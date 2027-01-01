//! NVIDIA Turing (`sm_75`) 128-bit SASS encoder and disassembler.
//!
//! Bit encodings follow the MIT-licensed Mesa NAK `sm70_encode.rs` specification
//! for Turing (`SM 7.5`, e.g. TU102/TU104/TU106/TU116/TU117).

use std::fmt::Write as _;

/// 128-bit SASS instruction word (`[w0, w1, w2, w3]` little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inst(pub [u32; 4]);

impl Inst {
    #[inline]
    pub fn set_bits(&mut self, lo: usize, hi: usize, val: u64) {
        debug_assert!(lo <= hi && hi < 128);
        for b in lo..=hi {
            let bit = ((val >> (b - lo)) & 1) as u32;
            let wi = b / 32;
            let bi = b % 32;
            if bit != 0 {
                self.0[wi] |= 1u32 << bi;
            } else {
                self.0[wi] &= !(1u32 << bi);
            }
        }
    }

    #[inline]
    pub fn get_bits(&self, lo: usize, hi: usize) -> u64 {
        debug_assert!(lo <= hi && hi < 128);
        let mut out = 0u64;
        for b in lo..=hi {
            let wi = b / 32;
            let bi = b % 32;
            if ((self.0[wi] >> bi) & 1) != 0 {
                out |= 1u64 << (b - lo);
            }
        }
        out
    }

    #[inline]
    pub fn set_pred(&mut self, pred: u8, pred_inv: bool) {
        self.set_bits(12, 14, (pred & 7) as u64);
        self.set_bits(15, 15, pred_inv as u64);
    }

    #[inline]
    pub fn set_sched(&mut self, sched: Sched) {
        self.set_bits(105, 108, (sched.delay & 0xF) as u64);
        self.set_bits(109, 109, sched.yld as u64);
        self.set_bits(110, 112, (sched.wr_bar.unwrap_or(7) & 7) as u64);
        self.set_bits(113, 115, (sched.rd_bar.unwrap_or(7) & 7) as u64);
        self.set_bits(116, 121, (sched.wt_mask & 0x3F) as u64);
        self.set_bits(122, 125, (sched.reuse & 0xF) as u64);
    }

    #[inline]
    pub fn sched(&self) -> Sched {
        let wr = self.get_bits(110, 112) as u8;
        let rd = self.get_bits(113, 115) as u8;
        Sched {
            delay: self.get_bits(105, 108) as u8,
            yld: self.get_bits(109, 109) != 0,
            wr_bar: if wr < 6 { Some(wr) } else { None },
            rd_bar: if rd < 6 { Some(rd) } else { None },
            wt_mask: self.get_bits(116, 121) as u8,
            reuse: self.get_bits(122, 125) as u8,
        }
    }
}

/// Per-instruction SASS control word (stall cycles, yield, dependency barriers, reuse).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sched {
    pub delay: u8,
    pub yld: bool,
    pub wr_bar: Option<u8>,
    pub rd_bar: Option<u8>,
    pub wt_mask: u8,
    pub reuse: u8,
}

impl Default for Sched {
    fn default() -> Self {
        Self {
            delay: 1,
            yld: false,
            wr_bar: None,
            rd_bar: None,
            wt_mask: 0,
            reuse: 0,
        }
    }
}

/// Predicate guard (`@P0`, `@!P0`, or unconditional `@PT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Guard {
    pub pred: u8,
    pub inv: bool,
}

impl Default for Guard {
    fn default() -> Self {
        Self { pred: 7, inv: false }
    }
}

/// FP16x2 operand lane swizzle (`.H0_H0` / `.H1_H1` for packed `F16v2` ALU ops).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Swizzle {
    #[default]
    None = 0,
    H0H0 = 2,
    H1H1 = 3,
}

/// General ALU source operand (GPR, UGPR, immediate u32, or constant bank `c[bank][off]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AluSrc {
    Reg {
        reg: u8,
        neg: bool,
        abs: bool,
        swizzle: Swizzle,
    },
    UReg {
        reg: u8,
        neg: bool,
        abs: bool,
        swizzle: Swizzle,
    },
    Imm32(u32),
    CBuf {
        bank: u8,
        offset: u16,
        neg: bool,
        abs: bool,
        swizzle: Swizzle,
    },
}

impl AluSrc {
    pub const RZ: Self = Self::Reg {
        reg: 255,
        neg: false,
        abs: false,
        swizzle: Swizzle::None,
    };

    pub const URZ: Self = Self::UReg {
        reg: 63,
        neg: false,
        abs: false,
        swizzle: Swizzle::None,
    };

    pub fn reg(r: u8) -> Self {
        Self::Reg {
            reg: r,
            neg: false,
            abs: false,
            swizzle: Swizzle::None,
        }
    }

    pub fn ureg(r: u8) -> Self {
        Self::UReg {
            reg: r,
            neg: false,
            abs: false,
            swizzle: Swizzle::None,
        }
    }
}

/// Memory element width (`U8`..`B128`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    B32 = 4,
    B64 = 5,
    B128 = 6,
}

impl MemType {
    pub fn regs(self) -> u8 {
        match self {
            Self::B64 => 2,
            Self::B128 => 4,
            _ => 1,
        }
    }
}

/// Memory coherence scope on Turing (`SM 7.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemScope {
    Cta = 0,
    Gpu = 2,
    Sys = 3,
}

/// Memory ordering / cache policy on Turing (`SM 7.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemOrder {
    /// Read-only constant-cached global load (`LDG.E.CONSTANT`, scope=SYS, order=0).
    Constant = 0,
    /// Weak / L1-cached default global load/store (`LDG.E` / `STG.E`, scope=CTA, order=1).
    Weak = 1,
    /// Strong coherent load/store (`LDG.E.<CTA|GPU|SYS>` / `STG.E.<CTA|GPU|SYS>`, order=2).
    Strong = 2,
}

/// Cache control operation for `CCTL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CctlOp {
    Pf1 = 0,
    Pf2 = 1,
    Wb = 2,
    Iv = 3,
    IvAll = 4,
    Rs = 5,
    IvAllP = 6,
    WbAll = 7,
    WbAllP = 8,
}

/// CTA barrier mode for `BAR` (`0x31d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BarMode {
    Sync = 0,
    Arv = 1,
    Red = 2,
    Scan = 3,
}

/// CTA barrier reduction op for `BAR.RED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BarRedOp {
    Popc = 0,
    And = 1,
    Or = 2,
}

/// Shared memory matrix load layout for `LDSM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LdsmLayout {
    M88 = 0,
    Mt88 = 1,
}

/// Half-precision Tensor Core MMA shape for `HMMA` (SM 7.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HmmaShape {
    M16N8K8 = 0,
    M16N8K16 = 1,
}

/// Integer Tensor Core MMA shape for `IMMA` (SM 7.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ImmaShape {
    M8N8K16 = 0,
    M8N8K32 = 2,
}

/// L2/L1 cache eviction priority on Turing (`SM 7.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemEvict {
    First = 0,
    Normal = 1,
    Last = 2,
    LastUse = 3,
    Unchanged = 4,
    NoAllocate = 5,
}

/// Constant-buffer load indexing mode for bound `LDC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LdcMode {
    Indexed = 0,
    IndexedLinear = 1,
    IndexedSegmented = 2,
    IndexedSegmentedLinear = 3,
}

/// Texture dimensionality for `TEX`/`TLD`/`TLD4`/`TMML`/`TXD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TexDim {
    D1 = 0,
    D2 = 1,
    D3 = 2,
    Cube = 3,
    Array1D = 4,
    Array2D = 5,
    ArrayCube = 7,
}

/// Texture LOD mode for `TEX` and `TLD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TexLodMode {
    Auto = 0,
    Zero = 1,
    Bias = 2,
    Lod = 3,
    Clamp = 4,
    BiasClamp = 5,
}

/// Texture offset mode for `TEX`/`TLD`/`TLD4`/`TXD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TexOffsetMode {
    None = 0,
    AddOffI = 1,
    PerPx = 2,
}

/// Texture handle reference (bound constant buffer vs. bindless `.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TexRef {
    CBuf { bank: u8, offset: u16 },
    Bindless,
}

/// Texture query selector for `TXQ`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TexQuery {
    Dimension = 0,
    TextureType = 1,
    SamplerPos = 2,
}

/// Surface image dimensionality for `SULD`/`SUST`/`SUATOM`/`SURED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ImageDim {
    D1 = 0,
    D1Buffer = 1,
    D1Array = 2,
    D2 = 3,
    D2Array = 4,
    D3 = 5,
}

/// Surface access mode: binary (`SULD.D`/`SUST.D`) vs. formatted (`SULD.P`/`SUST.P`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageAccess {
    Binary(MemType),
    Formatted(u8),
}

/// Interpolation sample location for `IPA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum InterpLoc {
    Default = 0,
    Centroid = 1,
    Offset = 2,
}

/// Interpolation frequency for `IPA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum InterpFreq {
    Pass = 0,
    Constant = 1,
    State = 2,
}

/// ISBE access type for `ISBERD`/`ISBEWR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum IsbeAccess {
    Map = 0,
    Patch = 1,
    Primitive = 2,
    Attribute = 3,
}

/// Pixel attribute selector for `PIXLD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PixVal {
    MsCount = 0,
    CovMask = 1,
    CentroidOffset = 2,
    MyIndex = 3,
    InnerCoverage = 4,
}

/// Geometry shader output operation for `OUT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OutType {
    Final = 0,
    Emit = 1,
    Cut = 2,
    EmitThenCut = 3,
}

/// Integer comparison mode for `ISETP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum IntCmp {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
}

/// Floating-point comparison mode for `FSETP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FloatCmp {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
    Num = 7,
    Nan = 8,
    Ltu = 9,
    Equ = 10,
    Leu = 11,
    Gtu = 12,
    Neu = 13,
    Geu = 14,
}

/// Predicate combining op for `ISETP` / `FSETP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PredCombine {
    And = 0,
    Or = 1,
    Xor = 2,
}

/// Multi-function unit operation (`MUFU.*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MufuOp {
    Cos = 0,
    Sin = 1,
    Ex2 = 2,
    Lg2 = 3,
    Rcp = 4,
    Rsq = 5,
    Sqrt = 8,
    Tanh = 9,
}

/// Warp shuffle mode (`SHFL.<IDX|UP|DOWN|BFLY>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ShflOp {
    Idx = 0,
    Up = 1,
    Down = 2,
    Bfly = 3,
}

/// Warp vote mode (`VOTE.<ALL|ANY|EQ>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VoteOp {
    All = 0,
    Any = 1,
    Eq = 2,
}

/// Floating-point rounding mode for `F2I`, `I2F`, `F2F`, `FRND`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RndMode {
    Rn = 0,
    Rm = 1,
    Rp = 2,
    Rz = 3,
}

/// Atomic data type for `ATOMS` / `ATOMG` / `RED` on SM 7.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AtomType {
    U32 = 0,
    I32 = 1,
    U64 = 2,
    F32 = 3,
    F16v2 = 4,
    I64 = 5,
    F64 = 6,
}

/// Atomic operation for `ATOMS` on SM 7.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AtomOp {
    Add = 0,
    Min = 1,
    Max = 2,
    Inc = 3,
    Dec = 4,
    And = 5,
    Or = 6,
    Xor = 7,
    Exch = 8,
}

/// Known `S2R` special register indices (from Mesa NAK `nak_private.h`).
pub const SR_LANEID: u8 = 0x00;
pub const SR_TID_X: u8 = 0x21;
pub const SR_TID_Y: u8 = 0x22;
pub const SR_TID_Z: u8 = 0x23;
pub const SR_CTAID_X: u8 = 0x25;
pub const SR_CTAID_Y: u8 = 0x26;
pub const SR_CTAID_Z: u8 = 0x27;
pub const SR_CLOCKLO: u8 = 0x50;
pub const SR_CLOCKHI: u8 = 0x51;

pub fn parse_special_reg(name: &str) -> Option<u8> {
    match name.to_ascii_uppercase().as_str() {
        "SR_LANEID" => Some(SR_LANEID),
        "SR_TID.X" | "SR_TID_X" => Some(SR_TID_X),
        "SR_TID.Y" | "SR_TID_Y" => Some(SR_TID_Y),
        "SR_TID.Z" | "SR_TID_Z" => Some(SR_TID_Z),
        "SR_CTAID.X" | "SR_CTAID_X" => Some(SR_CTAID_X),
        "SR_CTAID.Y" | "SR_CTAID_Y" => Some(SR_CTAID_Y),
        "SR_CTAID.Z" | "SR_CTAID_Z" => Some(SR_CTAID_Z),
        "SR_CLOCKLO" | "SR_CLOCK_LO" => Some(SR_CLOCKLO),
        "SR_CLOCKHI" | "SR_CLOCK_HI" => Some(SR_CLOCKHI),
        _ => None,
    }
}

fn encode_alu_cb(inst: &mut Inst, bank: u8, offset: u16, neg: bool, abs: bool, swz: Swizzle, is_fp16: bool) {
    // set_src_cb(32..59, cx_bit=91): offset in bits 38..53, bank in bits 54..58
    inst.set_bits(38, 53, offset as u64);
    inst.set_bits(54, 58, (bank & 0x1F) as u64);
    inst.set_bits(91, 91, 0);
    inst.set_bits(62, 62, abs as u64);
    inst.set_bits(63, 63, neg as u64);
    if is_fp16 {
        inst.set_bits(60, 61, swz as u64);
    }
}

fn encode_alu_ureg_s1(inst: &mut Inst, reg: u8, neg: bool, abs: bool, swz: Swizzle, is_fp16: bool) {
    inst.set_bits(32, 37, (reg & 0x3F) as u64);
    inst.set_bits(62, 62, abs as u64);
    inst.set_bits(63, 63, neg as u64);
    if is_fp16 {
        inst.set_bits(60, 61, swz as u64);
    }
    inst.set_bits(91, 91, 1);
}

fn encode_alu_src0(inst: &mut Inst, reg: u8, neg: bool, abs: bool, swz: Swizzle, is_fp16: bool, is_u: bool) {
    if is_u {
        inst.set_bits(24, 29, (reg & 0x3F) as u64);
    } else {
        inst.set_bits(24, 31, reg as u64);
    }
    inst.set_bits(72, 72, neg as u64);
    inst.set_bits(73, 73, abs as u64);
    if is_fp16 {
        inst.set_bits(74, 75, swz as u64);
    }
}

fn encode_alu_src2(inst: &mut Inst, reg: u8, neg: bool, abs: bool, swz: Swizzle, is_fp16: bool, is_u: bool) {
    if is_u {
        inst.set_bits(64, 69, (reg & 0x3F) as u64);
    } else {
        inst.set_bits(64, 71, reg as u64);
    }
    if is_fp16 {
        inst.set_bits(81, 82, swz as u64);
        inst.set_bits(83, 83, abs as u64);
        inst.set_bits(84, 84, neg as u64);
    } else {
        inst.set_bits(74, 74, abs as u64);
        inst.set_bits(75, 75, neg as u64);
    }
}

fn encode_alu_base(
    inst: &mut Inst,
    opcode: u16,
    dst: Option<u8>,
    src0: Option<AluSrc>,
    src1: Option<AluSrc>,
    src2: Option<AluSrc>,
    is_fp16: bool,
) -> Result<(), String> {
    if let Some(d) = dst {
        inst.set_bits(16, 23, d as u64);
    }
    if let Some(s0) = src0 {
        match s0 {
            AluSrc::Reg { reg, neg, abs, swizzle } => {
                encode_alu_src0(inst, reg, neg, abs, swizzle, is_fp16, false);
            }
            _ => return Err("ALU src0 must be a GPR".into()),
        }
    }
    let form: u8 = match src2 {
        None => match src1 {
            None => 1,
            Some(AluSrc::Reg { reg, neg, abs, swizzle }) => {
                inst.set_bits(32, 39, reg as u64);
                inst.set_bits(62, 62, abs as u64);
                inst.set_bits(63, 63, neg as u64);
                if is_fp16 {
                    inst.set_bits(60, 61, swizzle as u64);
                }
                1
            }
            Some(AluSrc::UReg { reg, neg, abs, swizzle }) => {
                encode_alu_ureg_s1(inst, reg, neg, abs, swizzle, is_fp16);
                6
            }
            Some(AluSrc::Imm32(imm)) => {
                inst.set_bits(32, 63, imm as u64);
                4
            }
            Some(AluSrc::CBuf { bank, offset, neg, abs, swizzle }) => {
                encode_alu_cb(inst, bank, offset, neg, abs, swizzle, is_fp16);
                5
            }
        },
        Some(AluSrc::Reg { reg: r2, neg: n2, abs: a2, swizzle: sw2 }) => {
            encode_alu_src2(inst, r2, n2, a2, sw2, is_fp16, false);
            match src1 {
                None => 1,
                Some(AluSrc::Reg { reg, neg, abs, swizzle }) => {
                    inst.set_bits(32, 39, reg as u64);
                    inst.set_bits(62, 62, abs as u64);
                    inst.set_bits(63, 63, neg as u64);
                    if is_fp16 {
                        inst.set_bits(60, 61, swizzle as u64);
                    }
                    1
                }
                Some(AluSrc::UReg { reg, neg, abs, swizzle }) => {
                    encode_alu_ureg_s1(inst, reg, neg, abs, swizzle, is_fp16);
                    6
                }
                Some(AluSrc::Imm32(imm)) => {
                    inst.set_bits(32, 63, imm as u64);
                    4
                }
                Some(AluSrc::CBuf { bank, offset, neg, abs, swizzle }) => {
                    encode_alu_cb(inst, bank, offset, neg, abs, swizzle, is_fp16);
                    5
                }
            }
        }
        Some(AluSrc::UReg { reg: r2, neg: n2, abs: a2, swizzle: sw2 }) => {
            encode_alu_ureg_s1(inst, r2, n2, a2, sw2, is_fp16);
            match src1 {
                Some(AluSrc::Reg { reg, neg, abs, swizzle }) => {
                    encode_alu_src2(inst, reg, neg, abs, swizzle, is_fp16, false);
                }
                None => {}
                _ => return Err("cannot have two non-GPR ALU sources".into()),
            }
            7
        }
        Some(AluSrc::Imm32(imm2)) => {
            inst.set_bits(32, 63, imm2 as u64);
            match src1 {
                Some(AluSrc::Reg { reg, neg, abs, swizzle }) => {
                    encode_alu_src2(inst, reg, neg, abs, swizzle, is_fp16, false);
                }
                None => {}
                _ => return Err("cannot have two non-GPR ALU sources".into()),
            }
            2
        }
        Some(AluSrc::CBuf { bank, offset, neg, abs, swizzle }) => {
            encode_alu_cb(inst, bank, offset, neg, abs, swizzle, is_fp16);
            match src1 {
                Some(AluSrc::Reg { reg, neg: n1, abs: a1, swizzle: sw1 }) => {
                    encode_alu_src2(inst, reg, n1, a1, sw1, is_fp16, false);
                }
                None => {}
                _ => return Err("cannot have two non-GPR ALU sources".into()),
            }
            3
        }
    };
    inst.set_bits(0, 8, (opcode & 0x1FF) as u64);
    inst.set_bits(9, 11, form as u64);
    Ok(())
}

fn encode_alu(
    inst: &mut Inst,
    opcode: u16,
    dst: Option<u8>,
    src0: Option<AluSrc>,
    src1: Option<AluSrc>,
    src2: Option<AluSrc>,
) -> Result<(), String> {
    encode_alu_base(inst, opcode, dst, src0, src1, src2, false)
}

fn encode_fp16v2_alu(
    inst: &mut Inst,
    opcode: u16,
    dst: Option<u8>,
    src0: Option<AluSrc>,
    src1: Option<AluSrc>,
    src2: Option<AluSrc>,
) -> Result<(), String> {
    encode_alu_base(inst, opcode, dst, src0, src1, src2, true)
}

fn encode_ualu(
    inst: &mut Inst,
    opcode: u16,
    dst: Option<u8>,
    src0: Option<AluSrc>,
    src1: Option<AluSrc>,
    src2: Option<AluSrc>,
) -> Result<(), String> {
    if let Some(d) = dst {
        inst.set_bits(16, 21, (d & 0x3F) as u64);
    }
    inst.set_bits(91, 91, 1);
    if let Some(s0) = src0 {
        match s0 {
            AluSrc::UReg { reg, neg, abs, .. } => {
                encode_alu_src0(inst, reg, neg, abs, Swizzle::None, false, true);
            }
            _ => return Err("UALU src0 must be a UGPR (UR0..UR62 or URZ)".into()),
        }
    }
    let form: u8 = match src2 {
        None => match src1 {
            None => 1,
            Some(AluSrc::UReg { reg, neg, abs, .. }) => {
                encode_alu_ureg_s1(inst, reg, neg, abs, Swizzle::None, false);
                1
            }
            Some(AluSrc::Imm32(imm)) => {
                inst.set_bits(32, 63, imm as u64);
                4
            }
            _ => return Err("UALU src1 must be a UGPR or Imm32".into()),
        },
        Some(AluSrc::UReg { reg: r2, neg: n2, abs: a2, .. }) => {
            encode_alu_src2(inst, r2, n2, a2, Swizzle::None, false, true);
            match src1 {
                None => 1,
                Some(AluSrc::UReg { reg, neg, abs, .. }) => {
                    encode_alu_ureg_s1(inst, reg, neg, abs, Swizzle::None, false);
                    1
                }
                Some(AluSrc::Imm32(imm)) => {
                    inst.set_bits(32, 63, imm as u64);
                    4
                }
                _ => return Err("UALU src1 must be a UGPR or Imm32".into()),
            }
        }
        Some(AluSrc::Imm32(imm2)) => {
            inst.set_bits(32, 63, imm2 as u64);
            match src1 {
                Some(AluSrc::UReg { reg, neg, abs, .. }) => {
                    encode_alu_src2(inst, reg, neg, abs, Swizzle::None, false, true);
                }
                None => {}
                _ => return Err("UALU cannot have two immediate sources".into()),
            }
            2
        }
        _ => return Err("UALU src2 must be a UGPR or Imm32".into()),
    };
    inst.set_bits(0, 8, (opcode & 0x1FF) as u64);
    inst.set_bits(9, 11, form as u64);
    Ok(())
}

pub fn encode_nop(guard: Guard, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x918);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_exit(guard: Guard, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x94d);
    i.set_bits(87, 89, 7);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_bar_sync(guard: Guard, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0xb1d);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_bar(
    guard: Guard,
    mode: BarMode,
    red_op: BarRedOp,
    dst: u8,
    pdst: u8,
    bar_reg: u8,
    cnt_reg: u8,
    psrc: u8,
    psrc_inv: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x31d);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, bar_reg as u64);
    i.set_bits(32, 39, cnt_reg as u64);
    i.set_bits(74, 75, red_op as u64);
    i.set_bits(77, 78, mode as u64);
    i.set_bits(81, 83, (pdst & 7) as u64);
    i.set_bits(87, 89, (psrc & 7) as u64);
    i.set_bits(90, 90, psrc_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_bclear(guard: Guard, bar: u8, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x355);
    i.set_bits(16, 23, 255); // RZ
    i.set_bits(24, 27, (bar & 0xF) as u64);
    i.set_bits(84, 84, 1); // .CLEAR
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_bmov_to_gpr(
    guard: Guard,
    dst: u8,
    bar: u8,
    clear: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x355);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 27, (bar & 0xF) as u64);
    i.set_bits(84, 84, clear as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_bmov_to_bar(
    guard: Guard,
    bar: u8,
    src_reg: u8,
    clear: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x356);
    i.set_bits(24, 27, (bar & 0xF) as u64);
    i.set_bits(32, 39, src_reg as u64);
    i.set_bits(84, 84, clear as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_bssy(
    guard: Guard,
    bar: u8,
    rel_bytes: i64,
    cond_pred: u8,
    cond_inv: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if rel_bytes % 4 != 0 {
        return Err("BSSY target offset must be 4-byte aligned".into());
    }
    let rel_words = rel_bytes / 4;
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x945);
    i.set_bits(16, 19, (bar & 0xF) as u64);
    i.set_bits(34, 63, (rel_words as u64) & 0x3FFF_FFFF);
    i.set_bits(87, 89, (cond_pred & 7) as u64);
    i.set_bits(90, 90, cond_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_bsync(
    guard: Guard,
    bar: u8,
    cond_pred: u8,
    cond_inv: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x941);
    i.set_bits(16, 19, (bar & 0xF) as u64);
    i.set_bits(87, 89, (cond_pred & 7) as u64);
    i.set_bits(90, 90, cond_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_break(
    guard: Guard,
    bar: u8,
    cond_pred: u8,
    cond_inv: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x942);
    i.set_bits(16, 19, (bar & 0xF) as u64);
    i.set_bits(87, 89, (cond_pred & 7) as u64);
    i.set_bits(90, 90, cond_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_nanosleep(guard: Guard, time: AluSrc, sched: Sched) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x15d, None, None, Some(time), None)?;
    i.set_bits(87, 89, 7); // PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_cctl(
    guard: Guard,
    op: CctlOp,
    addr_reg: u8,
    offset: i32,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x98f);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 63, offset as u32 as u64);
    i.set_bits(87, 90, op as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ldsm(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    uaddr: Option<u8>,
    offset: i32,
    mat_count: u8,
    layout: LdsmLayout,
    sched: Sched,
) -> Result<Inst, String> {
    let cnt_enc = match mat_count {
        1 => 0u64,
        2 => 1u64,
        4 => 2u64,
        _ => return Err(format!("invalid LDSM matrix count {mat_count} (expected 1, 2, or 4)")),
    };
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x83b);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 37, uaddr.unwrap_or(63) as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(72, 73, cnt_enc);
    i.set_bits(78, 79, layout as u64);
    i.set_bits(91, 91, uaddr.is_some() as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_movm(guard: Guard, dst: u8, src_reg: u8, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x23a);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, src_reg as u64);
    i.set_bits(78, 79, 0); // MT88
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_hmma(
    guard: Guard,
    dst: u8,
    src_a: u8,
    src_b: u8,
    src_c: u8,
    shape: HmmaShape,
    dst_f32: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x23c);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, src_a as u64);
    i.set_bits(32, 39, src_b as u64);
    i.set_bits(64, 71, src_c as u64);
    let sv = shape as u64;
    i.set_bits(75, 75, sv & 1);
    i.set_bits(78, 78, (sv >> 1) & 1);
    i.set_bits(76, 76, dst_f32 as u64);
    i.set_bits(82, 83, 0); // F16 source on SM75
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_imma(
    guard: Guard,
    dst: u8,
    src_a: u8,
    src_b: u8,
    src_c: u8,
    shape: ImmaShape,
    a_signed: bool,
    b_signed: bool,
    a_4bit: bool,
    b_4bit: bool,
    sat: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x237);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, src_a as u64);
    i.set_bits(32, 39, src_b as u64);
    i.set_bits(64, 71, src_c as u64);
    i.set_bits(74, 74, 1); // SRC1.COL
    let sv = shape as u64;
    i.set_bits(75, 75, sv & 1);
    i.set_bits(85, 86, (sv >> 1) & 3);
    i.set_bits(76, 76, a_signed as u64);
    i.set_bits(78, 78, b_signed as u64);
    i.set_bits(82, 82, sat as u64);
    i.set_bits(83, 83, a_4bit as u64);
    i.set_bits(84, 84, b_4bit as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_bra(guard: Guard, rel_bytes: i64, sched: Sched) -> Result<Inst, String> {
    if (rel_bytes & 3) != 0 {
        return Err("BRA relative offset must be 4-byte aligned".into());
    }
    let rel_words = rel_bytes >> 2;
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x947);
    i.set_bits(32, 32, 0);
    i.set_bits(34, 81, (rel_words as u64) & ((1u64 << 48) - 1));
    i.set_bits(87, 89, 7); // unconditional internal cond; guard predicate in 12..15
    i.set_bits(90, 90, 0);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_s2r(guard: Guard, dst: u8, sr_idx: u8, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x919);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(72, 79, sr_idx as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_mov(guard: Guard, dst: u8, src: AluSrc, sched: Sched) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x002, Some(dst), None, Some(src), None)?;
    i.set_bits(72, 75, 0xF); // quad_lanes = all
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_ldc_ex(
    guard: Guard,
    dst: u8,
    mem_type: MemType,
    bank: u8,
    offset: u16,
    idx_reg: u8,
    mode: LdcMode,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0xb82);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, idx_reg as u64);
    i.set_bits(38, 53, offset as u64);
    i.set_bits(54, 58, (bank & 0x1F) as u64);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(78, 79, mode as u64);
    i.set_bits(91, 91, 0); // Bound
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_ldc(
    guard: Guard,
    dst: u8,
    mem_type: MemType,
    bank: u8,
    offset: u16,
    idx_reg: u8,
    sched: Sched,
) -> Inst {
    encode_ldc_ex(
        guard,
        dst,
        mem_type,
        bank,
        offset,
        idx_reg,
        LdcMode::Indexed,
        sched,
    )
}

pub fn encode_ldc_bindless(
    guard: Guard,
    dst: u8,
    mem_type: MemType,
    uhandle: u8,
    offset: u16,
    idx_reg: u8,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x582);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 29, (uhandle & 0x3F) as u64);
    i.set_bits(38, 53, offset as u64);
    i.set_bits(64, 71, idx_reg as u64);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(91, 91, 1); // Bindless
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_iadd3_full(
    guard: Guard,
    dst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    mut s2: AluSrc,
    overflow_pd: u8,
    carry_in: Option<(u8, bool)>,
    sched: Sched,
) -> Result<Inst, String> {
    // SM75 IADD3 requires s0 and s2 to be GPRs; only s1 may be Imm32/CBuf (form 4/5).
    if !matches!(s0, AluSrc::Reg { .. }) && matches!(s1, AluSrc::Reg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
    }
    if !matches!(s2, AluSrc::Reg { .. }) && matches!(s1, AluSrc::Reg { .. }) {
        std::mem::swap(&mut s2, &mut s1);
    }
    let mut i = Inst::default();
    encode_alu(&mut i, 0x010, Some(dst), Some(s0), Some(s1), Some(s2))?;
    // pred carry-in 0 (87..90, inv 90) & carry-in 1 (77..80, inv 80 = !PT)
    i.set_bits(77, 79, 7);
    i.set_bits(80, 80, 1);
    if let Some((cp, cinv)) = carry_in {
        i.set_bits(74, 74, 1); // .X
        i.set_bits(87, 89, (cp & 7) as u64);
        i.set_bits(90, 90, cinv as u64);
    } else {
        i.set_bits(87, 89, 7);
        i.set_bits(90, 90, 1);
    }
    // overflow dst0 (81..83) & dst1 (84..86 = PT)
    i.set_bits(81, 83, (overflow_pd & 7) as u64);
    i.set_bits(84, 86, 7);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_iadd3(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    s2: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    encode_iadd3_full(guard, dst, s0, s1, s2, 7, None, sched)
}

pub fn encode_imad(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    s2: AluSrc,
    wide: bool,
    signed: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    let op = if wide { 0x025 } else { 0x024 };
    encode_alu(&mut i, op, Some(dst), Some(s0), Some(s1), Some(s2))?;
    i.set_bits(73, 73, signed as u64);
    i.set_bits(81, 83, 7); // pred dst = PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_idp4a(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    s2: AluSrc,
    s0_signed: bool,
    s1_signed: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if matches!(s1, AluSrc::Imm32(_)) {
        return Err("IDP4A src1 cannot be an immediate on SM75 (must be GPR, UGPR, or CBuf)".into());
    }
    let mut i = Inst::default();
    encode_alu(&mut i, 0x026, Some(dst), Some(s0), Some(s1), Some(s2))?;
    i.set_bits(73, 73, s0_signed as u64);
    i.set_bits(74, 74, s1_signed as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_lop3(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    s2: AluSrc,
    lut: u8,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x012, Some(dst), Some(s0), Some(s1), Some(s2))?;
    i.set_bits(72, 79, lut as u64);
    i.set_bits(80, 80, 0);
    i.set_bits(81, 83, 7); // pred dst = PT
    i.set_bits(87, 89, 7); // pred src = False (!PT)
    i.set_bits(90, 90, 1);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_shf(
    guard: Guard,
    dst: u8,
    low: AluSrc,
    shift: AluSrc,
    high: AluSrc,
    right: bool,
    signed: bool,
    wrap: bool,
    dst_high: bool,
    is_64: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x019, Some(dst), Some(low), Some(shift), Some(high))?;
    let dtype = match (is_64, signed) {
        (true, true) => 0u64,   // I64
        (true, false) => 1u64,  // U64
        (false, true) => 2u64,  // I32
        (false, false) => 3u64, // U32
    };
    i.set_bits(73, 74, dtype);
    i.set_bits(75, 75, wrap as u64);
    i.set_bits(76, 76, right as u64);
    i.set_bits(80, 80, dst_high as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_shfl(
    guard: Guard,
    op: ShflOp,
    dst: u8,
    pred_dst: u8,
    src_reg: u8,
    lane: AluSrc,
    c: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    match (lane, c) {
        (AluSrc::Reg { reg: lr, .. }, AluSrc::Reg { reg: cr, .. }) => {
            i.set_bits(0, 11, 0x389);
            i.set_bits(32, 39, lr as u64);
            i.set_bits(64, 71, cr as u64);
        }
        (AluSrc::Reg { reg: lr, .. }, AluSrc::Imm32(imm_c)) => {
            i.set_bits(0, 11, 0x589);
            i.set_bits(32, 39, lr as u64);
            i.set_bits(40, 52, (imm_c & 0x1FFF) as u64);
        }
        (AluSrc::Imm32(imm_l), AluSrc::Reg { reg: cr, .. }) => {
            i.set_bits(0, 11, 0x989);
            i.set_bits(53, 57, (imm_l & 0x1F) as u64);
            i.set_bits(64, 71, cr as u64);
        }
        (AluSrc::Imm32(imm_l), AluSrc::Imm32(imm_c)) => {
            i.set_bits(0, 11, 0xf89);
            i.set_bits(40, 52, (imm_c & 0x1FFF) as u64);
            i.set_bits(53, 57, (imm_l & 0x1F) as u64);
        }
        _ => return Err("SHFL lane and c must be GPR or Imm32".into()),
    }
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, src_reg as u64);
    i.set_bits(58, 59, op as u64);
    i.set_bits(81, 83, (pred_dst & 7) as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_vote(
    guard: Guard,
    op: VoteOp,
    ballot_dst: u8,
    pred_dst: u8,
    pred_src: u8,
    pred_src_inv: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x806);
    i.set_bits(16, 23, ballot_dst as u64);
    i.set_bits(72, 73, op as u64);
    i.set_bits(81, 83, (pred_dst & 7) as u64);
    i.set_bits(87, 89, (pred_src & 7) as u64);
    i.set_bits(90, 90, pred_src_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_popc(
    guard: Guard,
    dst: u8,
    src: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x109, Some(dst), None, Some(src), None)?;
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_sel(
    guard: Guard,
    dst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    mut cond_pred: u8,
    mut cond_inv: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !matches!(s0, AluSrc::Reg { .. }) && matches!(s1, AluSrc::Reg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
        cond_inv = !cond_inv;
    }
    if cond_pred > 7 {
        cond_pred = 7;
    }
    let mut i = Inst::default();
    encode_alu(&mut i, 0x007, Some(dst), Some(s0), Some(s1), None)?;
    i.set_bits(87, 89, (cond_pred & 7) as u64);
    i.set_bits(90, 90, cond_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_fmnmx(
    guard: Guard,
    dst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    min_pred: u8,
    min_inv: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !matches!(s0, AluSrc::Reg { .. }) && matches!(s1, AluSrc::Reg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
    }
    let mut i = Inst::default();
    encode_alu(&mut i, 0x009, Some(dst), Some(s0), Some(s1), None)?;
    i.set_bits(87, 89, (min_pred & 7) as u64);
    i.set_bits(90, 90, min_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_imnmx(
    guard: Guard,
    dst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    signed: bool,
    min_pred: u8,
    min_inv: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !matches!(s0, AluSrc::Reg { .. }) && matches!(s1, AluSrc::Reg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
    }
    let mut i = Inst::default();
    encode_alu(&mut i, 0x017, Some(dst), Some(s0), Some(s1), None)?;
    i.set_bits(73, 73, signed as u64);
    i.set_bits(87, 89, (min_pred & 7) as u64);
    i.set_bits(90, 90, min_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_prmt(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    sel: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x016, Some(dst), Some(s0), Some(sel), Some(s1))?;
    i.set_bits(72, 74, 0); // PrmtMode::Index
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_f2i(
    guard: Guard,
    dst: u8,
    src: AluSrc,
    dst_signed: bool,
    dst_bytes: u8,
    src_bytes: u8,
    rnd: RndMode,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    let op = if dst_bytes > 4 || src_bytes > 4 { 0x111 } else { 0x105 };
    encode_alu(&mut i, op, Some(dst), None, Some(src), None)?;
    i.set_bits(72, 72, dst_signed as u64);
    i.set_bits(75, 76, dst_bytes.ilog2() as u64);
    i.set_bits(78, 79, rnd as u64);
    i.set_bits(84, 85, src_bytes.ilog2() as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_i2f(
    guard: Guard,
    dst: u8,
    src: AluSrc,
    src_signed: bool,
    dst_bytes: u8,
    src_bytes: u8,
    rnd: RndMode,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    let op = if dst_bytes > 4 || src_bytes > 4 { 0x112 } else { 0x106 };
    encode_alu(&mut i, op, Some(dst), None, Some(src), None)?;
    i.set_bits(60, 61, 0);
    i.set_bits(74, 74, src_signed as u64);
    i.set_bits(75, 76, dst_bytes.ilog2() as u64);
    i.set_bits(78, 79, rnd as u64);
    i.set_bits(84, 85, src_bytes.ilog2() as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_f2f(
    guard: Guard,
    dst: u8,
    src: AluSrc,
    dst_bytes: u8,
    src_bytes: u8,
    rnd: RndMode,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    let op = if dst_bytes > 4 || src_bytes > 4 { 0x110 } else { 0x104 };
    encode_alu(&mut i, op, Some(dst), None, Some(src), None)?;
    i.set_bits(75, 76, dst_bytes.ilog2() as u64);
    i.set_bits(78, 79, rnd as u64);
    i.set_bits(84, 85, src_bytes.ilog2() as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_frnd(
    guard: Guard,
    dst: u8,
    src: AluSrc,
    bytes: u8,
    rnd: RndMode,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    let op = if bytes > 4 { 0x113 } else { 0x107 };
    encode_alu(&mut i, op, Some(dst), None, Some(src), None)?;
    i.set_bits(75, 76, bytes.ilog2() as u64);
    i.set_bits(78, 79, rnd as u64);
    i.set_bits(84, 85, bytes.ilog2() as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_atoms(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    data_reg: u8,
    atom_op: AtomOp,
    atom_type: AtomType,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x98c);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 69, 63); // URZ
    i.set_bits(73, 75, atom_type as u64);
    i.set_bits(78, 79, 0); // OffsetStride::X1
    i.set_bits(87, 90, atom_op as u64);
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_isetp(
    guard: Guard,
    pdst: u8,
    cmp: IntCmp,
    signed: bool,
    combine: PredCombine,
    s0: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x00c, None, Some(s0), Some(s1), None)?;
    i.set_bits(68, 70, 7); // low_cmp = PT
    i.set_bits(72, 72, 0); // ex = false
    i.set_bits(73, 73, signed as u64);
    i.set_bits(74, 75, combine as u64);
    i.set_bits(76, 78, cmp as u64);
    i.set_bits(81, 83, (pdst & 7) as u64);
    i.set_bits(84, 86, 7); // dst1 = PT
    i.set_bits(87, 89, 7); // accum = PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_fsetp(
    guard: Guard,
    pdst: u8,
    cmp: FloatCmp,
    combine: PredCombine,
    s0: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x00b, None, Some(s0), Some(s1), None)?;
    i.set_bits(74, 75, combine as u64);
    i.set_bits(76, 79, cmp as u64);
    i.set_bits(81, 83, (pdst & 7) as u64);
    i.set_bits(84, 86, 7);
    i.set_bits(87, 89, 7);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_fset(
    guard: Guard,
    dst: u8,
    cmp: FloatCmp,
    ftz: bool,
    s0: AluSrc,
    s1: AluSrc,
    psrc: u8,
    psrc_inv: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x00a, Some(dst), Some(s0), Some(s1), None)?;
    i.set_bits(76, 79, cmp as u64);
    i.set_bits(80, 80, ftz as u64);
    i.set_bits(87, 89, (psrc & 7) as u64);
    i.set_bits(90, 90, psrc_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_fswzadd(
    guard: Guard,
    dst: u8,
    s0_reg: u8,
    s1_reg: u8,
    subop: u8,
    ndv: bool,
    rnd: RndMode,
    ftz: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x822);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, s0_reg as u64);
    i.set_bits(32, 39, subop as u64);
    i.set_bits(64, 71, s1_reg as u64);
    i.set_bits(77, 77, ndv as u64);
    i.set_bits(78, 79, rnd as u64);
    i.set_bits(80, 80, ftz as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_dadd(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    rnd: RndMode,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x029, Some(dst), Some(s0), None, Some(s1))?;
    i.set_bits(78, 79, rnd as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_dmul(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    rnd: RndMode,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x028, Some(dst), Some(s0), Some(s1), None)?;
    i.set_bits(78, 79, rnd as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_dfma(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    s2: AluSrc,
    rnd: RndMode,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x02b, Some(dst), Some(s0), Some(s1), Some(s2))?;
    i.set_bits(78, 79, rnd as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_dsetp(
    guard: Guard,
    pdst: u8,
    cmp: FloatCmp,
    combine: PredCombine,
    s0: AluSrc,
    s1: AluSrc,
    accum: u8,
    accum_inv: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    if matches!(s1, AluSrc::Reg { .. }) {
        encode_alu(&mut i, 0x02a, None, Some(s0), Some(s1), None)?;
    } else {
        encode_alu(&mut i, 0x02a, None, Some(s0), None, Some(s1))?;
    }
    i.set_bits(74, 75, combine as u64);
    i.set_bits(76, 79, cmp as u64);
    i.set_bits(81, 83, (pdst & 7) as u64);
    i.set_bits(84, 86, 7);
    i.set_bits(87, 89, (accum & 7) as u64);
    i.set_bits(90, 90, accum_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_fadd(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    if matches!(s1, AluSrc::Reg { .. }) {
        encode_alu(&mut i, 0x021, Some(dst), Some(s0), Some(s1), None)?;
    } else {
        encode_alu(&mut i, 0x021, Some(dst), Some(s0), Some(AluSrc::RZ), Some(s1))?;
    }
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_fmul(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x020, Some(dst), Some(s0), Some(s1), Some(AluSrc::RZ))?;
    i.set_bits(84, 86, 0x4);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_ffma(
    guard: Guard,
    dst: u8,
    s0: AluSrc,
    s1: AluSrc,
    s2: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x023, Some(dst), Some(s0), Some(s1), Some(s2))?;
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_mufu(
    guard: Guard,
    op: MufuOp,
    dst: u8,
    src: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x108, Some(dst), None, Some(src), None)?;
    i.set_bits(74, 79, op as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

/// Shared-memory / atomic index scaling stride on Turing (`SM 7.5`, bits 78..79).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum OffsetStride {
    #[default]
    X1 = 0,
    X4 = 1,
    X8 = 2,
    X16 = 3,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ldg_u(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    addr_64: bool,
    uaddr_reg: u8,
    uaddr_64: bool,
    offset: i32,
    mem_type: MemType,
    order: MemOrder,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    let eff_scope = match order {
        MemOrder::Constant => MemScope::Sys,
        MemOrder::Weak => MemScope::Cta,
        MemOrder::Strong => scope,
    };
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x981);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 37, (uaddr_reg & 0x3F) as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 66, 0); // rev_pred(PT) = 7 - 7 = 0
    i.set_bits(72, 72, uaddr_64 as u64);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(77, 78, eff_scope as u64);
    i.set_bits(79, 80, order as u64);
    i.set_bits(81, 83, 7); // pred_dst = PT
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_bits(90, 90, addr_64 as u64);
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ldg_ex(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    mem_type: MemType,
    order: MemOrder,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    encode_ldg_u(guard, dst, addr_reg, true, 63, true, offset, mem_type, order, scope, sched)
}

pub fn encode_ldg(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    mem_type: MemType,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    encode_ldg_ex(guard, dst, addr_reg, offset, mem_type, MemOrder::Strong, scope, sched)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_stg_u(
    guard: Guard,
    addr_reg: u8,
    addr_64: bool,
    uaddr_reg: u8,
    uaddr_64: bool,
    offset: i32,
    data_reg: u8,
    mem_type: MemType,
    order: MemOrder,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    let eff_scope = match order {
        MemOrder::Constant => MemScope::Cta,
        MemOrder::Weak => MemScope::Cta,
        MemOrder::Strong => scope,
    };
    let eff_order = if order == MemOrder::Constant {
        MemOrder::Weak
    } else {
        order
    };
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x986);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 69, (uaddr_reg & 0x3F) as u64);
    i.set_bits(72, 72, uaddr_64 as u64);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(77, 78, eff_scope as u64);
    i.set_bits(79, 80, eff_order as u64);
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_bits(90, 90, addr_64 as u64);
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_stg_ex(
    guard: Guard,
    addr_reg: u8,
    offset: i32,
    data_reg: u8,
    mem_type: MemType,
    order: MemOrder,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    encode_stg_u(guard, addr_reg, true, 63, true, offset, data_reg, mem_type, order, scope, sched)
}

pub fn encode_stg(
    guard: Guard,
    addr_reg: u8,
    offset: i32,
    data_reg: u8,
    mem_type: MemType,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    encode_stg_ex(guard, addr_reg, offset, data_reg, mem_type, MemOrder::Strong, scope, sched)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_lds_u(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    uaddr_reg: u8,
    stride: OffsetStride,
    offset: i32,
    mem_type: MemType,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x984);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 37, (uaddr_reg & 0x3F) as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(78, 79, stride as u64);
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_lds(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    mem_type: MemType,
    sched: Sched,
) -> Inst {
    encode_lds_u(guard, dst, addr_reg, 63, OffsetStride::X1, offset, mem_type, sched)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_sts_u(
    guard: Guard,
    addr_reg: u8,
    uaddr_reg: u8,
    stride: OffsetStride,
    offset: i32,
    data_reg: u8,
    mem_type: MemType,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x988);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 69, (uaddr_reg & 0x3F) as u64);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(78, 79, stride as u64);
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_sts(
    guard: Guard,
    addr_reg: u8,
    offset: i32,
    data_reg: u8,
    mem_type: MemType,
    sched: Sched,
) -> Inst {
    encode_sts_u(guard, addr_reg, 63, OffsetStride::X1, offset, data_reg, mem_type, sched)
}

// =========================================================================
// FP16x2 packed math (2x FP32 throughput on Turing SM 7.5)
// =========================================================================

pub fn encode_hadd2(
    guard: Guard,
    dst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    sat: bool,
    f32_mode: bool,
    ftz: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !matches!(s0, AluSrc::Reg { .. }) && matches!(s1, AluSrc::Reg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
    }
    let mut i = Inst::default();
    if matches!(s1, AluSrc::Reg { .. }) {
        encode_fp16v2_alu(&mut i, 0x030, Some(dst), Some(s0), Some(s1), None)?;
    } else {
        encode_fp16v2_alu(&mut i, 0x030, Some(dst), Some(s0), None, Some(s1))?;
    }
    i.set_bits(77, 77, sat as u64);
    i.set_bits(78, 78, f32_mode as u64);
    i.set_bits(80, 80, ftz as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_hfma2(
    guard: Guard,
    dst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    s2: AluSrc,
    dnz: bool,
    sat: bool,
    f32_mode: bool,
    ftz: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !matches!(s0, AluSrc::Reg { .. }) && matches!(s1, AluSrc::Reg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
    }
    let mut i = Inst::default();
    encode_fp16v2_alu(&mut i, 0x031, Some(dst), Some(s0), Some(s1), Some(s2))?;
    i.set_bits(76, 76, dnz as u64);
    i.set_bits(77, 77, sat as u64);
    i.set_bits(78, 78, f32_mode as u64);
    i.set_bits(80, 80, ftz as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_hmul2(
    guard: Guard,
    dst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    dnz: bool,
    sat: bool,
    ftz: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !matches!(s0, AluSrc::Reg { .. }) && matches!(s1, AluSrc::Reg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
    }
    let mut i = Inst::default();
    encode_fp16v2_alu(&mut i, 0x032, Some(dst), Some(s0), Some(s1), None)?;
    i.set_bits(76, 76, dnz as u64);
    i.set_bits(77, 77, sat as u64);
    i.set_bits(80, 80, ftz as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_hset2(
    guard: Guard,
    dst: u8,
    cmp: FloatCmp,
    combine: PredCombine,
    bf: bool,
    ftz: bool,
    s0: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    if matches!(s1, AluSrc::Reg { .. }) {
        encode_fp16v2_alu(&mut i, 0x033, Some(dst), Some(s0), Some(s1), None)?;
    } else {
        encode_fp16v2_alu(&mut i, 0x033, Some(dst), Some(s0), None, Some(s1))?;
    }
    i.set_bits(69, 70, combine as u64);
    i.set_bits(71, 71, bf as u64);
    i.set_bits(76, 79, cmp as u64);
    i.set_bits(80, 80, ftz as u64);
    i.set_bits(87, 89, 7); // accum = PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_hsetp2(
    guard: Guard,
    pd0: u8,
    pd1: u8,
    cmp: FloatCmp,
    combine: PredCombine,
    horizontal: bool,
    ftz: bool,
    s0: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    if matches!(s1, AluSrc::Reg { .. }) {
        encode_fp16v2_alu(&mut i, 0x034, None, Some(s0), Some(s1), None)?;
    } else {
        encode_fp16v2_alu(&mut i, 0x034, None, Some(s0), None, Some(s1))?;
    }
    i.set_bits(69, 70, combine as u64);
    i.set_bits(71, 71, horizontal as u64);
    i.set_bits(76, 79, cmp as u64);
    i.set_bits(80, 80, ftz as u64);
    i.set_bits(81, 83, (pd0 & 7) as u64);
    i.set_bits(84, 86, (pd1 & 7) as u64);
    i.set_bits(87, 89, 7); // accum = PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

// =========================================================================
// Bit & address-generation integer ALU (`LEA`, `BMSK`, `SGXT`, `FLO`, `BREV`, `IABS`)
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn encode_lea_full(
    guard: Guard,
    dst: u8,
    overflow_pd: u8,
    a: AluSrc,
    b: AluSrc,
    a_hi: AluSrc,
    shift: u8,
    dst_high: bool,
    carry_in: Option<(u8, bool)>,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    let c = if dst_high { a_hi } else { AluSrc::RZ };
    encode_alu(&mut i, 0x011, Some(dst), Some(a), Some(b), Some(c))?;
    if let Some((cp, cinv)) = carry_in {
        i.set_bits(74, 74, 1); // .X
        i.set_bits(87, 89, (cp & 7) as u64);
        i.set_bits(90, 90, cinv as u64);
    } else {
        i.set_bits(74, 74, 0);
    }
    i.set_bits(75, 79, (shift & 0x1F) as u64);
    i.set_bits(80, 80, dst_high as u64);
    i.set_bits(81, 83, (overflow_pd & 7) as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_bmsk(
    guard: Guard,
    dst: u8,
    pos: AluSrc,
    width: AluSrc,
    wrap: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x01b, Some(dst), Some(pos), Some(width), None)?;
    i.set_bits(75, 75, wrap as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_sgxt(
    guard: Guard,
    dst: u8,
    a: AluSrc,
    bits: AluSrc,
    signed: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x01a, Some(dst), Some(a), Some(bits), None)?;
    i.set_bits(73, 73, signed as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_flo(
    guard: Guard,
    dst: u8,
    src: AluSrc,
    signed: bool,
    shift_amount: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x100, Some(dst), None, Some(src), None)?;
    i.set_bits(73, 73, signed as u64);
    i.set_bits(74, 74, shift_amount as u64);
    i.set_bits(81, 83, 7); // pred_dst = PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_brev(
    guard: Guard,
    dst: u8,
    src: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x101, Some(dst), None, Some(src), None)?;
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_iabs(
    guard: Guard,
    dst: u8,
    src: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x013, Some(dst), None, Some(src), None)?;
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

// =========================================================================
// Global/shared atomics, local memory, fences, warp & predicate control
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn encode_atomg(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    data_reg: u8,
    atom_op: AtomOp,
    atom_type: AtomType,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    if dst == 255 && (atom_op as u8) < 8 {
        // Fire-and-forget reduction (`RED` / `ATOMG` with RZ dst)
        return encode_red(guard, addr_reg, offset, data_reg, atom_op, atom_type, scope, sched);
    }
    i.set_bits(0, 11, 0x9a8);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 69, 63); // URZ
    i.set_bits(70, 70, 1); // reg_addr 64-bit
    i.set_bits(72, 72, 1); // ureg_addr 64-bit
    i.set_bits(73, 75, atom_type as u64);
    i.set_bits(77, 78, scope as u64);
    i.set_bits(79, 80, 2); // Strong
    i.set_bits(81, 83, 7); // pred_dst = PT
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_bits(87, 90, atom_op as u64);
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_red(
    guard: Guard,
    addr_reg: u8,
    offset: i32,
    data_reg: u8,
    atom_op: AtomOp,
    atom_type: AtomType,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x98e);
    i.set_bits(16, 23, 255); // RZ
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 69, 63); // URZ
    i.set_bits(72, 72, 1); // ureg_addr 64-bit
    i.set_bits(73, 75, atom_type as u64);
    i.set_bits(77, 78, scope as u64);
    i.set_bits(79, 80, 2); // Strong
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_bits(87, 89, (atom_op as u64) & 7);
    i.set_bits(90, 90, 1); // reg_addr 64-bit
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_atomg_cas(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    cmpr_reg: u8,
    data_reg: u8,
    atom_type: AtomType,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x3a9);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, cmpr_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 71, data_reg as u64);
    i.set_bits(72, 72, 1); // reg_addr 64-bit
    i.set_bits(73, 75, atom_type as u64);
    i.set_bits(77, 78, scope as u64);
    i.set_bits(79, 80, 2); // Strong
    i.set_bits(81, 83, 7); // pred_dst = PT
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_atoms_cas(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    cmpr_reg: u8,
    data_reg: u8,
    atom_type: AtomType,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x38d);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, cmpr_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 71, data_reg as u64);
    i.set_bits(73, 75, atom_type as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_ldl(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    mem_type: MemType,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x983);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 37, 63); // URZ
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_stl(
    guard: Guard,
    addr_reg: u8,
    offset: i32,
    data_reg: u8,
    mem_type: MemType,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x987);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 69, 63); // URZ
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_membar(guard: Guard, scope: MemScope, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x992);
    i.set_bits(76, 78, scope as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_warpsync(guard: Guard, mask: AluSrc, sched: Sched) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x148, None, None, Some(mask), None)?;
    i.set_bits(87, 89, 7); // PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_plop3(
    guard: Guard,
    pd0: u8,
    pd1: u8,
    p0: (u8, bool),
    p1: (u8, bool),
    p2: (u8, bool),
    lut0: u8,
    lut1: u8,
    uniform: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, if uniform { 0x89c } else { 0x81c });
    i.set_bits(16, 23, lut1 as u64);
    i.set_bits(64, 66, (lut0 & 0x7) as u64);
    i.set_bits(68, 70, (p2.0 & 7) as u64);
    i.set_bits(71, 71, p2.1 as u64);
    i.set_bits(72, 76, ((lut0 >> 3) & 0x1F) as u64);
    i.set_bits(77, 79, (p1.0 & 7) as u64);
    i.set_bits(80, 80, p1.1 as u64);
    i.set_bits(81, 83, (pd0 & 7) as u64);
    i.set_bits(84, 86, (pd1 & 7) as u64);
    i.set_bits(87, 89, (p0.0 & 7) as u64);
    i.set_bits(90, 90, p0.1 as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_match(
    guard: Guard,
    dst: u8,
    pred_dst: u8,
    src_reg: u8,
    is_any: bool,
    u64_mode: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x3a1);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, src_reg as u64);
    i.set_bits(73, 73, u64_mode as u64);
    i.set_bits(79, 79, is_any as u64);
    i.set_bits(81, 83, (if is_any { 7 } else { pred_dst & 7 }) as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_cs2r(guard: Guard, dst: u8, sr_idx: u8, is_64: bool, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x805);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(72, 79, sr_idx as u64);
    i.set_bits(80, 80, is_64 as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

// =========================================================================
// Uniform Datapath (Turing SM 7.5 `UR0..UR62`, `URZ=63`, `UP0..UP6`, `UPT=7`)
// =========================================================================

pub fn encode_umov(guard: Guard, udst: u8, src: AluSrc, sched: Sched) -> Result<Inst, String> {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0xc82);
    i.set_bits(16, 21, (udst & 0x3F) as u64);
    let form: u8 = match src {
        AluSrc::UReg { reg, neg, abs, .. } => {
            encode_alu_ureg_s1(&mut i, reg, neg, abs, Swizzle::None, false);
            6
        }
        AluSrc::Imm32(imm) => {
            i.set_bits(32, 63, imm as u64);
            4
        }
        _ => return Err("UMOV source must be UR0..UR62/URZ or Imm32".into()),
    };
    i.set_bits(9, 11, form as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_uldc(
    guard: Guard,
    udst: u8,
    mem_type: MemType,
    bank: u8,
    offset: u16,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0xab9);
    i.set_bits(16, 21, (udst & 0x3F) as u64);
    i.set_bits(38, 53, offset as u64);
    i.set_bits(54, 58, (bank & 0x1F) as u64);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(91, 91, 0);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_uldc_bindless(
    guard: Guard,
    udst: u8,
    mem_type: MemType,
    uhandle: u8,
    offset: u16,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0xab9);
    i.set_bits(16, 21, (udst & 0x3F) as u64);
    i.set_bits(24, 29, (uhandle & 0x3F) as u64);
    i.set_bits(38, 53, offset as u64);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(91, 91, 1);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_uldcg(
    guard: Guard,
    udst: u8,
    uaddr: u8,
    offset: i32,
    mem_type: MemType,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x8b8);
    i.set_bits(16, 21, (udst & 0x3F) as u64);
    i.set_bits(24, 29, (uaddr & 0x3F) as u64);
    i.set_bits(38, 69, offset as u32 as u64);
    i.set_bits(73, 75, mem_type as u64);
    // On SM 7.5+ ULDCG, pred=true forces the load to return 0; pass !UPT (False) to load normally.
    i.set_bits(87, 89, 7); // UPT
    i.set_bits(90, 90, 1); // !UPT (False)
    i.set_bits(91, 91, 1);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_s2ur(guard: Guard, udst: u8, sr_idx: u8, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x9c3);
    i.set_bits(16, 21, (udst & 0x3F) as u64);
    i.set_bits(72, 79, sr_idx as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_r2ur(guard: Guard, udst: u8, src_gpr: u8, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x3c2);
    i.set_bits(16, 21, (udst & 0x3F) as u64);
    i.set_bits(24, 31, src_gpr as u64);
    i.set_bits(81, 83, 7); // PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_uiadd3_full(
    guard: Guard,
    udst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    mut s2: AluSrc,
    overflow_upd: u8,
    carry_in: Option<(u8, bool)>,
    sched: Sched,
) -> Result<Inst, String> {
    if !matches!(s0, AluSrc::UReg { .. }) && matches!(s1, AluSrc::UReg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
    }
    if !matches!(s2, AluSrc::UReg { .. }) && matches!(s1, AluSrc::UReg { .. }) {
        std::mem::swap(&mut s2, &mut s1);
    }
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x090, Some(udst), Some(s0), Some(s1), Some(s2))?;
    i.set_bits(77, 79, 7);
    i.set_bits(80, 80, 1);
    if let Some((cp, cinv)) = carry_in {
        i.set_bits(74, 74, 1);
        i.set_bits(87, 89, (cp & 7) as u64);
        i.set_bits(90, 90, cinv as u64);
    } else {
        i.set_bits(87, 89, 7);
        i.set_bits(90, 90, 1);
    }
    i.set_bits(81, 83, (overflow_upd & 7) as u64);
    i.set_bits(84, 86, 7);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_uimad(
    guard: Guard,
    udst: u8,
    s0: AluSrc,
    s1: AluSrc,
    s2: AluSrc,
    wide: bool,
    signed: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    let op = if wide { 0x0a5 } else { 0x0a4 };
    encode_ualu(&mut i, op, Some(udst), Some(s0), Some(s1), Some(s2))?;
    i.set_bits(73, 73, signed as u64);
    i.set_bits(81, 83, 7);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_ulop3(
    guard: Guard,
    udst: u8,
    s0: AluSrc,
    s1: AluSrc,
    s2: AluSrc,
    lut: u8,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x092, Some(udst), Some(s0), Some(s1), Some(s2))?;
    i.set_bits(72, 79, lut as u64);
    i.set_bits(80, 80, 0);
    i.set_bits(81, 83, 7);
    i.set_bits(87, 89, 7);
    i.set_bits(90, 90, 1);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ushf(
    guard: Guard,
    udst: u8,
    low: AluSrc,
    shift: AluSrc,
    high: AluSrc,
    right: bool,
    signed: bool,
    wrap: bool,
    dst_high: bool,
    is_64: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x099, Some(udst), Some(low), Some(shift), Some(high))?;
    let dtype = match (is_64, signed) {
        (true, true) => 0u64,
        (true, false) => 1u64,
        (false, true) => 2u64,
        (false, false) => 3u64,
    };
    i.set_bits(73, 74, dtype);
    i.set_bits(75, 75, wrap as u64);
    i.set_bits(76, 76, right as u64);
    i.set_bits(80, 80, dst_high as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ulea_full(
    guard: Guard,
    udst: u8,
    overflow_upd: u8,
    a: AluSrc,
    b: AluSrc,
    a_hi: AluSrc,
    shift: u8,
    dst_high: bool,
    carry_in: Option<(u8, bool)>,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    let c = if dst_high { a_hi } else { AluSrc::URZ };
    encode_ualu(&mut i, 0x091, Some(udst), Some(a), Some(b), Some(c))?;
    if let Some((cp, cinv)) = carry_in {
        i.set_bits(74, 74, 1);
        i.set_bits(87, 89, (cp & 7) as u64);
        i.set_bits(90, 90, cinv as u64);
    }
    i.set_bits(75, 79, (shift & 0x1F) as u64);
    i.set_bits(80, 80, dst_high as u64);
    i.set_bits(81, 83, (overflow_upd & 7) as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_ubmsk(
    guard: Guard,
    udst: u8,
    pos: AluSrc,
    width: AluSrc,
    wrap: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x09b, Some(udst), Some(pos), Some(width), None)?;
    i.set_bits(75, 75, wrap as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_usgxt(
    guard: Guard,
    udst: u8,
    a: AluSrc,
    bits: AluSrc,
    signed: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x09a, Some(udst), Some(a), Some(bits), None)?;
    i.set_bits(73, 73, signed as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_uflo(
    guard: Guard,
    udst: u8,
    src: AluSrc,
    signed: bool,
    shift_amount: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x0bd, Some(udst), None, Some(src), None)?;
    i.set_bits(73, 73, signed as u64);
    i.set_bits(74, 74, shift_amount as u64);
    i.set_bits(81, 83, 7);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_ubrev(guard: Guard, udst: u8, src: AluSrc, sched: Sched) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x0be, Some(udst), None, Some(src), None)?;
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_upopc(guard: Guard, udst: u8, src: AluSrc, sched: Sched) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x0bf, Some(udst), None, Some(src), None)?;
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_uprmt(
    guard: Guard,
    udst: u8,
    s0: AluSrc,
    sel: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x096, Some(udst), Some(s0), Some(sel), Some(s1))?;
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_usel(
    guard: Guard,
    udst: u8,
    mut s0: AluSrc,
    mut s1: AluSrc,
    mut cond_upred: u8,
    mut cond_inv: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !matches!(s0, AluSrc::UReg { .. }) && matches!(s1, AluSrc::UReg { .. }) {
        std::mem::swap(&mut s0, &mut s1);
        cond_inv = !cond_inv;
    }
    if cond_upred > 7 {
        cond_upred = 7;
    }
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x087, Some(udst), Some(s0), Some(s1), None)?;
    i.set_bits(87, 89, (cond_upred & 7) as u64);
    i.set_bits(90, 90, cond_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_uisetp(
    guard: Guard,
    updst: u8,
    cmp: IntCmp,
    signed: bool,
    combine: PredCombine,
    s0: AluSrc,
    s1: AluSrc,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_ualu(&mut i, 0x08c, None, Some(s0), Some(s1), None)?;
    i.set_bits(68, 70, 7); // low_cmp = UPT
    i.set_bits(72, 72, 0);
    i.set_bits(73, 73, signed as u64);
    i.set_bits(74, 75, combine as u64);
    i.set_bits(76, 78, cmp as u64);
    i.set_bits(81, 83, (updst & 7) as u64);
    i.set_bits(84, 86, 7);
    i.set_bits(87, 89, 7); // accum = UPT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_uvote(
    guard: Guard,
    op: VoteOp,
    uballot_dst: u8,
    pred_dst: u8,
    pred_src: u8,
    pred_src_inv: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x886);
    i.set_bits(16, 21, (uballot_dst & 0x3F) as u64);
    i.set_bits(72, 73, op as u64);
    i.set_bits(81, 83, (pred_dst & 7) as u64);
    i.set_bits(87, 89, (pred_src & 7) as u64);
    i.set_bits(90, 90, pred_src_inv as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

// =========================================================================
// Texture, Surface, Graphics/Attribute, and Turing RT (TTU) Encoders
// =========================================================================

fn set_tex_ref(i: &mut Inst, op_cbuf: u64, op_bindless: u64, tex_ref: TexRef) -> Result<(), String> {
    match tex_ref {
        TexRef::CBuf { bank, offset } => {
            if offset % 4 != 0 {
                return Err(format!("texture cbuf offset 0x{offset:x} must be 4-byte aligned"));
            }
            i.set_bits(0, 11, op_cbuf);
            i.set_bits(40, 53, (offset / 4) as u64);
            i.set_bits(54, 58, (bank & 0x1F) as u64);
        }
        TexRef::Bindless => {
            i.set_bits(0, 11, op_bindless);
            i.set_bits(59, 59, 1);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn encode_tex(
    guard: Guard,
    dst0: u8,
    dst1: u8,
    fault_pred: u8,
    src0: u8,
    src1: u8,
    tex_ref: TexRef,
    dim: TexDim,
    channel_mask: u8,
    lod_mode: TexLodMode,
    aoffi: bool,
    ndv: bool,
    z_cmpr: bool,
    scalar: bool,
    nodep: bool,
    evict: MemEvict,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    set_tex_ref(&mut i, 0xb60, 0x361, tex_ref)?;
    i.set_bits(16, 23, dst0 as u64);
    i.set_bits(24, 31, src0 as u64);
    i.set_bits(32, 39, src1 as u64);
    i.set_bits(60, 60, scalar as u64);
    i.set_bits(61, 63, dim as u64);
    i.set_bits(64, 71, dst1 as u64);
    i.set_bits(72, 75, (channel_mask & 0xF) as u64);
    i.set_bits(76, 76, aoffi as u64);
    i.set_bits(77, 77, ndv as u64);
    i.set_bits(78, 78, z_cmpr as u64);
    i.set_bits(81, 83, (fault_pred & 7) as u64);
    i.set_bits(84, 86, evict as u64);
    i.set_bits(87, 89, lod_mode as u64);
    i.set_bits(90, 90, nodep as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_tld(
    guard: Guard,
    dst0: u8,
    dst1: u8,
    fault_pred: u8,
    src0: u8,
    src1: u8,
    tex_ref: TexRef,
    dim: TexDim,
    channel_mask: u8,
    lod_mode: TexLodMode,
    aoffi: bool,
    is_ms: bool,
    scalar: bool,
    nodep: bool,
    evict: MemEvict,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    set_tex_ref(&mut i, 0xb66, 0x367, tex_ref)?;
    i.set_bits(16, 23, dst0 as u64);
    i.set_bits(24, 31, src0 as u64);
    i.set_bits(32, 39, src1 as u64);
    i.set_bits(60, 60, scalar as u64);
    i.set_bits(61, 63, dim as u64);
    i.set_bits(64, 71, dst1 as u64);
    i.set_bits(72, 75, (channel_mask & 0xF) as u64);
    i.set_bits(76, 76, aoffi as u64);
    i.set_bits(78, 78, is_ms as u64);
    i.set_bits(81, 83, (fault_pred & 7) as u64);
    i.set_bits(84, 86, evict as u64);
    i.set_bits(87, 89, lod_mode as u64);
    i.set_bits(90, 90, nodep as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_tld4(
    guard: Guard,
    dst0: u8,
    dst1: u8,
    fault_pred: u8,
    src0: u8,
    src1: u8,
    tex_ref: TexRef,
    dim: TexDim,
    channel_mask: u8,
    comp: u8,
    offset_mode: TexOffsetMode,
    z_cmpr: bool,
    scalar: bool,
    nodep: bool,
    evict: MemEvict,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    set_tex_ref(&mut i, 0xb63, 0x364, tex_ref)?;
    i.set_bits(16, 23, dst0 as u64);
    i.set_bits(24, 31, src0 as u64);
    i.set_bits(32, 39, src1 as u64);
    i.set_bits(60, 60, scalar as u64);
    i.set_bits(61, 63, dim as u64);
    i.set_bits(64, 71, dst1 as u64);
    i.set_bits(72, 75, (channel_mask & 0xF) as u64);
    i.set_bits(76, 77, offset_mode as u64);
    i.set_bits(78, 78, z_cmpr as u64);
    i.set_bits(81, 83, (fault_pred & 7) as u64);
    i.set_bits(84, 86, evict as u64);
    i.set_bits(87, 88, (comp & 3) as u64);
    i.set_bits(90, 90, nodep as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_tmml(
    guard: Guard,
    dst0: u8,
    dst1: u8,
    src0: u8,
    src1: u8,
    tex_ref: TexRef,
    dim: TexDim,
    channel_mask: u8,
    ndv: bool,
    nodep: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    set_tex_ref(&mut i, 0xb69, 0x36a, tex_ref)?;
    i.set_bits(16, 23, dst0 as u64);
    i.set_bits(24, 31, src0 as u64);
    i.set_bits(32, 39, src1 as u64);
    i.set_bits(61, 63, dim as u64);
    i.set_bits(64, 71, dst1 as u64);
    i.set_bits(72, 75, (channel_mask & 0xF) as u64);
    i.set_bits(77, 77, ndv as u64);
    i.set_bits(90, 90, nodep as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_txd(
    guard: Guard,
    dst0: u8,
    dst1: u8,
    fault_pred: u8,
    src0: u8,
    src1: u8,
    tex_ref: TexRef,
    dim: TexDim,
    channel_mask: u8,
    aoffi: bool,
    nodep: bool,
    evict: MemEvict,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    set_tex_ref(&mut i, 0xb6c, 0x36d, tex_ref)?;
    i.set_bits(16, 23, dst0 as u64);
    i.set_bits(24, 31, src0 as u64);
    i.set_bits(32, 39, src1 as u64);
    i.set_bits(61, 63, dim as u64);
    i.set_bits(64, 71, dst1 as u64);
    i.set_bits(72, 75, (channel_mask & 0xF) as u64);
    i.set_bits(76, 76, aoffi as u64);
    i.set_bits(81, 83, (fault_pred & 7) as u64);
    i.set_bits(84, 86, evict as u64);
    i.set_bits(90, 90, nodep as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_txq(
    guard: Guard,
    dst0: u8,
    dst1: u8,
    src0: u8,
    tex_ref: TexRef,
    query: TexQuery,
    channel_mask: u8,
    nodep: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    set_tex_ref(&mut i, 0xb6f, 0x370, tex_ref)?;
    i.set_bits(16, 23, dst0 as u64);
    i.set_bits(24, 31, src0 as u64);
    i.set_bits(62, 63, query as u64);
    i.set_bits(64, 71, dst1 as u64);
    i.set_bits(72, 75, (channel_mask & 0xF) as u64);
    i.set_bits(90, 90, nodep as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_suld(
    guard: Guard,
    dst: u8,
    fault_pred: u8,
    coord: u8,
    handle: u8,
    dim: ImageDim,
    access: ImageAccess,
    order: MemOrder,
    scope: MemScope,
    evict: MemEvict,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    match access {
        ImageAccess::Binary(mt) => {
            i.set_bits(0, 11, 0x99a);
            i.set_bits(73, 75, mt as u64);
        }
        ImageAccess::Formatted(mask) => {
            if mask != 0x1 && mask != 0x3 && mask != 0xf {
                return Err(format!("SULD.P channel mask must be 0x1, 0x3, or 0xf (got 0x{mask:x})"));
            }
            i.set_bits(0, 11, 0x998);
            i.set_bits(72, 75, mask as u64);
        }
    }
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, coord as u64);
    i.set_bits(61, 63, dim as u64);
    i.set_bits(64, 71, handle as u64);
    let eff_scope = match order {
        MemOrder::Constant => MemScope::Sys,
        MemOrder::Weak => MemScope::Cta,
        MemOrder::Strong => scope,
    };
    i.set_bits(77, 78, eff_scope as u64);
    i.set_bits(79, 80, order as u64);
    i.set_bits(81, 83, (fault_pred & 7) as u64);
    i.set_bits(84, 86, evict as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_sust(
    guard: Guard,
    coord: u8,
    data: u8,
    handle: u8,
    dim: ImageDim,
    access: ImageAccess,
    order: MemOrder,
    scope: MemScope,
    evict: MemEvict,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    match access {
        ImageAccess::Binary(mt) => {
            i.set_bits(0, 11, 0x99e);
            i.set_bits(73, 75, mt as u64);
        }
        ImageAccess::Formatted(mask) => {
            if mask != 0x1 && mask != 0x3 && mask != 0xf {
                return Err(format!("SUST.P channel mask must be 0x1, 0x3, or 0xf (got 0x{mask:x})"));
            }
            i.set_bits(0, 11, 0x99c);
            i.set_bits(72, 75, mask as u64);
        }
    }
    i.set_bits(24, 31, coord as u64);
    i.set_bits(32, 39, data as u64);
    i.set_bits(61, 63, dim as u64);
    i.set_bits(64, 71, handle as u64);
    let eff_scope = match order {
        MemOrder::Constant => MemScope::Sys,
        MemOrder::Weak => MemScope::Cta,
        MemOrder::Strong => scope,
    };
    i.set_bits(77, 78, eff_scope as u64);
    i.set_bits(79, 80, order as u64);
    i.set_bits(84, 86, evict as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_suatom(
    guard: Guard,
    dst: Option<u8>,
    fault_pred: u8,
    coord: u8,
    data: u8,
    handle: u8,
    dim: ImageDim,
    op: Option<AtomOp>, // None => CAS (0x396)
    ty: AtomType,
    order: MemOrder,
    scope: MemScope,
    evict: MemEvict,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    match (dst, op) {
        (None, Some(aop)) => {
            i.set_bits(0, 11, 0x3a0);
            i.set_bits(16, 23, 255);
            i.set_bits(87, 89, (aop as u64) & 7);
        }
        (Some(d), None) => {
            i.set_bits(0, 11, 0x396);
            i.set_bits(16, 23, d as u64);
        }
        (Some(d), Some(aop)) => {
            i.set_bits(0, 11, 0x394);
            i.set_bits(16, 23, d as u64);
            i.set_bits(87, 90, aop as u64);
        }
        (None, None) => {
            return Err("SUATOM.CAS requires a destination register".to_owned());
        }
    }
    i.set_bits(24, 31, coord as u64);
    i.set_bits(32, 39, data as u64);
    i.set_bits(61, 63, dim as u64);
    i.set_bits(64, 71, handle as u64);
    i.set_bits(72, 72, 0); // .BA
    i.set_bits(73, 75, ty as u64);
    let eff_scope = match order {
        MemOrder::Constant => MemScope::Sys,
        MemOrder::Weak => MemScope::Cta,
        MemOrder::Strong => scope,
    };
    i.set_bits(77, 78, eff_scope as u64);
    i.set_bits(79, 80, order as u64);
    i.set_bits(81, 83, (fault_pred & 7) as u64);
    i.set_bits(84, 86, evict as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_al2p(
    guard: Guard,
    dst: u8,
    offset_reg: u8,
    addr: u16,
    output: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x920);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, offset_reg as u64);
    i.set_bits(40, 49, (addr & 0x3FF) as u64);
    i.set_bits(74, 75, 0);
    i.set_bits(79, 79, output as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ald(
    guard: Guard,
    dst: u8,
    offset_reg: u8,
    vtx_reg: u8,
    addr: u16,
    comps: u8,
    patch: bool,
    phys: bool,
    output: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !(1..=4).contains(&comps) {
        return Err(format!("ALD comps must be 1..=4, got {comps}"));
    }
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x321);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, offset_reg as u64);
    i.set_bits(32, 39, vtx_reg as u64);
    i.set_bits(40, 49, (addr & 0x3FF) as u64);
    i.set_bits(74, 75, (comps - 1) as u64);
    i.set_bits(76, 76, patch as u64);
    i.set_bits(77, 77, phys as u64);
    i.set_bits(79, 79, output as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ast(
    guard: Guard,
    offset_reg: u8,
    data_reg: u8,
    vtx_reg: u8,
    addr: u16,
    comps: u8,
    patch: bool,
    phys: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if !(1..=4).contains(&comps) {
        return Err(format!("AST comps must be 1..=4, got {comps}"));
    }
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x322);
    i.set_bits(24, 31, offset_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 49, (addr & 0x3FF) as u64);
    i.set_bits(64, 71, vtx_reg as u64);
    i.set_bits(74, 75, (comps - 1) as u64);
    i.set_bits(76, 76, patch as u64);
    i.set_bits(77, 77, phys as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_ipa(
    guard: Guard,
    dst: u8,
    offset_reg: u8,
    addr: u16,
    loc: InterpLoc,
    freq: InterpFreq,
    sched: Sched,
) -> Result<Inst, String> {
    if addr % 4 != 0 || addr > 1020 {
        return Err(format!("IPA addr must be 4-byte aligned in 0..=1020, got {addr}"));
    }
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x326);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(32, 39, offset_reg as u64);
    i.set_bits(64, 71, (addr >> 2) as u64);
    i.set_bits(76, 77, loc as u64);
    i.set_bits(78, 79, freq as u64);
    i.set_bits(81, 83, 7); // PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_ldtram(
    guard: Guard,
    dst: u8,
    addr: u16,
    use_c: bool,
    sched: Sched,
) -> Result<Inst, String> {
    if addr % 4 != 0 || addr > 1020 {
        return Err(format!("LDTRAM addr must be 4-byte aligned in 0..=1020, got {addr}"));
    }
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x3ad);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 29, 63); // URZ
    i.set_bits(64, 71, (addr >> 2) as u64);
    i.set_bits(72, 72, use_c as u64);
    i.set_bits(91, 91, 1);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_isberd(
    guard: Guard,
    dst: u8,
    offset_reg: u8,
    mem_type: MemType,
    access: IsbeAccess,
    skew: bool,
    output: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mt_bits = match mem_type {
        MemType::U8 => 0u64,
        MemType::U16 => 1u64,
        MemType::B32 => 2u64,
        _ => return Err(format!("ISBERD only supports U8, U16, B32 (got {mem_type:?})")),
    };
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x923);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, offset_reg as u64);
    i.set_bits(74, 75, mt_bits);
    i.set_bits(76, 77, access as u64);
    i.set_bits(78, 78, skew as u64);
    i.set_bits(79, 79, output as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_isbewr(
    guard: Guard,
    offset_reg: u8,
    data_reg: u8,
    mem_type: MemType,
    access: IsbeAccess,
    skew: bool,
    output: bool,
    sched: Sched,
) -> Result<Inst, String> {
    let mt_bits = match mem_type {
        MemType::U8 => 0u64,
        MemType::U16 => 1u64,
        MemType::B32 => 2u64,
        _ => return Err(format!("ISBEWR only supports U8, U16, B32 (got {mem_type:?})")),
    };
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x927);
    i.set_bits(24, 31, offset_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(74, 75, mt_bits);
    i.set_bits(76, 77, access as u64);
    i.set_bits(78, 78, skew as u64);
    i.set_bits(79, 79, output as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_kill(guard: Guard, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x95b);
    i.set_bits(87, 89, 7); // PT
    i.set_bits(90, 90, 0);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_pixld(guard: Guard, dst: u8, val: PixVal, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x925);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(78, 80, val as u64);
    i.set_bits(81, 83, 7); // PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_out(
    guard: Guard,
    dst: u8,
    handle: u8,
    stream: AluSrc,
    out_type: OutType,
    sched: Sched,
) -> Result<Inst, String> {
    let mut i = Inst::default();
    encode_alu(&mut i, 0x124, Some(dst), Some(AluSrc::reg(handle)), Some(stream), None)?;
    i.set_bits(78, 79, out_type as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    Ok(i)
}

pub fn encode_ttuopen(guard: Guard, dual: bool, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x3d0);
    i.set_bits(72, 72, dual as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_ttust(guard: Guard, offset: u16, src0: u8, src1: u8, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x3d1);
    i.set_bits(32, 39, src1 as u64);
    i.set_bits(40, 55, offset as u64);
    i.set_bits(64, 71, src0 as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_ttuld(
    guard: Guard,
    dst0: u8,
    dst1: u8,
    offset: u16,
    close: bool,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x3d2);
    i.set_bits(16, 23, dst0 as u64);
    i.set_bits(40, 55, offset as u64);
    i.set_bits(64, 71, dst1 as u64);
    i.set_bits(74, 74, close as u64);
    i.set_bits(81, 83, 7); // PT
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_ttugo(guard: Guard, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x3d3);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

pub fn encode_ttumacrofuse(guard: Guard, imm: u8, sched: Sched) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x9d4);
    i.set_bits(40, 44, (imm & 0x1F) as u64);
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

// =========================================================================
// Full SM 7.5 Disassembler
// =========================================================================

fn fmt_reg(r: u8) -> String {
    if r == 255 {
        "RZ".to_owned()
    } else {
        format!("R{r}")
    }
}

fn fmt_ureg(r: u8) -> String {
    if (r & 0x3F) == 63 {
        "URZ".to_owned()
    } else {
        format!("UR{}", r & 0x3F)
    }
}

fn fmt_pred(p: u8, inv: bool) -> String {
    let base = if (p & 7) == 7 {
        "PT".to_owned()
    } else {
        format!("P{}", p & 7)
    };
    if inv {
        format!("!{base}")
    } else {
        base
    }
}

fn fmt_upred(p: u8, inv: bool) -> String {
    let base = if (p & 7) == 7 {
        "UPT".to_owned()
    } else {
        format!("UP{}", p & 7)
    };
    if inv {
        format!("!{base}")
    } else {
        base
    }
}

fn fmt_swz(bits: u64, is_fp16: bool) -> &'static str {
    if !is_fp16 {
        return "";
    }
    match bits & 3 {
        2 => ".H0_H0",
        3 => ".H1_H1",
        _ => "",
    }
}

fn fmt_mod_tok(core: String, neg: bool, abs: bool, swz: &str) -> String {
    let s = if abs { format!("|{core}|") } else { core };
    let s = if neg { format!("-{s}") } else { s };
    if swz.is_empty() {
        s
    } else {
        format!("{s}{swz}")
    }
}

fn fmt_sr(idx: u8) -> String {
    match idx {
        SR_LANEID => "SR_LANEID".to_owned(),
        SR_TID_X => "SR_TID.X".to_owned(),
        SR_TID_Y => "SR_TID.Y".to_owned(),
        SR_TID_Z => "SR_TID.Z".to_owned(),
        SR_CTAID_X => "SR_CTAID.X".to_owned(),
        SR_CTAID_Y => "SR_CTAID.Y".to_owned(),
        SR_CTAID_Z => "SR_CTAID.Z".to_owned(),
        SR_CLOCKLO => "SR_CLOCKLO".to_owned(),
        SR_CLOCKHI => "SR_CLOCKHI".to_owned(),
        other => format!("0x{other:02x}"),
    }
}

fn fmt_mem_type(bits: u64) -> &'static str {
    match bits & 7 {
        0 => "U8",
        1 => "I8",
        2 => "U16",
        3 => "I16",
        4 => "32",
        5 => "64",
        6 => "128",
        _ => "32",
    }
}

fn fmt_mem_scope(bits: u64) -> &'static str {
    match bits & 3 {
        0 => "CTA",
        2 => "GPU",
        _ => "SYS",
    }
}

fn fmt_atom_op(bits: u64) -> &'static str {
    match bits & 0xF {
        0 => "ADD",
        1 => "MIN",
        2 => "MAX",
        3 => "INC",
        4 => "DEC",
        5 => "AND",
        6 => "OR",
        7 => "XOR",
        8 => "EXCH",
        _ => "ADD",
    }
}

fn fmt_atom_type(bits: u64) -> &'static str {
    match bits & 7 {
        0 => "U32",
        1 => "S32",
        2 => "U64",
        3 => "F32",
        4 => "F16x2",
        5 => "S64",
        6 => "F64",
        _ => "U32",
    }
}

fn fmt_int_cmp(bits: u64) -> &'static str {
    match bits & 7 {
        1 => "LT",
        2 => "EQ",
        3 => "LE",
        4 => "GT",
        5 => "NE",
        6 => "GE",
        _ => "EQ",
    }
}

fn fmt_float_cmp(bits: u64) -> &'static str {
    match bits & 0xF {
        1 => "LT",
        2 => "EQ",
        3 => "LE",
        4 => "GT",
        5 => "NE",
        6 => "GE",
        7 => "NUM",
        8 => "NAN",
        9 => "LTU",
        10 => "EQU",
        11 => "LEU",
        12 => "GTU",
        13 => "NEU",
        14 => "GEU",
        _ => "EQ",
    }
}

fn fmt_combine(bits: u64) -> &'static str {
    match bits & 3 {
        0 => "AND",
        1 => "OR",
        2 => "XOR",
        _ => "AND",
    }
}

fn fmt_rnd(bits: u64) -> &'static str {
    match bits & 3 {
        0 => "RN",
        1 => "RM",
        2 => "RP",
        _ => "RZ",
    }
}

fn fmt_mem_off(base: String, off_24: u64) -> String {
    let signed = ((off_24 << 40) as i64) >> 40;
    if signed > 0 {
        format!("[{base} + 0x{signed:x}]")
    } else if signed < 0 {
        format!("[{base} - 0x{:x}]", -signed)
    } else {
        format!("[{base}]")
    }
}

/// Decode `(src0, src1, src2)` strings for a vector ALU instruction (`encode_alu_base`).
fn dec_alu_srcs(inst: &Inst, is_fp16: bool) -> (String, String, String) {
    let form = inst.get_bits(9, 11) as u8;
    let r0 = inst.get_bits(24, 31) as u8;
    let n0 = inst.get_bits(72, 72) != 0;
    let a0 = inst.get_bits(73, 73) != 0;
    let sw0 = fmt_swz(inst.get_bits(74, 75), is_fp16);
    let s0 = fmt_mod_tok(fmt_reg(r0), n0, a0, sw0);

    let r_slot2 = inst.get_bits(64, 71) as u8;
    let (a_slot2, n_slot2, sw_slot2) = if is_fp16 {
        (
            inst.get_bits(83, 83) != 0,
            inst.get_bits(84, 84) != 0,
            fmt_swz(inst.get_bits(81, 82), true),
        )
    } else {
        (inst.get_bits(74, 74) != 0, inst.get_bits(75, 75) != 0, "")
    };
    let slot2 = fmt_mod_tok(fmt_reg(r_slot2), n_slot2, a_slot2, sw_slot2);

    let a_s1 = inst.get_bits(62, 62) != 0;
    let n_s1 = inst.get_bits(63, 63) != 0;
    let sw_s1 = fmt_swz(inst.get_bits(60, 61), is_fp16);

    let fmt_s1_cb = || {
        let bank = inst.get_bits(54, 58);
        let off = inst.get_bits(38, 53);
        fmt_mod_tok(format!("c[0x{bank:x}][0x{off:x}]"), n_s1, a_s1, sw_s1)
    };
    let fmt_s1_ur = || fmt_mod_tok(fmt_ureg(inst.get_bits(32, 37) as u8), n_s1, a_s1, sw_s1);
    let fmt_s1_imm = || format!("0x{:x}", inst.get_bits(32, 63));
    let fmt_s1_reg = || fmt_mod_tok(fmt_reg(inst.get_bits(32, 39) as u8), n_s1, a_s1, sw_s1);

    match form {
        1 => (s0, fmt_s1_reg(), slot2),
        2 => (s0, slot2, fmt_s1_imm()),
        3 => (s0, slot2, fmt_s1_cb()),
        4 => (s0, fmt_s1_imm(), slot2),
        5 => (s0, fmt_s1_cb(), slot2),
        6 => (s0, fmt_s1_ur(), slot2),
        7 => (s0, slot2, fmt_s1_ur()),
        _ => (s0, fmt_s1_reg(), slot2),
    }
}

/// Decode `(src0, src1, src2)` strings for a uniform ALU instruction (`encode_ualu`).
fn dec_ualu_srcs(inst: &Inst) -> (String, String, String) {
    let form = inst.get_bits(9, 11) as u8;
    let u0 = inst.get_bits(24, 29) as u8;
    let n0 = inst.get_bits(72, 72) != 0;
    let a0 = inst.get_bits(73, 73) != 0;
    let s0 = fmt_mod_tok(fmt_ureg(u0), n0, a0, "");

    let u2 = inst.get_bits(64, 69) as u8;
    let a2 = inst.get_bits(74, 74) != 0;
    let n2 = inst.get_bits(75, 75) != 0;
    let slot2 = fmt_mod_tok(fmt_ureg(u2), n2, a2, "");

    let a1 = inst.get_bits(62, 62) != 0;
    let n1 = inst.get_bits(63, 63) != 0;
    let u1 = fmt_mod_tok(fmt_ureg(inst.get_bits(32, 37) as u8), n1, a1, "");
    let imm = format!("0x{:x}", inst.get_bits(32, 63));

    match form {
        1 => (s0, u1, slot2),
        2 => (s0, slot2, imm),
        4 => (s0, imm, slot2),
        _ => (s0, u1, slot2),
    }
}

fn fmt_sched_comment(s: Sched) -> String {
    let mut parts = Vec::with_capacity(5);
    parts.push(format!("d={}", s.delay));
    if s.yld {
        parts.push("yld=1".to_owned());
    }
    if let Some(wb) = s.wr_bar {
        parts.push(format!("wr={wb}"));
    }
    if let Some(rb) = s.rd_bar {
        parts.push(format!("rd={rb}"));
    }
    if s.wt_mask != 0 {
        parts.push(format!("wt=0x{:x}", s.wt_mask));
    }
    if s.reuse != 0 {
        parts.push(format!("reuse=0x{:x}", s.reuse));
    }
    format!("[{}]", parts.join(", "))
}

/// Disassemble one `sm_75` 128-bit instruction into assembly syntax (without address prefix).
pub fn disassemble_inst(inst: Inst) -> String {
    let op12 = inst.get_bits(0, 11) as u16;
    let op9 = inst.get_bits(0, 8) as u16;
    let form = inst.get_bits(9, 11) as u8;
    let pred = inst.get_bits(12, 14) as u8;
    let pred_inv = inst.get_bits(15, 15) != 0;
    let dst = inst.get_bits(16, 23) as u8;
    let udst = inst.get_bits(16, 21) as u8;
    let s0_r = inst.get_bits(24, 31) as u8;
    let s1_r = inst.get_bits(32, 39) as u8;
    let s2_r = inst.get_bits(64, 71) as u8;

    let pfx = if pred == 7 && !pred_inv {
        String::new()
    } else {
        format!("@{} ", fmt_pred(pred, pred_inv))
    };

    let body = match op12 {
        0x918 => "NOP".to_owned(),
        0x94d => "EXIT".to_owned(),
        0xb1d => "BAR.SYNC 0".to_owned(),
        0x31d => {
            let mode = match inst.get_bits(77, 78) {
                0 => "SYNC",
                1 => "ARV",
                2 => match inst.get_bits(74, 75) {
                    0 => "RED.POPC",
                    1 => "RED.AND",
                    _ => "RED.OR",
                },
                _ => "SCAN",
            };
            let pd = fmt_pred(inst.get_bits(81, 83) as u8, false);
            let ps = fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
            if inst.get_bits(77, 78) == 2 {
                if inst.get_bits(74, 75) == 0 {
                    format!(
                        "BAR.{mode} {}, {}, {}, {ps}",
                        fmt_reg(dst),
                        fmt_reg(s0_r),
                        fmt_reg(s1_r)
                    )
                } else {
                    format!("BAR.{mode} {pd}, {}, {}, {ps}", fmt_reg(s0_r), fmt_reg(s1_r))
                }
            } else {
                format!("BAR.{mode} {}, {}", fmt_reg(s0_r), fmt_reg(s1_r))
            }
        }
        0x355 => {
            let bar = inst.get_bits(24, 27);
            let clr = inst.get_bits(84, 84) != 0;
            if dst == 255 && clr {
                format!("BCLEAR B{bar}")
            } else {
                let cs = if clr { ".CLEAR" } else { "" };
                format!("BMOV.32{cs} {}, B{bar}", fmt_reg(dst))
            }
        }
        0x356 => {
            let bar = inst.get_bits(24, 27);
            let cs = if inst.get_bits(84, 84) != 0 { ".CLEAR" } else { "" };
            format!("BMOV.32{cs} B{bar}, {}", fmt_reg(s1_r))
        }
        0x945 => {
            let bar = inst.get_bits(16, 19);
            let raw = inst.get_bits(34, 63);
            let signed = ((raw << 34) as i64) >> 34;
            let p = inst.get_bits(87, 89) as u8;
            let pinv = inst.get_bits(90, 90) != 0;
            if p == 7 && !pinv {
                format!("BSSY B{bar}, {:+}", signed * 4)
            } else {
                format!("BSSY B{bar}, {:+}, {}", signed * 4, fmt_pred(p, pinv))
            }
        }
        0x941 => {
            let bar = inst.get_bits(16, 19);
            let p = inst.get_bits(87, 89) as u8;
            let pinv = inst.get_bits(90, 90) != 0;
            if p == 7 && !pinv {
                format!("BSYNC B{bar}")
            } else {
                format!("BSYNC B{bar}, {}", fmt_pred(p, pinv))
            }
        }
        0x942 => {
            let bar = inst.get_bits(16, 19);
            let p = inst.get_bits(87, 89) as u8;
            let pinv = inst.get_bits(90, 90) != 0;
            if p == 7 && !pinv {
                format!("BREAK B{bar}")
            } else {
                format!("BREAK B{bar}, {}", fmt_pred(p, pinv))
            }
        }
        0x98f => {
            let cop = match inst.get_bits(87, 90) {
                0 => "PF1",
                1 => "PF2",
                2 => "WB",
                3 => "IV",
                4 => "IVALL",
                5 => "RS",
                6 => "IVALLP",
                7 => "WBALL",
                8 => "WBALLP",
                _ => "IV",
            };
            let off = inst.get_bits(32, 63) as u32 as i32;
            let base = format!("{}.64", fmt_reg(s0_r));
            let mem = if off > 0 {
                format!("[{base} + 0x{off:x}]")
            } else if off < 0 {
                format!("[{base} - 0x{:x}]", -(off as i64))
            } else {
                format!("[{base}]")
            };
            format!("CCTL.{cop} {mem}")
        }
        0x83b => {
            let cnt = match inst.get_bits(72, 73) {
                0 => 1,
                1 => 2,
                _ => 4,
            };
            let lay = if inst.get_bits(78, 79) == 1 { "MT88" } else { "M88" };
            let ur = inst.get_bits(32, 37) as u8;
            let has_u = inst.get_bits(91, 91) != 0 && ur != 63;
            let base = if has_u {
                if s0_r != 255 {
                    format!("{} + {}", fmt_ureg(ur), fmt_reg(s0_r))
                } else {
                    fmt_ureg(ur)
                }
            } else {
                fmt_reg(s0_r)
            };
            let mem = fmt_mem_off(base, inst.get_bits(40, 63));
            format!("LDSM.16.{lay}.{cnt} {}, {mem}", fmt_reg(dst))
        }
        0x23a => format!("MOVM.16.MT88 {}, {}", fmt_reg(dst), fmt_reg(s0_r)),
        0x23c => {
            let sv = (inst.get_bits(75, 75) | (inst.get_bits(78, 78) << 1)) as u8;
            let sh = if sv == 1 { "16816" } else { "1688" };
            let dt = if inst.get_bits(76, 76) != 0 { "F32" } else { "F16" };
            format!(
                "HMMA.{sh}.{dt} {}, {}, {}, {}",
                fmt_reg(dst),
                fmt_reg(s0_r),
                fmt_reg(s1_r),
                fmt_reg(s2_r)
            )
        }
        0x237 => {
            let sv = (inst.get_bits(75, 75) | (inst.get_bits(85, 86) << 1)) as u8;
            let sh = if sv == 2 { "8832" } else { "8816" };
            let ta = match (inst.get_bits(76, 76) != 0, inst.get_bits(83, 83) != 0) {
                (true, true) => "S4",
                (false, true) => "U4",
                (true, false) => "S8",
                (false, false) => "U8",
            };
            let tb = match (inst.get_bits(78, 78) != 0, inst.get_bits(84, 84) != 0) {
                (true, true) => "S4",
                (false, true) => "U4",
                (true, false) => "S8",
                (false, false) => "U8",
            };
            let sat = if inst.get_bits(82, 82) != 0 { ".SAT" } else { "" };
            format!(
                "IMMA.{sh}.{ta}.{tb}{sat} {}, {}, {}, {}",
                fmt_reg(dst),
                fmt_reg(s0_r),
                fmt_reg(s1_r),
                fmt_reg(s2_r)
            )
        }
        0x919 => format!("S2R {}, {}", fmt_reg(dst), fmt_sr(inst.get_bits(72, 79) as u8)),
        0x805 => {
            let w64 = if inst.get_bits(80, 80) != 0 { ".64" } else { "" };
            format!(
                "CS2R{w64} {}, {}",
                fmt_reg(dst),
                fmt_sr(inst.get_bits(72, 79) as u8)
            )
        }
        0x9c3 => format!("S2UR {}, {}", fmt_ureg(udst), fmt_sr(inst.get_bits(72, 79) as u8)),
        0x3c2 => format!("R2UR {}, {}", fmt_ureg(udst), fmt_reg(s0_r)),
        0x947 => {
            let raw = inst.get_bits(34, 81);
            let signed = ((raw << 16) as i64) >> 16;
            format!("BRA {:+}", signed * 4)
        }
        0x992 => format!("MEMBAR.{}", fmt_mem_scope(inst.get_bits(76, 78))),
        0x981 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let ord = inst.get_bits(79, 80);
            let ur = inst.get_bits(32, 37) as u8;
            let r64 = inst.get_bits(90, 90) != 0;
            let base = if ur != 63 {
                if s0_r != 255 {
                    format!("{}.64 + {}", fmt_ureg(ur), fmt_reg(s0_r))
                } else {
                    format!("{}.64", fmt_ureg(ur))
                }
            } else if r64 {
                format!("{}.64", fmt_reg(s0_r))
            } else {
                fmt_reg(s0_r)
            };
            let mem = fmt_mem_off(base, inst.get_bits(40, 63));
            match ord {
                0 => format!("LDG.E.{mt}.CONSTANT {}, {mem}", fmt_reg(dst)),
                1 => format!("LDG.E.{mt} {}, {mem}", fmt_reg(dst)),
                _ => {
                    let sc = fmt_mem_scope(inst.get_bits(77, 78));
                    format!("LDG.E.{mt}.{sc} {}, {mem}", fmt_reg(dst))
                }
            }
        }
        0x986 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let ord = inst.get_bits(79, 80);
            let ur = inst.get_bits(64, 69) as u8;
            let r64 = inst.get_bits(90, 90) != 0;
            let base = if ur != 63 {
                if s0_r != 255 {
                    format!("{}.64 + {}", fmt_ureg(ur), fmt_reg(s0_r))
                } else {
                    format!("{}.64", fmt_ureg(ur))
                }
            } else if r64 {
                format!("{}.64", fmt_reg(s0_r))
            } else {
                fmt_reg(s0_r)
            };
            let mem = fmt_mem_off(base, inst.get_bits(40, 63));
            if ord == 1 {
                format!("STG.E.{mt} {mem}, {}", fmt_reg(s1_r))
            } else {
                let sc = fmt_mem_scope(inst.get_bits(77, 78));
                format!("STG.E.{mt}.{sc} {mem}, {}", fmt_reg(s1_r))
            }
        }
        0x984 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let ur = inst.get_bits(32, 37) as u8;
            let stride = match inst.get_bits(78, 79) {
                1 => ".X4",
                2 => ".X8",
                3 => ".X16",
                _ => "",
            };
            let base = if ur != 63 {
                if s0_r != 255 {
                    format!("{} + {}{stride}", fmt_ureg(ur), fmt_reg(s0_r))
                } else {
                    fmt_ureg(ur)
                }
            } else {
                format!("{}{stride}", fmt_reg(s0_r))
            };
            let mem = fmt_mem_off(base, inst.get_bits(40, 63));
            format!("LDS.{mt} {}, {mem}", fmt_reg(dst))
        }
        0x988 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let ur = inst.get_bits(64, 69) as u8;
            let stride = match inst.get_bits(78, 79) {
                1 => ".X4",
                2 => ".X8",
                3 => ".X16",
                _ => "",
            };
            let base = if ur != 63 {
                if s0_r != 255 {
                    format!("{} + {}{stride}", fmt_ureg(ur), fmt_reg(s0_r))
                } else {
                    fmt_ureg(ur)
                }
            } else {
                format!("{}{stride}", fmt_reg(s0_r))
            };
            let mem = fmt_mem_off(base, inst.get_bits(40, 63));
            format!("STS.{mt} {mem}, {}", fmt_reg(s1_r))
        }
        0x983 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let mem = fmt_mem_off(fmt_reg(s0_r), inst.get_bits(40, 63));
            format!("LDL.{mt} {}, {mem}", fmt_reg(dst))
        }
        0x987 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let mem = fmt_mem_off(fmt_reg(s0_r), inst.get_bits(40, 63));
            format!("STL.{mt} {mem}, {}", fmt_reg(s1_r))
        }
        0x98c => {
            let aop = fmt_atom_op(inst.get_bits(87, 90));
            let aty = fmt_atom_type(inst.get_bits(73, 75));
            let mem = fmt_mem_off(fmt_reg(s0_r), inst.get_bits(40, 63));
            format!("ATOMS.{aop}.{aty} {}, {mem}, {}", fmt_reg(dst), fmt_reg(s1_r))
        }
        0x38d => {
            let aty = fmt_atom_type(inst.get_bits(73, 75));
            let mem = fmt_mem_off(fmt_reg(s0_r), inst.get_bits(40, 63));
            format!(
                "ATOMS.CAS.{aty} {}, {mem}, {}, {}",
                fmt_reg(dst),
                fmt_reg(s1_r),
                fmt_reg(s2_r)
            )
        }
        0x9a8 => {
            let aop = fmt_atom_op(inst.get_bits(87, 90));
            let aty = fmt_atom_type(inst.get_bits(73, 75));
            let sc = fmt_mem_scope(inst.get_bits(77, 78));
            let mem = fmt_mem_off(format!("{}.64", fmt_reg(s0_r)), inst.get_bits(40, 63));
            format!(
                "ATOMG.E.{aop}.{aty}.{sc} {}, {mem}, {}",
                fmt_reg(dst),
                fmt_reg(s1_r)
            )
        }
        0x98e => {
            let aop = fmt_atom_op(inst.get_bits(87, 89));
            let aty = fmt_atom_type(inst.get_bits(73, 75));
            let sc = fmt_mem_scope(inst.get_bits(77, 78));
            let mem = fmt_mem_off(format!("{}.64", fmt_reg(s0_r)), inst.get_bits(40, 63));
            format!("RED.E.{aop}.{aty}.{sc} {mem}, {}", fmt_reg(s1_r))
        }
        0x3a9 => {
            let aty = fmt_atom_type(inst.get_bits(73, 75));
            let sc = fmt_mem_scope(inst.get_bits(77, 78));
            let mem = fmt_mem_off(format!("{}.64", fmt_reg(s0_r)), inst.get_bits(40, 63));
            format!(
                "ATOMG.E.CAS.{aty}.{sc} {}, {mem}, {}, {}",
                fmt_reg(dst),
                fmt_reg(s1_r),
                fmt_reg(s2_r)
            )
        }
        0x389 | 0x589 | 0x989 | 0xf89 => {
            let sop = match inst.get_bits(58, 59) {
                0 => "IDX",
                1 => "UP",
                2 => "DOWN",
                _ => "BFLY",
            };
            let pd = inst.get_bits(81, 83) as u8;
            let (lane, c) = match op12 {
                0x389 => (fmt_reg(s1_r), fmt_reg(s2_r)),
                0x589 => (fmt_reg(s1_r), format!("0x{:x}", inst.get_bits(40, 52))),
                0x989 => (format!("0x{:x}", inst.get_bits(53, 57)), fmt_reg(s2_r)),
                _ => (
                    format!("0x{:x}", inst.get_bits(53, 57)),
                    format!("0x{:x}", inst.get_bits(40, 52)),
                ),
            };
            if pd == 7 {
                format!("SHFL.{sop} {}, {}, {lane}, {c}", fmt_reg(dst), fmt_reg(s0_r))
            } else {
                format!(
                    "SHFL.{sop} P{pd}, {}, {}, {lane}, {c}",
                    fmt_reg(dst),
                    fmt_reg(s0_r)
                )
            }
        }
        0x806 => {
            let vop = match inst.get_bits(72, 73) {
                0 => "ALL",
                1 => "ANY",
                _ => "EQ",
            };
            let pd = fmt_pred(inst.get_bits(81, 83) as u8, false);
            let ps = fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
            format!("VOTE.{vop} {}, {pd}, {ps}", fmt_reg(dst))
        }
        0x886 => {
            let vop = match inst.get_bits(72, 73) {
                0 => "ALL",
                1 => "ANY",
                _ => "EQ",
            };
            let pd = fmt_pred(inst.get_bits(81, 83) as u8, false);
            let ps = fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
            format!("UVOTE.{vop} {}, {pd}, {ps}", fmt_ureg(udst))
        }
        0x3a1 => {
            let is_any = inst.get_bits(79, 79) != 0;
            let u64m = if inst.get_bits(73, 73) != 0 { ".U64" } else { "" };
            if is_any {
                format!("MATCH.ANY{u64m} {}, {}", fmt_reg(dst), fmt_reg(s0_r))
            } else {
                let pd = fmt_pred(inst.get_bits(81, 83) as u8, false);
                format!("MATCH.ALL{u64m} {}, {pd}, {}", fmt_reg(dst), fmt_reg(s0_r))
            }
        }
        0x81c | 0x89c => {
            let is_u = op12 == 0x89c;
            let lut0 = (inst.get_bits(64, 66) | (inst.get_bits(72, 76) << 3)) as u8;
            let lut1 = inst.get_bits(16, 23) as u8;
            let (pd0, pd1, p0, p1, p2, mn) = if is_u {
                (
                    fmt_upred(inst.get_bits(81, 83) as u8, false),
                    fmt_upred(inst.get_bits(84, 86) as u8, false),
                    fmt_upred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0),
                    fmt_upred(inst.get_bits(77, 79) as u8, inst.get_bits(80, 80) != 0),
                    fmt_upred(inst.get_bits(68, 70) as u8, inst.get_bits(71, 71) != 0),
                    "UPLOP3.LUT",
                )
            } else {
                (
                    fmt_pred(inst.get_bits(81, 83) as u8, false),
                    fmt_pred(inst.get_bits(84, 86) as u8, false),
                    fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0),
                    fmt_pred(inst.get_bits(77, 79) as u8, inst.get_bits(80, 80) != 0),
                    fmt_pred(inst.get_bits(68, 70) as u8, inst.get_bits(71, 71) != 0),
                    "PLOP3.LUT",
                )
            };
            format!("{mn} {pd0}, {pd1}, {p0}, {p1}, {p2}, 0x{lut0:02x}, 0x{lut1:02x}")
        }
        0xb82 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let mode = match inst.get_bits(78, 79) {
                1 => ".IL",
                2 => ".IS",
                3 => ".ISL",
                _ => "",
            };
            let bank = inst.get_bits(54, 58);
            let off = inst.get_bits(38, 53);
            if s0_r != 255 {
                format!(
                    "LDC.{mt}{mode} {}, c[0x{bank:x}][{} + 0x{off:x}]",
                    fmt_reg(dst),
                    fmt_reg(s0_r)
                )
            } else {
                format!("LDC.{mt}{mode} {}, c[0x{bank:x}][0x{off:x}]", fmt_reg(dst))
            }
        }
        0x582 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let uh = fmt_ureg(inst.get_bits(24, 29) as u8);
            let off = inst.get_bits(38, 53);
            if s2_r != 255 {
                format!(
                    "LDC.{mt} {}, cx[{uh}][{} + 0x{off:x}]",
                    fmt_reg(dst),
                    fmt_reg(s2_r)
                )
            } else {
                format!("LDC.{mt} {}, cx[{uh}][0x{off:x}]", fmt_reg(dst))
            }
        }
        0xab9 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let off = inst.get_bits(38, 53);
            if inst.get_bits(91, 91) != 0 {
                let uh = fmt_ureg(inst.get_bits(24, 29) as u8);
                format!("ULDC.{mt} {}, cx[{uh}][0x{off:x}]", fmt_ureg(udst))
            } else {
                format!(
                    "ULDC.{mt} {}, c[0x{:x}][0x{off:x}]",
                    fmt_ureg(udst),
                    inst.get_bits(54, 58)
                )
            }
        }
        0xb60 | 0x361 | 0xb66 | 0x367 | 0xb63 | 0x364 | 0xb69 | 0x36a | 0xb6c | 0x36d
        | 0xb6f | 0x370 => {
            let is_b = matches!(op12, 0x361 | 0x367 | 0x364 | 0x36a | 0x36d | 0x370);
            let base = match op12 {
                0xb60 | 0x361 => "TEX",
                0xb66 | 0x367 => "TLD",
                0xb63 | 0x364 => "TLD4",
                0xb69 | 0x36a => "TMML",
                0xb6c | 0x36d => "TXD",
                _ => "TXQ",
            };
            let mut m = String::from(base);
            if is_b {
                m.push_str(".B");
            }
            let is_txq = matches!(op12, 0xb6f | 0x370);
            if is_txq {
                match inst.get_bits(62, 63) {
                    0 => m.push_str(".DIMENSION"),
                    1 => m.push_str(".TEXTURE_TYPE"),
                    _ => m.push_str(".SAMPLER_POS"),
                }
            } else {
                let dim = match inst.get_bits(61, 63) {
                    0 => "1D",
                    1 => "2D",
                    2 => "3D",
                    3 => "CUBE",
                    4 => "ARRAY_1D",
                    5 => "ARRAY_2D",
                    _ => "ARRAY_CUBE",
                };
                let _ = write!(m, ".{dim}");
            }
            let has_scalar = matches!(op12, 0xb60 | 0x361 | 0xb66 | 0x367 | 0xb63 | 0x364);
            if has_scalar && inst.get_bits(60, 60) != 0 {
                m.push_str(".S");
            }
            match op12 {
                0xb60 | 0x361 => {
                    if inst.get_bits(76, 76) != 0 { m.push_str(".AOFFI"); }
                    if inst.get_bits(77, 77) != 0 { m.push_str(".NDV"); }
                    if inst.get_bits(78, 78) != 0 { m.push_str(".DC"); }
                    match inst.get_bits(87, 89) {
                        1 => m.push_str(".LZ"),
                        2 => m.push_str(".LB"),
                        3 => m.push_str(".LL"),
                        4 => m.push_str(".LC"),
                        5 => m.push_str(".LBC"),
                        _ => {}
                    }
                }
                0xb66 | 0x367 => {
                    if inst.get_bits(76, 76) != 0 { m.push_str(".AOFFI"); }
                    if inst.get_bits(78, 78) != 0 { m.push_str(".MS"); }
                    match inst.get_bits(87, 89) {
                        1 => m.push_str(".LZ"),
                        2 => m.push_str(".LB"),
                        3 => m.push_str(".LL"),
                        4 => m.push_str(".LC"),
                        5 => m.push_str(".LBC"),
                        _ => {}
                    }
                }
                0xb63 | 0x364 => {
                    match inst.get_bits(87, 88) {
                        0 => m.push_str(".CR"),
                        1 => m.push_str(".CG"),
                        2 => m.push_str(".CB"),
                        _ => m.push_str(".CA"),
                    }
                    match inst.get_bits(76, 77) {
                        1 => m.push_str(".AOFFI"),
                        2 => m.push_str(".PTP"),
                        _ => {}
                    }
                    if inst.get_bits(78, 78) != 0 { m.push_str(".DC"); }
                }
                0xb69 | 0x36a => {
                    if inst.get_bits(77, 77) != 0 { m.push_str(".NDV"); }
                }
                0xb6c | 0x36d => {
                    if inst.get_bits(76, 76) != 0 { m.push_str(".AOFFI"); }
                }
                _ => {}
            }
            if inst.get_bits(90, 90) != 0 {
                m.push_str(".NODEP");
            }
            let has_evict = !matches!(op12, 0xb69 | 0x36a | 0xb6f | 0x370);
            if has_evict {
                match inst.get_bits(84, 86) {
                    0 => m.push_str(".EF"),
                    2 => m.push_str(".EL"),
                    3 => m.push_str(".LU"),
                    4 => m.push_str(".EU"),
                    5 => m.push_str(".NA"),
                    _ => {}
                }
            }
            let mut ops = Vec::new();
            if has_evict {
                let fp = inst.get_bits(81, 83) as u8;
                if fp != 7 {
                    ops.push(format!("P{fp}"));
                }
            }
            ops.push(fmt_reg(dst));
            if is_txq {
                if s2_r != 255 {
                    ops.push(fmt_reg(s2_r));
                }
                ops.push(fmt_reg(s0_r));
            } else if s2_r != 255 {
                ops.push(fmt_reg(s2_r));
                ops.push(fmt_reg(s0_r));
                ops.push(fmt_reg(s1_r));
            } else if s1_r != 255 {
                ops.push(fmt_reg(s0_r));
                ops.push(fmt_reg(s1_r));
            } else {
                ops.push(fmt_reg(s0_r));
            }
            if !is_b {
                let bank = inst.get_bits(54, 58);
                let off = inst.get_bits(40, 53) * 4;
                ops.push(format!("c[0x{bank:x}][0x{off:x}]"));
            }
            let mask = inst.get_bits(72, 75);
            ops.push(format!("0x{mask:x}"));
            format!("{m} {}", ops.join(", "))
        }
        0x99a | 0x998 | 0x99e | 0x99c => {
            let is_load = matches!(op12, 0x99a | 0x998);
            let is_fmt = matches!(op12, 0x998 | 0x99c);
            let dim = match inst.get_bits(61, 63) {
                0 => "1D",
                1 => "1D_BUFFER",
                2 => "1D_ARRAY",
                3 => "2D",
                4 => "2D_ARRAY",
                _ => "3D",
            };
            let mut m = String::from(if is_load { "SULD" } else { "SUST" });
            m.push_str(if is_fmt { ".P." } else { ".D." });
            m.push_str(dim);
            if !is_fmt {
                let _ = write!(m, ".{}", fmt_mem_type(inst.get_bits(73, 75)));
            }
            match inst.get_bits(79, 80) {
                0 => m.push_str(".CONSTANT"),
                2 => {
                    let _ = write!(m, ".{}", fmt_mem_scope(inst.get_bits(77, 78)));
                }
                _ => {}
            }
            match inst.get_bits(84, 86) {
                0 => m.push_str(".EF"),
                2 => m.push_str(".EL"),
                3 => m.push_str(".LU"),
                4 => m.push_str(".EU"),
                5 => m.push_str(".NA"),
                _ => {}
            }
            let mut ops = Vec::new();
            if is_load {
                let fp = inst.get_bits(81, 83) as u8;
                if fp != 7 {
                    ops.push(format!("P{fp}"));
                }
                ops.push(fmt_reg(dst));
                ops.push(fmt_reg(s0_r));
                ops.push(fmt_reg(s2_r));
            } else {
                ops.push(fmt_reg(s0_r));
                ops.push(fmt_reg(s1_r));
                ops.push(fmt_reg(s2_r));
            }
            if is_fmt {
                ops.push(format!("0x{:x}", inst.get_bits(72, 75)));
            }
            format!("{m} {}", ops.join(", "))
        }
        0x394 | 0x396 | 0x3a0 => {
            let dim = match inst.get_bits(61, 63) {
                0 => "1D",
                1 => "1D_BUFFER",
                2 => "1D_ARRAY",
                3 => "2D",
                4 => "2D_ARRAY",
                _ => "3D",
            };
            let aty = fmt_atom_type(inst.get_bits(73, 75));
            let mut m = match op12 {
                0x3a0 => format!("SURED.{dim}.{}.{aty}", fmt_atom_op(inst.get_bits(87, 89))),
                0x396 => format!("SUATOM.{dim}.CAS.{aty}"),
                _ => format!("SUATOM.{dim}.{}.{aty}", fmt_atom_op(inst.get_bits(87, 90))),
            };
            match inst.get_bits(79, 80) {
                0 => m.push_str(".CONSTANT"),
                2 => {
                    let _ = write!(m, ".{}", fmt_mem_scope(inst.get_bits(77, 78)));
                }
                _ => {}
            }
            match inst.get_bits(84, 86) {
                0 => m.push_str(".EF"),
                2 => m.push_str(".EL"),
                3 => m.push_str(".LU"),
                4 => m.push_str(".EU"),
                5 => m.push_str(".NA"),
                _ => {}
            }
            let mut ops = Vec::new();
            let fp = inst.get_bits(81, 83) as u8;
            if fp != 7 {
                ops.push(format!("P{fp}"));
            }
            if op12 != 0x3a0 {
                ops.push(fmt_reg(dst));
            }
            ops.push(fmt_reg(s0_r));
            ops.push(fmt_reg(s1_r));
            ops.push(fmt_reg(s2_r));
            format!("{m} {}", ops.join(", "))
        }
        0x920 => {
            let out = if inst.get_bits(79, 79) != 0 { ".O" } else { "" };
            let addr = inst.get_bits(40, 49);
            let mem = if s0_r != 255 {
                format!("[{} + 0x{addr:x}]", fmt_reg(s0_r))
            } else {
                format!("[0x{addr:x}]")
            };
            format!("AL2P{out} {}, {mem}", fmt_reg(dst))
        }
        0x321 => {
            let comps = match inst.get_bits(74, 75) {
                1 => ".64",
                2 => ".96",
                3 => ".128",
                _ => "",
            };
            let patch = if inst.get_bits(76, 76) != 0 { ".P" } else { "" };
            let phys = if inst.get_bits(77, 77) != 0 { ".PHYS" } else { "" };
            let out = if inst.get_bits(79, 79) != 0 { ".O" } else { "" };
            let addr = inst.get_bits(40, 49);
            let mem = if s0_r != 255 {
                format!("[{} + 0x{addr:x}]", fmt_reg(s0_r))
            } else {
                format!("[0x{addr:x}]")
            };
            if s1_r != 255 {
                format!("ALD{comps}{patch}{phys}{out} {}, {mem}, {}", fmt_reg(dst), fmt_reg(s1_r))
            } else {
                format!("ALD{comps}{patch}{phys}{out} {}, {mem}", fmt_reg(dst))
            }
        }
        0x322 => {
            let comps = match inst.get_bits(74, 75) {
                1 => ".64",
                2 => ".96",
                3 => ".128",
                _ => "",
            };
            let patch = if inst.get_bits(76, 76) != 0 { ".P" } else { "" };
            let phys = if inst.get_bits(77, 77) != 0 { ".PHYS" } else { "" };
            let addr = inst.get_bits(40, 49);
            let mem = if s0_r != 255 {
                format!("[{} + 0x{addr:x}]", fmt_reg(s0_r))
            } else {
                format!("[0x{addr:x}]")
            };
            if s2_r != 255 {
                format!("AST{comps}{patch}{phys} {mem}, {}, {}", fmt_reg(s1_r), fmt_reg(s2_r))
            } else {
                format!("AST{comps}{patch}{phys} {mem}, {}", fmt_reg(s1_r))
            }
        }
        0x326 => {
            let freq = match inst.get_bits(78, 79) {
                1 => ".CONSTANT",
                2 => ".STATE",
                _ => ".PASS",
            };
            let loc = match inst.get_bits(76, 77) {
                1 => ".CENTROID",
                2 => ".OFFSET",
                _ => "",
            };
            let addr = inst.get_bits(64, 71) << 2;
            if s1_r != 255 {
                format!("IPA{freq}{loc} {}, [0x{addr:x}], {}", fmt_reg(dst), fmt_reg(s1_r))
            } else {
                format!("IPA{freq}{loc} {}, [0x{addr:x}]", fmt_reg(dst))
            }
        }
        0x3ad => {
            let c = if inst.get_bits(72, 72) != 0 { ".C" } else { "" };
            let addr = inst.get_bits(64, 71) << 2;
            format!("LDTRAM{c} {}, [0x{addr:x}]", fmt_reg(dst))
        }
        0x923 | 0x927 => {
            let is_rd = op12 == 0x923;
            let mt = match inst.get_bits(74, 75) {
                0 => "U8",
                1 => "U16",
                _ => "B32",
            };
            let acc = match inst.get_bits(76, 77) {
                0 => "MAP",
                1 => "PATCH",
                2 => "PRIMITIVE",
                _ => "ATTRIBUTE",
            };
            let skew = if inst.get_bits(78, 78) != 0 { ".SKEW" } else { "" };
            let out = if inst.get_bits(79, 79) != 0 { ".O" } else { "" };
            if is_rd {
                format!("ISBERD.{mt}.{acc}{skew}{out} {}, {}", fmt_reg(dst), fmt_reg(s0_r))
            } else {
                format!("ISBEWR.{mt}.{acc}{skew}{out} {}, {}", fmt_reg(s0_r), fmt_reg(s1_r))
            }
        }
        0x95b => "KILL".to_owned(),
        0x925 => {
            let pv = match inst.get_bits(78, 80) {
                0 => "MSCOUNT",
                1 => "COVMASK",
                2 => "CENTROID_OFFSET",
                3 => "MY_INDEX",
                _ => "INNER_COVERAGE",
            };
            format!("PIXLD.{pv} {}", fmt_reg(dst))
        }
        0x3d0 => {
            if inst.get_bits(72, 72) != 0 {
                "TTUOPEN.DUAL".to_owned()
            } else {
                "TTUOPEN".to_owned()
            }
        }
        0x3d1 => {
            let off = inst.get_bits(40, 55);
            format!("TTUST [0x{off:x}], {}, {}", fmt_reg(s2_r), fmt_reg(s1_r))
        }
        0x3d2 => {
            let cl = if inst.get_bits(74, 74) != 0 { ".CLOSE" } else { "" };
            let off = inst.get_bits(40, 55);
            if s2_r != 255 {
                format!("TTULD{cl} {}, {}, [0x{off:x}]", fmt_reg(dst), fmt_reg(s2_r))
            } else {
                format!("TTULD{cl} {}, [0x{off:x}]", fmt_reg(dst))
            }
        }
        0x3d3 => "TTUGO".to_owned(),
        0x9d4 => format!("TTUMACROFUSE 0x{:x}", inst.get_bits(40, 44)),
        0x8b8 => {
            let mt = fmt_mem_type(inst.get_bits(73, 75));
            let uaddr = fmt_ureg(inst.get_bits(24, 29) as u8);
            let off = inst.get_bits(38, 69) as u32 as i32;
            let mem = if off > 0 {
                format!("[{uaddr}.64 + 0x{off:x}]")
            } else if off < 0 {
                format!("[{uaddr}.64 - 0x{:x}]", -(off as i64))
            } else {
                format!("[{uaddr}.64]")
            };
            format!("ULDCG.{mt} {}, {mem}", fmt_ureg(udst))
        }
        0x822 => {
            let ndv = if inst.get_bits(77, 77) != 0 { ".NDV" } else { "" };
            let rnd = fmt_rnd(inst.get_bits(78, 79));
            let ftz = if inst.get_bits(80, 80) != 0 { ".FTZ" } else { "" };
            let subop = inst.get_bits(32, 39) as u8;
            format!(
                "FSWZADD{ndv}.{rnd}{ftz} {}, {}, {}, 0x{subop:02x}",
                fmt_reg(dst),
                fmt_reg(s0_r),
                fmt_reg(s2_r)
            )
        }
        0x882 | 0xc82 => {
            let src = if form == 4 {
                format!("0x{:x}", inst.get_bits(32, 63))
            } else {
                fmt_ureg(inst.get_bits(32, 37) as u8)
            };
            format!("UMOV {}, {src}", fmt_ureg(udst))
        }
        _ => match op9 {
            0x002 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                format!("MOV {}, {s1}", fmt_reg(dst))
            }
            0x021 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                let rhs = if matches!(form, 2 | 3 | 7) { s2 } else { s1 };
                format!("FADD {}, {s0}, {rhs}", fmt_reg(dst))
            }
            0x020 => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                format!("FMUL {}, {s0}, {s1}", fmt_reg(dst))
            }
            0x023 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                format!("FFMA {}, {s0}, {s1}, {s2}", fmt_reg(dst))
            }
            0x028 => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let rnd = inst.get_bits(78, 79);
                let rs = if rnd == 0 { String::new() } else { format!(".{}", fmt_rnd(rnd)) };
                format!("DMUL{rs} {}, {s0}, {s1}", fmt_reg(dst))
            }
            0x029 => {
                let (s0, _, s2) = dec_alu_srcs(&inst, false);
                let rnd = inst.get_bits(78, 79);
                let rs = if rnd == 0 { String::new() } else { format!(".{}", fmt_rnd(rnd)) };
                format!("DADD{rs} {}, {s0}, {s2}", fmt_reg(dst))
            }
            0x02a => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                let rhs = if matches!(form, 2 | 3 | 7) { s2 } else { s1 };
                let cmp = fmt_float_cmp(inst.get_bits(76, 79));
                let comb = fmt_combine(inst.get_bits(74, 75));
                let pd = fmt_pred(inst.get_bits(81, 83) as u8, false);
                let acc = fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
                format!("DSETP.{cmp}.{comb} {pd}, PT, {s0}, {rhs}, {acc}")
            }
            0x02b => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                let rnd = inst.get_bits(78, 79);
                let rs = if rnd == 0 { String::new() } else { format!(".{}", fmt_rnd(rnd)) };
                format!("DFMA{rs} {}, {s0}, {s1}, {s2}", fmt_reg(dst))
            }
            0x030 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, true);
                let rhs = if matches!(form, 2 | 3 | 7) { s2 } else { s1 };
                let mut m = String::from("HADD2");
                if inst.get_bits(77, 77) != 0 { m.push_str(".SAT"); }
                if inst.get_bits(78, 78) != 0 { m.push_str(".F32"); }
                if inst.get_bits(80, 80) != 0 { m.push_str(".FTZ"); }
                format!("{m} {}, {s0}, {rhs}", fmt_reg(dst))
            }
            0x031 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, true);
                let mut m = String::from("HFMA2");
                if inst.get_bits(76, 76) != 0 { m.push_str(".DNZ"); }
                if inst.get_bits(77, 77) != 0 { m.push_str(".SAT"); }
                if inst.get_bits(78, 78) != 0 { m.push_str(".F32"); }
                if inst.get_bits(80, 80) != 0 { m.push_str(".FTZ"); }
                format!("{m} {}, {s0}, {s1}, {s2}", fmt_reg(dst))
            }
            0x032 => {
                let (s0, s1, _) = dec_alu_srcs(&inst, true);
                let mut m = String::from("HMUL2");
                if inst.get_bits(76, 76) != 0 { m.push_str(".DNZ"); }
                if inst.get_bits(77, 77) != 0 { m.push_str(".SAT"); }
                if inst.get_bits(80, 80) != 0 { m.push_str(".FTZ"); }
                format!("{m} {}, {s0}, {s1}", fmt_reg(dst))
            }
            0x033 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, true);
                let rhs = if matches!(form, 2 | 3 | 7) { s2 } else { s1 };
                let cmp = fmt_float_cmp(inst.get_bits(76, 79));
                let comb = fmt_combine(inst.get_bits(69, 70));
                let bf = if inst.get_bits(71, 71) != 0 { ".BF" } else { "" };
                let ftz = if inst.get_bits(80, 80) != 0 { ".FTZ" } else { "" };
                format!("HSET2.{cmp}.{comb}{bf}{ftz} {}, {s0}, {rhs}", fmt_reg(dst))
            }
            0x034 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, true);
                let rhs = if matches!(form, 2 | 3 | 7) { s2 } else { s1 };
                let cmp = fmt_float_cmp(inst.get_bits(76, 79));
                let comb = fmt_combine(inst.get_bits(69, 70));
                let h = if inst.get_bits(71, 71) != 0 { ".H_AND" } else { "" };
                let ftz = if inst.get_bits(80, 80) != 0 { ".FTZ" } else { "" };
                let pd0 = fmt_pred(inst.get_bits(81, 83) as u8, false);
                let pd1 = fmt_pred(inst.get_bits(84, 86) as u8, false);
                format!("HSETP2.{cmp}.{comb}{h}{ftz} {pd0}, {pd1}, {s0}, {rhs}, PT")
            }
            0x024 | 0x025 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                let w = if op9 == 0x025 { ".WIDE" } else { "" };
                let sg = if inst.get_bits(73, 73) != 0 { ".S32" } else { ".U32" };
                format!("IMAD{w}{sg} {}, {s0}, {s1}, {s2}", fmt_reg(dst))
            }
            0x026 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                let t0 = if inst.get_bits(73, 73) != 0 { "S8" } else { "U8" };
                let t1 = if inst.get_bits(74, 74) != 0 { "S8" } else { "U8" };
                format!("IDP4A.{t0}.{t1} {}, {s0}, {s1}, {s2}", fmt_reg(dst))
            }
            0x010 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                let is_x = inst.get_bits(74, 74) != 0;
                let ov = inst.get_bits(81, 83) as u8;
                let mut m = String::from("IADD3");
                if is_x { m.push_str(".X"); }
                let mut ops = vec![fmt_reg(dst)];
                if ov < 7 {
                    ops.push(format!("P{ov}"));
                }
                ops.push(s0);
                ops.push(s1);
                ops.push(s2);
                if is_x {
                    ops.push(fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0));
                }
                format!("{m} {}", ops.join(", "))
            }
            0x011 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                let is_x = inst.get_bits(74, 74) != 0;
                let hi = inst.get_bits(80, 80) != 0;
                let sh = inst.get_bits(75, 79);
                let ov = inst.get_bits(81, 83) as u8;
                let mut m = String::from("LEA");
                if hi { m.push_str(".HI"); }
                if is_x { m.push_str(".X"); }
                let mut ops = vec![fmt_reg(dst)];
                if ov < 7 {
                    ops.push(format!("P{ov}"));
                }
                ops.push(s0);
                ops.push(s1);
                if hi {
                    ops.push(s2);
                }
                ops.push(format!("{sh}"));
                if is_x {
                    ops.push(fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0));
                }
                format!("{m} {}", ops.join(", "))
            }
            0x012 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                format!("LOP3 {}, {s0}, {s1}, {s2}, 0x{:02x}", fmt_reg(dst), inst.get_bits(72, 79))
            }
            0x013 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                format!("IABS {}, {s1}", fmt_reg(dst))
            }
            0x016 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                format!("PRMT {}, {s0}, {s1}, {s2}", fmt_reg(dst))
            }
            0x017 => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let sg = if inst.get_bits(73, 73) != 0 { ".S32" } else { ".U32" };
                let mp = fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
                format!("IMNMX{sg} {}, {s0}, {s1}, {mp}", fmt_reg(dst))
            }
            0x019 => {
                let (s0, s1, s2) = dec_alu_srcs(&inst, false);
                let dir = if inst.get_bits(76, 76) != 0 { "R" } else { "L" };
                let dt = match inst.get_bits(73, 74) {
                    0 => "S64",
                    1 => "U64",
                    2 => "S32",
                    _ => "U32",
                };
                let w = if inst.get_bits(75, 75) != 0 { ".W" } else { "" };
                let hi = if inst.get_bits(80, 80) != 0 { ".HI" } else { "" };
                format!("SHF.{dir}.{dt}{w}{hi} {}, {s0}, {s1}, {s2}", fmt_reg(dst))
            }
            0x01a => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let sg = if inst.get_bits(73, 73) != 0 { ".S32" } else { ".U32" };
                format!("SGXT{sg} {}, {s0}, {s1}", fmt_reg(dst))
            }
            0x01b => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let w = if inst.get_bits(75, 75) != 0 { ".W" } else { "" };
                format!("BMSK{w} {}, {s0}, {s1}", fmt_reg(dst))
            }
            0x007 => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let cp = fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
                format!("SEL {}, {s0}, {s1}, {cp}", fmt_reg(dst))
            }
            0x009 => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let mp = fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
                format!("FMNMX {}, {s0}, {s1}, {mp}", fmt_reg(dst))
            }
            0x00a => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let cmp = fmt_float_cmp(inst.get_bits(76, 79));
                let ftz = if inst.get_bits(80, 80) != 0 { ".FTZ" } else { "" };
                let ps = fmt_pred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
                format!("FSET.{cmp}{ftz} {}, {s0}, {s1}, {ps}", fmt_reg(dst))
            }
            0x00b => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let cmp = fmt_float_cmp(inst.get_bits(76, 79));
                let comb = fmt_combine(inst.get_bits(74, 75));
                let pd = fmt_pred(inst.get_bits(81, 83) as u8, false);
                format!("FSETP.{cmp}.{comb} {pd}, PT, {s0}, {s1}, PT")
            }
            0x00c => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                let cmp = fmt_int_cmp(inst.get_bits(76, 78));
                let sg = if inst.get_bits(73, 73) != 0 { "S32" } else { "U32" };
                let comb = fmt_combine(inst.get_bits(74, 75));
                let pd = fmt_pred(inst.get_bits(81, 83) as u8, false);
                format!("ISETP.{cmp}.{sg}.{comb} {pd}, PT, {s0}, {s1}, PT")
            }
            0x100 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                let sg = if inst.get_bits(73, 73) != 0 { ".S32" } else { ".U32" };
                let sh = if inst.get_bits(74, 74) != 0 { ".SH" } else { "" };
                format!("FLO{sg}{sh} {}, {s1}", fmt_reg(dst))
            }
            0x101 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                format!("BREV {}, {s1}", fmt_reg(dst))
            }
            0x104 | 0x110 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                let dt = match inst.get_bits(75, 76) {
                    1 => "F16",
                    3 => "F64",
                    _ => "F32",
                };
                let st = match inst.get_bits(84, 85) {
                    1 => "F16",
                    3 => "F64",
                    _ => "F32",
                };
                let rnd = fmt_rnd(inst.get_bits(78, 79));
                format!("F2F.{dt}.{st}.{rnd} {}, {s1}", fmt_reg(dst))
            }
            0x105 | 0x111 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                let sg = inst.get_bits(72, 72) != 0;
                let dt = match (sg, inst.get_bits(75, 76)) {
                    (true, 0) => "S8",
                    (false, 0) => "U8",
                    (true, 1) => "S16",
                    (false, 1) => "U16",
                    (true, 3) => "S64",
                    (false, 3) => "U64",
                    (true, _) => "S32",
                    (false, _) => "U32",
                };
                let st = match inst.get_bits(84, 85) {
                    1 => "F16",
                    3 => "F64",
                    _ => "F32",
                };
                let rnd = fmt_rnd(inst.get_bits(78, 79));
                format!("F2I.{dt}.{st}.{rnd} {}, {s1}", fmt_reg(dst))
            }
            0x106 | 0x112 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                let sg = inst.get_bits(74, 74) != 0;
                let dt = match inst.get_bits(75, 76) {
                    1 => "F16",
                    3 => "F64",
                    _ => "F32",
                };
                let st = match (sg, inst.get_bits(84, 85)) {
                    (true, 0) => "S8",
                    (false, 0) => "U8",
                    (true, 1) => "S16",
                    (false, 1) => "U16",
                    (true, 3) => "S64",
                    (false, 3) => "U64",
                    (true, _) => "S32",
                    (false, _) => "U32",
                };
                let rnd = fmt_rnd(inst.get_bits(78, 79));
                format!("I2F.{dt}.{st}.{rnd} {}, {s1}", fmt_reg(dst))
            }
            0x107 | 0x113 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                let ft = match inst.get_bits(75, 76) {
                    1 => "F16",
                    3 => "F64",
                    _ => "F32",
                };
                let rnd = fmt_rnd(inst.get_bits(78, 79));
                format!("FRND.{ft}.{rnd} {}, {s1}", fmt_reg(dst))
            }
            0x108 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                let mop = match inst.get_bits(74, 79) {
                    0 => "COS",
                    1 => "SIN",
                    2 => "EX2",
                    3 => "LG2",
                    4 => "RCP",
                    5 => "RSQ",
                    8 => "SQRT",
                    9 => "TANH",
                    _ => "RCP",
                };
                format!("MUFU.{mop} {}, {s1}", fmt_reg(dst))
            }
            0x109 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                format!("POPC {}, {s1}", fmt_reg(dst))
            }
            0x124 => {
                let (s0, s1, _) = dec_alu_srcs(&inst, false);
                match inst.get_bits(78, 79) {
                    0 => format!("OUT.FINAL {s0}"),
                    1 => format!("OUT.EMIT {}, {s0}, {s1}", fmt_reg(dst)),
                    2 => format!("OUT.CUT {}, {s0}, {s1}", fmt_reg(dst)),
                    _ => format!("OUT.EMIT.CUT {}, {s0}, {s1}", fmt_reg(dst)),
                }
            }
            0x148 => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                format!("WARPSYNC {s1}")
            }
            0x15d => {
                let (_, s1, _) = dec_alu_srcs(&inst, false);
                format!("NANOSLEEP {s1}")
            }
            // Uniform ALU opcodes
            0x087 => {
                let (s0, s1, _) = dec_ualu_srcs(&inst);
                let cp = fmt_upred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0);
                format!("USEL {}, {s0}, {s1}, {cp}", fmt_ureg(udst))
            }
            0x08c => {
                let (s0, s1, _) = dec_ualu_srcs(&inst);
                let cmp = fmt_int_cmp(inst.get_bits(76, 78));
                let sg = if inst.get_bits(73, 73) != 0 { "S32" } else { "U32" };
                let comb = fmt_combine(inst.get_bits(74, 75));
                let pd = fmt_upred(inst.get_bits(81, 83) as u8, false);
                format!("UISETP.{cmp}.{sg}.{comb} {pd}, UPT, {s0}, {s1}, UPT")
            }
            0x090 => {
                let (s0, s1, s2) = dec_ualu_srcs(&inst);
                let is_x = inst.get_bits(74, 74) != 0;
                let ov = inst.get_bits(81, 83) as u8;
                let mut m = String::from("UIADD3");
                if is_x { m.push_str(".X"); }
                let mut ops = vec![fmt_ureg(udst)];
                if ov < 7 {
                    ops.push(format!("UP{ov}"));
                }
                ops.push(s0);
                ops.push(s1);
                ops.push(s2);
                if is_x {
                    ops.push(fmt_upred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0));
                }
                format!("{m} {}", ops.join(", "))
            }
            0x091 => {
                let (s0, s1, s2) = dec_ualu_srcs(&inst);
                let is_x = inst.get_bits(74, 74) != 0;
                let hi = inst.get_bits(80, 80) != 0;
                let sh = inst.get_bits(75, 79);
                let ov = inst.get_bits(81, 83) as u8;
                let mut m = String::from("ULEA");
                if hi { m.push_str(".HI"); }
                if is_x { m.push_str(".X"); }
                let mut ops = vec![fmt_ureg(udst)];
                if ov < 7 {
                    ops.push(format!("UP{ov}"));
                }
                ops.push(s0);
                ops.push(s1);
                if hi {
                    ops.push(s2);
                }
                ops.push(format!("{sh}"));
                if is_x {
                    ops.push(fmt_upred(inst.get_bits(87, 89) as u8, inst.get_bits(90, 90) != 0));
                }
                format!("{m} {}", ops.join(", "))
            }
            0x092 => {
                let (s0, s1, s2) = dec_ualu_srcs(&inst);
                format!("ULOP3 {}, {s0}, {s1}, {s2}, 0x{:02x}", fmt_ureg(udst), inst.get_bits(72, 79))
            }
            0x096 => {
                let (s0, s1, s2) = dec_ualu_srcs(&inst);
                format!("UPRMT {}, {s0}, {s1}, {s2}", fmt_ureg(udst))
            }
            0x099 => {
                let (s0, s1, s2) = dec_ualu_srcs(&inst);
                let dir = if inst.get_bits(76, 76) != 0 { "R" } else { "L" };
                let dt = match inst.get_bits(73, 74) {
                    0 => "S64",
                    1 => "U64",
                    2 => "S32",
                    _ => "U32",
                };
                let w = if inst.get_bits(75, 75) != 0 { ".W" } else { "" };
                let hi = if inst.get_bits(80, 80) != 0 { ".HI" } else { "" };
                format!("USHF.{dir}.{dt}{w}{hi} {}, {s0}, {s1}, {s2}", fmt_ureg(udst))
            }
            0x09a => {
                let (s0, s1, _) = dec_ualu_srcs(&inst);
                let sg = if inst.get_bits(73, 73) != 0 { ".S32" } else { ".U32" };
                format!("USGXT{sg} {}, {s0}, {s1}", fmt_ureg(udst))
            }
            0x09b => {
                let (s0, s1, _) = dec_ualu_srcs(&inst);
                let w = if inst.get_bits(75, 75) != 0 { ".W" } else { "" };
                format!("UBMSK{w} {}, {s0}, {s1}", fmt_ureg(udst))
            }
            0x0a4 | 0x0a5 => {
                let (s0, s1, s2) = dec_ualu_srcs(&inst);
                let w = if op9 == 0x0a5 { ".WIDE" } else { "" };
                let sg = if inst.get_bits(73, 73) != 0 { ".S32" } else { ".U32" };
                format!("UIMAD{w}{sg} {}, {s0}, {s1}, {s2}", fmt_ureg(udst))
            }
            0x0bd => {
                let (_, s1, _) = dec_ualu_srcs(&inst);
                let sg = if inst.get_bits(73, 73) != 0 { ".S32" } else { ".U32" };
                let sh = if inst.get_bits(74, 74) != 0 { ".SH" } else { "" };
                format!("UFLO{sg}{sh} {}, {s1}", fmt_ureg(udst))
            }
            0x0be => {
                let (_, s1, _) = dec_ualu_srcs(&inst);
                format!("UBREV {}, {s1}", fmt_ureg(udst))
            }
            0x0bf => {
                let (_, s1, _) = dec_ualu_srcs(&inst);
                format!("UPOPC {}, {s1}", fmt_ureg(udst))
            }
            _ => format!(
                ".raw 0x{:08x} 0x{:08x} 0x{:08x} 0x{:08x}",
                inst.0[0], inst.0[1], inst.0[2], inst.0[3]
            ),
        },
    };
    format!("{pfx}{body} {}", fmt_sched_comment(inst.sched()))
}

/// Disassemble `sm_75` 128-bit instruction words (4 × `u32` per instruction) into readable text.
pub fn disassemble_to_string(words: &[u32]) -> String {
    let mut out = String::new();
    for (idx, chunk) in words.chunks_exact(4).enumerate() {
        let inst = Inst([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let _ = writeln!(out, "{:04x}: {}", idx * 16, disassemble_inst(inst));
    }
    out
}
