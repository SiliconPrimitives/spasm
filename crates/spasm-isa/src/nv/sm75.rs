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

/// General ALU source operand (register, immediate u32, or constant bank `c[bank][off]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AluSrc {
    Reg { reg: u8, neg: bool, abs: bool },
    Imm32(u32),
    CBuf { bank: u8, offset: u16, neg: bool, abs: bool },
}

impl AluSrc {
    pub const RZ: Self = Self::Reg {
        reg: 255,
        neg: false,
        abs: false,
    };

    pub fn reg(r: u8) -> Self {
        Self::Reg {
            reg: r,
            neg: false,
            abs: false,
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

/// Atomic data type for `ATOMS` on SM 7.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AtomType {
    U32 = 0,
    I32 = 1,
    U64 = 2,
    F32 = 3,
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

fn encode_alu_cb(inst: &mut Inst, bank: u8, offset: u16, neg: bool, abs: bool) {
    // set_src_cb(32..59, cx_bit=91): offset in bits 38..54, bank in bits 54..59
    inst.set_bits(38, 53, offset as u64);
    inst.set_bits(54, 58, (bank & 0x1F) as u64);
    inst.set_bits(91, 91, 0);
    inst.set_bits(62, 62, abs as u64);
    inst.set_bits(63, 63, neg as u64);
}

fn encode_alu_src0(inst: &mut Inst, reg: u8, neg: bool, abs: bool) {
    inst.set_bits(24, 31, reg as u64);
    inst.set_bits(72, 72, neg as u64);
    inst.set_bits(73, 73, abs as u64);
}

fn encode_alu_src2(inst: &mut Inst, reg: u8, neg: bool, abs: bool) {
    inst.set_bits(64, 71, reg as u64);
    inst.set_bits(75, 75, neg as u64);
    inst.set_bits(74, 74, abs as u64);
}

fn encode_alu(
    inst: &mut Inst,
    opcode: u16,
    dst: Option<u8>,
    src0: Option<AluSrc>,
    src1: Option<AluSrc>,
    src2: Option<AluSrc>,
) -> Result<(), String> {
    if let Some(d) = dst {
        inst.set_bits(16, 23, d as u64);
    }
    if let Some(s0) = src0 {
        match s0 {
            AluSrc::Reg { reg, neg, abs } => encode_alu_src0(inst, reg, neg, abs),
            _ => return Err("ALU src0 must be a GPR".into()),
        }
    }
    let form: u8 = match src2 {
        None => match src1 {
            None => 1,
            Some(AluSrc::Reg { reg, neg, abs }) => {
                inst.set_bits(32, 39, reg as u64);
                inst.set_bits(62, 62, abs as u64);
                inst.set_bits(63, 63, neg as u64);
                1
            }
            Some(AluSrc::Imm32(imm)) => {
                inst.set_bits(32, 63, imm as u64);
                4
            }
            Some(AluSrc::CBuf { bank, offset, neg, abs }) => {
                encode_alu_cb(inst, bank, offset, neg, abs);
                5
            }
        },
        Some(AluSrc::Reg { reg: r2, neg: n2, abs: a2 }) => {
            encode_alu_src2(inst, r2, n2, a2);
            match src1 {
                None => 1,
                Some(AluSrc::Reg { reg, neg, abs }) => {
                    inst.set_bits(32, 39, reg as u64);
                    inst.set_bits(62, 62, abs as u64);
                    inst.set_bits(63, 63, neg as u64);
                    1
                }
                Some(AluSrc::Imm32(imm)) => {
                    inst.set_bits(32, 63, imm as u64);
                    4
                }
                Some(AluSrc::CBuf { bank, offset, neg, abs }) => {
                    encode_alu_cb(inst, bank, offset, neg, abs);
                    5
                }
            }
        }
        Some(AluSrc::Imm32(imm2)) => {
            inst.set_bits(32, 63, imm2 as u64);
            match src1 {
                Some(AluSrc::Reg { reg, neg, abs }) => encode_alu_src2(inst, reg, neg, abs),
                None => {}
                _ => return Err("cannot have two non-register ALU sources".into()),
            }
            2
        }
        Some(AluSrc::CBuf { bank, offset, neg, abs }) => {
            encode_alu_cb(inst, bank, offset, neg, abs);
            match src1 {
                Some(AluSrc::Reg { reg, neg: n1, abs: a1 }) => encode_alu_src2(inst, reg, n1, a1),
                None => {}
                _ => return Err("cannot have two non-register ALU sources".into()),
            }
            3
        }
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

pub fn encode_ldc(
    guard: Guard,
    dst: u8,
    mem_type: MemType,
    bank: u8,
    offset: u16,
    idx_reg: u8,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0xb82);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, idx_reg as u64);
    i.set_bits(38, 53, offset as u64);
    i.set_bits(54, 58, (bank & 0x1F) as u64);
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(78, 79, 0); // Indexed
    i.set_bits(91, 91, 0); // Bound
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
    encode_alu(&mut i, 0x105, Some(dst), None, Some(src), None)?;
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
    encode_alu(&mut i, 0x106, Some(dst), None, Some(src), None)?;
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
    encode_alu(&mut i, 0x104, Some(dst), None, Some(src), None)?;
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
    encode_alu(&mut i, 0x107, Some(dst), None, Some(src), None)?;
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

pub fn encode_ldg(
    guard: Guard,
    dst: u8,
    addr_reg: u8,
    offset: i32,
    mem_type: MemType,
    scope: MemScope,
    sched: Sched,
) -> Inst {
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x981);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 37, 63); // URZ
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 66, 0); // rev_pred(PT) = 7 - 7 = 0
    i.set_bits(72, 72, 1); // ureg_addr 64-bit
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(77, 78, scope as u64);
    i.set_bits(79, 80, 2); // Strong
    i.set_bits(81, 83, 7); // pred_dst = PT
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_bits(90, 90, 1); // reg_addr 64-bit
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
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
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x986);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 69, 63); // URZ
    i.set_bits(72, 72, 1); // ureg_addr 64-bit
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(77, 78, scope as u64);
    i.set_bits(79, 80, 2); // Strong
    i.set_bits(84, 86, 1); // Normal eviction
    i.set_bits(90, 90, 1); // reg_addr 64-bit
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
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x984);
    i.set_bits(16, 23, dst as u64);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 37, 63); // URZ
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(73, 75, mem_type as u64);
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
    let mut i = Inst::default();
    i.set_bits(0, 11, 0x988);
    i.set_bits(24, 31, addr_reg as u64);
    i.set_bits(32, 39, data_reg as u64);
    i.set_bits(40, 63, (offset as u32 as u64) & 0xFF_FFFF);
    i.set_bits(64, 69, 63); // URZ
    i.set_bits(73, 75, mem_type as u64);
    i.set_bits(91, 91, 1); // SM75 UGPR mode
    i.set_pred(guard.pred, guard.inv);
    i.set_sched(sched);
    i
}

fn fmt_reg(r: u8) -> String {
    if r == 255 {
        "RZ".to_owned()
    } else {
        format!("R{r}")
    }
}

/// Disassemble `sm_75` 128-bit instruction words (4 × `u32` per instruction) into readable text.
pub fn disassemble_to_string(words: &[u32]) -> String {
    let mut out = String::new();
    for (idx, chunk) in words.chunks_exact(4).enumerate() {
        let inst = Inst([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let op12 = inst.get_bits(0, 11) as u16;
        let op9 = inst.get_bits(0, 8) as u16;
        let form = inst.get_bits(9, 11) as u8;
        let pred = inst.get_bits(12, 14) as u8;
        let pred_inv = inst.get_bits(15, 15) != 0;
        let dst = inst.get_bits(16, 23) as u8;
        let s0 = inst.get_bits(24, 31) as u8;
        let s1 = inst.get_bits(32, 39) as u8;
        let s2 = inst.get_bits(64, 71) as u8;
        let sched = inst.sched();

        let pfx = if pred == 7 && !pred_inv {
            String::new()
        } else if pred_inv {
            format!("@!P{pred} ")
        } else {
            format!("@P{pred} ")
        };

        let body = match op12 {
            0x918 => "NOP".to_owned(),
            0x94d => "EXIT".to_owned(),
            0xb1d => "BAR.SYNC 0".to_owned(),
            0x919 => format!("S2R {}, SR(0x{:02x})", fmt_reg(dst), inst.get_bits(72, 79)),
            0x947 => {
                let raw = inst.get_bits(34, 81);
                let signed = ((raw << 16) as i64) >> 16;
                format!("BRA {:+}", signed * 4)
            }
            0x981 => format!("LDG.E {}, [{}.64]", fmt_reg(dst), fmt_reg(s0)),
            0x986 => format!("STG.E [{}.64], {}", fmt_reg(s0), fmt_reg(s1)),
            0x984 => format!("LDS {}, [{}]", fmt_reg(dst), fmt_reg(s0)),
            0x988 => format!("STS [{}], {}", fmt_reg(s0), fmt_reg(s1)),
            0x98c => format!("ATOMS {}, [{}], {}", fmt_reg(dst), fmt_reg(s0), fmt_reg(s1)),
            0x389 | 0x589 | 0x989 | 0xf89 => {
                let sop = match inst.get_bits(58, 59) {
                    0 => "IDX",
                    1 => "UP",
                    2 => "DOWN",
                    _ => "BFLY",
                };
                format!("SHFL.{sop} {}, {}, ...", fmt_reg(dst), fmt_reg(s0))
            }
            0x806 => format!("VOTE {}, P{}, ...", fmt_reg(dst), inst.get_bits(81, 83)),
            0xb82 => format!(
                "LDC {}, c[0x{:x}][0x{:x}]",
                fmt_reg(dst),
                inst.get_bits(54, 58),
                inst.get_bits(38, 53)
            ),
            _ => match op9 {
                0x002 if form == 5 => format!(
                    "MOV {}, c[0x{:x}][0x{:x}]",
                    fmt_reg(dst),
                    inst.get_bits(54, 58),
                    inst.get_bits(38, 53)
                ),
                0x002 if form == 4 => format!("MOV {}, 0x{:x}", fmt_reg(dst), inst.get_bits(32, 63)),
                0x002 => format!("MOV {}, {}", fmt_reg(dst), fmt_reg(s1)),
                0x021 => format!("FADD {}, {}, {}", fmt_reg(dst), fmt_reg(s0), fmt_reg(s1)),
                0x020 => format!("FMUL {}, {}, {}", fmt_reg(dst), fmt_reg(s0), fmt_reg(s1)),
                0x023 => format!(
                    "FFMA {}, {}, {}, {}",
                    fmt_reg(dst),
                    fmt_reg(s0),
                    fmt_reg(s1),
                    fmt_reg(s2)
                ),
                0x024 if form == 4 => format!(
                    "IMAD {}, {}, 0x{:x}, {}",
                    fmt_reg(dst),
                    fmt_reg(s0),
                    inst.get_bits(32, 63),
                    fmt_reg(s2)
                ),
                0x024 => format!(
                    "IMAD {}, {}, {}, {}",
                    fmt_reg(dst),
                    fmt_reg(s0),
                    fmt_reg(s1),
                    fmt_reg(s2)
                ),
                0x025 => format!(
                    "IMAD.WIDE {}, {}, 0x{:x}, {}",
                    fmt_reg(dst),
                    fmt_reg(s0),
                    inst.get_bits(32, 63),
                    fmt_reg(s2)
                ),
                0x026 => format!(
                    "IDP4A {}, {}, {}, {}",
                    fmt_reg(dst),
                    fmt_reg(s0),
                    fmt_reg(s1),
                    fmt_reg(s2)
                ),
                0x010 if form == 4 => format!(
                    "IADD3 {}, {}, 0x{:x}, {}",
                    fmt_reg(dst),
                    fmt_reg(s0),
                    inst.get_bits(32, 63),
                    fmt_reg(s2)
                ),
                0x010 => format!(
                    "IADD3 {}, {}, {}, {}",
                    fmt_reg(dst),
                    fmt_reg(s0),
                    fmt_reg(s1),
                    fmt_reg(s2)
                ),
                0x00c => format!(
                    "ISETP P{}, PT, {}, ...",
                    inst.get_bits(81, 83),
                    fmt_reg(s0)
                ),
                0x00b => format!(
                    "FSETP P{}, PT, {}, ...",
                    inst.get_bits(81, 83),
                    fmt_reg(s0)
                ),
                0x007 => format!("SEL {}, {}, ..., P{}", fmt_reg(dst), fmt_reg(s0), inst.get_bits(87, 89)),
                0x009 => format!("FMNMX {}, {}, ...", fmt_reg(dst), fmt_reg(s0)),
                0x017 => format!("IMNMX {}, {}, ...", fmt_reg(dst), fmt_reg(s0)),
                0x016 => format!("PRMT {}, {}, ..., {}", fmt_reg(dst), fmt_reg(s0), fmt_reg(s2)),
                0x012 => format!("LOP3 {}, {}, ..., 0x{:02x}", fmt_reg(dst), fmt_reg(s0), inst.get_bits(72, 79)),
                0x019 => format!("SHF {}, {}, ..., {}", fmt_reg(dst), fmt_reg(s0), fmt_reg(s2)),
                0x104 => format!("F2F {}, {}", fmt_reg(dst), fmt_reg(s1)),
                0x105 => format!("F2I {}, {}", fmt_reg(dst), fmt_reg(s1)),
                0x106 => format!("I2F {}, {}", fmt_reg(dst), fmt_reg(s1)),
                0x107 => format!("FRND {}, {}", fmt_reg(dst), fmt_reg(s1)),
                0x108 => format!("MUFU {}, {}", fmt_reg(dst), fmt_reg(s1)),
                0x109 => format!("POPC {}, {}", fmt_reg(dst), fmt_reg(s1)),
                _ => format!(
                    ".raw 0x{:08x} 0x{:08x} 0x{:08x} 0x{:08x}",
                    chunk[0], chunk[1], chunk[2], chunk[3]
                ),
            },
        };
        let _ = writeln!(
            out,
            "{:04x}: {pfx}{body} ; d={} wr={:?} wt=0x{:02x}",
            idx * 16,
            sched.delay,
            sched.wr_bar,
            sched.wt_mask
        );
    }
    out
}
