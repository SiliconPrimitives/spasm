pub mod asm;
mod asm_gcn5;
mod asm_rdna;
mod asm_rdna35;
mod decode_rdna;
pub mod gcn5;
pub mod nv;
pub mod pack;
pub mod preprocess;
pub mod rdna35;
pub mod rdna4;
pub mod x86_64;

pub use asm::{assemble, assemble_with_includes, assemble_with_options, AsmError, SourceLoc};
pub use pack::{build_effective_defines, Pack, PackCodec, PackError};
pub use preprocess::{
    parse_defines, preprocess, preprocess_with_includes, preprocess_with_options,
};
pub use rdna4::{
    Scope, SmemOp, Sop1Op, Sop2Op, SopcOp, SoppOp, Src, VdsOp, VglobalOp, Vop1Op, Vop2Op, Vop3Op,
    Vop3pOp, VopcOp, WmmaOp,
};
use std::fmt;

/// Hardware capabilities of a target architecture.
/// Exposed as built-in compile-time constants in `.spcl` and as preprocessor defines in `.spasm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchCaps {
    /// Native hardware wave/SIMD lane width (4/8/16 on CPU, 32 on RDNA/Turing, 64 on GCN 5).
    pub native_lane_width: u32,
    /// Maximum shared memory (LDS / SMEM) per workgroup in bytes.
    pub lds_bytes: u32,
    /// True on GPU SIMT targets (hardware waves, barriers, LDS/SMEM); false on CPU SIMD.
    pub is_gpu: bool,
    /// Native 4x8-bit integer dot-product (`vpdpbusd` / `v_dot4_i32_*` / `IDP4A`).
    pub has_dot4: bool,
    /// Native 2x-rate packed FP16x2 arithmetic (`v_pk_fma_f16` / `HFMA2`).
    pub has_fp16_2x: bool,
    /// Native hardware matrix/tensor-core MMA (`v_wmma_*` / `HMMA` / `IMMA`).
    pub has_wmma: bool,
    /// Single-instruction in-lane 16-entry byte LUT (`vpshufb`).
    pub has_lut16_b8: bool,
    /// Hardware in-register cross-lane permute (`vpermd` / `ds_bpermute` / `SHFL.IDX`).
    pub has_vperm: bool,
    /// Hardware tolerates unaligned 128-bit `vload4`/`vstore4` (false on strict NVIDIA `LDG.E.128`).
    pub has_unaligned_vec4: bool,
}

/// Target architectures supported by `spasm-isa` (AMD GPUs, NVIDIA GPUs, and x86-64 CPUs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Arch {
    Gcn5Gfx90c = 90012,
    Rdna35Gfx1150 = 110500,
    Rdna35Gfx1151 = 110501,
    Rdna35Gfx1152 = 110502,
    Rdna35Gfx1153 = 110503,
    Rdna4Gfx1200 = 120000,
    Rdna4Gfx1201 = 120001,
    X86_64Baseline = 0x0086_0000,
    X86_64Avx2 = 0x0086_0002,
    X86_64Avx512 = 0x0086_0005,
    NvTuringSm75 = 0x0075_0000,
}

impl Arch {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            90012 => Some(Self::Gcn5Gfx90c),
            110500 => Some(Self::Rdna35Gfx1150),
            110501 => Some(Self::Rdna35Gfx1151),
            110502 => Some(Self::Rdna35Gfx1152),
            110503 => Some(Self::Rdna35Gfx1153),
            120000 => Some(Self::Rdna4Gfx1200),
            120001 => Some(Self::Rdna4Gfx1201),
            0x0086_0000 => Some(Self::X86_64Baseline),
            0x0086_0002 => Some(Self::X86_64Avx2),
            0x0086_0005 => Some(Self::X86_64Avx512),
            0x0075_0000 => Some(Self::NvTuringSm75),
            _ => None,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gcn5" | "vega" | "renoir" | "gfx9" | "gfx90c" => Some(Self::Gcn5Gfx90c),
            "rdna35" | "rdna3.5" | "gfx115" | "gfx1150" => Some(Self::Rdna35Gfx1150),
            "gfx1151" => Some(Self::Rdna35Gfx1151),
            "gfx1152" => Some(Self::Rdna35Gfx1152),
            "gfx1153" => Some(Self::Rdna35Gfx1153),
            "gfx1200" => Some(Self::Rdna4Gfx1200),
            "rdna4" | "gfx12" | "gfx1201" => Some(Self::Rdna4Gfx1201),
            "x86_64" | "x86-64" | "amd64" => Some(Self::X86_64Baseline),
            "x86_64_avx2" | "x86-64-avx2" | "avx2" => Some(Self::X86_64Avx2),
            "x86_64_avx512" | "x86-64-avx512" | "avx512" => Some(Self::X86_64Avx512),
            "sm75" | "sm_75" | "turing" | "tu116" | "nv_sm75" => Some(Self::NvTuringSm75),
            _ => None,
        }
    }

    pub fn vendor(self) -> &'static str {
        match self {
            Self::Gcn5Gfx90c
            | Self::Rdna35Gfx1150
            | Self::Rdna35Gfx1151
            | Self::Rdna35Gfx1152
            | Self::Rdna35Gfx1153
            | Self::Rdna4Gfx1200
            | Self::Rdna4Gfx1201 => "amd",
            Self::X86_64Baseline | Self::X86_64Avx2 | Self::X86_64Avx512 => "cpu",
            Self::NvTuringSm75 => "nvidia",
        }
    }

    pub fn family(self) -> &'static str {
        match self {
            Self::Gcn5Gfx90c => "gcn",
            Self::Rdna35Gfx1150
            | Self::Rdna35Gfx1151
            | Self::Rdna35Gfx1152
            | Self::Rdna35Gfx1153
            | Self::Rdna4Gfx1200
            | Self::Rdna4Gfx1201 => "rdna",
            Self::X86_64Baseline | Self::X86_64Avx2 | Self::X86_64Avx512 => "x86_64",
            Self::NvTuringSm75 => "turing",
        }
    }

    pub fn uarch(self) -> &'static str {
        match self {
            Self::Gcn5Gfx90c => "gcn5",
            Self::Rdna35Gfx1150
            | Self::Rdna35Gfx1151
            | Self::Rdna35Gfx1152
            | Self::Rdna35Gfx1153 => "rdna35",
            Self::Rdna4Gfx1200 | Self::Rdna4Gfx1201 => "rdna4",
            Self::X86_64Baseline => "x86_64",
            Self::X86_64Avx2 => "avx2",
            Self::X86_64Avx512 => "avx512",
            Self::NvTuringSm75 => "sm75",
        }
    }

    pub fn model(self) -> &'static str {
        match self {
            Self::Gcn5Gfx90c => "gfx90c",
            Self::Rdna35Gfx1150 => "gfx1150",
            Self::Rdna35Gfx1151 => "gfx1151",
            Self::Rdna35Gfx1152 => "gfx1152",
            Self::Rdna35Gfx1153 => "gfx1153",
            Self::Rdna4Gfx1200 => "gfx1200",
            Self::Rdna4Gfx1201 => "gfx1201",
            Self::X86_64Baseline => "x86_64",
            Self::X86_64Avx2 => "x86_64_avx2",
            Self::X86_64Avx512 => "x86_64_avx512",
            Self::NvTuringSm75 => "sm75",
        }
    }

    pub fn target_chain(self) -> &'static [&'static str] {
        match self {
            Self::Gcn5Gfx90c => &["amd/gcn/gcn5/gfx90c", "amd/gcn/gcn5", "amd/gcn", "common"],
            Self::Rdna35Gfx1150 => &["amd/rdna/rdna35/gfx1150", "amd/rdna/rdna35", "amd/rdna", "common"],
            Self::Rdna35Gfx1151 => &["amd/rdna/rdna35/gfx1151", "amd/rdna/rdna35", "amd/rdna", "common"],
            Self::Rdna35Gfx1152 => &["amd/rdna/rdna35/gfx1152", "amd/rdna/rdna35", "amd/rdna", "common"],
            Self::Rdna35Gfx1153 => &["amd/rdna/rdna35/gfx1153", "amd/rdna/rdna35", "amd/rdna", "common"],
            Self::Rdna4Gfx1200 => &["amd/rdna/rdna4/gfx1200", "amd/rdna/rdna4", "amd/rdna", "common"],
            Self::Rdna4Gfx1201 => &["amd/rdna/rdna4/gfx1201", "amd/rdna/rdna4", "amd/rdna", "common"],
            Self::X86_64Baseline => &["cpu/x86_64", "cpu", "common"],
            Self::X86_64Avx2 => &["cpu/x86_64/avx2", "cpu/x86_64", "cpu", "common"],
            Self::X86_64Avx512 => &["cpu/x86_64/avx512", "cpu/x86_64/avx2", "cpu/x86_64", "cpu", "common"],
            Self::NvTuringSm75 => &["nvidia/turing/sm75", "nvidia/turing", "nvidia", "common"],
        }
    }

    pub fn target_chain_str(self) -> String {
        self.target_chain().join(":")
    }

    pub fn default_defines(self) -> [(&'static str, &'static str); 4] {
        [
            ("SPASM_VENDOR", self.vendor()),
            ("SPASM_FAMILY", self.family()),
            ("SPASM_UARCH", self.uarch()),
            ("SPASM_MODEL", self.model()),
        ]
    }

    /// Hardware capabilities for this target architecture.
    pub const fn caps(self) -> ArchCaps {
        match self {
            Self::Gcn5Gfx90c => ArchCaps {
                native_lane_width: 64,
                lds_bytes: 65536,
                is_gpu: true,
                has_dot4: false,
                has_fp16_2x: true,
                has_wmma: false,
                has_lut16_b8: false,
                has_vperm: true,
                has_unaligned_vec4: true,
            },
            Self::Rdna35Gfx1150
            | Self::Rdna35Gfx1151
            | Self::Rdna35Gfx1152
            | Self::Rdna35Gfx1153
            | Self::Rdna4Gfx1200
            | Self::Rdna4Gfx1201 => ArchCaps {
                native_lane_width: 32,
                lds_bytes: 65536,
                is_gpu: true,
                has_dot4: true,
                has_fp16_2x: true,
                has_wmma: true,
                has_lut16_b8: false,
                has_vperm: true,
                has_unaligned_vec4: true,
            },
            Self::NvTuringSm75 => ArchCaps {
                native_lane_width: 32,
                lds_bytes: 65536,
                is_gpu: true,
                has_dot4: true,
                has_fp16_2x: true,
                has_wmma: true,
                has_lut16_b8: false,
                has_vperm: true,
                has_unaligned_vec4: false,
            },
            Self::X86_64Avx512 => ArchCaps {
                native_lane_width: 16,
                lds_bytes: 65536,
                is_gpu: false,
                has_dot4: true,
                has_fp16_2x: false,
                has_wmma: false,
                has_lut16_b8: true,
                has_vperm: true,
                has_unaligned_vec4: true,
            },
            Self::X86_64Avx2 => ArchCaps {
                native_lane_width: 8,
                lds_bytes: 65536,
                is_gpu: false,
                has_dot4: false,
                has_fp16_2x: false,
                has_wmma: false,
                has_lut16_b8: true,
                has_vperm: true,
                has_unaligned_vec4: true,
            },
            Self::X86_64Baseline => ArchCaps {
                native_lane_width: 4,
                lds_bytes: 65536,
                is_gpu: false,
                has_dot4: false,
                has_fp16_2x: false,
                has_wmma: false,
                has_lut16_b8: false,
                has_vperm: false,
                has_unaligned_vec4: true,
            },
        }
    }

    /// Numeric capability defines injected into `.spasm` preprocessing (`1`/`0` or byte/lane counts).
    pub fn capability_defines(self) -> [(&'static str, String); 10] {
        let c = self.caps();
        let b = |v: bool| if v { "1".to_owned() } else { "0".to_owned() };
        [
            ("SPASM_NATIVE_W", c.native_lane_width.to_string()),
            ("SPASM_LDS_BYTES", c.lds_bytes.to_string()),
            ("SPASM_IS_GPU", b(c.is_gpu)),
            ("SPASM_IS_CPU", b(!c.is_gpu)),
            ("SPASM_HAS_DOT4", b(c.has_dot4)),
            ("SPASM_HAS_FP16_2X", b(c.has_fp16_2x)),
            ("SPASM_HAS_WMMA", b(c.has_wmma)),
            ("SPASM_HAS_LUT16_B8", b(c.has_lut16_b8)),
            ("SPASM_HAS_VPERM", b(c.has_vperm)),
            ("SPASM_HAS_UNALIGNED_VEC4", b(c.has_unaligned_vec4)),
        ]
    }

    pub fn is_gcn5(self) -> bool {
        matches!(self, Self::Gcn5Gfx90c)
    }

    pub fn is_rdna35(self) -> bool {
        matches!(
            self,
            Self::Rdna35Gfx1150
                | Self::Rdna35Gfx1151
                | Self::Rdna35Gfx1152
                | Self::Rdna35Gfx1153
        )
    }

    pub fn is_rdna4(self) -> bool {
        matches!(self, Self::Rdna4Gfx1200 | Self::Rdna4Gfx1201)
    }

    pub fn is_x86_64(self) -> bool {
        matches!(
            self,
            Self::X86_64Baseline | Self::X86_64Avx2 | Self::X86_64Avx512
        )
    }

    pub fn is_cpu(self) -> bool {
        self.is_x86_64()
    }

    pub fn is_nvidia(self) -> bool {
        matches!(self, Self::NvTuringSm75)
    }

    /// True if a device running `self` can execute bytecode compiled for `kernel_arch`.
    pub fn can_execute(self, kernel_arch: Arch) -> bool {
        match (self, kernel_arch) {
            (a, b) if a.is_gcn5() && b.is_gcn5() => true,
            (a, b) if a.is_rdna35() && b.is_rdna35() => true,
            (a, b) if a.is_rdna4() && b.is_rdna4() => true,
            (Self::X86_64Avx512, b) if b.is_x86_64() => true,
            (Self::X86_64Avx2, Self::X86_64Baseline | Self::X86_64Avx2) => true,
            (Self::X86_64Baseline, Self::X86_64Baseline) => true,
            (Self::NvTuringSm75, Self::NvTuringSm75) => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
pub enum IsaError {
    UnsupportedArch(u32),
    InvalidBytecode(&'static str),
    InvalidInstruction(&'static str),
}

impl fmt::Display for IsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedArch(a) => write!(f, "unsupported architecture: {a}"),
            Self::InvalidBytecode(msg) => write!(f, "invalid bytecode: {msg}"),
            Self::InvalidInstruction(msg) => write!(f, "invalid instruction: {msg}"),
        }
    }
}

impl std::error::Error for IsaError {}

/// Flat bytecode IR operations (architecture-native ops + symbolic labels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Label(u32),
    Rdna4Sopp {
        op: SoppOp,
        simm16: u16,
    },
    Rdna4Branch {
        op: SoppOp,
        label: u32,
    },
    Rdna4Sop1 {
        op: Sop1Op,
        sdst: u8,
        ssrc0: Src,
    },
    Rdna4Sop2 {
        op: Sop2Op,
        sdst: u8,
        ssrc0: Src,
        ssrc1: Src,
    },
    Rdna4Sopc {
        op: SopcOp,
        ssrc0: Src,
        ssrc1: Src,
    },
    Rdna4Smem {
        op: SmemOp,
        sdata: u8,
        sbase: u8,
        offset: i32,
        scope: Scope,
    },
    Rdna4Vop1 {
        op: Vop1Op,
        vdst: u8,
        src0: Src,
    },
    Rdna4Vop2 {
        op: Vop2Op,
        vdst: u8,
        src0: Src,
        vsrc1: u8,
    },
    Rdna4Vopc {
        op: VopcOp,
        src0: Src,
        vsrc1: u8,
    },
    Rdna4Vop3 {
        op: Vop3Op,
        vdst: u8,
        sdst: u8,
        src0: Src,
        src1: Src,
        src2: Option<Src>,
    },
    Rdna4Vop3p {
        op: Vop3pOp,
        vdst: u8,
        src0: Src,
        src1: Src,
        src2: Src,
    },
    Rdna4Wmma {
        op: WmmaOp,
        vdst: u8,
        vsrc0: u8,
        vsrc1: u8,
        vsrc2: u8,
    },
    Rdna4Vds {
        op: VdsOp,
        vdst: u8,
        vaddr: u8,
        vdata: u8,
        offset: u16,
    },
    Rdna4Vglobal {
        op: VglobalOp,
        vdst: u8,
        vaddr: u8,
        vsrc: u8,
        saddr: u8,
        offset: i32,
        scope: Scope,
    },
    /// Pre-encoded RDNA4 (GFX12) instruction words (1..=4 DWORDs) + highest VGPR count touched (`0..=256`).
    Rdna4Raw {
        words: [u32; 4],
        len: u8,
        vgpr_count: u16,
    },
    /// Generic RDNA4 (GFX12) symbolic label branch (`SOPP` or `SOPK` `s_call_b64`).
    Rdna4BranchRaw {
        is_sopk: bool,
        opcode: u8,
        sdst: u8,
        label: u32,
    },
    /// Pre-encoded RDNA 3.5 (GFX11.5) instruction words (1..=4 DWORDs) + highest VGPR count touched (`0..=256`).
    Rdna35Raw {
        words: [u32; 4],
        len: u8,
        vgpr_count: u16,
    },
    /// Generic RDNA 3.5 (GFX11.5) symbolic label branch (`SOPP` or `SOPK` `s_call_b64`).
    Rdna35BranchRaw {
        is_sopk: bool,
        opcode: u8,
        sdst: u8,
        label: u32,
    },
    /// Pre-encoded x86-64 instruction bytes (1..=15 bytes).
    X86_64Raw {
        bytes: [u8; 15],
        len: u8,
    },
    /// Symbolic rel32 x86-64 branch/call (`jmp`, `jcc`, `call`).
    X86_64Branch {
        kind: u8,
        label: u32,
    },
    /// Pre-encoded 128-bit NVIDIA SASS instruction (`[u32; 4]`).
    NvRaw {
        words: [u32; 4],
    },
    /// Symbolic NVIDIA SASS branch (`BRA`) resolved at lowering time.
    NvBranch {
        pred: u8,
        pred_inv: bool,
        delay: u8,
        wt_mask: u8,
        label: u32,
    },
    /// Pre-encoded GCN 5 (GFX9) instruction words (1..=4 DWORDs) + highest VGPR/SGPR counts touched.
    Gcn5Raw {
        words: [u32; 4],
        len: u8,
        vgpr_count: u16,
        sgpr_count: u16,
    },
    /// Symbolic GCN 5 (GFX9) label branch (`SOPP` or `SOPK`).
    Gcn5BranchRaw {
        is_sopk: bool,
        op: u8,
        sdst: u8,
        label: u32,
    },
}

const BYTECODE_MAGIC: [u8; 4] = *b"SPMB";
const BYTECODE_VERSION: u16 = 2;

const TAG_LABEL: u8 = 0x01;
const TAG_RDNA4_SOPP: u8 = 0x10;
const TAG_RDNA4_BRANCH: u8 = 0x11;
const TAG_RDNA4_SOP1: u8 = 0x12;
const TAG_RDNA4_SOP2: u8 = 0x13;
const TAG_RDNA4_SOPC: u8 = 0x14;
const TAG_RDNA4_SMEM: u8 = 0x15;
const TAG_RDNA4_VOP1: u8 = 0x16;
const TAG_RDNA4_VOP2: u8 = 0x17;
const TAG_RDNA4_VOPC: u8 = 0x18;
const TAG_RDNA4_VOP3: u8 = 0x19;
const TAG_RDNA4_WMMA: u8 = 0x1A;
const TAG_RDNA4_VDS: u8 = 0x1B;
const TAG_RDNA4_VGLOBAL: u8 = 0x1C;
const TAG_RDNA4_VOP3P: u8 = 0x1D;
const TAG_RDNA4_RAW: u8 = 0x20;
const TAG_RDNA4_BRANCH_RAW: u8 = 0x21;
const TAG_RDNA35_RAW: u8 = 0x30;
const TAG_RDNA35_BRANCH_RAW: u8 = 0x31;
const TAG_X86_64_RAW: u8 = 0x40;
const TAG_X86_64_BRANCH: u8 = 0x41;
const TAG_NV_RAW: u8 = 0x50;
const TAG_NV_BRANCH: u8 = 0x51;
const TAG_GCN5_RAW: u8 = 0x60;
const TAG_GCN5_BRANCH_RAW: u8 = 0x61;

/// Programmatic kernel builder emitting a flat instruction stream into bytecode.
#[derive(Debug, Clone)]
pub struct Builder {
    arch: Arch,
    flags: u16,
    lds_bytes: u32,
    kernarg_size: u32,
    next_label: u32,
    ops: Vec<Op>,
}

impl Builder {
    pub fn new(arch: Arch) -> Self {
        Self {
            arch,
            flags: 0,
            lds_bytes: 0,
            kernarg_size: 0,
            next_label: 0,
            ops: Vec::new(),
        }
    }

    pub fn arch(&self) -> Arch {
        self.arch
    }

    pub fn set_flags(&mut self, flags: u16) {
        self.flags = flags;
    }

    pub fn set_wg_dims(&mut self, dims: u8) {
        self.flags &= !(rdna4::KERNEL_FLAG_TGID_Y | rdna4::KERNEL_FLAG_TGID_Z);
        if dims >= 2 {
            self.flags |= rdna4::KERNEL_FLAG_TGID_Y;
        }
        if dims >= 3 {
            self.flags |= rdna4::KERNEL_FLAG_TGID_Z;
        }
    }

    pub fn set_tid_dims(&mut self, dims: u8) {
        let cnt = dims.saturating_sub(1).min(2) as u16;
        self.flags &= !(0x3 << rdna4::KERNEL_FLAG_TIDIG_SHIFT);
        self.flags |= cnt << rdna4::KERNEL_FLAG_TIDIG_SHIFT;
    }

    pub fn set_wave64(&mut self, enable: bool) {
        if enable {
            self.flags |= rdna4::KERNEL_FLAG_WAVE64;
        } else {
            self.flags &= !rdna4::KERNEL_FLAG_WAVE64;
        }
    }

    pub fn set_wgp_mode(&mut self, enable: bool) {
        if enable {
            self.flags |= rdna4::KERNEL_FLAG_WGP_MODE;
        } else {
            self.flags &= !rdna4::KERNEL_FLAG_WGP_MODE;
        }
    }

    pub fn set_lds_bytes(&mut self, bytes: u32) {
        self.lds_bytes = bytes;
    }

    pub fn set_kernarg_size(&mut self, bytes: u32) {
        self.kernarg_size = bytes;
    }

    pub fn create_label(&mut self) -> u32 {
        let id = self.next_label;
        self.next_label += 1;
        id
    }

    pub fn bind_label(&mut self, label: u32) -> Result<(), IsaError> {
        if label >= self.next_label {
            return Err(IsaError::InvalidInstruction("unknown label id"));
        }
        self.ops.push(Op::Label(label));
        Ok(())
    }

    fn require_rdna4(&self) -> Result<(), IsaError> {
        if !self.arch.is_rdna4() {
            return Err(IsaError::InvalidInstruction(
                "instruction requires an RDNA4 target",
            ));
        }
        Ok(())
    }

    fn require_rdna35(&self) -> Result<(), IsaError> {
        if !self.arch.is_rdna35() {
            return Err(IsaError::InvalidInstruction(
                "instruction requires an RDNA 3.5 target",
            ));
        }
        Ok(())
    }

    fn require_x86_64(&self) -> Result<(), IsaError> {
        if !self.arch.is_x86_64() {
            return Err(IsaError::InvalidInstruction(
                "instruction requires an x86-64 target",
            ));
        }
        Ok(())
    }

    pub fn emit_rdna4_sopp(&mut self, op: SoppOp, simm16: u16) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4Sopp { op, simm16 });
        Ok(())
    }

    pub fn emit_rdna4_branch(&mut self, op: SoppOp, label: u32) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if label >= self.next_label {
            return Err(IsaError::InvalidInstruction("unknown branch target label"));
        }
        self.ops.push(Op::Rdna4Branch { op, label });
        Ok(())
    }

    pub fn emit_rdna4_sop1(&mut self, op: Sop1Op, sdst: u8, ssrc0: Src) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if ssrc0.encode_8bit_scalar().is_none() {
            return Err(IsaError::InvalidInstruction("SOP1 source cannot be a VGPR"));
        }
        self.ops.push(Op::Rdna4Sop1 { op, sdst, ssrc0 });
        Ok(())
    }

    pub fn emit_rdna4_sop2(
        &mut self,
        op: Sop2Op,
        sdst: u8,
        ssrc0: Src,
        ssrc1: Src,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if ssrc0.encode_8bit_scalar().is_none() || ssrc1.encode_8bit_scalar().is_none() {
            return Err(IsaError::InvalidInstruction("SOP2 source cannot be a VGPR"));
        }
        self.ops.push(Op::Rdna4Sop2 {
            op,
            sdst,
            ssrc0,
            ssrc1,
        });
        Ok(())
    }

    pub fn emit_rdna4_sopc(&mut self, op: SopcOp, ssrc0: Src, ssrc1: Src) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if ssrc0.encode_8bit_scalar().is_none() || ssrc1.encode_8bit_scalar().is_none() {
            return Err(IsaError::InvalidInstruction("SOPC source cannot be a VGPR"));
        }
        self.ops.push(Op::Rdna4Sopc { op, ssrc0, ssrc1 });
        Ok(())
    }

    pub fn emit_rdna4_smem(
        &mut self,
        op: SmemOp,
        sdata: u8,
        sbase: u8,
        offset: i32,
        scope: Scope,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if sbase > 104 || (sbase & 1) != 0 {
            return Err(IsaError::InvalidInstruction(
                "sbase must be an even SGPR <= 104",
            ));
        }
        if !(-(1 << 23)..(1 << 23)).contains(&offset) {
            return Err(IsaError::InvalidInstruction(
                "SMEM offset out of 24-bit signed range",
            ));
        }
        self.ops.push(Op::Rdna4Smem {
            op,
            sdata,
            sbase,
            offset,
            scope,
        });
        Ok(())
    }

    pub fn emit_rdna4_vop1(&mut self, op: Vop1Op, vdst: u8, src0: Src) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4Vop1 { op, vdst, src0 });
        Ok(())
    }

    pub fn emit_rdna4_vop2(
        &mut self,
        op: Vop2Op,
        vdst: u8,
        src0: Src,
        vsrc1: u8,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4Vop2 {
            op,
            vdst,
            src0,
            vsrc1,
        });
        Ok(())
    }

    pub fn emit_rdna4_vopc(&mut self, op: VopcOp, src0: Src, vsrc1: u8) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4Vopc { op, src0, vsrc1 });
        Ok(())
    }

    pub fn emit_rdna4_vop3(
        &mut self,
        op: Vop3Op,
        vdst: u8,
        sdst: u8,
        src0: Src,
        src1: Src,
        src2: Option<Src>,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4Vop3 {
            op,
            vdst,
            sdst,
            src0,
            src1,
            src2,
        });
        Ok(())
    }

    pub fn emit_rdna4_vop3p(
        &mut self,
        op: Vop3pOp,
        vdst: u8,
        src0: Src,
        src1: Src,
        src2: Src,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4Vop3p {
            op,
            vdst,
            src0,
            src1,
            src2,
        });
        Ok(())
    }

    pub fn emit_rdna4_wmma(
        &mut self,
        op: WmmaOp,
        vdst: u8,
        vsrc0: u8,
        vsrc1: u8,
        vsrc2: u8,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4Wmma {
            op,
            vdst,
            vsrc0,
            vsrc1,
            vsrc2,
        });
        Ok(())
    }

    pub fn emit_rdna4_vds(
        &mut self,
        op: VdsOp,
        vdst: u8,
        vaddr: u8,
        vdata: u8,
        offset: u16,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4Vds {
            op,
            vdst,
            vaddr,
            vdata,
            offset,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_rdna4_vglobal(
        &mut self,
        op: VglobalOp,
        vdst: u8,
        vaddr: u8,
        vsrc: u8,
        saddr: u8,
        offset: i32,
        scope: Scope,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if saddr != rdna4::SGPR_NULL && (saddr > 104 || (saddr & 1) != 0) {
            return Err(IsaError::InvalidInstruction(
                "saddr must be an even SGPR <= 104 or SGPR_NULL (0x7C)",
            ));
        }
        if !(-(1 << 23)..(1 << 23)).contains(&offset) {
            return Err(IsaError::InvalidInstruction(
                "VGLOBAL offset out of 24-bit signed range",
            ));
        }
        self.ops.push(Op::Rdna4Vglobal {
            op,
            vdst,
            vaddr,
            vsrc,
            saddr,
            offset,
            scope,
        });
        Ok(())
    }

    pub fn emit_rdna4_raw(&mut self, words: &[u32], vgpr_count: u16) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if words.is_empty() || words.len() > 4 {
            return Err(IsaError::InvalidInstruction(
                "raw RDNA4 instruction must be 1..=4 DWORDs",
            ));
        }
        let mut buf = [0u32; 4];
        buf[..words.len()].copy_from_slice(words);
        self.ops.push(Op::Rdna4Raw {
            words: buf,
            len: words.len() as u8,
            vgpr_count,
        });
        Ok(())
    }

    pub fn emit_rdna4_branch_raw(
        &mut self,
        is_sopk: bool,
        opcode: u8,
        sdst: u8,
        label: u32,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if label >= self.next_label {
            return Err(IsaError::InvalidInstruction("unknown branch target label"));
        }
        self.ops.push(Op::Rdna4BranchRaw {
            is_sopk,
            opcode,
            sdst,
            label,
        });
        Ok(())
    }

    pub fn emit_rdna35_raw(&mut self, words: &[u32], vgpr_count: u16) -> Result<(), IsaError> {
        self.require_rdna35()?;
        if words.is_empty() || words.len() > 4 {
            return Err(IsaError::InvalidInstruction(
                "raw RDNA 3.5 instruction must be 1..=4 DWORDs",
            ));
        }
        let mut buf = [0u32; 4];
        buf[..words.len()].copy_from_slice(words);
        self.ops.push(Op::Rdna35Raw {
            words: buf,
            len: words.len() as u8,
            vgpr_count,
        });
        Ok(())
    }

    pub fn emit_rdna35_branch_raw(
        &mut self,
        is_sopk: bool,
        opcode: u8,
        sdst: u8,
        label: u32,
    ) -> Result<(), IsaError> {
        self.require_rdna35()?;
        if label >= self.next_label {
            return Err(IsaError::InvalidInstruction("unknown branch target label"));
        }
        self.ops.push(Op::Rdna35BranchRaw {
            is_sopk,
            opcode,
            sdst,
            label,
        });
        Ok(())
    }

    pub fn emit_x86_64_raw(&mut self, bytes: &[u8]) -> Result<(), IsaError> {
        self.require_x86_64()?;
        if bytes.is_empty() || bytes.len() > 15 {
            return Err(IsaError::InvalidInstruction(
                "raw x86-64 instruction must be 1..=15 bytes",
            ));
        }
        let mut buf = [0u8; 15];
        buf[..bytes.len()].copy_from_slice(bytes);
        self.ops.push(Op::X86_64Raw {
            bytes: buf,
            len: bytes.len() as u8,
        });
        Ok(())
    }

    pub fn emit_x86_64_branch(&mut self, kind: u8, label: u32) -> Result<(), IsaError> {
        self.require_x86_64()?;
        if label >= self.next_label {
            return Err(IsaError::InvalidInstruction("unknown branch target label"));
        }
        self.ops.push(Op::X86_64Branch { kind, label });
        Ok(())
    }

    pub fn emit_gcn5_raw(
        &mut self,
        words: &[u32],
        vgpr_count: u16,
        sgpr_count: u16,
    ) -> Result<(), IsaError> {
        if !self.arch.is_gcn5() {
            return Err(IsaError::UnsupportedArch(self.arch as u32));
        }
        if words.is_empty() || words.len() > 4 {
            return Err(IsaError::InvalidInstruction(
                "raw GCN 5 instruction must be 1..=4 DWORDs",
            ));
        }
        let mut buf = [0u32; 4];
        buf[..words.len()].copy_from_slice(words);
        self.ops.push(Op::Gcn5Raw {
            words: buf,
            len: words.len() as u8,
            vgpr_count,
            sgpr_count,
        });
        Ok(())
    }

    pub fn emit_gcn5_branch_raw(
        &mut self,
        is_sopk: bool,
        op: u8,
        sdst: u8,
        label: u32,
    ) -> Result<(), IsaError> {
        if !self.arch.is_gcn5() {
            return Err(IsaError::UnsupportedArch(self.arch as u32));
        }
        if label >= self.next_label {
            return Err(IsaError::InvalidInstruction("unknown branch target label"));
        }
        self.ops.push(Op::Gcn5BranchRaw {
            is_sopk,
            op,
            sdst,
            label,
        });
        Ok(())
    }

    pub fn emit_nv_raw(&mut self, words: [u32; 4]) -> Result<(), IsaError> {
        if !self.arch.is_nvidia() {
            return Err(IsaError::UnsupportedArch(self.arch as u32));
        }
        self.ops.push(Op::NvRaw { words });
        Ok(())
    }

    pub fn emit_nv_branch(
        &mut self,
        pred: u8,
        pred_inv: bool,
        delay: u8,
        wt_mask: u8,
        label: u32,
    ) -> Result<(), IsaError> {
        if !self.arch.is_nvidia() {
            return Err(IsaError::UnsupportedArch(self.arch as u32));
        }
        if label >= self.next_label {
            return Err(IsaError::InvalidInstruction("unknown branch target label"));
        }
        self.ops.push(Op::NvBranch {
            pred,
            pred_inv,
            delay,
            wt_mask,
            label,
        });
        Ok(())
    }

    /// Serialize the instruction stream into flat `spasm` bytecode.
    pub fn finalize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + self.ops.len() * 10);
        out.extend_from_slice(&BYTECODE_MAGIC);
        out.extend_from_slice(&BYTECODE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&(self.arch as u32).to_le_bytes());
        out.extend_from_slice(&self.lds_bytes.to_le_bytes());
        out.extend_from_slice(&self.kernarg_size.to_le_bytes());
        out.extend_from_slice(&(self.ops.len() as u32).to_le_bytes());

        for &op in &self.ops {
            match op {
                Op::Label(id) => {
                    out.push(TAG_LABEL);
                    out.extend_from_slice(&id.to_le_bytes());
                }
                Op::Rdna4Sopp { op, simm16 } => {
                    out.push(TAG_RDNA4_SOPP);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.extend_from_slice(&simm16.to_le_bytes());
                }
                Op::Rdna4Branch { op, label } => {
                    out.push(TAG_RDNA4_BRANCH);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.extend_from_slice(&label.to_le_bytes());
                }
                Op::Rdna4Sop1 { op, sdst, ssrc0 } => {
                    out.push(TAG_RDNA4_SOP1);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(sdst);
                    write_src(&mut out, ssrc0);
                }
                Op::Rdna4Sop2 {
                    op,
                    sdst,
                    ssrc0,
                    ssrc1,
                } => {
                    out.push(TAG_RDNA4_SOP2);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(sdst);
                    write_src(&mut out, ssrc0);
                    write_src(&mut out, ssrc1);
                }
                Op::Rdna4Sopc { op, ssrc0, ssrc1 } => {
                    out.push(TAG_RDNA4_SOPC);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    write_src(&mut out, ssrc0);
                    write_src(&mut out, ssrc1);
                }
                Op::Rdna4Smem {
                    op,
                    sdata,
                    sbase,
                    offset,
                    scope,
                } => {
                    out.push(TAG_RDNA4_SMEM);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(sdata);
                    out.push(sbase);
                    out.push(scope as u8);
                    out.extend_from_slice(&offset.to_le_bytes());
                }
                Op::Rdna4Vop1 { op, vdst, src0 } => {
                    out.push(TAG_RDNA4_VOP1);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(vdst);
                    write_src(&mut out, src0);
                }
                Op::Rdna4Vop2 {
                    op,
                    vdst,
                    src0,
                    vsrc1,
                } => {
                    out.push(TAG_RDNA4_VOP2);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(vdst);
                    out.push(vsrc1);
                    write_src(&mut out, src0);
                }
                Op::Rdna4Vopc { op, src0, vsrc1 } => {
                    out.push(TAG_RDNA4_VOPC);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(vsrc1);
                    write_src(&mut out, src0);
                }
                Op::Rdna4Vop3 {
                    op,
                    vdst,
                    sdst,
                    src0,
                    src1,
                    src2,
                } => {
                    out.push(TAG_RDNA4_VOP3);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(vdst);
                    out.push(sdst);
                    write_src(&mut out, src0);
                    write_src(&mut out, src1);
                    match src2 {
                        Some(s) => {
                            out.push(1);
                            write_src(&mut out, s);
                        }
                        None => out.push(0),
                    }
                }
                Op::Rdna4Vop3p {
                    op,
                    vdst,
                    src0,
                    src1,
                    src2,
                } => {
                    out.push(TAG_RDNA4_VOP3P);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(vdst);
                    write_src(&mut out, src0);
                    write_src(&mut out, src1);
                    write_src(&mut out, src2);
                }
                Op::Rdna4Wmma {
                    op,
                    vdst,
                    vsrc0,
                    vsrc1,
                    vsrc2,
                } => {
                    out.push(TAG_RDNA4_WMMA);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(vdst);
                    out.push(vsrc0);
                    out.push(vsrc1);
                    out.push(vsrc2);
                }
                Op::Rdna4Vds {
                    op,
                    vdst,
                    vaddr,
                    vdata,
                    offset,
                } => {
                    out.push(TAG_RDNA4_VDS);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(vdst);
                    out.push(vaddr);
                    out.push(vdata);
                    out.extend_from_slice(&offset.to_le_bytes());
                }
                Op::Rdna4Vglobal {
                    op,
                    vdst,
                    vaddr,
                    vsrc,
                    saddr,
                    offset,
                    scope,
                } => {
                    out.push(TAG_RDNA4_VGLOBAL);
                    out.extend_from_slice(&(op as u16).to_le_bytes());
                    out.push(vdst);
                    out.push(vaddr);
                    out.push(vsrc);
                    out.push(saddr);
                    out.push(scope as u8);
                    out.extend_from_slice(&offset.to_le_bytes());
                }
                Op::Rdna4Raw {
                    words,
                    len,
                    vgpr_count,
                } => {
                    out.push(TAG_RDNA4_RAW);
                    out.push(len);
                    out.extend_from_slice(&vgpr_count.to_le_bytes());
                    for &w in &words[..(len as usize).min(4)] {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
                Op::Rdna4BranchRaw {
                    is_sopk,
                    opcode,
                    sdst,
                    label,
                } => {
                    out.push(TAG_RDNA4_BRANCH_RAW);
                    out.push(u8::from(is_sopk));
                    out.push(opcode);
                    out.push(sdst);
                    out.extend_from_slice(&label.to_le_bytes());
                }
                Op::Rdna35Raw {
                    words,
                    len,
                    vgpr_count,
                } => {
                    out.push(TAG_RDNA35_RAW);
                    out.push(len);
                    out.extend_from_slice(&vgpr_count.to_le_bytes());
                    for &w in &words[..(len as usize).min(4)] {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
                Op::Rdna35BranchRaw {
                    is_sopk,
                    opcode,
                    sdst,
                    label,
                } => {
                    out.push(TAG_RDNA35_BRANCH_RAW);
                    out.push(u8::from(is_sopk));
                    out.push(opcode);
                    out.push(sdst);
                    out.extend_from_slice(&label.to_le_bytes());
                }
                Op::X86_64Raw { bytes, len } => {
                    out.push(TAG_X86_64_RAW);
                    out.push(len);
                    out.extend_from_slice(&bytes[..(len as usize).min(15)]);
                }
                Op::X86_64Branch { kind, label } => {
                    out.push(TAG_X86_64_BRANCH);
                    out.push(kind);
                    out.extend_from_slice(&label.to_le_bytes());
                }
                Op::NvRaw { words } => {
                    out.push(TAG_NV_RAW);
                    for w in words {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
                Op::NvBranch {
                    pred,
                    pred_inv,
                    delay,
                    wt_mask,
                    label,
                } => {
                    out.push(TAG_NV_BRANCH);
                    out.push((pred & 7) | ((pred_inv as u8) << 3));
                    out.push(delay);
                    out.push(wt_mask);
                    out.extend_from_slice(&label.to_le_bytes());
                }
                Op::Gcn5Raw {
                    words,
                    len,
                    vgpr_count,
                    sgpr_count,
                } => {
                    out.push(TAG_GCN5_RAW);
                    out.push(len);
                    out.extend_from_slice(&vgpr_count.to_le_bytes());
                    out.extend_from_slice(&sgpr_count.to_le_bytes());
                    for &w in &words[..(len as usize).min(4)] {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
                Op::Gcn5BranchRaw {
                    is_sopk,
                    op,
                    sdst,
                    label,
                } => {
                    out.push(TAG_GCN5_BRANCH_RAW);
                    out.push(u8::from(is_sopk));
                    out.push(op);
                    out.push(sdst);
                    out.extend_from_slice(&label.to_le_bytes());
                }
            }
        }
        out
    }
}

fn write_src(out: &mut Vec<u8>, src: Src) {
    match src {
        Src::Scalar(s) => {
            out.push(0);
            out.push(s);
        }
        Src::Vgpr(v) => {
            out.push(1);
            out.push(v);
        }
        Src::InlineInt(i) => {
            out.push(2);
            out.push(i as u8);
        }
        Src::Literal(v) => {
            out.push(3);
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn read_u8(bytes: &[u8], pos: &mut usize) -> Result<u8, IsaError> {
    if *pos + 1 > bytes.len() {
        return Err(IsaError::InvalidBytecode("truncated byte"));
    }
    let v = bytes[*pos];
    *pos += 1;
    Ok(v)
}

fn read_u16(bytes: &[u8], pos: &mut usize) -> Result<u16, IsaError> {
    if *pos + 2 > bytes.len() {
        return Err(IsaError::InvalidBytecode("truncated u16"));
    }
    let v = u16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, IsaError> {
    if *pos + 4 > bytes.len() {
        return Err(IsaError::InvalidBytecode("truncated u32"));
    }
    let v = u32::from_le_bytes([
        bytes[*pos],
        bytes[*pos + 1],
        bytes[*pos + 2],
        bytes[*pos + 3],
    ]);
    *pos += 4;
    Ok(v)
}

fn read_src(bytes: &[u8], pos: &mut usize) -> Result<Src, IsaError> {
    match read_u8(bytes, pos)? {
        0 => Ok(Src::Scalar(read_u8(bytes, pos)?)),
        1 => Ok(Src::Vgpr(read_u8(bytes, pos)?)),
        2 => Ok(Src::InlineInt(read_u8(bytes, pos)? as i8)),
        3 => Ok(Src::Literal(read_u32(bytes, pos)?)),
        _ => Err(IsaError::InvalidBytecode("invalid Src tag")),
    }
}

pub(crate) fn decode_sopp_op(v: u16) -> Result<SoppOp, IsaError> {
    match v {
        0x00 => Ok(SoppOp::SNop),
        0x07 => Ok(SoppOp::SDelayAlu),
        0x08 => Ok(SoppOp::SWaitAlu),
        0x14 => Ok(SoppOp::SBarrierWait),
        0x1F => Ok(SoppOp::SCodeEnd),
        0x20 => Ok(SoppOp::SBranch),
        0x21 => Ok(SoppOp::SCbranchScc0),
        0x22 => Ok(SoppOp::SCbranchScc1),
        0x23 => Ok(SoppOp::SCbranchVccz),
        0x24 => Ok(SoppOp::SCbranchVccnz),
        0x25 => Ok(SoppOp::SCbranchExecz),
        0x26 => Ok(SoppOp::SCbranchExecnz),
        0x30 => Ok(SoppOp::SEndpgm),
        0x40 => Ok(SoppOp::SWaitLoadcnt),
        0x41 => Ok(SoppOp::SWaitStorecnt),
        0x46 => Ok(SoppOp::SWaitDscnt),
        0x47 => Ok(SoppOp::SWaitKmcnt),
        0x48 => Ok(SoppOp::SWaitLoadcntDscnt),
        0x49 => Ok(SoppOp::SWaitStorecntDscnt),
        _ => Err(IsaError::InvalidBytecode("invalid SOPP opcode")),
    }
}

pub(crate) fn decode_sop1_op(v: u16) -> Result<Sop1Op, IsaError> {
    match v {
        0x00 => Ok(Sop1Op::SMovB32),
        0x01 => Ok(Sop1Op::SMovB64),
        0x1C => Ok(Sop1Op::SWqmB32),
        0x1E => Ok(Sop1Op::SNotB32),
        0x20 => Ok(Sop1Op::SAndSaveexecB32),
        0x4E => Ok(Sop1Op::SBarrierSignal),
        _ => Err(IsaError::InvalidBytecode("invalid SOP1 opcode")),
    }
}

pub(crate) fn decode_sop2_op(v: u16) -> Result<Sop2Op, IsaError> {
    match v {
        0x00 => Ok(Sop2Op::SAddCoU32),
        0x01 => Ok(Sop2Op::SSubCoU32),
        0x02 => Ok(Sop2Op::SAddCoI32),
        0x03 => Ok(Sop2Op::SSubCoI32),
        0x04 => Ok(Sop2Op::SAddCoCiU32),
        0x08 => Ok(Sop2Op::SLshlB32),
        0x0A => Ok(Sop2Op::SLshrB32),
        0x13 => Ok(Sop2Op::SMinU32),
        0x15 => Ok(Sop2Op::SMaxU32),
        0x16 => Ok(Sop2Op::SAndB32),
        0x18 => Ok(Sop2Op::SOrB32),
        0x1A => Ok(Sop2Op::SXorB32),
        0x2C => Ok(Sop2Op::SMulI32),
        0x30 => Ok(Sop2Op::SCselectB32),
        _ => Err(IsaError::InvalidBytecode("invalid SOP2 opcode")),
    }
}

pub(crate) fn decode_sopc_op(v: u16) -> Result<SopcOp, IsaError> {
    match v {
        0x03 => Ok(SopcOp::SCmpGeI32),
        0x04 => Ok(SopcOp::SCmpLtI32),
        0x06 => Ok(SopcOp::SCmpEqU32),
        0x07 => Ok(SopcOp::SCmpLgU32),
        0x09 => Ok(SopcOp::SCmpGeU32),
        0x0A => Ok(SopcOp::SCmpLtU32),
        _ => Err(IsaError::InvalidBytecode("invalid SOPC opcode")),
    }
}

pub(crate) fn decode_smem_op(v: u16) -> Result<SmemOp, IsaError> {
    match v {
        0x00 => Ok(SmemOp::SLoadB32),
        0x01 => Ok(SmemOp::SLoadB64),
        0x02 => Ok(SmemOp::SLoadB128),
        0x03 => Ok(SmemOp::SLoadB256),
        0x04 => Ok(SmemOp::SLoadB512),
        _ => Err(IsaError::InvalidBytecode("invalid SMEM opcode")),
    }
}

pub(crate) fn decode_vop1_op(v: u16) -> Result<Vop1Op, IsaError> {
    match v {
        0x00 => Ok(Vop1Op::VNop),
        0x01 => Ok(Vop1Op::VMovB32),
        0x02 => Ok(Vop1Op::VReadfirstlaneB32),
        0x05 => Ok(Vop1Op::VCvtF32I32),
        0x06 => Ok(Vop1Op::VCvtF32U32),
        0x07 => Ok(Vop1Op::VCvtU32F32),
        0x08 => Ok(Vop1Op::VCvtI32F32),
        0x0A => Ok(Vop1Op::VCvtF16F32),
        0x0B => Ok(Vop1Op::VCvtF32F16),
        0x23 => Ok(Vop1Op::VRndneF32),
        0x25 => Ok(Vop1Op::VExpF32),
        0x27 => Ok(Vop1Op::VLogF32),
        0x2A => Ok(Vop1Op::VRcpF32),
        0x2E => Ok(Vop1Op::VRsqF32),
        0x33 => Ok(Vop1Op::VSqrtF32),
        0x35 => Ok(Vop1Op::VSinF32),
        0x36 => Ok(Vop1Op::VCosF32),
        _ => Err(IsaError::InvalidBytecode("invalid VOP1 opcode")),
    }
}

pub(crate) fn decode_vop2_op(v: u16) -> Result<Vop2Op, IsaError> {
    match v {
        0x01 => Ok(Vop2Op::VCndmaskB32),
        0x03 => Ok(Vop2Op::VAddF32),
        0x04 => Ok(Vop2Op::VSubF32),
        0x05 => Ok(Vop2Op::VSubrevF32),
        0x08 => Ok(Vop2Op::VMulF32),
        0x15 => Ok(Vop2Op::VMinNumF32),
        0x16 => Ok(Vop2Op::VMaxNumF32),
        0x18 => Ok(Vop2Op::VLshlrevB32),
        0x19 => Ok(Vop2Op::VLshrrevB32),
        0x1A => Ok(Vop2Op::VAshrrevI32),
        0x1B => Ok(Vop2Op::VAndB32),
        0x1C => Ok(Vop2Op::VOrB32),
        0x1D => Ok(Vop2Op::VXorB32),
        0x20 => Ok(Vop2Op::VAddCoCiU32),
        0x25 => Ok(Vop2Op::VAddNcU32),
        0x26 => Ok(Vop2Op::VSubNcU32),
        0x2B => Ok(Vop2Op::VFmacF32),
        0x2F => Ok(Vop2Op::VCvtPkRtzF16F32),
        _ => Err(IsaError::InvalidBytecode("invalid VOP2 opcode")),
    }
}

pub(crate) fn decode_vopc_op(v: u16) -> Result<VopcOp, IsaError> {
    match v {
        0x11 => Ok(VopcOp::VCmpLtF32),
        0x12 => Ok(VopcOp::VCmpEqF32),
        0x13 => Ok(VopcOp::VCmpLeF32),
        0x14 => Ok(VopcOp::VCmpGtF32),
        0x16 => Ok(VopcOp::VCmpGeF32),
        0x41 => Ok(VopcOp::VCmpLtI32),
        0x49 => Ok(VopcOp::VCmpLtU32),
        0x4A => Ok(VopcOp::VCmpEqU32),
        0x4B => Ok(VopcOp::VCmpLeU32),
        0x4C => Ok(VopcOp::VCmpGtU32),
        0x4D => Ok(VopcOp::VCmpNeU32),
        0x4E => Ok(VopcOp::VCmpGeU32),
        _ => Err(IsaError::InvalidBytecode("invalid VOPC opcode")),
    }
}

pub(crate) fn decode_vop3_op(v: u16) -> Result<Vop3Op, IsaError> {
    match v {
        0x20B => Ok(Vop3Op::VMadU32U24),
        0x210 => Ok(Vop3Op::VBfeU32),
        0x211 => Ok(Vop3Op::VBfeI32),
        0x213 => Ok(Vop3Op::VFmaF32),
        0x244 => Ok(Vop3Op::VPermB32),
        0x246 => Ok(Vop3Op::VLshlAddU32),
        0x255 => Ok(Vop3Op::VAdd3U32),
        0x257 => Ok(Vop3Op::VAndOrB32),
        0x25B => Ok(Vop3Op::VPermlane16B32),
        0x300 => Ok(Vop3Op::VAddCoU32),
        0x301 => Ok(Vop3Op::VSubCoU32),
        0x32C => Ok(Vop3Op::VMulLoU32),
        0x32D => Ok(Vop3Op::VMulHiU32),
        0x360 => Ok(Vop3Op::VReadlaneB32),
        _ => Err(IsaError::InvalidBytecode("invalid VOP3 opcode")),
    }
}

pub(crate) fn decode_vop3p_op(v: u16) -> Result<Vop3pOp, IsaError> {
    match v {
        0x013 => Ok(Vop3pOp::VDot2F32F16),
        0x016 => Ok(Vop3pOp::VDot4I32I8),
        0x01A => Ok(Vop3pOp::VDot2F32Bf16),
        _ => Err(IsaError::InvalidBytecode("invalid VOP3P opcode")),
    }
}

pub(crate) fn decode_wmma_op(v: u16) -> Result<WmmaOp, IsaError> {
    match v {
        0x040 => Ok(WmmaOp::F32_16x16x16F16),
        0x041 => Ok(WmmaOp::F32_16x16x16Bf16),
        0x044 => Ok(WmmaOp::I32_16x16x16I8),
        0x046 => Ok(WmmaOp::F32_16x16x16Fp8Fp8),
        0x049 => Ok(WmmaOp::F32_16x16x16Bf8Bf8),
        _ => Err(IsaError::InvalidBytecode("invalid WMMA opcode")),
    }
}

pub(crate) fn decode_vds_op(v: u16) -> Result<VdsOp, IsaError> {
    match v {
        0x0D => Ok(VdsOp::DsStoreB32),
        0x35 => Ok(VdsOp::DsSwizzleB32),
        0x36 => Ok(VdsOp::DsLoadB32),
        0x4D => Ok(VdsOp::DsStoreB64),
        0x76 => Ok(VdsOp::DsLoadB64),
        0xB3 => Ok(VdsOp::DsBpermuteB32),
        0xDF => Ok(VdsOp::DsStoreB128),
        0xFF => Ok(VdsOp::DsLoadB128),
        _ => Err(IsaError::InvalidBytecode("invalid VDS opcode")),
    }
}

pub(crate) fn decode_vglobal_op(v: u16) -> Result<VglobalOp, IsaError> {
    match v {
        0x10 => Ok(VglobalOp::GlobalLoadU8),
        0x11 => Ok(VglobalOp::GlobalLoadI8),
        0x12 => Ok(VglobalOp::GlobalLoadU16),
        0x13 => Ok(VglobalOp::GlobalLoadI16),
        0x14 => Ok(VglobalOp::GlobalLoadB32),
        0x15 => Ok(VglobalOp::GlobalLoadB64),
        0x17 => Ok(VglobalOp::GlobalLoadB128),
        0x18 => Ok(VglobalOp::GlobalStoreB8),
        0x19 => Ok(VglobalOp::GlobalStoreB16),
        0x1A => Ok(VglobalOp::GlobalStoreB32),
        0x1B => Ok(VglobalOp::GlobalStoreB64),
        0x1D => Ok(VglobalOp::GlobalStoreB128),
        0x35 => Ok(VglobalOp::GlobalAtomicAddU32),
        _ => Err(IsaError::InvalidBytecode("invalid VGLOBAL opcode")),
    }
}

/// Decoded bytecode header + instruction stream.
#[derive(Debug, Clone)]
pub struct DecodedBytecode {
    pub arch: Arch,
    pub flags: u16,
    pub lds_bytes: u32,
    pub kernarg_size: u32,
    pub ops: Vec<Op>,
}

pub fn decode_bytecode(bytes: &[u8]) -> Result<DecodedBytecode, IsaError> {
    if bytes.len() < 24 {
        return Err(IsaError::InvalidBytecode("header too short"));
    }
    if bytes[0..4] != BYTECODE_MAGIC {
        return Err(IsaError::InvalidBytecode("bad magic"));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != BYTECODE_VERSION {
        return Err(IsaError::InvalidBytecode("unsupported bytecode version"));
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let mut pos = 8;
    let arch_raw = read_u32(bytes, &mut pos)?;
    let arch = Arch::from_u32(arch_raw).ok_or(IsaError::UnsupportedArch(arch_raw))?;
    let lds_bytes = read_u32(bytes, &mut pos)?;
    let kernarg_size = read_u32(bytes, &mut pos)?;
    let op_count = read_u32(bytes, &mut pos)? as usize;

    let mut ops = Vec::with_capacity(op_count);
    for _ in 0..op_count {
        let tag = read_u8(bytes, &mut pos)?;
        match tag {
            TAG_LABEL => ops.push(Op::Label(read_u32(bytes, &mut pos)?)),
            TAG_RDNA4_SOPP => {
                let op = decode_sopp_op(read_u16(bytes, &mut pos)?)?;
                let simm16 = read_u16(bytes, &mut pos)?;
                ops.push(Op::Rdna4Sopp { op, simm16 });
            }
            TAG_RDNA4_BRANCH => {
                let op = decode_sopp_op(read_u16(bytes, &mut pos)?)?;
                let label = read_u32(bytes, &mut pos)?;
                ops.push(Op::Rdna4Branch { op, label });
            }
            TAG_RDNA4_SOP1 => {
                let op = decode_sop1_op(read_u16(bytes, &mut pos)?)?;
                let sdst = read_u8(bytes, &mut pos)?;
                let ssrc0 = read_src(bytes, &mut pos)?;
                ops.push(Op::Rdna4Sop1 { op, sdst, ssrc0 });
            }
            TAG_RDNA4_SOP2 => {
                let op = decode_sop2_op(read_u16(bytes, &mut pos)?)?;
                let sdst = read_u8(bytes, &mut pos)?;
                let ssrc0 = read_src(bytes, &mut pos)?;
                let ssrc1 = read_src(bytes, &mut pos)?;
                ops.push(Op::Rdna4Sop2 {
                    op,
                    sdst,
                    ssrc0,
                    ssrc1,
                });
            }
            TAG_RDNA4_SOPC => {
                let op = decode_sopc_op(read_u16(bytes, &mut pos)?)?;
                let ssrc0 = read_src(bytes, &mut pos)?;
                let ssrc1 = read_src(bytes, &mut pos)?;
                ops.push(Op::Rdna4Sopc { op, ssrc0, ssrc1 });
            }
            TAG_RDNA4_SMEM => {
                let op = decode_smem_op(read_u16(bytes, &mut pos)?)?;
                let sdata = read_u8(bytes, &mut pos)?;
                let sbase = read_u8(bytes, &mut pos)?;
                let scope = Scope::from_u8(read_u8(bytes, &mut pos)?)
                    .ok_or(IsaError::InvalidBytecode("invalid scope"))?;
                let offset = read_u32(bytes, &mut pos)? as i32;
                ops.push(Op::Rdna4Smem {
                    op,
                    sdata,
                    sbase,
                    offset,
                    scope,
                });
            }
            TAG_RDNA4_VOP1 => {
                let op = decode_vop1_op(read_u16(bytes, &mut pos)?)?;
                let vdst = read_u8(bytes, &mut pos)?;
                let src0 = read_src(bytes, &mut pos)?;
                ops.push(Op::Rdna4Vop1 { op, vdst, src0 });
            }
            TAG_RDNA4_VOP2 => {
                let op = decode_vop2_op(read_u16(bytes, &mut pos)?)?;
                let vdst = read_u8(bytes, &mut pos)?;
                let vsrc1 = read_u8(bytes, &mut pos)?;
                let src0 = read_src(bytes, &mut pos)?;
                ops.push(Op::Rdna4Vop2 {
                    op,
                    vdst,
                    src0,
                    vsrc1,
                });
            }
            TAG_RDNA4_VOPC => {
                let op = decode_vopc_op(read_u16(bytes, &mut pos)?)?;
                let vsrc1 = read_u8(bytes, &mut pos)?;
                let src0 = read_src(bytes, &mut pos)?;
                ops.push(Op::Rdna4Vopc { op, src0, vsrc1 });
            }
            TAG_RDNA4_VOP3 => {
                let op = decode_vop3_op(read_u16(bytes, &mut pos)?)?;
                let vdst = read_u8(bytes, &mut pos)?;
                let sdst = read_u8(bytes, &mut pos)?;
                let src0 = read_src(bytes, &mut pos)?;
                let src1 = read_src(bytes, &mut pos)?;
                let has_src2 = read_u8(bytes, &mut pos)?;
                let src2 = if has_src2 != 0 {
                    Some(read_src(bytes, &mut pos)?)
                } else {
                    None
                };
                ops.push(Op::Rdna4Vop3 {
                    op,
                    vdst,
                    sdst,
                    src0,
                    src1,
                    src2,
                });
            }
            TAG_RDNA4_VOP3P => {
                let op = decode_vop3p_op(read_u16(bytes, &mut pos)?)?;
                let vdst = read_u8(bytes, &mut pos)?;
                let src0 = read_src(bytes, &mut pos)?;
                let src1 = read_src(bytes, &mut pos)?;
                let src2 = read_src(bytes, &mut pos)?;
                ops.push(Op::Rdna4Vop3p {
                    op,
                    vdst,
                    src0,
                    src1,
                    src2,
                });
            }
            TAG_RDNA4_WMMA => {
                let op = decode_wmma_op(read_u16(bytes, &mut pos)?)?;
                let vdst = read_u8(bytes, &mut pos)?;
                let vsrc0 = read_u8(bytes, &mut pos)?;
                let vsrc1 = read_u8(bytes, &mut pos)?;
                let vsrc2 = read_u8(bytes, &mut pos)?;
                ops.push(Op::Rdna4Wmma {
                    op,
                    vdst,
                    vsrc0,
                    vsrc1,
                    vsrc2,
                });
            }
            TAG_RDNA4_VDS => {
                let op = decode_vds_op(read_u16(bytes, &mut pos)?)?;
                let vdst = read_u8(bytes, &mut pos)?;
                let vaddr = read_u8(bytes, &mut pos)?;
                let vdata = read_u8(bytes, &mut pos)?;
                let offset = read_u16(bytes, &mut pos)?;
                ops.push(Op::Rdna4Vds {
                    op,
                    vdst,
                    vaddr,
                    vdata,
                    offset,
                });
            }
            TAG_RDNA4_VGLOBAL => {
                let op = decode_vglobal_op(read_u16(bytes, &mut pos)?)?;
                let vdst = read_u8(bytes, &mut pos)?;
                let vaddr = read_u8(bytes, &mut pos)?;
                let vsrc = read_u8(bytes, &mut pos)?;
                let saddr = read_u8(bytes, &mut pos)?;
                let scope = Scope::from_u8(read_u8(bytes, &mut pos)?)
                    .ok_or(IsaError::InvalidBytecode("invalid scope"))?;
                let offset = read_u32(bytes, &mut pos)? as i32;
                ops.push(Op::Rdna4Vglobal {
                    op,
                    vdst,
                    vaddr,
                    vsrc,
                    saddr,
                    offset,
                    scope,
                });
            }
            TAG_RDNA4_RAW => {
                let len = read_u8(bytes, &mut pos)?;
                if len == 0 || len > 4 {
                    return Err(IsaError::InvalidBytecode("invalid raw RDNA4 instruction length"));
                }
                let vgpr_count = read_u16(bytes, &mut pos)?;
                let mut words = [0u32; 4];
                for w in words.iter_mut().take(len as usize) {
                    *w = read_u32(bytes, &mut pos)?;
                }
                ops.push(Op::Rdna4Raw {
                    words,
                    len,
                    vgpr_count,
                });
            }
            TAG_RDNA4_BRANCH_RAW => {
                let is_sopk = read_u8(bytes, &mut pos)? != 0;
                let opcode = read_u8(bytes, &mut pos)?;
                let sdst = read_u8(bytes, &mut pos)?;
                let label = read_u32(bytes, &mut pos)?;
                ops.push(Op::Rdna4BranchRaw {
                    is_sopk,
                    opcode,
                    sdst,
                    label,
                });
            }
            TAG_RDNA35_RAW => {
                let len = read_u8(bytes, &mut pos)?;
                if len == 0 || len > 4 {
                    return Err(IsaError::InvalidBytecode(
                        "invalid raw RDNA 3.5 instruction length",
                    ));
                }
                let vgpr_count = read_u16(bytes, &mut pos)?;
                let mut words = [0u32; 4];
                for w in words.iter_mut().take(len as usize) {
                    *w = read_u32(bytes, &mut pos)?;
                }
                ops.push(Op::Rdna35Raw {
                    words,
                    len,
                    vgpr_count,
                });
            }
            TAG_RDNA35_BRANCH_RAW => {
                let is_sopk = read_u8(bytes, &mut pos)? != 0;
                let opcode = read_u8(bytes, &mut pos)?;
                let sdst = read_u8(bytes, &mut pos)?;
                let label = read_u32(bytes, &mut pos)?;
                ops.push(Op::Rdna35BranchRaw {
                    is_sopk,
                    opcode,
                    sdst,
                    label,
                });
            }
            TAG_X86_64_RAW => {
                let len = read_u8(bytes, &mut pos)?;
                if len == 0 || len > 15 {
                    return Err(IsaError::InvalidBytecode("invalid raw x86-64 instruction length"));
                }
                let mut buf = [0u8; 15];
                for b in buf.iter_mut().take(len as usize) {
                    *b = read_u8(bytes, &mut pos)?;
                }
                ops.push(Op::X86_64Raw { bytes: buf, len });
            }
            TAG_X86_64_BRANCH => {
                let kind = read_u8(bytes, &mut pos)?;
                let label = read_u32(bytes, &mut pos)?;
                ops.push(Op::X86_64Branch { kind, label });
            }
            TAG_NV_RAW => {
                let w0 = read_u32(bytes, &mut pos)?;
                let w1 = read_u32(bytes, &mut pos)?;
                let w2 = read_u32(bytes, &mut pos)?;
                let w3 = read_u32(bytes, &mut pos)?;
                ops.push(Op::NvRaw {
                    words: [w0, w1, w2, w3],
                });
            }
            TAG_NV_BRANCH => {
                let p = read_u8(bytes, &mut pos)?;
                let delay = read_u8(bytes, &mut pos)?;
                let wt_mask = read_u8(bytes, &mut pos)?;
                let label = read_u32(bytes, &mut pos)?;
                ops.push(Op::NvBranch {
                    pred: p & 7,
                    pred_inv: (p & 8) != 0,
                    delay,
                    wt_mask,
                    label,
                });
            }
            TAG_GCN5_RAW => {
                let len = read_u8(bytes, &mut pos)?;
                if len == 0 || len > 4 {
                    return Err(IsaError::InvalidBytecode("invalid raw GCN 5 instruction length"));
                }
                let vgpr_count = read_u16(bytes, &mut pos)?;
                let sgpr_count = read_u16(bytes, &mut pos)?;
                let mut words = [0u32; 4];
                for w in words.iter_mut().take(len as usize) {
                    *w = read_u32(bytes, &mut pos)?;
                }
                ops.push(Op::Gcn5Raw {
                    words,
                    len,
                    vgpr_count,
                    sgpr_count,
                });
            }
            TAG_GCN5_BRANCH_RAW => {
                let is_sopk = read_u8(bytes, &mut pos)? != 0;
                let op = read_u8(bytes, &mut pos)?;
                let sdst = read_u8(bytes, &mut pos)?;
                let label = read_u32(bytes, &mut pos)?;
                ops.push(Op::Gcn5BranchRaw {
                    is_sopk,
                    op,
                    sdst,
                    label,
                });
            }
            _ => return Err(IsaError::InvalidBytecode("unknown instruction tag")),
        }
    }

    if pos != bytes.len() {
        return Err(IsaError::InvalidBytecode("trailing bytes in bytecode"));
    }

    Ok(DecodedBytecode {
        arch,
        flags,
        lds_bytes,
        kernarg_size,
        ops,
    })
}

/// Lowered machine code + resource metadata (architecture-agnostic).
#[derive(Debug, Clone)]
pub struct LoweredKernel {
    pub arch: Arch,
    /// Fixed-width 32-bit machine words (populated for GPU targets).
    pub words: Vec<u32>,
    /// Variable-length machine bytes (populated for byte-oriented targets such as x86-64).
    pub code: Vec<u8>,
    pub vgpr_count: u32,
    pub sgpr_count: u32,
    pub lds_bytes: u32,
    pub kernarg_size: u32,
    pub kernel_flags: u16,
}

impl LoweredKernel {
    /// Total lowered machine code size in bytes.
    pub fn code_len_bytes(&self) -> usize {
        if self.arch.is_x86_64() {
            self.code.len()
        } else {
            self.words.len() * 4
        }
    }
}

/// Peek the target `Arch` stored in the `spasm` bytecode header without decoding all ops.
pub fn bytecode_arch(bytes: &[u8]) -> Result<Arch, IsaError> {
    if bytes.len() < 12 {
        return Err(IsaError::InvalidBytecode("header too short"));
    }
    if bytes[0..4] != BYTECODE_MAGIC {
        return Err(IsaError::InvalidBytecode("bad magic"));
    }
    let arch_raw = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    Arch::from_u32(arch_raw).ok_or(IsaError::UnsupportedArch(arch_raw))
}

/// Lower `spasm` bytecode for its target architecture (RDNA 3.5, RDNA4, or x86-64).
pub fn lower_detailed(bytecode: &[u8]) -> Result<LoweredKernel, IsaError> {
    let arch = bytecode_arch(bytecode)?;
    if arch.is_gcn5() {
        let l = gcn5::lower_detailed(bytecode)?;
        Ok(LoweredKernel {
            arch,
            words: l.words,
            code: Vec::new(),
            vgpr_count: l.vgpr_count,
            sgpr_count: l.sgpr_count,
            lds_bytes: l.lds_bytes,
            kernarg_size: l.kernarg_size,
            kernel_flags: l.kernel_flags,
        })
    } else if arch.is_nvidia() {
        let l = nv::lower_detailed(bytecode)?;
        Ok(LoweredKernel {
            arch,
            words: l.words,
            code: Vec::new(),
            vgpr_count: l.reg_count,
            sgpr_count: 0,
            lds_bytes: l.lds_bytes,
            kernarg_size: l.kernarg_size,
            kernel_flags: l.kernel_flags,
        })
    } else if arch.is_x86_64() {
        let l = x86_64::lower_detailed(bytecode)?;
        Ok(LoweredKernel {
            arch,
            words: Vec::new(),
            code: l.code,
            vgpr_count: 0,
            sgpr_count: 0,
            lds_bytes: l.lds_bytes,
            kernarg_size: l.kernarg_size,
            kernel_flags: l.kernel_flags,
        })
    } else if arch.is_rdna35() {
        let l = rdna35::lower_detailed(bytecode)?;
        Ok(LoweredKernel {
            arch,
            words: l.words,
            code: Vec::new(),
            vgpr_count: l.vgpr_count,
            sgpr_count: 0,
            lds_bytes: l.lds_bytes,
            kernarg_size: l.kernarg_size,
            kernel_flags: l.kernel_flags,
        })
    } else {
        let l = rdna4::lower_detailed(bytecode)?;
        Ok(LoweredKernel {
            arch,
            words: l.words,
            code: Vec::new(),
            vgpr_count: l.vgpr_count,
            sgpr_count: 0,
            lds_bytes: l.lds_bytes,
            kernarg_size: l.kernarg_size,
            kernel_flags: l.kernel_flags,
        })
    }
}

/// Build a ready-to-load AMDHSA code object blob from lowered machine words for `arch`.
pub fn build_code_object_for_arch(
    arch: Arch,
    words: &[u32],
    vgpr_count: u32,
    lds_bytes: u32,
    kernarg_size: u32,
    kernel_flags: u16,
) -> Vec<u8> {
    build_code_object_for_arch_ex(arch, words, vgpr_count, 0, lds_bytes, kernarg_size, kernel_flags)
}

/// Build a ready-to-load AMDHSA code object blob with explicit SGPR count (used by GCN 5 / GFX9).
pub fn build_code_object_for_arch_ex(
    arch: Arch,
    words: &[u32],
    vgpr_count: u32,
    sgpr_count: u32,
    lds_bytes: u32,
    kernarg_size: u32,
    kernel_flags: u16,
) -> Vec<u8> {
    if arch.is_gcn5() {
        gcn5::build_code_object_with_flags(
            words,
            vgpr_count,
            sgpr_count,
            lds_bytes,
            kernarg_size,
            kernel_flags,
        )
    } else if arch.is_rdna35() {
        rdna35::build_code_object_with_flags(words, vgpr_count, lds_bytes, kernarg_size, kernel_flags)
    } else {
        rdna4::build_code_object_with_flags(words, vgpr_count, lds_bytes, kernarg_size, kernel_flags)
    }
}

/// Lower `spasm` bytecode to raw machine words + `(vgpr_count, lds_bytes, kernarg_size)`.
pub fn lower_to_words(bytecode: &[u8]) -> Result<(Vec<u32>, u32, u32, u32), IsaError> {
    let l = lower_detailed(bytecode)?;
    Ok((l.words, l.vgpr_count, l.lds_bytes, l.kernarg_size))
}

/// Disassemble `spasm` bytecode by lowering it to native machine code and decoding it.
pub fn disassemble_bytecode(bytecode: &[u8]) -> Result<String, IsaError> {
    let l = lower_detailed(bytecode)?;
    if l.arch.is_gcn5() {
        gcn5::disassemble_to_string(&l.words)
    } else if l.arch.is_nvidia() {
        nv::disassemble_to_string(&l.words)
    } else if l.arch.is_x86_64() {
        x86_64::disassemble_to_string(&l.code)
    } else if l.arch.is_rdna35() {
        rdna35::disassemble_to_string(&l.words, false)
    } else {
        rdna4::disassemble_to_string(&l.words, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna4::{disassemble, encode};

    fn to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn golden_gfx12_all_format_classes() {
        // Every golden byte array below is copied verbatim from LLVM AMDGPU GFX12 MC tests.

        // 1. SOPP
        assert_eq!(encode::encode_sopp(SoppOp::SNop, 0x1234).to_le_bytes(), [0x34, 0x12, 0x80, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SCodeEnd, 0).to_le_bytes(), [0x00, 0x00, 0x9f, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SEndpgm, 0).to_le_bytes(), [0x00, 0x00, 0xb0, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SBranch, 0).to_le_bytes(), [0x00, 0x00, 0xa0, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SCbranchExecz, 0).to_le_bytes(), [0x00, 0x00, 0xa5, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SBarrierWait, 0xffff).to_le_bytes(), [0xff, 0xff, 0x94, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SWaitLoadcnt, 0x1234).to_le_bytes(), [0x34, 0x12, 0xc0, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SWaitStorecnt, 0x1234).to_le_bytes(), [0x34, 0x12, 0xc1, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SWaitDscnt, 0x1234).to_le_bytes(), [0x34, 0x12, 0xc6, 0xbf]);
        assert_eq!(encode::encode_sopp(SoppOp::SWaitKmcnt, 0x1234).to_le_bytes(), [0x34, 0x12, 0xc7, 0xbf]);

        // 2. SOP1
        let mut w = Vec::new();
        encode::encode_sop1(Sop1Op::SMovB32, 0, Src::Scalar(1), &mut w).unwrap();
        assert_eq!(to_bytes(&w), [0x01, 0x00, 0x80, 0xbe]);
        w.clear();
        encode::encode_sop1(Sop1Op::SAndSaveexecB32, 0, Src::Scalar(1), &mut w).unwrap();
        assert_eq!(to_bytes(&w), [0x01, 0x20, 0x80, 0xbe]);
        w.clear();
        encode::encode_sop1(Sop1Op::SBarrierSignal, 0, Src::InlineInt(-2), &mut w).unwrap();
        assert_eq!(to_bytes(&w), [0xc2, 0x4e, 0x80, 0xbe]);

        // 3. SOP2
        w.clear();
        encode::encode_sop2(Sop2Op::SAddCoU32, 0, Src::Scalar(1), Src::Scalar(2), &mut w).unwrap();
        assert_eq!(to_bytes(&w), [0x01, 0x02, 0x00, 0x80]);
        w.clear();
        encode::encode_sop2(Sop2Op::SMulI32, 0, Src::Scalar(1), Src::Scalar(2), &mut w).unwrap();
        assert_eq!(to_bytes(&w), [0x01, 0x02, 0x00, 0x96]);

        // 4. SOPC
        w.clear();
        encode::encode_sopc(SopcOp::SCmpLtU32, Src::Scalar(0), Src::Scalar(1), &mut w).unwrap();
        assert_eq!(to_bytes(&w), [0x00, 0x01, 0x0a, 0xbf]);

        // 5. SMEM
        assert_eq!(
            to_bytes(&encode::encode_smem(SmemOp::SLoadB64, 10, 2, 0, Scope::Cu, 0).unwrap()),
            [0x81, 0x22, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8]
        );
        assert_eq!(
            to_bytes(&encode::encode_smem(SmemOp::SLoadB128, rdna4::SGPR_NULL, 2, 0, Scope::Cu, 0).unwrap()),
            [0x01, 0x5f, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8]
        );

        // 6. VOP1
        w.clear();
        encode::encode_vop1(Vop1Op::VMovB32, 255, Src::Literal(0xaf12_3456), &mut w);
        assert_eq!(to_bytes(&w), [0xff, 0x02, 0xfe, 0x7f, 0x56, 0x34, 0x12, 0xaf]);
        w.clear();
        encode::encode_vop1(Vop1Op::VRsqF32, 5, Src::Vgpr(1), &mut w);
        assert_eq!(to_bytes(&w), [0x01, 0x5d, 0x0a, 0x7e]);

        // 7. VOP2
        w.clear();
        encode::encode_vop2(Vop2Op::VAddF32, 5, Src::Vgpr(1), 2, &mut w);
        assert_eq!(to_bytes(&w), [0x01, 0x05, 0x0a, 0x06]);
        w.clear();
        encode::encode_vop2(Vop2Op::VLshlrevB32, 5, Src::Vgpr(1), 2, &mut w);
        assert_eq!(to_bytes(&w), [0x01, 0x05, 0x0a, 0x30]);
        w.clear();
        encode::encode_vop2(Vop2Op::VFmacF32, 5, Src::Vgpr(1), 2, &mut w);
        assert_eq!(to_bytes(&w), [0x01, 0x05, 0x0a, 0x56]);
        w.clear();
        encode::encode_vop2(Vop2Op::VCvtPkRtzF16F32, 5, Src::Vgpr(1), 2, &mut w);
        assert_eq!(to_bytes(&w), [0x01, 0x05, 0x0a, 0x5e]);

        // 8. VOPC
        w.clear();
        encode::encode_vopc(VopcOp::VCmpLtU32, Src::InlineInt(-1), 2, &mut w);
        assert_eq!(to_bytes(&w), [0xc1, 0x04, 0x92, 0x7c]);

        // 9. VOP3
        w.clear();
        encode::encode_vop3(
            Vop3Op::VFmaF32,
            5,
            0,
            Src::Vgpr(1),
            Src::Vgpr(2),
            Some(Src::Scalar(3)),
            &mut w,
        )
        .unwrap();
        assert_eq!(to_bytes(&w), [0x05, 0x00, 0x13, 0xd6, 0x01, 0x05, 0x0e, 0x00]);
        w.clear();
        encode::encode_vop3(
            Vop3Op::VMadU32U24,
            5,
            0,
            Src::Vgpr(1),
            Src::Vgpr(2),
            Some(Src::Scalar(3)),
            &mut w,
        )
        .unwrap();
        assert_eq!(to_bytes(&w), [0x05, 0x00, 0x0b, 0xd6, 0x01, 0x05, 0x0e, 0x00]);
        w.clear();
        encode::encode_vop3(
            Vop3Op::VMulLoU32,
            5,
            0,
            Src::Vgpr(1),
            Src::Vgpr(2),
            None,
            &mut w,
        )
        .unwrap();
        assert_eq!(to_bytes(&w), [0x05, 0x00, 0x2c, 0xd7, 0x01, 0x05, 0x02, 0x02]);

        // 10. VOP3P-WMMA (Wave32)
        assert_eq!(
            to_bytes(&encode::encode_wmma(WmmaOp::F32_16x16x16F16, 8, 0, 4, 8)),
            [0x08, 0x40, 0x40, 0xcc, 0x00, 0x09, 0x22, 0x1c]
        );
        assert_eq!(
            to_bytes(&encode::encode_wmma(WmmaOp::F32_16x16x16Bf16, 8, 0, 4, 8)),
            [0x08, 0x40, 0x41, 0xcc, 0x00, 0x09, 0x22, 0x1c]
        );
        assert_eq!(
            to_bytes(&encode::encode_wmma(WmmaOp::F32_16x16x16Fp8Fp8, 4, 0, 2, 4)),
            [0x04, 0x40, 0x46, 0xcc, 0x00, 0x05, 0x12, 0x1c]
        );
        assert_eq!(
            to_bytes(&encode::encode_wmma(WmmaOp::F32_16x16x16Bf8Bf8, 4, 0, 2, 4)),
            [0x04, 0x40, 0x49, 0xcc, 0x00, 0x05, 0x12, 0x1c]
        );
        assert_eq!(
            to_bytes(&encode::encode_wmma(WmmaOp::I32_16x16x16I8, 8, 0, 2, 8)),
            [0x08, 0x40, 0x44, 0xcc, 0x00, 0x05, 0x22, 0x7c]
        );
        w.clear();
        encode::encode_vop3p(Vop3pOp::VDot4I32I8, 6, Src::Vgpr(3), Src::Vgpr(4), Src::Vgpr(5), &mut w).unwrap();
        assert_eq!(to_bytes(&w), [0x06, 0x40, 0x16, 0xcc, 0x03, 0x09, 0x16, 0x7c]);

        // 11. VDS (LDS)
        assert_eq!(
            to_bytes(&encode::encode_vds(VdsOp::DsLoadB32, 255, 255, 0, 4)),
            [0x04, 0x00, 0xd8, 0xd8, 0xff, 0x00, 0x00, 0xff]
        );
        assert_eq!(
            to_bytes(&encode::encode_vds(VdsOp::DsStoreB64, 0, 1, 2, 0)),
            [0x00, 0x00, 0x34, 0xd9, 0x01, 0x02, 0x00, 0x00]
        );
        assert_eq!(
            to_bytes(&encode::encode_vds(VdsOp::DsLoadB128, 252, 255, 0, 4)),
            [0x04, 0x00, 0xfc, 0xdb, 0xff, 0x00, 0x00, 0xfc]
        );

        // 12. VGLOBAL
        assert_eq!(
            to_bytes(&encode::encode_vglobal(VglobalOp::GlobalLoadB32, 1, 0, 0, 0, -64, Scope::Cu, 0).unwrap()),
            [0x00, 0x00, 0x05, 0xee, 0x01, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xff, 0xff]
        );
        assert_eq!(
            to_bytes(&encode::encode_vglobal(VglobalOp::GlobalStoreB32, 0, 3, 1, 2, 16, Scope::Cu, 0).unwrap()),
            [0x02, 0x80, 0x06, 0xee, 0x00, 0x00, 0x80, 0x00, 0x03, 0x10, 0x00, 0x00]
        );
        assert_eq!(
            to_bytes(&encode::encode_vglobal(VglobalOp::GlobalStoreB128, 0, 0, 2, 0, -64, Scope::Cu, 0).unwrap()),
            [0x00, 0x40, 0x07, 0xee, 0x00, 0x00, 0x00, 0x01, 0x00, 0xc0, 0xff, 0xff]
        );
        assert_eq!(
            to_bytes(&encode::encode_vglobal(VglobalOp::GlobalAtomicAddU32, 0, 0, 2, 0, -64, Scope::Cu, 0).unwrap()),
            [0x00, 0x40, 0x0d, 0xee, 0x00, 0x00, 0x00, 0x01, 0x00, 0xc0, 0xff, 0xff]
        );
    }

    #[test]
    fn label_branch_and_disassembler_roundtrip() {
        let mut b = Builder::new(Arch::Rdna4Gfx1201);
        let l_done = b.create_label();
        b.emit_rdna4_smem(SmemOp::SLoadB128, 4, 0, 0, Scope::Cu).unwrap();
        b.emit_rdna4_sopp(SoppOp::SWaitKmcnt, 0).unwrap();
        b.emit_rdna4_vop3(Vop3Op::VMadU32U24, 1, 0, Src::Scalar(2), Src::InlineInt(64), Some(Src::Vgpr(0))).unwrap();
        b.emit_rdna4_vop1(Vop1Op::VMovB32, 2, Src::Scalar(10)).unwrap();
        b.emit_rdna4_vopc(VopcOp::VCmpLtU32, Src::Vgpr(1), 2).unwrap();
        b.emit_rdna4_sop1(Sop1Op::SAndSaveexecB32, 3, Src::VCC_LO).unwrap();
        b.emit_rdna4_branch(SoppOp::SCbranchExecz, l_done).unwrap();
        b.emit_rdna4_vop2(Vop2Op::VLshlrevB32, 2, Src::InlineInt(2), 1).unwrap();
        b.emit_rdna4_vglobal(VglobalOp::GlobalLoadB32, 3, 2, 0, 4, 0, Scope::Cu).unwrap();
        b.emit_rdna4_sopp(SoppOp::SWaitLoadcnt, 0).unwrap();
        b.emit_rdna4_vop2(Vop2Op::VAddF32, 5, Src::Vgpr(3), 4).unwrap();
        b.emit_rdna4_vglobal(VglobalOp::GlobalStoreB32, 0, 2, 5, 8, 0, Scope::Sys).unwrap();
        b.emit_rdna4_sopp(SoppOp::SWaitStorecnt, 0).unwrap();
        b.bind_label(l_done).unwrap();
        b.emit_rdna4_sopp(SoppOp::SEndpgm, 0).unwrap();

        let bc = b.finalize();
        let (words, vgprs, _, _) = rdna4::lower_to_words(&bc).unwrap();
        assert_eq!(vgprs, 6); // v0..v5

        let insts = disassemble(&words).unwrap();
        assert_eq!(insts.len(), 14);
        assert_eq!(insts[0].text, "s_load_b128 s[4:7], s[0:1], 0x0");
        assert_eq!(insts[2].text, "v_mad_u32_u24 v1, s2, 64, v0");
        assert!(insts[6].text.starts_with("s_cbranch_execz +10"));
        assert_eq!(insts[13].text, "s_endpgm");
    }
}
