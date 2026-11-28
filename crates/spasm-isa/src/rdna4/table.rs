//! Declarative RDNA4 (GFX12) compute instruction tables — single source of truth
//! shared by both the encoder and the disassembler.
//!
//! All opcodes and bitfields are verified against LLVM AMDGPU GFX12 MC test vectors.

/// Encoding format families supported in Phase 1 (compute AI subset).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Sopp,
    Sop1,
    Sop2,
    Sopc,
    Smem,
    Vop1,
    Vop2,
    Vopc,
    Vop3,
    Vop3b,
    Wmma,
    Vds,
    Vglobal,
}

/// Declarative descriptor for a single RDNA4 instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstDesc {
    pub mnemonic: &'static str,
    pub format: Format,
    pub opcode: u16,
    /// Number of 32-bit registers in destination (e.g. 1=b32, 2=b64, 4=b128, 8=WMMA).
    pub dst_regs: u8,
    /// Number of 32-bit registers in primary data/src0 (used by stores/WMMA).
    pub src_regs: u8,
    /// Number of explicit source operands (for VOP3/VOP3P disassembly).
    pub num_srcs: u8,
    /// True for memory stores/atomics without a load destination (VDS/VGLOBAL).
    pub is_store: bool,
    /// True for branch instructions (SOPP relative DWORD offset).
    pub is_branch: bool,
}

macro_rules! sopp {
    ($m:expr, $op:expr, branch: $b:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Sopp,
            opcode: $op,
            dst_regs: 0,
            src_regs: 0,
            num_srcs: 0,
            is_store: false,
            is_branch: $b,
        }
    };
}

macro_rules! sop1 {
    ($m:expr, $op:expr, regs: $r:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Sop1,
            opcode: $op,
            dst_regs: $r,
            src_regs: $r,
            num_srcs: 1,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! sop2 {
    ($m:expr, $op:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Sop2,
            opcode: $op,
            dst_regs: 1,
            src_regs: 1,
            num_srcs: 2,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! sopc {
    ($m:expr, $op:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Sopc,
            opcode: $op,
            dst_regs: 0,
            src_regs: 1,
            num_srcs: 2,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! smem {
    ($m:expr, $op:expr, regs: $r:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Smem,
            opcode: $op,
            dst_regs: $r,
            src_regs: 2,
            num_srcs: 1,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! vop1 {
    ($m:expr, $op:expr, srcs: $s:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Vop1,
            opcode: $op,
            dst_regs: if $s == 0 { 0 } else { 1 },
            src_regs: 1,
            num_srcs: $s,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! vop2 {
    ($m:expr, $op:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Vop2,
            opcode: $op,
            dst_regs: 1,
            src_regs: 1,
            num_srcs: 2,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! vopc {
    ($m:expr, $op:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Vopc,
            opcode: $op,
            dst_regs: 0,
            src_regs: 1,
            num_srcs: 2,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! vop3 {
    ($m:expr, $op:expr, srcs: $s:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Vop3,
            opcode: $op,
            dst_regs: 1,
            src_regs: 1,
            num_srcs: $s,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! wmma {
    ($m:expr, $op:expr, ab_regs: $ab:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Wmma,
            opcode: $op,
            dst_regs: 8,
            src_regs: $ab,
            num_srcs: 3,
            is_store: false,
            is_branch: false,
        }
    };
}

macro_rules! vds {
    ($m:expr, $op:expr, regs: $r:expr, store: $st:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Vds,
            opcode: $op,
            dst_regs: if $st { 0 } else { $r },
            src_regs: if $st { $r } else { 0 },
            num_srcs: 1,
            is_store: $st,
            is_branch: false,
        }
    };
}

macro_rules! vglobal {
    ($m:expr, $op:expr, regs: $r:expr, store: $st:expr) => {
        InstDesc {
            mnemonic: $m,
            format: Format::Vglobal,
            opcode: $op,
            dst_regs: if $st { 0 } else { $r },
            src_regs: if $st { $r } else { 0 },
            num_srcs: 2,
            is_store: $st,
            is_branch: false,
        }
    };
}

/// SOPP opcodes (7-bit `Inst[22:16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum SoppOp {
    SNop = 0x00,
    SDelayAlu = 0x07,
    SWaitAlu = 0x08,
    SBarrierWait = 0x14,
    SCodeEnd = 0x1F,
    SBranch = 0x20,
    SCbranchScc0 = 0x21,
    SCbranchScc1 = 0x22,
    SCbranchVccz = 0x23,
    SCbranchVccnz = 0x24,
    SCbranchExecz = 0x25,
    SCbranchExecnz = 0x26,
    SEndpgm = 0x30,
    SWaitLoadcnt = 0x40,
    SWaitStorecnt = 0x41,
    SWaitDscnt = 0x46,
    SWaitKmcnt = 0x47,
    SWaitLoadcntDscnt = 0x48,
    SWaitStorecntDscnt = 0x49,
}

/// SOP1 opcodes (8-bit `Inst[15:8]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum Sop1Op {
    SMovB32 = 0x00,
    SMovB64 = 0x01,
    SWqmB32 = 0x1C,
    SNotB32 = 0x1E,
    SAndSaveexecB32 = 0x20,
    SBarrierSignal = 0x4E,
}

/// SOP2 opcodes (7-bit `Inst[29:23]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum Sop2Op {
    SAddCoU32 = 0x00,
    SSubCoU32 = 0x01,
    SAddCoCiU32 = 0x04,
    SLshlB32 = 0x08,
    SLshrB32 = 0x0A,
    SAndB32 = 0x16,
    SOrB32 = 0x18,
    SXorB32 = 0x1A,
    SMulI32 = 0x2C,
    SCselectB32 = 0x30,
}

/// SOPC opcodes (7-bit `Inst[22:16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum SopcOp {
    SCmpGeI32 = 0x03,
    SCmpLtI32 = 0x04,
    SCmpEqU32 = 0x06,
    SCmpLgU32 = 0x07,
    SCmpGeU32 = 0x09,
    SCmpLtU32 = 0x0A,
}

/// SMEM opcodes (6-bit `Inst[18:13]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum SmemOp {
    SLoadB32 = 0x00,
    SLoadB64 = 0x01,
    SLoadB128 = 0x02,
    SLoadB256 = 0x03,
    SLoadB512 = 0x04,
}

/// VOP1 opcodes (8-bit `Inst[16:9]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum Vop1Op {
    VNop = 0x00,
    VMovB32 = 0x01,
    VCvtF32I32 = 0x05,
    VCvtF32U32 = 0x06,
    VCvtI32F32 = 0x08,
    VExpF32 = 0x25,
    VLogF32 = 0x27,
    VRcpF32 = 0x2A,
    VRsqF32 = 0x2E,
    VSqrtF32 = 0x33,
    VSinF32 = 0x35,
    VCosF32 = 0x36,
}

/// VOP2 opcodes (6-bit `Inst[30:25]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum Vop2Op {
    VCndmaskB32 = 0x01,
    VAddF32 = 0x03,
    VSubF32 = 0x04,
    VMulF32 = 0x08,
    VMinNumF32 = 0x15,
    VMaxNumF32 = 0x16,
    VLshlrevB32 = 0x18,
    VLshrrevB32 = 0x19,
    VAndB32 = 0x1B,
    VOrB32 = 0x1C,
    VXorB32 = 0x1D,
    VAddCoCiU32 = 0x20,
    VAddNcU32 = 0x25,
    VSubNcU32 = 0x26,
    VFmacF32 = 0x2B,
}

/// VOPC opcodes (8-bit `Inst[24:17]`, writes `vcc_lo` in Wave32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum VopcOp {
    VCmpLtF32 = 0x11,
    VCmpGtF32 = 0x14,
    VCmpLtI32 = 0x41,
    VCmpLtU32 = 0x49,
    VCmpEqU32 = 0x4A,
    VCmpGeU32 = 0x4E,
}

/// VOP3 opcodes (10-bit `Inst[25:16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum Vop3Op {
    VMadU32U24 = 0x20B,
    VFmaF32 = 0x213,
    VLshlAddU32 = 0x246,
    VAdd3U32 = 0x255,
    VAddCoU32 = 0x300,
    VMulLoU32 = 0x32C,
}

/// VOP3P-WMMA Wave32 opcodes (10-bit `Inst[25:16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum WmmaOp {
    F32_16x16x16F16 = 0x040,
    F32_16x16x16Bf16 = 0x041,
    F32_16x16x16Fp8Fp8 = 0x046,
    F32_16x16x16Bf8Bf8 = 0x049,
}

/// VDS (LDS) opcodes (8-bit `Inst[25:18]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum VdsOp {
    DsStoreB32 = 0x0D,
    DsLoadB32 = 0x36,
    DsStoreB64 = 0x4D,
    DsLoadB64 = 0x76,
    DsStoreB128 = 0xDF,
    DsLoadB128 = 0xFF,
}

/// VGLOBAL opcodes (8-bit `Inst[21:14]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum VglobalOp {
    GlobalLoadB32 = 0x14,
    GlobalLoadB64 = 0x15,
    GlobalLoadB128 = 0x17,
    GlobalStoreB32 = 0x1A,
    GlobalStoreB64 = 0x1B,
    GlobalStoreB128 = 0x1D,
    GlobalAtomicAddU32 = 0x35,
}

pub const ISA_TABLE: &[InstDesc] = &[
    // SOPP
    sopp!("s_nop", SoppOp::SNop as u16, branch: false),
    sopp!("s_delay_alu", SoppOp::SDelayAlu as u16, branch: false),
    sopp!("s_wait_alu", SoppOp::SWaitAlu as u16, branch: false),
    sopp!("s_barrier_wait", SoppOp::SBarrierWait as u16, branch: false),
    sopp!("s_code_end", SoppOp::SCodeEnd as u16, branch: false),
    sopp!("s_branch", SoppOp::SBranch as u16, branch: true),
    sopp!("s_cbranch_scc0", SoppOp::SCbranchScc0 as u16, branch: true),
    sopp!("s_cbranch_scc1", SoppOp::SCbranchScc1 as u16, branch: true),
    sopp!("s_cbranch_vccz", SoppOp::SCbranchVccz as u16, branch: true),
    sopp!("s_cbranch_vccnz", SoppOp::SCbranchVccnz as u16, branch: true),
    sopp!("s_cbranch_execz", SoppOp::SCbranchExecz as u16, branch: true),
    sopp!("s_cbranch_execnz", SoppOp::SCbranchExecnz as u16, branch: true),
    sopp!("s_endpgm", SoppOp::SEndpgm as u16, branch: false),
    sopp!("s_wait_loadcnt", SoppOp::SWaitLoadcnt as u16, branch: false),
    sopp!("s_wait_storecnt", SoppOp::SWaitStorecnt as u16, branch: false),
    sopp!("s_wait_dscnt", SoppOp::SWaitDscnt as u16, branch: false),
    sopp!("s_wait_kmcnt", SoppOp::SWaitKmcnt as u16, branch: false),
    sopp!("s_wait_loadcnt_dscnt", SoppOp::SWaitLoadcntDscnt as u16, branch: false),
    sopp!("s_wait_storecnt_dscnt", SoppOp::SWaitStorecntDscnt as u16, branch: false),
    // SOP1
    sop1!("s_mov_b32", Sop1Op::SMovB32 as u16, regs: 1),
    sop1!("s_mov_b64", Sop1Op::SMovB64 as u16, regs: 2),
    sop1!("s_wqm_b32", Sop1Op::SWqmB32 as u16, regs: 1),
    sop1!("s_not_b32", Sop1Op::SNotB32 as u16, regs: 1),
    sop1!("s_and_saveexec_b32", Sop1Op::SAndSaveexecB32 as u16, regs: 1),
    InstDesc {
        mnemonic: "s_barrier_signal",
        format: Format::Sop1,
        opcode: Sop1Op::SBarrierSignal as u16,
        dst_regs: 0,
        src_regs: 1,
        num_srcs: 1,
        is_store: false,
        is_branch: false,
    },
    // SOP2
    sop2!("s_add_co_u32", Sop2Op::SAddCoU32 as u16),
    sop2!("s_sub_co_u32", Sop2Op::SSubCoU32 as u16),
    sop2!("s_add_co_ci_u32", Sop2Op::SAddCoCiU32 as u16),
    sop2!("s_lshl_b32", Sop2Op::SLshlB32 as u16),
    sop2!("s_lshr_b32", Sop2Op::SLshrB32 as u16),
    sop2!("s_and_b32", Sop2Op::SAndB32 as u16),
    sop2!("s_or_b32", Sop2Op::SOrB32 as u16),
    sop2!("s_xor_b32", Sop2Op::SXorB32 as u16),
    sop2!("s_mul_i32", Sop2Op::SMulI32 as u16),
    sop2!("s_cselect_b32", Sop2Op::SCselectB32 as u16),
    // SOPC
    sopc!("s_cmp_ge_i32", SopcOp::SCmpGeI32 as u16),
    sopc!("s_cmp_lt_i32", SopcOp::SCmpLtI32 as u16),
    sopc!("s_cmp_eq_u32", SopcOp::SCmpEqU32 as u16),
    sopc!("s_cmp_lg_u32", SopcOp::SCmpLgU32 as u16),
    sopc!("s_cmp_ge_u32", SopcOp::SCmpGeU32 as u16),
    sopc!("s_cmp_lt_u32", SopcOp::SCmpLtU32 as u16),
    // SMEM
    smem!("s_load_b32", SmemOp::SLoadB32 as u16, regs: 1),
    smem!("s_load_b64", SmemOp::SLoadB64 as u16, regs: 2),
    smem!("s_load_b128", SmemOp::SLoadB128 as u16, regs: 4),
    smem!("s_load_b256", SmemOp::SLoadB256 as u16, regs: 8),
    smem!("s_load_b512", SmemOp::SLoadB512 as u16, regs: 16),
    // VOP1
    vop1!("v_nop", Vop1Op::VNop as u16, srcs: 0),
    vop1!("v_mov_b32_e32", Vop1Op::VMovB32 as u16, srcs: 1),
    vop1!("v_cvt_f32_i32_e32", Vop1Op::VCvtF32I32 as u16, srcs: 1),
    vop1!("v_cvt_f32_u32_e32", Vop1Op::VCvtF32U32 as u16, srcs: 1),
    vop1!("v_cvt_i32_f32_e32", Vop1Op::VCvtI32F32 as u16, srcs: 1),
    vop1!("v_exp_f32_e32", Vop1Op::VExpF32 as u16, srcs: 1),
    vop1!("v_log_f32_e32", Vop1Op::VLogF32 as u16, srcs: 1),
    vop1!("v_rcp_f32_e32", Vop1Op::VRcpF32 as u16, srcs: 1),
    vop1!("v_rsq_f32_e32", Vop1Op::VRsqF32 as u16, srcs: 1),
    vop1!("v_sqrt_f32_e32", Vop1Op::VSqrtF32 as u16, srcs: 1),
    vop1!("v_sin_f32_e32", Vop1Op::VSinF32 as u16, srcs: 1),
    vop1!("v_cos_f32_e32", Vop1Op::VCosF32 as u16, srcs: 1),
    // VOP2
    vop2!("v_cndmask_b32_e32", Vop2Op::VCndmaskB32 as u16),
    vop2!("v_add_f32_e32", Vop2Op::VAddF32 as u16),
    vop2!("v_sub_f32_e32", Vop2Op::VSubF32 as u16),
    vop2!("v_mul_f32_e32", Vop2Op::VMulF32 as u16),
    vop2!("v_min_num_f32_e32", Vop2Op::VMinNumF32 as u16),
    vop2!("v_max_num_f32_e32", Vop2Op::VMaxNumF32 as u16),
    vop2!("v_lshlrev_b32_e32", Vop2Op::VLshlrevB32 as u16),
    vop2!("v_lshrrev_b32_e32", Vop2Op::VLshrrevB32 as u16),
    vop2!("v_and_b32_e32", Vop2Op::VAndB32 as u16),
    vop2!("v_or_b32_e32", Vop2Op::VOrB32 as u16),
    vop2!("v_xor_b32_e32", Vop2Op::VXorB32 as u16),
    vop2!("v_add_co_ci_u32_e32", Vop2Op::VAddCoCiU32 as u16),
    vop2!("v_add_nc_u32_e32", Vop2Op::VAddNcU32 as u16),
    vop2!("v_sub_nc_u32_e32", Vop2Op::VSubNcU32 as u16),
    vop2!("v_fmac_f32_e32", Vop2Op::VFmacF32 as u16),
    // VOPC
    vopc!("v_cmp_lt_f32_e32", VopcOp::VCmpLtF32 as u16),
    vopc!("v_cmp_gt_f32_e32", VopcOp::VCmpGtF32 as u16),
    vopc!("v_cmp_lt_i32_e32", VopcOp::VCmpLtI32 as u16),
    vopc!("v_cmp_lt_u32_e32", VopcOp::VCmpLtU32 as u16),
    vopc!("v_cmp_eq_u32_e32", VopcOp::VCmpEqU32 as u16),
    vopc!("v_cmp_ge_u32_e32", VopcOp::VCmpGeU32 as u16),
    // VOP3 / VOP3b
    vop3!("v_mad_u32_u24", Vop3Op::VMadU32U24 as u16, srcs: 3),
    vop3!("v_fma_f32", Vop3Op::VFmaF32 as u16, srcs: 3),
    vop3!("v_lshl_add_u32", Vop3Op::VLshlAddU32 as u16, srcs: 3),
    vop3!("v_add3_u32", Vop3Op::VAdd3U32 as u16, srcs: 3),
    InstDesc {
        mnemonic: "v_add_co_u32",
        format: Format::Vop3b,
        opcode: Vop3Op::VAddCoU32 as u16,
        dst_regs: 1,
        src_regs: 1,
        num_srcs: 2,
        is_store: false,
        is_branch: false,
    },
    vop3!("v_mul_lo_u32", Vop3Op::VMulLoU32 as u16, srcs: 2),
    // VOP3P-WMMA (Wave32)
    wmma!("v_wmma_f32_16x16x16_f16", WmmaOp::F32_16x16x16F16 as u16, ab_regs: 4),
    wmma!("v_wmma_f32_16x16x16_bf16", WmmaOp::F32_16x16x16Bf16 as u16, ab_regs: 4),
    wmma!("v_wmma_f32_16x16x16_fp8_fp8", WmmaOp::F32_16x16x16Fp8Fp8 as u16, ab_regs: 2),
    wmma!("v_wmma_f32_16x16x16_bf8_bf8", WmmaOp::F32_16x16x16Bf8Bf8 as u16, ab_regs: 2),
    // VDS (LDS)
    vds!("ds_store_b32", VdsOp::DsStoreB32 as u16, regs: 1, store: true),
    vds!("ds_load_b32", VdsOp::DsLoadB32 as u16, regs: 1, store: false),
    vds!("ds_store_b64", VdsOp::DsStoreB64 as u16, regs: 2, store: true),
    vds!("ds_load_b64", VdsOp::DsLoadB64 as u16, regs: 2, store: false),
    vds!("ds_store_b128", VdsOp::DsStoreB128 as u16, regs: 4, store: true),
    vds!("ds_load_b128", VdsOp::DsLoadB128 as u16, regs: 4, store: false),
    // VGLOBAL
    vglobal!("global_load_b32", VglobalOp::GlobalLoadB32 as u16, regs: 1, store: false),
    vglobal!("global_load_b64", VglobalOp::GlobalLoadB64 as u16, regs: 2, store: false),
    vglobal!("global_load_b128", VglobalOp::GlobalLoadB128 as u16, regs: 4, store: false),
    vglobal!("global_store_b32", VglobalOp::GlobalStoreB32 as u16, regs: 1, store: true),
    vglobal!("global_store_b64", VglobalOp::GlobalStoreB64 as u16, regs: 2, store: true),
    vglobal!("global_store_b128", VglobalOp::GlobalStoreB128 as u16, regs: 4, store: true),
    vglobal!("global_atomic_add_u32", VglobalOp::GlobalAtomicAddU32 as u16, regs: 1, store: true),
];

/// Look up an instruction descriptor by `(Format, opcode)`.
pub fn lookup(format: Format, opcode: u16) -> Option<&'static InstDesc> {
    ISA_TABLE
        .iter()
        .find(|d| d.format == format && d.opcode == opcode)
}

/// Look up an instruction descriptor by mnemonic.
pub fn lookup_mnemonic(mnemonic: &str) -> Option<&'static InstDesc> {
    ISA_TABLE.iter().find(|d| d.mnemonic == mnemonic)
}
