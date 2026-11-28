//! RDNA4 (GFX12) C ABI instruction emitters matching `<spasm/rdna4.h>`.

use crate::{
    ffi_guard, set_last_error, spasm_builder, spasm_status, SPASM_ERR_INVALID_ARG,
    SPASM_ERR_UNSUPPORTED, SPASM_OK,
};
use spasm_isa::{
    Scope, SmemOp, Sop1Op, Sop2Op, SopcOp, SoppOp, Src, VdsOp, VglobalOp, Vop1Op, Vop2Op, Vop3Op,
    VopcOp, WmmaOp,
};

/// ABI-compatible wrapper for C `enum spasm_rdna4_scope` (32-bit unsigned).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_rdna4_scope(pub u32);

/// Tagged 64-bit RDNA4 source operand matching `typedef uint64_t spasm_rdna4_src`.
pub type spasm_rdna4_src = u64;

fn decode_src(raw: spasm_rdna4_src) -> Result<Src, spasm_status> {
    let tag = (raw >> 32) as u32;
    let val = raw as u32;
    match tag {
        0 => Ok(Src::Scalar(val as u8)),
        1 => Ok(Src::Vgpr(val as u8)),
        2 => Ok(Src::InlineInt(val as u8 as i8)),
        3 => Ok(Src::Literal(val)),
        _ => {
            set_last_error(format!("invalid spasm_rdna4_src tag {tag}"));
            Err(SPASM_ERR_INVALID_ARG)
        }
    }
}

fn decode_scope(scope: spasm_rdna4_scope) -> Result<Scope, spasm_status> {
    Scope::from_u8(scope.0 as u8)
        .filter(|_| scope.0 <= 3)
        .ok_or_else(|| {
            set_last_error(format!("invalid rdna4 scope {}", scope.0));
            SPASM_ERR_INVALID_ARG
        })
}

fn map_isa_err(e: spasm_isa::IsaError) -> spasm_status {
    set_last_error(e.to_string());
    match e {
        spasm_isa::IsaError::UnsupportedArch(_) => SPASM_ERR_UNSUPPORTED,
        _ => SPASM_ERR_INVALID_ARG,
    }
}

unsafe fn emit_sopp(builder: *mut spasm_builder, op: SoppOp, imm: u16) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*builder)
            .inner
            .emit_rdna4_sopp(op, imm)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

unsafe fn emit_branch(builder: *mut spasm_builder, op: SoppOp, label: u32) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*builder)
            .inner
            .emit_rdna4_branch(op, label)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

// SOPP
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_nop(b: *mut spasm_builder, simm16: u16) -> spasm_status {
    emit_sopp(b, SoppOp::SNop, simm16)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_endpgm(b: *mut spasm_builder) -> spasm_status {
    emit_sopp(b, SoppOp::SEndpgm, 0)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_wait_loadcnt(b: *mut spasm_builder, cnt: u16) -> spasm_status {
    emit_sopp(b, SoppOp::SWaitLoadcnt, cnt)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_wait_storecnt(b: *mut spasm_builder, cnt: u16) -> spasm_status {
    emit_sopp(b, SoppOp::SWaitStorecnt, cnt)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_wait_dscnt(b: *mut spasm_builder, cnt: u16) -> spasm_status {
    emit_sopp(b, SoppOp::SWaitDscnt, cnt)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_wait_kmcnt(b: *mut spasm_builder, cnt: u16) -> spasm_status {
    emit_sopp(b, SoppOp::SWaitKmcnt, cnt)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_barrier_wait(b: *mut spasm_builder, id: u16) -> spasm_status {
    emit_sopp(b, SoppOp::SBarrierWait, id)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_branch(b: *mut spasm_builder, label: u32) -> spasm_status {
    emit_branch(b, SoppOp::SBranch, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_cbranch_scc0(b: *mut spasm_builder, label: u32) -> spasm_status {
    emit_branch(b, SoppOp::SCbranchScc0, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_cbranch_scc1(b: *mut spasm_builder, label: u32) -> spasm_status {
    emit_branch(b, SoppOp::SCbranchScc1, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_cbranch_vccz(b: *mut spasm_builder, label: u32) -> spasm_status {
    emit_branch(b, SoppOp::SCbranchVccz, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_cbranch_vccnz(b: *mut spasm_builder, label: u32) -> spasm_status {
    emit_branch(b, SoppOp::SCbranchVccnz, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_cbranch_execz(b: *mut spasm_builder, label: u32) -> spasm_status {
    emit_branch(b, SoppOp::SCbranchExecz, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_cbranch_execnz(b: *mut spasm_builder, label: u32) -> spasm_status {
    emit_branch(b, SoppOp::SCbranchExecnz, label)
}

// SOP1 / SOP2 / SOPC
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_mov_b32(
    b: *mut spasm_builder,
    sdst: u8,
    ssrc0: spasm_rdna4_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(ssrc0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_sop1(Sop1Op::SMovB32, sdst, s0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_and_saveexec_b32(
    b: *mut spasm_builder,
    sdst: u8,
    ssrc0: spasm_rdna4_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(ssrc0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_sop1(Sop1Op::SAndSaveexecB32, sdst, s0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_barrier_signal(
    b: *mut spasm_builder,
    id: i8,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*b).inner
            .emit_rdna4_sop1(Sop1Op::SBarrierSignal, 0, Src::InlineInt(id))
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_add_co_u32(
    b: *mut spasm_builder,
    sdst: u8,
    ssrc0: spasm_rdna4_src,
    ssrc1: spasm_rdna4_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1)) = (decode_src(ssrc0), decode_src(ssrc1)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_sop2(Sop2Op::SAddCoU32, sdst, s0, s1)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_mul_i32(
    b: *mut spasm_builder,
    sdst: u8,
    ssrc0: spasm_rdna4_src,
    ssrc1: spasm_rdna4_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1)) = (decode_src(ssrc0), decode_src(ssrc1)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_sop2(Sop2Op::SMulI32, sdst, s0, s1)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_cmp_lt_u32(
    b: *mut spasm_builder,
    ssrc0: spasm_rdna4_src,
    ssrc1: spasm_rdna4_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1)) = (decode_src(ssrc0), decode_src(ssrc1)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_sopc(SopcOp::SCmpLtU32, s0, s1)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

// SMEM
unsafe fn emit_smem(
    b: *mut spasm_builder,
    op: SmemOp,
    sdst: u8,
    sbase: u8,
    offset: i32,
    scope: spasm_rdna4_scope,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(sc) = decode_scope(scope) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_smem(op, sdst, sbase, offset, sc)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_load_b32(
    b: *mut spasm_builder,
    sdst: u8,
    sbase: u8,
    offset: i32,
    scope: spasm_rdna4_scope,
) -> spasm_status {
    emit_smem(b, SmemOp::SLoadB32, sdst, sbase, offset, scope)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_load_b64(
    b: *mut spasm_builder,
    sdst: u8,
    sbase: u8,
    offset: i32,
    scope: spasm_rdna4_scope,
) -> spasm_status {
    emit_smem(b, SmemOp::SLoadB64, sdst, sbase, offset, scope)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_load_b128(
    b: *mut spasm_builder,
    sdst: u8,
    sbase: u8,
    offset: i32,
    scope: spasm_rdna4_scope,
) -> spasm_status {
    emit_smem(b, SmemOp::SLoadB128, sdst, sbase, offset, scope)
}

// VOP1 / VOP2 / VOPC / VOP3 / WMMA
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_mov_b32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna4_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(src0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_vop1(Vop1Op::VMovB32, vdst, s0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_mov_b32_imm(
    b: *mut spasm_builder,
    vdst: u8,
    imm: u32,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*b).inner
            .emit_rdna4_vop1(Vop1Op::VMovB32, vdst, Src::Literal(imm))
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

unsafe fn emit_vop2(
    b: *mut spasm_builder,
    op: Vop2Op,
    vdst: u8,
    src0: spasm_rdna4_src,
    vsrc1: u8,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(src0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_vop2(op, vdst, s0, vsrc1)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_add_f32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna4_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, Vop2Op::VAddF32, vdst, src0, vsrc1)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_mul_f32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna4_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, Vop2Op::VMulF32, vdst, src0, vsrc1)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_fmac_f32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna4_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, Vop2Op::VFmacF32, vdst, src0, vsrc1)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_lshlrev_b32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna4_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, Vop2Op::VLshlrevB32, vdst, src0, vsrc1)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_add_nc_u32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna4_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, Vop2Op::VAddNcU32, vdst, src0, vsrc1)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_cmp_lt_u32(
    b: *mut spasm_builder,
    src0: spasm_rdna4_src,
    vsrc1: u8,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(src0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_vopc(VopcOp::VCmpLtU32, s0, vsrc1)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_fma_f32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna4_src,
    src1: spasm_rdna4_src,
    src2: spasm_rdna4_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1), Ok(s2)) = (decode_src(src0), decode_src(src1), decode_src(src2)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_vop3(Vop3Op::VFmaF32, vdst, 0, s0, s1, Some(s2))
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_mad_u32_u24(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna4_src,
    src1: spasm_rdna4_src,
    src2: spasm_rdna4_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1), Ok(s2)) = (decode_src(src0), decode_src(src1), decode_src(src2)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_vop3(Vop3Op::VMadU32U24, vdst, 0, s0, s1, Some(s2))
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_wmma_f32_16x16x16_f16(
    b: *mut spasm_builder,
    vdst: u8,
    vsrc0: u8,
    vsrc1: u8,
    vsrc2: u8,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*b).inner
            .emit_rdna4_wmma(WmmaOp::F32_16x16x16F16, vdst, vsrc0, vsrc1, vsrc2)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_wmma_f32_16x16x16_bf16(
    b: *mut spasm_builder,
    vdst: u8,
    vsrc0: u8,
    vsrc1: u8,
    vsrc2: u8,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*b).inner
            .emit_rdna4_wmma(WmmaOp::F32_16x16x16Bf16, vdst, vsrc0, vsrc1, vsrc2)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

// VDS / VGLOBAL
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_ds_load_b32(
    b: *mut spasm_builder,
    vdst: u8,
    vaddr: u8,
    offset: u16,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*b).inner
            .emit_rdna4_vds(VdsOp::DsLoadB32, vdst, vaddr, 0, offset)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_ds_store_b32(
    b: *mut spasm_builder,
    vaddr: u8,
    vdata: u8,
    offset: u16,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*b).inner
            .emit_rdna4_vds(VdsOp::DsStoreB32, 0, vaddr, vdata, offset)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_global_load_b32(
    b: *mut spasm_builder,
    vdst: u8,
    vaddr: u8,
    saddr: u8,
    offset: i32,
    scope: spasm_rdna4_scope,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(sc) = decode_scope(scope) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_vglobal(VglobalOp::GlobalLoadB32, vdst, vaddr, 0, saddr, offset, sc)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_global_store_b32(
    b: *mut spasm_builder,
    vaddr: u8,
    vsrc: u8,
    saddr: u8,
    offset: i32,
    scope: spasm_rdna4_scope,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(sc) = decode_scope(scope) else {
            return SPASM_ERR_INVALID_ARG;
        };
        (*b).inner
            .emit_rdna4_vglobal(VglobalOp::GlobalStoreB32, 0, vaddr, vsrc, saddr, offset, sc)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}
