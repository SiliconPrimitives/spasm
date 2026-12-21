//! RDNA 3.5 (GFX11.5) C ABI instruction emitters matching `<spasm/rdna35.h>`.

use crate::{
    ffi_guard, set_last_error, spasm_builder, spasm_status, SPASM_ERR_INVALID_ARG,
    SPASM_ERR_UNSUPPORTED, SPASM_OK,
};
use spasm_isa::rdna35::encode_full::{
    self, encode_waitcnt, DppExt, Vop3Mods, Vop3pMods, FLAT_SEG_GLOBAL,
};
use spasm_isa::rdna4::operand::SGPR_NULL;
use spasm_isa::Src;

/// Tagged 64-bit RDNA 3.5 source operand matching `typedef uint64_t spasm_rdna35_src`.
pub type spasm_rdna35_src = u64;

const CACHE_GLC: u32 = 1 << 0;
const CACHE_SLC: u32 = 1 << 1;
const CACHE_DLC: u32 = 1 << 2;

fn decode_src(raw: spasm_rdna35_src) -> Result<Src, spasm_status> {
    let tag = (raw >> 32) as u32;
    let val = raw as u32;
    match tag {
        0 => Ok(Src::Scalar(val as u8)),
        1 => Ok(Src::Vgpr(val as u8)),
        2 => Ok(Src::InlineInt(val as u8 as i8)),
        3 => Ok(Src::Literal(val)),
        _ => {
            set_last_error(format!("invalid spasm_rdna35_src tag {tag}"));
            Err(SPASM_ERR_INVALID_ARG)
        }
    }
}

fn map_isa_err(e: spasm_isa::IsaError) -> spasm_status {
    set_last_error(e.to_string());
    match e {
        spasm_isa::IsaError::UnsupportedArch(_) => SPASM_ERR_UNSUPPORTED,
        _ => SPASM_ERR_INVALID_ARG,
    }
}

unsafe fn emit_sopp(b: *mut spasm_builder, op: u16, imm: u16) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let enc = encode_full::enc_sopp(op, imm);
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), 0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

unsafe fn emit_branch(b: *mut spasm_builder, op: u8, label: u32) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*b).inner
            .emit_rdna35_branch_raw(false, op, 0, label)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

// SOPP / SOPK
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_nop(b: *mut spasm_builder, simm16: u16) -> spasm_status {
    emit_sopp(b, 0x00, simm16)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_endpgm(b: *mut spasm_builder) -> spasm_status {
    emit_sopp(b, 0x30, 0)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_waitcnt_vmcnt(
    b: *mut spasm_builder,
    cnt: u8,
) -> spasm_status {
    emit_sopp(b, 0x09, encode_waitcnt(Some(cnt), None, None))
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_waitcnt_lgkmcnt(
    b: *mut spasm_builder,
    cnt: u8,
) -> spasm_status {
    emit_sopp(b, 0x09, encode_waitcnt(None, Some(cnt), None))
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_waitcnt_expcnt(
    b: *mut spasm_builder,
    cnt: u8,
) -> spasm_status {
    emit_sopp(b, 0x09, encode_waitcnt(None, None, Some(cnt)))
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_waitcnt_vscnt(
    b: *mut spasm_builder,
    cnt: u16,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let enc = encode_full::enc_sopk(0x18, SGPR_NULL, cnt, None);
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), 0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_barrier(b: *mut spasm_builder) -> spasm_status {
    emit_sopp(b, 0x3D, 0)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_branch(b: *mut spasm_builder, label: u32) -> spasm_status {
    emit_branch(b, 0x20, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_cbranch_scc0(
    b: *mut spasm_builder,
    label: u32,
) -> spasm_status {
    emit_branch(b, 0x21, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_cbranch_scc1(
    b: *mut spasm_builder,
    label: u32,
) -> spasm_status {
    emit_branch(b, 0x22, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_cbranch_vccz(
    b: *mut spasm_builder,
    label: u32,
) -> spasm_status {
    emit_branch(b, 0x23, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_cbranch_vccnz(
    b: *mut spasm_builder,
    label: u32,
) -> spasm_status {
    emit_branch(b, 0x24, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_cbranch_execz(
    b: *mut spasm_builder,
    label: u32,
) -> spasm_status {
    emit_branch(b, 0x25, label)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_cbranch_execnz(
    b: *mut spasm_builder,
    label: u32,
) -> spasm_status {
    emit_branch(b, 0x26, label)
}

// SOP1 / SOP2 / SOPC
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_mov_b32(
    b: *mut spasm_builder,
    sdst: u8,
    ssrc0: spasm_rdna35_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(ssrc0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let enc = match encode_full::enc_sop1(0x00, sdst, s0) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), 0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_and_saveexec_b32(
    b: *mut spasm_builder,
    sdst: u8,
    ssrc0: spasm_rdna35_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(ssrc0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let enc = match encode_full::enc_sop1(0x20, sdst, s0) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), 0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_add_u32(
    b: *mut spasm_builder,
    sdst: u8,
    ssrc0: spasm_rdna35_src,
    ssrc1: spasm_rdna35_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1)) = (decode_src(ssrc0), decode_src(ssrc1)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let enc = match encode_full::enc_sop2(0x00, sdst, s0, s1, None) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), 0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_mul_i32(
    b: *mut spasm_builder,
    sdst: u8,
    ssrc0: spasm_rdna35_src,
    ssrc1: spasm_rdna35_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1)) = (decode_src(ssrc0), decode_src(ssrc1)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let enc = match encode_full::enc_sop2(0x2C, sdst, s0, s1, None) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), 0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_cmp_lt_u32(
    b: *mut spasm_builder,
    ssrc0: spasm_rdna35_src,
    ssrc1: spasm_rdna35_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1)) = (decode_src(ssrc0), decode_src(ssrc1)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let enc = match encode_full::enc_sopc(0x0A, s0, s1) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), 0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

// SMEM
unsafe fn emit_smem(
    b: *mut spasm_builder,
    op: u16,
    sdst: u8,
    sbase: u8,
    offset: i32,
    cache_flags: u32,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let glc = (cache_flags & CACHE_GLC) != 0;
        let dlc = (cache_flags & CACHE_DLC) != 0;
        let enc = match encode_full::enc_smem(op, sdst, sbase, SGPR_NULL, offset, glc, dlc) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), 0)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_load_b32(
    b: *mut spasm_builder,
    sdst: u8,
    sbase: u8,
    offset: i32,
    cache_flags: u32,
) -> spasm_status {
    emit_smem(b, 0x00, sdst, sbase, offset, cache_flags)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_load_b64(
    b: *mut spasm_builder,
    sdst: u8,
    sbase: u8,
    offset: i32,
    cache_flags: u32,
) -> spasm_status {
    emit_smem(b, 0x01, sdst, sbase, offset, cache_flags)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_s_load_b128(
    b: *mut spasm_builder,
    sdst: u8,
    sbase: u8,
    offset: i32,
    cache_flags: u32,
) -> spasm_status {
    emit_smem(b, 0x02, sdst, sbase, offset, cache_flags)
}

// VOP1 / VOP2 / VOPC / VOP3 / WMMA
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_mov_b32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna35_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(src0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let vgprs = (vdst as u16 + 1).max(s0.vgpr_index().map_or(0, |v| v as u16 + 1));
        let enc = match encode_full::enc_vop1(0x01, vdst, s0, DppExt::None) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_mov_b32_imm(
    b: *mut spasm_builder,
    vdst: u8,
    imm: u32,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let enc = match encode_full::enc_vop1(0x01, vdst, Src::Literal(imm), DppExt::None) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vdst as u16 + 1)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

unsafe fn emit_vop2(
    b: *mut spasm_builder,
    op: u16,
    vdst: u8,
    src0: spasm_rdna35_src,
    vsrc1: u8,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(src0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let vgprs = (vdst as u16 + 1)
            .max(vsrc1 as u16 + 1)
            .max(s0.vgpr_index().map_or(0, |v| v as u16 + 1));
        let enc = match encode_full::enc_vop2(op, vdst, s0, vsrc1, None, DppExt::None) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_add_f32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna35_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, 0x03, vdst, src0, vsrc1)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_mul_f32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna35_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, 0x08, vdst, src0, vsrc1)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_fmac_f32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna35_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, 0x2B, vdst, src0, vsrc1)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_lshlrev_b32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna35_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, 0x18, vdst, src0, vsrc1)
}
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_add_nc_u32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna35_src,
    vsrc1: u8,
) -> spasm_status {
    emit_vop2(b, 0x25, vdst, src0, vsrc1)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_cmp_lt_u32(
    b: *mut spasm_builder,
    src0: spasm_rdna35_src,
    vsrc1: u8,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Ok(s0) = decode_src(src0) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let vgprs = (vsrc1 as u16 + 1).max(s0.vgpr_index().map_or(0, |v| v as u16 + 1));
        let enc = match encode_full::enc_vopc(0x49, s0, vsrc1, DppExt::None) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

unsafe fn emit_vop3_3src(
    b: *mut spasm_builder,
    op: u16,
    vdst: u8,
    src0: spasm_rdna35_src,
    src1: spasm_rdna35_src,
    src2: spasm_rdna35_src,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let (Ok(s0), Ok(s1), Ok(s2)) = (decode_src(src0), decode_src(src1), decode_src(src2)) else {
            return SPASM_ERR_INVALID_ARG;
        };
        let vgprs = (vdst as u16 + 1)
            .max(s0.vgpr_index().map_or(0, |v| v as u16 + 1))
            .max(s1.vgpr_index().map_or(0, |v| v as u16 + 1))
            .max(s2.vgpr_index().map_or(0, |v| v as u16 + 1));
        let enc = match encode_full::enc_vop3(
            op,
            vdst,
            s0,
            s1,
            Some(s2),
            Vop3Mods::default(),
            DppExt::None,
        ) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_fma_f32(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna35_src,
    src1: spasm_rdna35_src,
    src2: spasm_rdna35_src,
) -> spasm_status {
    emit_vop3_3src(b, 0x213, vdst, src0, src1, src2)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_mad_u32_u24(
    b: *mut spasm_builder,
    vdst: u8,
    src0: spasm_rdna35_src,
    src1: spasm_rdna35_src,
    src2: spasm_rdna35_src,
) -> spasm_status {
    emit_vop3_3src(b, 0x20B, vdst, src0, src1, src2)
}

unsafe fn emit_wmma(
    b: *mut spasm_builder,
    op: u16,
    vdst: u8,
    vsrc0: u8,
    vsrc1: u8,
    vsrc2: u8,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        // On RDNA 3.5 Wave32, FP16/BF16 WMMA uses 8 VGPRs for A, B, C, and D.
        let vgprs = (vdst as u16 + 8)
            .max(vsrc0 as u16 + 8)
            .max(vsrc1 as u16 + 8)
            .max(vsrc2 as u16 + 8);
        let mods = Vop3pMods {
            opsel_hi: 0b111,
            ..Default::default()
        };
        let enc = match encode_full::enc_vop3p(
            op,
            vdst,
            Src::Vgpr(vsrc0),
            Src::Vgpr(vsrc1),
            Some(Src::Vgpr(vsrc2)),
            mods,
            DppExt::None,
        ) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_wmma_f32_16x16x16_f16(
    b: *mut spasm_builder,
    vdst: u8,
    vsrc0: u8,
    vsrc1: u8,
    vsrc2: u8,
) -> spasm_status {
    emit_wmma(b, 0x40, vdst, vsrc0, vsrc1, vsrc2)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_v_wmma_f32_16x16x16_bf16(
    b: *mut spasm_builder,
    vdst: u8,
    vsrc0: u8,
    vsrc1: u8,
    vsrc2: u8,
) -> spasm_status {
    emit_wmma(b, 0x41, vdst, vsrc0, vsrc1, vsrc2)
}

// DS / FLAT_GLOBAL
#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_ds_load_b32(
    b: *mut spasm_builder,
    vdst: u8,
    vaddr: u8,
    offset: u16,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let enc = encode_full::enc_ds(
            0x36,
            vdst,
            vaddr,
            0,
            0,
            (offset & 0xFF) as u8,
            (offset >> 8) as u8,
            false,
        );
        let vgprs = (vdst as u16 + 1).max(vaddr as u16 + 1);
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_ds_store_b32(
    b: *mut spasm_builder,
    vaddr: u8,
    vdata: u8,
    offset: u16,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let enc = encode_full::enc_ds(
            0x0D,
            0,
            vaddr,
            vdata,
            0,
            (offset & 0xFF) as u8,
            (offset >> 8) as u8,
            false,
        );
        let vgprs = (vaddr as u16 + 1).max(vdata as u16 + 1);
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_global_load_b32(
    b: *mut spasm_builder,
    vdst: u8,
    vaddr: u8,
    saddr: u8,
    offset: i32,
    cache_flags: u32,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let glc = (cache_flags & CACHE_GLC) != 0;
        let slc = (cache_flags & CACHE_SLC) != 0;
        let dlc = (cache_flags & CACHE_DLC) != 0;
        let enc = match encode_full::enc_flat_seg(
            FLAT_SEG_GLOBAL,
            0x14,
            vdst,
            vaddr,
            0,
            saddr,
            offset,
            glc,
            slc,
            dlc,
            false,
        ) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        let addr_regs = if saddr == SGPR_NULL { 2u16 } else { 1u16 };
        let vgprs = (vdst as u16 + 1).max(vaddr as u16 + addr_regs);
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna35_global_store_b32(
    b: *mut spasm_builder,
    vaddr: u8,
    vsrc: u8,
    saddr: u8,
    offset: i32,
    cache_flags: u32,
) -> spasm_status {
    ffi_guard(|| {
        if b.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let glc = (cache_flags & CACHE_GLC) != 0;
        let slc = (cache_flags & CACHE_SLC) != 0;
        let dlc = (cache_flags & CACHE_DLC) != 0;
        let enc = match encode_full::enc_flat_seg(
            FLAT_SEG_GLOBAL,
            0x1A,
            0,
            vaddr,
            vsrc,
            saddr,
            offset,
            glc,
            slc,
            dlc,
            false,
        ) {
            Ok(e) => e,
            Err(e) => return map_isa_err(e),
        };
        let addr_regs = if saddr == SGPR_NULL { 2u16 } else { 1u16 };
        let vgprs = (vsrc as u16 + 1).max(vaddr as u16 + addr_regs);
        (*b).inner
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_or_else(map_isa_err, |_| SPASM_OK)
    })
}
