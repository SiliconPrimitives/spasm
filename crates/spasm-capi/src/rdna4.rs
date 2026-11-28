//! RDNA4 (GFX12) C ABI instruction emitters matching `<spasm/rdna4.h>`.

use crate::{
    ffi_guard, set_last_error, spasm_builder, spasm_status, SPASM_ERR_INVALID_ARG,
    SPASM_ERR_UNSUPPORTED, SPASM_OK,
};
use spasm_isa::Scope;

/// ABI-compatible wrapper for C `enum spasm_rdna4_scope` (32-bit unsigned).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_rdna4_scope(pub u32);

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_nop(
    builder: *mut spasm_builder,
    simm16: u16,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*builder).inner.emit_rdna4_s_nop(simm16) {
            Ok(()) => SPASM_OK,
            Err(e) => {
                set_last_error(e.to_string());
                SPASM_ERR_UNSUPPORTED
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_endpgm(builder: *mut spasm_builder) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*builder).inner.emit_rdna4_s_endpgm() {
            Ok(()) => SPASM_OK,
            Err(e) => {
                set_last_error(e.to_string());
                SPASM_ERR_UNSUPPORTED
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_wait_kmcnt(
    builder: *mut spasm_builder,
    cnt: u16,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*builder).inner.emit_rdna4_s_wait_kmcnt(cnt) {
            Ok(()) => SPASM_OK,
            Err(e) => {
                set_last_error(e.to_string());
                SPASM_ERR_UNSUPPORTED
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_wait_storecnt(
    builder: *mut spasm_builder,
    cnt: u16,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*builder).inner.emit_rdna4_s_wait_storecnt(cnt) {
            Ok(()) => SPASM_OK,
            Err(e) => {
                set_last_error(e.to_string());
                SPASM_ERR_UNSUPPORTED
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_s_load_b64(
    builder: *mut spasm_builder,
    sdst: u8,
    sbase: u8,
    offset: i32,
    scope: spasm_rdna4_scope,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(scope) = Scope::from_u8(scope.0 as u8).filter(|_| scope.0 <= 3) else {
            set_last_error(format!("invalid rdna4 scope {}", scope.0));
            return SPASM_ERR_INVALID_ARG;
        };
        match (*builder)
            .inner
            .emit_rdna4_s_load_b64(sdst, sbase, offset, scope)
        {
            Ok(()) => SPASM_OK,
            Err(e) => {
                set_last_error(e.to_string());
                SPASM_ERR_INVALID_ARG
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_v_mov_b32_imm(
    builder: *mut spasm_builder,
    vdst: u8,
    imm: u32,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*builder).inner.emit_rdna4_v_mov_b32_imm(vdst, imm) {
            Ok(()) => SPASM_OK,
            Err(e) => {
                set_last_error(e.to_string());
                SPASM_ERR_UNSUPPORTED
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_rdna4_global_store_b32(
    builder: *mut spasm_builder,
    vaddr: u8,
    vsrc: u8,
    saddr: u8,
    offset: i32,
    scope: spasm_rdna4_scope,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(scope) = Scope::from_u8(scope.0 as u8).filter(|_| scope.0 <= 3) else {
            set_last_error(format!("invalid rdna4 scope {}", scope.0));
            return SPASM_ERR_INVALID_ARG;
        };
        match (*builder)
            .inner
            .emit_rdna4_global_store_b32(vaddr, vsrc, saddr, offset, scope)
        {
            Ok(()) => SPASM_OK,
            Err(e) => {
                set_last_error(e.to_string());
                SPASM_ERR_INVALID_ARG
            }
        }
    })
}
