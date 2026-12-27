//! Slim, zero-exposed-struct, multi-vendor C ABI for `spasm`.

#![allow(non_camel_case_types)]

use spasm_isa::{
    assemble_with_options, build_effective_defines, disassemble_bytecode, preprocess_with_options,
    Arch, Pack,
};
use spasm_runtime::{
    CmdBuf, Context, Device, Event, GpuBuffer, Kernel, MemKind, Queue, QueueKind, RuntimeError,
};
use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::Arc;

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_status(pub i32);

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_mem_kind(pub u32);

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_queue_kind(pub u32);

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_prop(pub u32);

pub const SPASM_OK: spasm_status = spasm_status(0);
pub const SPASM_ERR_INVALID_ARG: spasm_status = spasm_status(-1);
pub const SPASM_ERR_NO_DEVICE: spasm_status = spasm_status(-2);
pub const SPASM_ERR_OS: spasm_status = spasm_status(-3);
pub const SPASM_ERR_TIMEOUT: spasm_status = spasm_status(-4);
pub const SPASM_ERR_OUT_OF_MEMORY: spasm_status = spasm_status(-5);
pub const SPASM_ERR_UNSUPPORTED: spasm_status = spasm_status(-6);
pub const SPASM_ERR_INTERNAL: spasm_status = spasm_status(-7);

pub const SPASM_DISPATCH_NO_BARRIER: u32 = 1;
pub const SPASM_DISPATCH_DEFER_DOORBELL: u32 = 2;

// Device property constants
const PROP_VENDOR: u32 = 0x0001;
const PROP_FAMILY: u32 = 0x0002;
const PROP_UARCH: u32 = 0x0003;
const PROP_MODEL: u32 = 0x0004;
const PROP_NAME: u32 = 0x0005;
const PROP_PCI_BUS_ID: u32 = 0x0006;
const PROP_TARGET_CHAIN: u32 = 0x0007;

const PROP_COMPUTE_UNITS: u32 = 0x0101;
const PROP_VRAM_BYTES: u32 = 0x0102;
const PROP_AVAIL_VRAM_BYTES: u32 = 0x0103;
const PROP_SHARED_MEM_BYTES: u32 = 0x0104;
const PROP_L2_BYTES: u32 = 0x0105;
const PROP_SUBGROUP_MIN: u32 = 0x0106;
const PROP_SUBGROUP_MAX: u32 = 0x0107;
const PROP_IS_UNIFIED_MEM: u32 = 0x0108;
const PROP_HAS_DISPLAY: u32 = 0x0109;
const PROP_DRM_RENDER_MINOR: u32 = 0x010A;

pub type spasm_alloc_fn = Option<unsafe extern "C" fn(usize, usize, *mut c_void) -> *mut c_void>;
pub type spasm_realloc_fn =
    Option<unsafe extern "C" fn(*mut c_void, usize, usize, usize, *mut c_void) -> *mut c_void>;
pub type spasm_free_fn = Option<unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void)>;

#[derive(Clone, Copy)]
struct HostAllocator {
    alloc_fn: spasm_alloc_fn,
    _realloc_fn: spasm_realloc_fn,
    free_fn: spasm_free_fn,
    user_data: *mut c_void,
}

unsafe impl Send for HostAllocator {}
unsafe impl Sync for HostAllocator {}

impl HostAllocator {
    unsafe fn alloc_val<T>(&self, val: T) -> Result<*mut T, spasm_status> {
        let layout = Layout::new::<T>();
        let raw = if let Some(f) = self.alloc_fn {
            f(layout.size(), layout.align(), self.user_data)
        } else {
            alloc(layout) as *mut c_void
        };
        if raw.is_null() {
            return Err(SPASM_ERR_OUT_OF_MEMORY);
        }
        let ptr = raw as *mut T;
        ptr.write(val);
        Ok(ptr)
    }

    unsafe fn free_val<T>(&self, ptr: *mut T) {
        if ptr.is_null() {
            return;
        }
        let layout = Layout::new::<T>();
        ptr::drop_in_place(ptr);
        if let Some(f) = self.free_fn {
            f(
                ptr as *mut c_void,
                layout.size(),
                layout.align(),
                self.user_data,
            );
        } else {
            dealloc(ptr as *mut u8, layout);
        }
    }

    unsafe fn alloc_bytes(&self, bytes: &[u8]) -> Result<(*mut u8, usize), spasm_status> {
        let len = bytes.len();
        if len == 0 {
            return Ok((ptr::null_mut(), 0));
        }
        let layout = Layout::from_size_align(len, 1).map_err(|_| SPASM_ERR_OUT_OF_MEMORY)?;
        let raw = if let Some(f) = self.alloc_fn {
            f(layout.size(), layout.align(), self.user_data)
        } else {
            alloc(layout) as *mut c_void
        };
        if raw.is_null() {
            return Err(SPASM_ERR_OUT_OF_MEMORY);
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), raw as *mut u8, len);
        Ok((raw as *mut u8, len))
    }

    unsafe fn free_bytes(&self, ptr: *mut u8, len: usize) {
        if ptr.is_null() || len == 0 {
            return;
        }
        if let Some(f) = self.free_fn {
            f(ptr as *mut c_void, len, 1, self.user_data);
        } else if let Ok(layout) = Layout::from_size_align(len, 1) {
            dealloc(ptr, layout);
        }
    }

    unsafe fn alloc_text(&self, s: &str) -> Result<*mut spasm_text, spasm_status> {
        let mut bytes = Vec::with_capacity(s.len() + 1);
        bytes.extend_from_slice(s.as_bytes());
        bytes.push(0);
        let (data, len_with_nul) = self.alloc_bytes(&bytes)?;
        match self.alloc_val(spasm_text {
            data,
            len_with_nul,
            alloc: *self,
        }) {
            Ok(p) => Ok(p),
            Err(code) => {
                self.free_bytes(data, len_with_nul);
                Err(code)
            }
        }
    }
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    let cs = CString::new(s).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cs;
    });
}

fn map_runtime_err(err: RuntimeError) -> spasm_status {
    set_last_error(err.to_string());
    match err {
        RuntimeError::InvalidArg(_) => SPASM_ERR_INVALID_ARG,
        RuntimeError::NoDevice => SPASM_ERR_NO_DEVICE,
        RuntimeError::Os(_, _) | RuntimeError::Io(_) => SPASM_ERR_OS,
        RuntimeError::Timeout(_) => SPASM_ERR_TIMEOUT,
        RuntimeError::OutOfMemory(_) => SPASM_ERR_OUT_OF_MEMORY,
        RuntimeError::Unsupported(_) | RuntimeError::Isa(_) => SPASM_ERR_UNSUPPORTED,
    }
}

fn ffi_guard<F: FnOnce() -> spasm_status>(f: F) -> spasm_status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => {
            set_last_error("internal panic caught at FFI boundary");
            SPASM_ERR_INTERNAL
        }
    }
}

unsafe fn parse_opt_cstr<'a>(p: *const c_char, name: &str) -> Result<Option<&'a str>, spasm_status> {
    if p.is_null() {
        return Ok(None);
    }
    match CStr::from_ptr(p).to_str() {
        Ok(s) if !s.is_empty() => Ok(Some(s)),
        Ok(_) => Ok(None),
        Err(_) => {
            set_last_error(format!("{name} is not valid UTF-8"));
            Err(SPASM_ERR_INVALID_ARG)
        }
    }
}

unsafe fn parse_src_slice<'a>(src: *const c_char, len: usize) -> Result<&'a str, spasm_status> {
    if src.is_null() {
        set_last_error("source pointer is NULL");
        return Err(SPASM_ERR_INVALID_ARG);
    }
    let bytes = if len == 0 {
        CStr::from_ptr(src).to_bytes()
    } else {
        std::slice::from_raw_parts(src as *const u8, len)
    };
    std::str::from_utf8(bytes).map_err(|_| {
        set_last_error("source is not valid UTF-8");
        SPASM_ERR_INVALID_ARG
    })
}

unsafe fn parse_opt_target(target: *const c_char) -> Result<Option<Arch>, spasm_status> {
    let Some(t) = parse_opt_cstr(target, "target")? else {
        return Ok(None);
    };
    match Arch::from_name(t) {
        Some(a) => Ok(Some(a)),
        None => {
            set_last_error(format!("unsupported target '{t}'"));
            Err(SPASM_ERR_UNSUPPORTED)
        }
    }
}

// =========================================================================
// Opaque C handles
// =========================================================================

pub struct spasm_ctx {
    inner: Arc<Context>,
    alloc: HostAllocator,
}

pub struct spasm_device {
    inner: Arc<Device>,
    alloc: HostAllocator,
}

pub struct spasm_queue {
    inner: Queue,
    alloc: HostAllocator,
}

pub struct spasm_cmdbuf {
    inner: CmdBuf,
    alloc: HostAllocator,
}

pub struct spasm_event {
    inner: Event,
    alloc: HostAllocator,
}

pub struct spasm_buffer {
    inner: GpuBuffer,
    alloc: HostAllocator,
}

pub struct spasm_pack {
    inner: Pack,
    alloc: HostAllocator,
}

pub struct spasm_bytecode {
    data: *mut u8,
    size: usize,
    alloc: HostAllocator,
}

impl Drop for spasm_bytecode {
    fn drop(&mut self) {
        unsafe {
            self.alloc.free_bytes(self.data, self.size);
        }
    }
}

pub struct spasm_kernel {
    inner: Kernel,
    alloc: HostAllocator,
}

pub struct spasm_text {
    data: *mut u8,
    len_with_nul: usize,
    alloc: HostAllocator,
}

impl Drop for spasm_text {
    fn drop(&mut self) {
        unsafe {
            self.alloc.free_bytes(self.data, self.len_with_nul);
        }
    }
}

// =========================================================================
// Diagnostics
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn spasm_version(major: *mut u32, minor: *mut u32, patch: *mut u32) {
    if !major.is_null() {
        *major = 0;
    }
    if !minor.is_null() {
        *minor = 2;
    }
    if !patch.is_null() {
        *patch = 0;
    }
}

#[no_mangle]
pub extern "C" fn spasm_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

// =========================================================================
// Context & Device Discovery
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_create(out: *mut *mut spasm_ctx) -> spasm_status {
    spasm_ctx_create_with_allocator(None, None, None, ptr::null_mut(), out)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_create_with_allocator(
    alloc_fn: spasm_alloc_fn,
    realloc_fn: spasm_realloc_fn,
    free_fn: spasm_free_fn,
    user_data: *mut c_void,
    out: *mut *mut spasm_ctx,
) -> spasm_status {
    ffi_guard(|| {
        if out.is_null() {
            set_last_error("out pointer is NULL");
            return SPASM_ERR_INVALID_ARG;
        }
        if alloc_fn.is_some() != free_fn.is_some() {
            set_last_error("alloc_fn and free_fn must either both be set or both be NULL");
            return SPASM_ERR_INVALID_ARG;
        }
        let host_alloc = HostAllocator {
            alloc_fn,
            _realloc_fn: realloc_fn,
            free_fn,
            user_data,
        };
        let ctx = match Context::new() {
            Ok(c) => c,
            Err(e) => return map_runtime_err(e),
        };
        match host_alloc.alloc_val(spasm_ctx {
            inner: ctx,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_destroy(ctx: *mut spasm_ctx) {
    if ctx.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*ctx).alloc;
        host_alloc.free_val(ctx);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_count(ctx: *const spasm_ctx) -> u32 {
    if ctx.is_null() {
        return 0;
    }
    (*ctx).inner.gpus().len() as u32
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_get_u64(
    ctx: *const spasm_ctx,
    idx: u32,
    prop: spasm_prop,
    out: *mut u64,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let gpus = (*ctx).inner.gpus();
        let Some(info) = gpus.get(idx as usize) else {
            set_last_error("device index out of range");
            return SPASM_ERR_NO_DEVICE;
        };
        let val = match prop.0 {
            PROP_COMPUTE_UNITS => info.cu_count as u64,
            PROP_VRAM_BYTES => info.vram_bytes,
            PROP_AVAIL_VRAM_BYTES => match (*ctx).inner.available_vram_bytes(idx as usize) {
                Ok(v) => v,
                Err(e) => return map_runtime_err(e),
            },
            PROP_SHARED_MEM_BYTES => (info.lds_size_in_kb as u64) * 1024,
            PROP_L2_BYTES => info.l2_bytes,
            PROP_SUBGROUP_MIN => if info.is_cpu() {
                info.wave_front_size.max(4) as u64
            } else {
                info.wave_front_size.max(32) as u64
            },
            PROP_SUBGROUP_MAX => match info.arch() {
                Some(a) if a.is_rdna35() || a.is_rdna4() => 64,
                Some(a) if a.is_cpu() => info.wave_front_size.max(4) as u64,
                _ => info.wave_front_size.max(32) as u64,
            },
            PROP_IS_UNIFIED_MEM => if info.is_apu { 1 } else { 0 },
            PROP_HAS_DISPLAY => if info.has_display { 1 } else { 0 },
            PROP_DRM_RENDER_MINOR => {
                if info.is_cpu() {
                    set_last_error("DRM render minor is not applicable to CPU devices");
                    return SPASM_ERR_UNSUPPORTED;
                }
                info.drm_render_minor as u64
            }
            _ => {
                set_last_error(format!("unsupported u64 property 0x{:04x}", prop.0));
                return SPASM_ERR_UNSUPPORTED;
            }
        };
        *out = val;
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_get_str(
    ctx: *const spasm_ctx,
    idx: u32,
    prop: spasm_prop,
    buf: *mut c_char,
    cap: usize,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || buf.is_null() || cap == 0 {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let gpus = (*ctx).inner.gpus();
        let Some(info) = gpus.get(idx as usize) else {
            set_last_error("device index out of range");
            return SPASM_ERR_NO_DEVICE;
        };
        let arch = info.arch();
        let val: String = match prop.0 {
            PROP_VENDOR => arch.map_or("amd", Arch::vendor).to_string(),
            PROP_FAMILY => match arch {
                Some(a) => a.family().to_string(),
                None => {
                    set_last_error("unknown device family");
                    return SPASM_ERR_UNSUPPORTED;
                }
            },
            PROP_UARCH => match arch {
                Some(a) => a.uarch().to_string(),
                None => {
                    set_last_error("unknown device uarch");
                    return SPASM_ERR_UNSUPPORTED;
                }
            },
            PROP_MODEL => match arch {
                Some(a) => a.model().to_string(),
                None => format!("gfx{}", info.gfx_target_version),
            },
            PROP_NAME => info.name.clone(),
            PROP_PCI_BUS_ID => info.pci_bus_id(),
            PROP_TARGET_CHAIN => match arch {
                Some(a) => a.target_chain_str(),
                None => {
                    set_last_error("unknown device target chain");
                    return SPASM_ERR_UNSUPPORTED;
                }
            },
            _ => {
                set_last_error(format!("unsupported string property 0x{:04x}", prop.0));
                return SPASM_ERR_UNSUPPORTED;
            }
        };
        let bytes = val.as_bytes();
        let n = bytes.len().min(cap - 1);
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
        *(buf as *mut u8).add(n) = 0;
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_device_open(
    ctx: *mut spasm_ctx,
    idx: u32,
    out: *mut *mut spasm_device,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let dev = match (*ctx).inner.open_device(idx as usize) {
            Ok(d) => d,
            Err(e) => return map_runtime_err(e),
        };
        let host_alloc = (*ctx).alloc;
        match host_alloc.alloc_val(spasm_device {
            inner: dev,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_device_close(dev: *mut spasm_device) {
    if dev.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*dev).alloc;
        host_alloc.free_val(dev);
    }));
}

// =========================================================================
// Buffers
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_alloc(
    dev: *mut spasm_device,
    size: usize,
    kind: spasm_mem_kind,
    out: *mut *mut spasm_buffer,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(mem_kind) = MemKind::from_u32(kind.0) else {
            set_last_error("invalid memory kind");
            return SPASM_ERR_INVALID_ARG;
        };
        let buf = match (*dev).inner.alloc_buffer_ex(size, mem_kind) {
            Ok(b) => b,
            Err(e) => return map_runtime_err(e),
        };
        let host_alloc = (*dev).alloc;
        match host_alloc.alloc_val(spasm_buffer {
            inner: buf,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_free(buf: *mut spasm_buffer) {
    if buf.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*buf).alloc;
        host_alloc.free_val(buf);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_host_ptr(buf: *mut spasm_buffer) -> *mut c_void {
    if buf.is_null() {
        return ptr::null_mut();
    }
    (*buf).inner.host_ptr() as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_gpu_va(buf: *const spasm_buffer) -> u64 {
    if buf.is_null() {
        return 0;
    }
    (*buf).inner.gpu_va()
}

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_size(buf: *const spasm_buffer) -> usize {
    if buf.is_null() {
        return 0;
    }
    (*buf).inner.size()
}

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_upload(
    buf: *mut spasm_buffer,
    offset: usize,
    src: *const c_void,
    size: usize,
) -> spasm_status {
    ffi_guard(|| {
        if buf.is_null() || (size > 0 && src.is_null()) {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let slice = if size == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(src as *const u8, size)
        };
        match (*buf).inner.upload(offset, slice) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_download(
    buf: *mut spasm_buffer,
    offset: usize,
    dst: *mut c_void,
    size: usize,
) -> spasm_status {
    ffi_guard(|| {
        if buf.is_null() || (size > 0 && dst.is_null()) {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let slice = if size == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(dst as *mut u8, size)
        };
        match (*buf).inner.download(offset, slice) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_memset(
    buf: *mut spasm_buffer,
    offset: usize,
    value: u8,
    size: usize,
) -> spasm_status {
    ffi_guard(|| {
        if buf.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*buf).inner.memset(offset, value, size) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

// =========================================================================
// Events
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn spasm_event_create(
    dev: *mut spasm_device,
    out: *mut *mut spasm_event,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let ev = match (*dev).inner.create_event() {
            Ok(e) => e,
            Err(e) => return map_runtime_err(e),
        };
        let host_alloc = (*dev).alloc;
        match host_alloc.alloc_val(spasm_event {
            inner: ev,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_event_destroy(event: *mut spasm_event) {
    if event.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*event).alloc;
        host_alloc.free_val(event);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_event_sync(
    event: *mut spasm_event,
    timeout_ms: u32,
) -> spasm_status {
    ffi_guard(|| {
        if event.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*event).inner.sync(timeout_ms) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_event_query(
    event: *const spasm_event,
    out_complete: *mut u32,
) -> spasm_status {
    ffi_guard(|| {
        if event.is_null() || out_complete.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        *out_complete = if (*event).inner.is_complete() { 1 } else { 0 };
        SPASM_OK
    })
}

// =========================================================================
// Queues, Dispatch, Copy & Command-Buffer Replay
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_create(
    dev: *mut spasm_device,
    kind: spasm_queue_kind,
    out: *mut *mut spasm_queue,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(qkind) = QueueKind::from_u32(kind.0) else {
            set_last_error("invalid queue kind");
            return SPASM_ERR_INVALID_ARG;
        };
        let queue = match (*dev).inner.create_queue_kind(qkind) {
            Ok(q) => q,
            Err(e) => return map_runtime_err(e),
        };
        let host_alloc = (*dev).alloc;
        match host_alloc.alloc_val(spasm_queue {
            inner: queue,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_destroy(q: *mut spasm_queue) {
    if q.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*q).alloc;
        host_alloc.free_val(q);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_dispatch(
    q: *mut spasm_queue,
    kernel: *mut spasm_kernel,
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    wg_x: u16,
    wg_y: u16,
    wg_z: u16,
    shared_mem_bytes: u32,
    kernarg: *const c_void,
    kernarg_size: usize,
    flags: u32,
) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() || kernel.is_null() || (kernarg_size > 0 && kernarg.is_null()) {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let ka = if kernarg_size > 0 {
            Some(std::slice::from_raw_parts(
                kernarg as *const u8,
                kernarg_size,
            ))
        } else {
            None
        };
        let barrier = (flags & SPASM_DISPATCH_NO_BARRIER) == 0;
        let defer = (flags & SPASM_DISPATCH_DEFER_DOORBELL) != 0;
        match (*q).inner.dispatch_async_ex(
            &(*kernel).inner,
            [groups_x, groups_y, groups_z],
            [wg_x, wg_y, wg_z],
            shared_mem_bytes,
            ka,
            barrier,
            defer,
        ) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_copy(
    q: *mut spasm_queue,
    dst_va: u64,
    src_va: u64,
    size: usize,
) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*q).inner.copy(dst_va, src_va, size) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_record_event(
    q: *mut spasm_queue,
    event: *mut spasm_event,
) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() || event.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*q).inner.record_event(&(*event).inner) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_wait_event(
    q: *mut spasm_queue,
    event: *mut spasm_event,
) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() || event.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*q).inner.wait_event(&(*event).inner) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_flush(q: *mut spasm_queue) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        (*q).inner.flush();
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_sync(q: *mut spasm_queue, timeout_ms: u32) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*q).inner.sync(timeout_ms) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_capture_begin(q: *mut spasm_queue) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*q).inner.capture_begin() {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_capture_end(
    q: *mut spasm_queue,
    out: *mut *mut spasm_cmdbuf,
) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*q).inner.capture_end() {
            Ok(Some(cb)) => {
                if out.is_null() {
                    drop(cb);
                    return SPASM_OK;
                }
                let host_alloc = (*q).alloc;
                match host_alloc.alloc_val(spasm_cmdbuf {
                    inner: cb,
                    alloc: host_alloc,
                }) {
                    Ok(ptr) => {
                        *out = ptr;
                        SPASM_OK
                    }
                    Err(code) => code,
                }
            }
            Ok(None) => {
                if !out.is_null() {
                    *out = ptr::null_mut();
                }
                SPASM_OK
            }
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_replay(
    q: *mut spasm_queue,
    cmdbuf: *const spasm_cmdbuf,
) -> spasm_status {
    ffi_guard(|| {
        if q.is_null() || cmdbuf.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        match (*q).inner.replay(&(*cmdbuf).inner) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_cmdbuf_dispatch_count(cmdbuf: *const spasm_cmdbuf) -> u32 {
    if cmdbuf.is_null() {
        return 0;
    }
    (*cmdbuf).inner.dispatch_count()
}

#[no_mangle]
pub unsafe extern "C" fn spasm_cmdbuf_destroy(cmdbuf: *mut spasm_cmdbuf) {
    if cmdbuf.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*cmdbuf).alloc;
        host_alloc.free_val(cmdbuf);
    }));
}

// =========================================================================
// Kernel Packs & Dynamic Compilation
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn spasm_pack_open_mem(
    ctx: *mut spasm_ctx,
    data: *const u8,
    size: usize,
    out: *mut *mut spasm_pack,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || data.is_null() || size == 0 || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let slice = std::slice::from_raw_parts(data, size);
        let pack = match Pack::from_bytes(slice.to_vec()) {
            Ok(p) => p,
            Err(e) => {
                set_last_error(e.to_string());
                return SPASM_ERR_INVALID_ARG;
            }
        };
        let host_alloc = (*ctx).alloc;
        match host_alloc.alloc_val(spasm_pack {
            inner: pack,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_pack_open_dir(
    ctx: *mut spasm_ctx,
    dir_path: *const c_char,
    out: *mut *mut spasm_pack,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || dir_path.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(dir_str) = (match parse_opt_cstr(dir_path, "dir_path") {
            Ok(v) => v,
            Err(c) => return c,
        }) else {
            set_last_error("dir_path is empty");
            return SPASM_ERR_INVALID_ARG;
        };
        let pack = match Pack::from_dir(dir_str) {
            Ok(p) => p,
            Err(e) => {
                set_last_error(e.to_string());
                return SPASM_ERR_OS;
            }
        };
        let host_alloc = (*ctx).alloc;
        match host_alloc.alloc_val(spasm_pack {
            inner: pack,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_pack_read(
    ctx: *mut spasm_ctx,
    pack: *const spasm_pack,
    target: *const c_char,
    name: *const c_char,
    out: *mut *mut spasm_text,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || pack.is_null() || name.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let arch = match parse_opt_target(target) {
            Ok(a) => a,
            Err(c) => return c,
        };
        let Some(name_str) = (match parse_opt_cstr(name, "name") {
            Ok(v) => v,
            Err(c) => return c,
        }) else {
            set_last_error("name is empty");
            return SPASM_ERR_INVALID_ARG;
        };
        let chain: &[&str] = arch.map_or(&[], Arch::target_chain);
        let text = match (*pack).inner.resolve_for_chain(name_str, chain) {
            Ok(Some((_, src))) => src,
            Ok(None) => {
                set_last_error(format!("kernel '{}' not found in pack", name_str));
                return SPASM_ERR_INVALID_ARG;
            }
            Err(e) => {
                set_last_error(e.to_string());
                return SPASM_ERR_INTERNAL;
            }
        };
        match (*ctx).alloc.alloc_text(&text) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_pack_close(pack: *mut spasm_pack) {
    if pack.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*pack).alloc;
        host_alloc.free_val(pack);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_kernel_load_pack(
    dev: *mut spasm_device,
    pack: *const spasm_pack,
    name: *const c_char,
    defines: *const c_char,
    out: *mut *mut spasm_kernel,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || pack.is_null() || name.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(arch) = (*dev).inner.arch() else {
            set_last_error("device architecture is not supported");
            return SPASM_ERR_UNSUPPORTED;
        };
        let Some(name_str) = (match parse_opt_cstr(name, "name") {
            Ok(v) => v,
            Err(c) => return c,
        }) else {
            set_last_error("name is empty");
            return SPASM_ERR_INVALID_ARG;
        };
        let defs_str = match parse_opt_cstr(defines, "defines") {
            Ok(v) => v,
            Err(c) => return c,
        };
        let bc = match spasm_lang::compile_pack_kernel(&(*pack).inner, arch, name_str, defs_str) {
            Ok(b) => b,
            Err(e) => {
                set_last_error(e.to_string());
                return SPASM_ERR_INVALID_ARG;
            }
        };
        let kernel = match (*dev).inner.load_kernel(&bc) {
            Ok(k) => k,
            Err(e) => return map_runtime_err(e),
        };
        let host_alloc = (*dev).alloc;
        match host_alloc.alloc_val(spasm_kernel {
            inner: kernel,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

// =========================================================================
// Low-level Standalone Assembler / Preprocessor / Loader
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn spasm_assemble(
    ctx: *mut spasm_ctx,
    target: *const c_char,
    src: *const c_char,
    len: usize,
    defines: *const c_char,
    include_pack: *const spasm_pack,
    out: *mut *mut spasm_bytecode,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let arch = match parse_opt_target(target) {
            Ok(a) => a,
            Err(c) => return c,
        };
        let src_str = match parse_src_slice(src, len) {
            Ok(s) => s,
            Err(c) => return c,
        };
        let defs_str = match parse_opt_cstr(defines, "defines") {
            Ok(v) => v,
            Err(c) => return c,
        };
        let bc = if !include_pack.is_null() {
            match (*include_pack).inner.assemble_source(src_str, arch, defs_str) {
                Ok(b) => b,
                Err(e) => {
                    set_last_error(e.to_string());
                    return SPASM_ERR_INVALID_ARG;
                }
            }
        } else {
            let defs = match build_effective_defines(arch, defs_str) {
                Ok(d) => d,
                Err(e) => {
                    set_last_error(e.to_string());
                    return SPASM_ERR_INVALID_ARG;
                }
            };
            match assemble_with_options(src_str, arch, &defs, |p| {
                Err(format!("cannot include '{p}': no include_pack provided"))
            }) {
                Ok(b) => b,
                Err(e) => {
                    set_last_error(e.to_string());
                    return SPASM_ERR_INVALID_ARG;
                }
            }
        };
        let host_alloc = (*ctx).alloc;
        let (data, size) = match host_alloc.alloc_bytes(&bc) {
            Ok(pair) => pair,
            Err(code) => return code,
        };
        match host_alloc.alloc_val(spasm_bytecode {
            data,
            size,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => {
                host_alloc.free_bytes(data, size);
                code
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_preprocess(
    ctx: *mut spasm_ctx,
    target: *const c_char,
    src: *const c_char,
    len: usize,
    defines: *const c_char,
    include_pack: *const spasm_pack,
    out: *mut *mut spasm_text,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let arch = match parse_opt_target(target) {
            Ok(a) => a,
            Err(c) => return c,
        };
        let src_str = match parse_src_slice(src, len) {
            Ok(s) => s,
            Err(c) => return c,
        };
        let defs_str = match parse_opt_cstr(defines, "defines") {
            Ok(v) => v,
            Err(c) => return c,
        };
        let expanded = if !include_pack.is_null() {
            match (*include_pack)
                .inner
                .preprocess_source(src_str, arch, defs_str)
            {
                Ok(s) => s,
                Err(e) => {
                    set_last_error(e.to_string());
                    return SPASM_ERR_INVALID_ARG;
                }
            }
        } else {
            let defs = match build_effective_defines(arch, defs_str) {
                Ok(d) => d,
                Err(e) => {
                    set_last_error(e.to_string());
                    return SPASM_ERR_INVALID_ARG;
                }
            };
            match preprocess_with_options(src_str, &defs, |p| {
                Err(format!("cannot include '{p}': no include_pack provided"))
            }) {
                Ok(s) => s,
                Err(e) => {
                    set_last_error(e.to_string());
                    return SPASM_ERR_INVALID_ARG;
                }
            }
        };
        match (*ctx).alloc.alloc_text(&expanded) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_disassemble(
    ctx: *mut spasm_ctx,
    bc: *const u8,
    bc_len: usize,
    out: *mut *mut spasm_text,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || bc.is_null() || bc_len == 0 || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let slice = std::slice::from_raw_parts(bc, bc_len);
        let text = match disassemble_bytecode(slice) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e.to_string());
                return SPASM_ERR_INVALID_ARG;
            }
        };
        match (*ctx).alloc.alloc_text(&text) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_bytecode_data(bc: *const spasm_bytecode) -> *const u8 {
    if bc.is_null() {
        return ptr::null();
    }
    (*bc).data
}

#[no_mangle]
pub unsafe extern "C" fn spasm_bytecode_size(bc: *const spasm_bytecode) -> usize {
    if bc.is_null() {
        return 0;
    }
    (*bc).size
}

#[no_mangle]
pub unsafe extern "C" fn spasm_bytecode_destroy(bc: *mut spasm_bytecode) {
    if bc.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*bc).alloc;
        host_alloc.free_val(bc);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_text_cstr(text: *const spasm_text) -> *const c_char {
    if text.is_null() || (*text).data.is_null() {
        return c"".as_ptr();
    }
    (*text).data as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn spasm_text_destroy(text: *mut spasm_text) {
    if text.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*text).alloc;
        host_alloc.free_val(text);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_kernel_load(
    dev: *mut spasm_device,
    bc: *const u8,
    bc_len: usize,
    out: *mut *mut spasm_kernel,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || bc.is_null() || bc_len == 0 || out.is_null() {
            set_last_error("invalid argument");
            return SPASM_ERR_INVALID_ARG;
        }
        let slice = std::slice::from_raw_parts(bc, bc_len);
        let kernel = match (*dev).inner.load_kernel(slice) {
            Ok(k) => k,
            Err(e) => return map_runtime_err(e),
        };
        let host_alloc = (*dev).alloc;
        match host_alloc.alloc_val(spasm_kernel {
            inner: kernel,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => code,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_kernel_unload(kernel: *mut spasm_kernel) {
    if kernel.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*kernel).alloc;
        host_alloc.free_val(kernel);
    }));
}
