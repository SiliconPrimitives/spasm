//! SemVer-stable, 100% opaque C ABI for `spasm`.

#![allow(non_camel_case_types)]

pub mod rdna35;
pub mod rdna4;

use spasm_isa::{Arch, Builder};
use spasm_runtime::{CmdBuf, Context, Device, Event, GpuBuffer, Kernel, MemKind, Queue, RuntimeError, SdmaQueue};
use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::{Arc, Mutex};

/// ABI-compatible wrapper for C `enum spasm_status` (32-bit signed).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_status(pub i32);

/// ABI-compatible wrapper for C `enum spasm_arch` (32-bit unsigned).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_arch(pub u32);

/// ABI-compatible wrapper for C `enum spasm_mem_kind` (32-bit unsigned).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct spasm_mem_kind(pub u32);

pub const SPASM_OK: spasm_status = spasm_status(0);
pub const SPASM_ERR_INVALID_ARG: spasm_status = spasm_status(-1);
pub const SPASM_ERR_NO_DEVICE: spasm_status = spasm_status(-2);
pub const SPASM_ERR_OS: spasm_status = spasm_status(-3);
pub const SPASM_ERR_TIMEOUT: spasm_status = spasm_status(-4);
pub const SPASM_ERR_OUT_OF_MEMORY: spasm_status = spasm_status(-5);
pub const SPASM_ERR_UNSUPPORTED: spasm_status = spasm_status(-6);
pub const SPASM_ERR_INTERNAL: spasm_status = spasm_status(-7);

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

impl Default for HostAllocator {
    fn default() -> Self {
        Self {
            alloc_fn: None,
            _realloc_fn: None,
            free_fn: None,
            user_data: ptr::null_mut(),
        }
    }
}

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
            f(ptr as *mut c_void, layout.size(), layout.align(), self.user_data);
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
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

pub(crate) fn set_last_error(msg: impl Into<String>) {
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
        RuntimeError::Isa(_) => SPASM_ERR_UNSUPPORTED,
    }
}

pub(crate) fn ffi_guard<F: FnOnce() -> spasm_status>(f: F) -> spasm_status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => {
            set_last_error("internal panic caught at FFI boundary");
            SPASM_ERR_INTERNAL
        }
    }
}

// Opaque C handles.
pub struct spasm_ctx {
    inner: Arc<Context>,
    alloc: HostAllocator,
}

pub struct spasm_device {
    sdma: Mutex<Option<SdmaQueue>>,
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

pub struct spasm_builder {
    pub(crate) inner: Builder,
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

#[no_mangle]
pub unsafe extern "C" fn spasm_version(major: *mut u32, minor: *mut u32, patch: *mut u32) {
    if !major.is_null() {
        *major = 0;
    }
    if !minor.is_null() {
        *minor = 1;
    }
    if !patch.is_null() {
        *patch = 0;
    }
}

#[no_mangle]
pub extern "C" fn spasm_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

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
pub unsafe extern "C" fn spasm_ctx_device_arch(
    ctx: *const spasm_ctx,
    index: u32,
    out: *mut spasm_arch,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(gpu) = (*ctx).inner.gpus().get(index as usize) else {
            return SPASM_ERR_NO_DEVICE;
        };
        *out = spasm_arch(gpu.gfx_target_version);
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_render_minor(
    ctx: *const spasm_ctx,
    index: u32,
    out: *mut u32,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(gpu) = (*ctx).inner.gpus().get(index as usize) else {
            return SPASM_ERR_NO_DEVICE;
        };
        *out = gpu.drm_render_minor;
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_has_display(
    ctx: *const spasm_ctx,
    index: u32,
    out: *mut u32,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(gpu) = (*ctx).inner.gpus().get(index as usize) else {
            return SPASM_ERR_NO_DEVICE;
        };
        *out = u32::from(gpu.has_display);
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_vram_bytes(
    ctx: *const spasm_ctx,
    index: u32,
    out: *mut u64,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(gpu) = (*ctx).inner.gpus().get(index as usize) else {
            return SPASM_ERR_NO_DEVICE;
        };
        *out = gpu.vram_bytes;
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_available_vram_bytes(
    ctx: *const spasm_ctx,
    index: u32,
    out: *mut u64,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*ctx).inner.available_vram_bytes(index as usize) {
            Ok(bytes) => {
                *out = bytes;
                SPASM_OK
            }
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_pci_bus_id(
    ctx: *const spasm_ctx,
    index: u32,
    buf: *mut c_char,
    buf_size: usize,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || buf.is_null() || buf_size == 0 {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(gpu) = (*ctx).inner.gpus().get(index as usize) else {
            return SPASM_ERR_NO_DEVICE;
        };
        let id = gpu.pci_bus_id();
        let bytes = id.as_bytes();
        if bytes.len() + 1 > buf_size {
            set_last_error("buffer too small for PCI bus id");
            return SPASM_ERR_INVALID_ARG;
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, bytes.len());
        *buf.add(bytes.len()) = 0;
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_ctx_device_cu_count(
    ctx: *const spasm_ctx,
    index: u32,
    out: *mut u32,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(gpu) = (*ctx).inner.gpus().get(index as usize) else {
            return SPASM_ERR_NO_DEVICE;
        };
        *out = gpu.cu_count;
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_device_open(
    ctx: *mut spasm_ctx,
    index: u32,
    out: *mut *mut spasm_device,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let dev = match (*ctx).inner.open_device(index as usize) {
            Ok(d) => d,
            Err(e) => return map_runtime_err(e),
        };
        let host_alloc = (*ctx).alloc;
        match host_alloc.alloc_val(spasm_device {
            sdma: Mutex::new(None),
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

#[no_mangle]
pub unsafe extern "C" fn spasm_device_dma_copy(
    dev: *mut spasm_device,
    dst_va: u64,
    src_va: u64,
    size: usize,
    timeout_ms: u32,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let mut guard = match (*dev).sdma.lock() {
            Ok(g) => g,
            Err(_) => return SPASM_ERR_INTERNAL,
        };
        if guard.is_none() {
            match (*dev).inner.create_sdma_queue() {
                Ok(q) => *guard = Some(q),
                Err(e) => return map_runtime_err(e),
            }
        }
        match guard.as_mut().unwrap().copy_sync(dst_va, src_va, size, timeout_ms) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_device_dma_copy_async(
    dev: *mut spasm_device,
    dst_va: u64,
    src_va: u64,
    size: usize,
    wait_event: *mut spasm_event,
    signal_event: *mut spasm_event,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let mut guard = match (*dev).sdma.lock() {
            Ok(g) => g,
            Err(_) => return SPASM_ERR_INTERNAL,
        };
        if guard.is_none() {
            match (*dev).inner.create_sdma_queue() {
                Ok(q) => *guard = Some(q),
                Err(e) => return map_runtime_err(e),
            }
        }
        let wait_ref = if wait_event.is_null() {
            None
        } else {
            Some(&(*wait_event).inner)
        };
        let signal_ref = if signal_event.is_null() {
            None
        } else {
            Some(&(*signal_event).inner)
        };
        match guard
            .as_mut()
            .unwrap()
            .copy_async(dst_va, src_va, size, wait_ref, signal_ref)
        {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_device_dma_sync(
    dev: *mut spasm_device,
    timeout_ms: u32,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let mut guard = match (*dev).sdma.lock() {
            Ok(g) => g,
            Err(_) => return SPASM_ERR_INTERNAL,
        };
        if let Some(q) = guard.as_mut() {
            match q.sync(timeout_ms) {
                Ok(()) => SPASM_OK,
                Err(e) => map_runtime_err(e),
            }
        } else {
            SPASM_OK
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_event_create(
    dev: *mut spasm_device,
    out: *mut *mut spasm_event,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || out.is_null() {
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
            return SPASM_ERR_INVALID_ARG;
        }
        *out_complete = if (*event).inner.is_complete() { 1 } else { 0 };
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_create(
    dev: *mut spasm_device,
    out: *mut *mut spasm_queue,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let queue = match (*dev).inner.create_queue() {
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
pub unsafe extern "C" fn spasm_queue_destroy(queue: *mut spasm_queue) {
    if queue.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*queue).alloc;
        host_alloc.free_val(queue);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_barrier_sync(
    queue: *mut spasm_queue,
    timeout_ms: u32,
    out_rptr: *mut u64,
) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*queue).inner.barrier_sync(timeout_ms) {
            Ok(rptr) => {
                if !out_rptr.is_null() {
                    *out_rptr = rptr;
                }
                SPASM_OK
            }
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_sync(
    queue: *mut spasm_queue,
    timeout_ms: u32,
) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*queue).inner.sync(timeout_ms) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_flush(queue: *mut spasm_queue) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*queue).inner.flush();
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_record_event(
    queue: *mut spasm_queue,
    event: *mut spasm_event,
) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() || event.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*queue).inner.record_event(&(*event).inner) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_wait_event(
    queue: *mut spasm_queue,
    event: *mut spasm_event,
) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() || event.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*queue).inner.wait_event(&(*event).inner) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_capture_begin(queue: *mut spasm_queue) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*queue).inner.capture_begin() {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_capture_end(
    queue: *mut spasm_queue,
    out: *mut *mut spasm_cmdbuf,
) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        if !out.is_null() {
            *out = ptr::null_mut();
        }
        let cap = match (*queue).inner.capture_end() {
            Ok(c) => c,
            Err(e) => return map_runtime_err(e),
        };
        if out.is_null() {
            return SPASM_OK;
        }
        let Some(cb) = cap else {
            return SPASM_OK;
        };
        let host_alloc = (*queue).alloc;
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
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_replay(
    queue: *mut spasm_queue,
    cmdbuf: *const spasm_cmdbuf,
) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() || cmdbuf.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*queue).inner.replay(&(*cmdbuf).inner) {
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

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_alloc(
    dev: *mut spasm_device,
    size: usize,
    out: *mut *mut spasm_buffer,
) -> spasm_status {
    spasm_buffer_alloc_ex(dev, size, spasm_mem_kind(0), out)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_buffer_alloc_ex(
    dev: *mut spasm_device,
    size: usize,
    mem_kind: spasm_mem_kind,
    out: *mut *mut spasm_buffer,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(kind) = MemKind::from_u32(mem_kind.0) else {
            set_last_error(format!("invalid mem_kind {}", mem_kind.0));
            return SPASM_ERR_INVALID_ARG;
        };
        let buf = match (*dev).inner.alloc_buffer_ex(size, kind) {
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
        if buf.is_null() || (src.is_null() && size > 0) {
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
    buf: *const spasm_buffer,
    offset: usize,
    dst: *mut c_void,
    size: usize,
) -> spasm_status {
    ffi_guard(|| {
        if buf.is_null() || (dst.is_null() && size > 0) {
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
            return SPASM_ERR_INVALID_ARG;
        }
        match (*buf).inner.memset(offset, value, size) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_builder_create(
    ctx: *mut spasm_ctx,
    arch: spasm_arch,
    out: *mut *mut spasm_builder,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let Some(arch) = Arch::from_u32(arch.0) else {
            set_last_error(format!("unsupported arch {}", arch.0));
            return SPASM_ERR_UNSUPPORTED;
        };
        let host_alloc = (*ctx).alloc;
        match host_alloc.alloc_val(spasm_builder {
            inner: Builder::new(arch),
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
pub unsafe extern "C" fn spasm_builder_destroy(builder: *mut spasm_builder) {
    if builder.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let host_alloc = (*builder).alloc;
        host_alloc.free_val(builder);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn spasm_builder_set_lds_bytes(
    builder: *mut spasm_builder,
    lds_bytes: u32,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        (*builder).inner.set_lds_bytes(lds_bytes);
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_builder_create_label(
    builder: *mut spasm_builder,
    out_label: *mut u32,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() || out_label.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        *out_label = (*builder).inner.create_label();
        SPASM_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_builder_bind_label(
    builder: *mut spasm_builder,
    label: u32,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        match (*builder).inner.bind_label(label) {
            Ok(()) => SPASM_OK,
            Err(e) => {
                set_last_error(e.to_string());
                SPASM_ERR_INVALID_ARG
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_builder_finalize(
    builder: *mut spasm_builder,
    out: *mut *mut spasm_bytecode,
) -> spasm_status {
    ffi_guard(|| {
        if builder.is_null() || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let host_alloc = (*builder).alloc;
        let bytes = (*builder).inner.finalize();
        let (data, size) = match host_alloc.alloc_bytes(&bytes) {
            Ok(v) => v,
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

pub type spasm_include_fn = Option<
    unsafe extern "C" fn(
        path: *const c_char,
        out_src: *mut *const c_char,
        out_len: *mut usize,
        user_data: *mut c_void,
    ) -> std::ffi::c_int,
>;

unsafe fn c_source_to_str<'a>(source: *const c_char, source_len: usize) -> Result<&'a str, &'static str> {
    if source_len == 0 {
        std::ffi::CStr::from_ptr(source)
            .to_str()
            .map_err(|_| "source is not valid UTF-8")
    } else {
        let bytes = std::slice::from_raw_parts(source as *const u8, source_len);
        std::str::from_utf8(bytes).map_err(|_| "source is not valid UTF-8")
    }
}

unsafe fn resolve_c_include(
    include_fn: spasm_include_fn,
    user_data: *mut c_void,
    path: &str,
) -> Result<String, String> {
    let Some(cb) = include_fn else {
        return Err(format!(
            "cannot resolve .include \"{path}\": no include resolver registered"
        ));
    };
    let c_path = std::ffi::CString::new(path)
        .map_err(|_| format!("invalid NUL byte in include path '{path}'"))?;
    let mut out_src: *const c_char = ptr::null();
    let mut out_len: usize = 0;
    let rc = cb(c_path.as_ptr(), &mut out_src, &mut out_len, user_data);
    if rc != 0 || out_src.is_null() {
        return Err(format!("include '{path}' not found (callback rc={rc})"));
    }
    let s = c_source_to_str(out_src, out_len)
        .map_err(|e| format!("include '{path}': {e}"))?;
    Ok(s.to_owned())
}

#[no_mangle]
pub unsafe extern "C" fn spasm_preprocess(
    ctx: *mut spasm_ctx,
    source: *const c_char,
    source_len: usize,
    include_fn: spasm_include_fn,
    user_data: *mut c_void,
    out: *mut *mut spasm_text,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || source.is_null() || out.is_null() {
            set_last_error("NULL pointer passed to spasm_preprocess");
            return SPASM_ERR_INVALID_ARG;
        }
        let src_str = match c_source_to_str(source, source_len) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return SPASM_ERR_INVALID_ARG;
            }
        };
        let text = match spasm_isa::preprocess_with_includes(src_str, |p| {
            resolve_c_include(include_fn, user_data, p)
        }) {
            Ok(t) => t,
            Err(e) => {
                set_last_error(e.to_string());
                return SPASM_ERR_INVALID_ARG;
            }
        };
        let mut nul_bytes = text.into_bytes();
        nul_bytes.push(0);
        let host_alloc = (*ctx).alloc;
        let (data, len_with_nul) = match host_alloc.alloc_bytes(&nul_bytes) {
            Ok(v) => v,
            Err(code) => return code,
        };
        match host_alloc.alloc_val(spasm_text {
            data,
            len_with_nul,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => {
                host_alloc.free_bytes(data, len_with_nul);
                code
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_assemble_with_includes(
    ctx: *mut spasm_ctx,
    default_arch: spasm_arch,
    source: *const c_char,
    source_len: usize,
    include_fn: spasm_include_fn,
    user_data: *mut c_void,
    out: *mut *mut spasm_bytecode,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || source.is_null() || out.is_null() {
            set_last_error("NULL pointer passed to spasm_assemble_with_includes");
            return SPASM_ERR_INVALID_ARG;
        }
        let default = if default_arch.0 == 0 {
            None
        } else {
            let Some(a) = Arch::from_u32(default_arch.0) else {
                set_last_error(format!("unsupported default_arch {}", default_arch.0));
                return SPASM_ERR_UNSUPPORTED;
            };
            Some(a)
        };
        let src_str = match c_source_to_str(source, source_len) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return SPASM_ERR_INVALID_ARG;
            }
        };
        let bytes = match spasm_isa::assemble_with_includes(src_str, default, |p| {
            resolve_c_include(include_fn, user_data, p)
        }) {
            Ok(b) => b,
            Err(e) => {
                set_last_error(e.to_string());
                return SPASM_ERR_INVALID_ARG;
            }
        };
        let host_alloc = (*ctx).alloc;
        let (data, size) = match host_alloc.alloc_bytes(&bytes) {
            Ok(v) => v,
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
pub unsafe extern "C" fn spasm_assemble(
    ctx: *mut spasm_ctx,
    default_arch: spasm_arch,
    source: *const c_char,
    source_len: usize,
    out: *mut *mut spasm_bytecode,
) -> spasm_status {
    spasm_assemble_with_includes(ctx, default_arch, source, source_len, None, ptr::null_mut(), out)
}

#[no_mangle]
pub unsafe extern "C" fn spasm_bytecode_disassemble(
    ctx: *mut spasm_ctx,
    bytecode: *const u8,
    bytecode_size: usize,
    out: *mut *mut spasm_text,
) -> spasm_status {
    ffi_guard(|| {
        if ctx.is_null() || bytecode.is_null() || bytecode_size == 0 || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let slice = std::slice::from_raw_parts(bytecode, bytecode_size);
        let text = match spasm_isa::disassemble_bytecode(slice) {
            Ok(t) => t,
            Err(e) => {
                set_last_error(e.to_string());
                return SPASM_ERR_INVALID_ARG;
            }
        };
        let mut nul_bytes = text.into_bytes();
        nul_bytes.push(0);
        let host_alloc = (*ctx).alloc;
        let (data, len_with_nul) = match host_alloc.alloc_bytes(&nul_bytes) {
            Ok(v) => v,
            Err(code) => return code,
        };
        match host_alloc.alloc_val(spasm_text {
            data,
            len_with_nul,
            alloc: host_alloc,
        }) {
            Ok(ptr) => {
                *out = ptr;
                SPASM_OK
            }
            Err(code) => {
                host_alloc.free_bytes(data, len_with_nul);
                code
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_text_cstr(text: *const spasm_text) -> *const c_char {
    if text.is_null() || (*text).data.is_null() {
        return ptr::null();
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
    bytecode: *const u8,
    bytecode_size: usize,
    out: *mut *mut spasm_kernel,
) -> spasm_status {
    ffi_guard(|| {
        if dev.is_null() || bytecode.is_null() || bytecode_size == 0 || out.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let slice = std::slice::from_raw_parts(bytecode, bytecode_size);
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

pub const SPASM_DISPATCH_NO_BARRIER: u32 = 1;
pub const SPASM_DISPATCH_DEFER_DOORBELL: u32 = 2;

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_dispatch(
    queue: *mut spasm_queue,
    kernel: *mut spasm_kernel,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    workgroup_x: u16,
    workgroup_y: u16,
    workgroup_z: u16,
    dynamic_lds_bytes: u32,
    kernarg: *const c_void,
    kernarg_size: usize,
) -> spasm_status {
    spasm_queue_dispatch_ex(
        queue,
        kernel,
        grid_x,
        grid_y,
        grid_z,
        workgroup_x,
        workgroup_y,
        workgroup_z,
        dynamic_lds_bytes,
        kernarg,
        kernarg_size,
        0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_dispatch_ex(
    queue: *mut spasm_queue,
    kernel: *mut spasm_kernel,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    workgroup_x: u16,
    workgroup_y: u16,
    workgroup_z: u16,
    dynamic_lds_bytes: u32,
    kernarg: *const c_void,
    kernarg_size: usize,
    flags: u32,
) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() || kernel.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        if (flags & !(SPASM_DISPATCH_NO_BARRIER | SPASM_DISPATCH_DEFER_DOORBELL)) != 0 {
            set_last_error(format!("invalid dispatch flags 0x{flags:x}"));
            return SPASM_ERR_INVALID_ARG;
        }
        let args_slice = if !kernarg.is_null() && kernarg_size > 0 {
            Some(std::slice::from_raw_parts(
                kernarg as *const u8,
                kernarg_size,
            ))
        } else {
            None
        };
        let barrier = (flags & SPASM_DISPATCH_NO_BARRIER) == 0;
        let defer_doorbell = (flags & SPASM_DISPATCH_DEFER_DOORBELL) != 0;
        match (*queue).inner.dispatch_async_ex(
            &(*kernel).inner,
            [grid_x, grid_y, grid_z],
            [workgroup_x, workgroup_y, workgroup_z],
            dynamic_lds_bytes,
            args_slice,
            barrier,
            defer_doorbell,
        ) {
            Ok(()) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn spasm_queue_dispatch_sync(
    queue: *mut spasm_queue,
    kernel: *mut spasm_kernel,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    workgroup_x: u16,
    workgroup_y: u16,
    workgroup_z: u16,
    kernarg: *const c_void,
    kernarg_size: usize,
    timeout_ms: u32,
) -> spasm_status {
    ffi_guard(|| {
        if queue.is_null() || kernel.is_null() {
            return SPASM_ERR_INVALID_ARG;
        }
        let args_slice = if !kernarg.is_null() && kernarg_size > 0 {
            Some(std::slice::from_raw_parts(
                kernarg as *const u8,
                kernarg_size,
            ))
        } else {
            None
        };
        match (*queue).inner.dispatch_sync(
            &(*kernel).inner,
            [grid_x, grid_y, grid_z],
            [workgroup_x, workgroup_y, workgroup_z],
            args_slice,
            timeout_ms,
        ) {
            Ok(_) => SPASM_OK,
            Err(e) => map_runtime_err(e),
        }
    })
}
