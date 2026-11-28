pub mod aql;
pub mod kfd;
pub mod topology;

use crate::aql::{
    aql_header, AmdSignal, HsaBarrierAndPacket, HsaKernelDispatchPacket, AMD_SIGNAL_KIND_USER,
    HSA_PACKET_TYPE_BARRIER_AND, HSA_PACKET_TYPE_INVALID, HSA_PACKET_TYPE_KERNEL_DISPATCH,
};
use crate::kfd::*;
use crate::topology::{discover_gpus, GpuNodeInfo};
use spasm_isa::rdna4;
use std::ffi::CString;
use std::fmt;
use std::os::raw::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug)]
pub enum RuntimeError {
    Os(&'static str, i32),
    Io(std::io::Error),
    NoDevice,
    InvalidArg(&'static str),
    OutOfMemory(&'static str),
    Timeout(&'static str),
    Isa(spasm_isa::IsaError),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Os(op, errno) => write!(f, "{op} failed (errno {errno})"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::NoDevice => write!(f, "no matching GPU device"),
            Self::InvalidArg(msg) => write!(f, "invalid argument: {msg}"),
            Self::OutOfMemory(msg) => write!(f, "out of memory: {msg}"),
            Self::Timeout(msg) => write!(f, "timeout: {msg}"),
            Self::Isa(e) => write!(f, "ISA error: {e}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<std::io::Error> for RuntimeError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<spasm_isa::IsaError> for RuntimeError {
    fn from(e: spasm_isa::IsaError) -> Self {
        Self::Isa(e)
    }
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Shared `/dev/kfd` handle + discovered topology.
pub struct Context {
    kfd_fd: c_int,
    kfd_version: (u32, u32),
    gpus: Vec<GpuNodeInfo>,
}

impl Context {
    pub fn new() -> Result<Arc<Self>, RuntimeError> {
        let gpus = discover_gpus()?;
        let path = CString::new("/dev/kfd").unwrap();
        let kfd_fd = open_rw_cloexec(&path).map_err(|e| RuntimeError::Os("open(/dev/kfd)", e))?;

        let mut ver = KfdIoctlGetVersionArgs::default();
        if let Err(e) = kfd_ioctl(kfd_fd, AMDKFD_IOC_GET_VERSION, &mut ver) {
            unsafe {
                close(kfd_fd);
            }
            return Err(RuntimeError::Os("AMDKFD_IOC_GET_VERSION", e));
        }

        Ok(Arc::new(Self {
            kfd_fd,
            kfd_version: (ver.major_version, ver.minor_version),
            gpus,
        }))
    }

    pub fn kfd_version(&self) -> (u32, u32) {
        self.kfd_version
    }

    pub fn gpus(&self) -> &[GpuNodeInfo] {
        &self.gpus
    }

    pub fn open_device(self: &Arc<Self>, index: usize) -> Result<Arc<Device>, RuntimeError> {
        let info = self.gpus.get(index).ok_or(RuntimeError::NoDevice)?.clone();
        Device::open(Arc::clone(self), info)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            close(self.kfd_fd);
        }
    }
}

struct VaAllocator {
    next: u64,
    limit: u64,
}

impl VaAllocator {
    fn new(gpuvm_base: u64, gpuvm_limit: u64) -> Self {
        // Start safely above base (aligned to 2 MiB) within the GPUVM aperture.
        let start = ((gpuvm_base.max(0x1000_0000) + 0x1F_FFFF) & !0x1F_FFFF).min(gpuvm_limit);
        Self {
            next: start,
            limit: gpuvm_limit,
        }
    }

    /// Reserve `size` bytes of virtual address space inside `[gpuvm_base, gpuvm_limit)`
    /// via `PROT_NONE` + `MAP_FIXED_NOREPLACE` so CPU pointers and GPU VAs match 1:1.
    fn reserve(&mut self, size: usize, align: usize) -> Result<u64, RuntimeError> {
        let align = align.max(4096) as u64;
        let size_u64 = align_up(size, 4096) as u64;

        for _ in 0..4096 {
            let candidate = (self.next + align - 1) & !(align - 1);
            let Some(end) = candidate.checked_add(size_u64) else {
                return Err(RuntimeError::OutOfMemory("GPUVM VA overflow"));
            };
            if end > self.limit {
                return Err(RuntimeError::OutOfMemory("GPUVM aperture exhausted"));
            }

            let ptr = unsafe {
                mmap(
                    candidate as *mut c_void,
                    size_u64 as usize,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if ptr != MAP_FAILED {
                self.next = end;
                return Ok(candidate);
            }
            // Region busy; advance past candidate and retry.
            self.next = candidate + align.max(0x20_0000);
        }

        Err(RuntimeError::OutOfMemory(
            "failed to find free VA slot in GPUVM aperture",
        ))
    }
}

/// An open KFD GPU device bound to its `/dev/dri/renderD*` VM.
pub struct Device {
    ctx: Arc<Context>,
    info: GpuNodeInfo,
    drm_fd: c_int,
    va_alloc: Mutex<VaAllocator>,
}

impl Device {
    fn open(ctx: Arc<Context>, info: GpuNodeInfo) -> Result<Arc<Self>, RuntimeError> {
        let render_path = CString::new(format!("/dev/dri/renderD{}", info.drm_render_minor))
            .map_err(|_| RuntimeError::InvalidArg("render path"))?;
        let drm_fd = open_rw_cloexec(&render_path)
            .map_err(|e| RuntimeError::Os("open(/dev/dri/renderD*)", e))?;

        let mut acquire = KfdIoctlAcquireVmArgs {
            drm_fd: drm_fd as u32,
            gpu_id: info.gpu_id,
        };
        if let Err(e) = kfd_ioctl(ctx.kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &mut acquire) {
            unsafe {
                close(drm_fd);
            }
            return Err(RuntimeError::Os("AMDKFD_IOC_ACQUIRE_VM", e));
        }

        // Query process apertures (two-step: first get exact node count, then fill).
        let mut ap_args = KfdIoctlGetProcessAperturesNewArgs {
            kfd_process_device_apertures_ptr: 0,
            num_of_nodes: 0,
            pad: 0,
        };
        if let Err(e) = kfd_ioctl(
            ctx.kfd_fd,
            AMDKFD_IOC_GET_PROCESS_APERTURES_NEW,
            &mut ap_args,
        ) {
            unsafe {
                close(drm_fd);
            }
            return Err(RuntimeError::Os(
                "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW(count)",
                e,
            ));
        }

        let mut apertures = vec![KfdProcessDeviceApertures::default(); ap_args.num_of_nodes as usize];
        ap_args.kfd_process_device_apertures_ptr = apertures.as_mut_ptr() as u64;
        if let Err(e) = kfd_ioctl(
            ctx.kfd_fd,
            AMDKFD_IOC_GET_PROCESS_APERTURES_NEW,
            &mut ap_args,
        ) {
            unsafe {
                close(drm_fd);
            }
            return Err(RuntimeError::Os(
                "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW",
                e,
            ));
        }

        let ap = apertures[..ap_args.num_of_nodes as usize]
            .iter()
            .find(|a| a.gpu_id == info.gpu_id)
            .copied()
            .ok_or(RuntimeError::NoDevice)?;

        let mut policy = KfdIoctlSetMemoryPolicyArgs {
            alternate_aperture_base: 0,
            alternate_aperture_size: 0,
            gpu_id: info.gpu_id,
            default_policy: KFD_IOC_CACHE_POLICY_COHERENT,
            alternate_policy: KFD_IOC_CACHE_POLICY_COHERENT,
            misc_process_flag: 0,
        };
        if let Err(e) = kfd_ioctl(ctx.kfd_fd, AMDKFD_IOC_SET_MEMORY_POLICY, &mut policy) {
            unsafe {
                close(drm_fd);
            }
            return Err(RuntimeError::Os("AMDKFD_IOC_SET_MEMORY_POLICY", e));
        }

        Ok(Arc::new(Self {
            ctx,
            info,
            drm_fd,
            va_alloc: Mutex::new(VaAllocator::new(ap.gpuvm_base, ap.gpuvm_limit)),
        }))
    }

    pub fn info(&self) -> &GpuNodeInfo {
        &self.info
    }

    pub fn alloc_buffer(self: &Arc<Self>, size: usize) -> Result<GpuBuffer, RuntimeError> {
        if size == 0 {
            return Err(RuntimeError::InvalidArg("buffer size must be > 0"));
        }
        // CPU-visible coherent GTT allocation (zero-copy between host and GPU).
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        self.alloc_raw(size, flags, true, false)
    }

    pub(crate) fn alloc_raw(
        self: &Arc<Self>,
        size: usize,
        flags: u32,
        cpu_map: bool,
        double_map: bool,
    ) -> Result<GpuBuffer, RuntimeError> {
        let alloc_size = align_up(size, 4096);
        let reserve_size = if double_map {
            alloc_size * 2
        } else {
            alloc_size
        };

        let va = {
            let mut va_alloc = self.va_alloc.lock().unwrap();
            va_alloc.reserve(reserve_size, 4096)?
        };

        // For KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM, KFD allocates a physical BO
        // of `ioctl_size / 2` and double-maps it in GPUVM across `ioctl_size`.
        let ioctl_size = if double_map { reserve_size } else { alloc_size };

        let mut args = KfdIoctlAllocMemoryOfGpuArgs {
            va_addr: va,
            size: ioctl_size as u64,
            handle: 0,
            mmap_offset: 0,
            gpu_id: self.info.gpu_id,
            flags,
        };
        if let Err(e) = kfd_ioctl(self.ctx.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut args) {
            unsafe {
                munmap(va as *mut c_void, reserve_size);
            }
            return Err(RuntimeError::Os("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU", e));
        }

        let mut gpu_ids = [self.info.gpu_id];
        let mut map_args = KfdIoctlMapMemoryToGpuArgs {
            handle: args.handle,
            device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        if let Err(e) = kfd_ioctl(self.ctx.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map_args) {
            let mut free_args = KfdIoctlFreeMemoryOfGpuArgs {
                handle: args.handle,
            };
            let _ = kfd_ioctl(
                self.ctx.kfd_fd,
                AMDKFD_IOC_FREE_MEMORY_OF_GPU,
                &mut free_args,
            );
            unsafe {
                munmap(va as *mut c_void, reserve_size);
            }
            return Err(RuntimeError::Os("AMDKFD_IOC_MAP_MEMORY_TO_GPU", e));
        }

        let mut host_ptr = ptr::null_mut();
        if cpu_map {
            let p1 = unsafe {
                mmap(
                    va as *mut c_void,
                    alloc_size,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_FIXED,
                    self.drm_fd,
                    args.mmap_offset as i64,
                )
            };
            if p1 == MAP_FAILED {
                let err = last_errno();
                let mut unmap_args = KfdIoctlUnmapMemoryFromGpuArgs {
                    handle: args.handle,
                    device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
                    n_devices: 1,
                    n_success: 0,
                };
                let _ = kfd_ioctl(
                    self.ctx.kfd_fd,
                    AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU,
                    &mut unmap_args,
                );
                let mut free_args = KfdIoctlFreeMemoryOfGpuArgs {
                    handle: args.handle,
                };
                let _ = kfd_ioctl(
                    self.ctx.kfd_fd,
                    AMDKFD_IOC_FREE_MEMORY_OF_GPU,
                    &mut free_args,
                );
                unsafe {
                    munmap(va as *mut c_void, reserve_size);
                }
                return Err(RuntimeError::Os("mmap(drm_fd)", err));
            }
            if double_map {
                let p2 = unsafe {
                    mmap(
                        (va + alloc_size as u64) as *mut c_void,
                        alloc_size,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED,
                        self.drm_fd,
                        args.mmap_offset as i64,
                    )
                };
                if p2 == MAP_FAILED {
                    let err = last_errno();
                    let mut unmap_args = KfdIoctlUnmapMemoryFromGpuArgs {
                        handle: args.handle,
                        device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
                        n_devices: 1,
                        n_success: 0,
                    };
                    let _ = kfd_ioctl(
                        self.ctx.kfd_fd,
                        AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU,
                        &mut unmap_args,
                    );
                    let mut free_args = KfdIoctlFreeMemoryOfGpuArgs {
                        handle: args.handle,
                    };
                    let _ = kfd_ioctl(
                        self.ctx.kfd_fd,
                        AMDKFD_IOC_FREE_MEMORY_OF_GPU,
                        &mut free_args,
                    );
                    unsafe {
                        munmap(va as *mut c_void, reserve_size);
                    }
                    return Err(RuntimeError::Os("mmap(drm_fd double_map)", err));
                }
            }
            host_ptr = p1 as *mut u8;
        }

        Ok(GpuBuffer {
            dev: Arc::clone(self),
            handle: args.handle,
            gpu_va: va,
            host_ptr,
            size: alloc_size,
            reserve_size,
        })
    }

    pub fn create_queue(self: &Arc<Self>) -> Result<Queue, RuntimeError> {
        Queue::new(Arc::clone(self))
    }

    pub fn load_kernel(self: &Arc<Self>, bytecode: &[u8]) -> Result<Kernel, RuntimeError> {
        let code_obj = rdna4::lower_to_code_object(bytecode)?;
        // Code object lives in executable public VRAM (or coherent GTT).
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let buf = self.alloc_raw(code_obj.len(), flags, true, false)?;
        unsafe {
            ptr::copy_nonoverlapping(code_obj.as_ptr(), buf.host_ptr, code_obj.len());
        }
        fence(Ordering::SeqCst);
        Ok(Kernel { code_buf: buf })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            close(self.drm_fd);
        }
    }
}

/// GPU-mapped memory buffer (RAII cleanup on Drop).
pub struct GpuBuffer {
    dev: Arc<Device>,
    handle: u64,
    gpu_va: u64,
    host_ptr: *mut u8,
    size: usize,
    reserve_size: usize,
}

unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl GpuBuffer {
    pub fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.host_ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        let mut gpu_ids = [self.dev.info.gpu_id];
        let mut unmap = KfdIoctlUnmapMemoryFromGpuArgs {
            handle: self.handle,
            device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        let _ = kfd_ioctl(
            self.dev.ctx.kfd_fd,
            AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU,
            &mut unmap,
        );
        let mut free_args = KfdIoctlFreeMemoryOfGpuArgs {
            handle: self.handle,
        };
        let _ = kfd_ioctl(
            self.dev.ctx.kfd_fd,
            AMDKFD_IOC_FREE_MEMORY_OF_GPU,
            &mut free_args,
        );
        unsafe {
            munmap(self.gpu_va as *mut c_void, self.reserve_size);
        }
    }
}

pub struct Kernel {
    code_buf: GpuBuffer,
}

impl Kernel {
    pub fn descriptor_va(&self) -> u64 {
        self.code_buf.gpu_va()
    }
}

const AQL_RING_SIZE: usize = 64 * 1024; // 1024 packets of 64 bytes
const AQL_RING_PACKETS: u64 = (AQL_RING_SIZE / 64) as u64;
const DOORBELL_MAP_SIZE: usize = 8192; // 2 pages on GFX10/11/12

/// User-mode HSA AQL compute queue on `/dev/kfd`.
pub struct Queue {
    dev: Arc<Device>,
    queue_id: u32,
    doorbell_map: *mut c_void,
    doorbell_ptr: *const AtomicU64,
    next_packet_id: u64,
    // Backing buffers MUST live longer than `queue_id` (destroyed first in Drop).
    ring_buf: GpuBuffer,
    ctrl_buf: GpuBuffer, // [0..8] wptr, [64..72] rptr, [128..192] AmdSignal
    _eop_buf: GpuBuffer,
    _cwsr_buf: GpuBuffer,
}

unsafe impl Send for Queue {}

impl Queue {
    fn new(dev: Arc<Device>) -> Result<Self, RuntimeError> {
        let gtt_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;

        // 1. AQL ring buffer (double-mapped virtual ring).
        let ring_buf = dev.alloc_raw(
            AQL_RING_SIZE,
            gtt_flags | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM,
            true,
            true,
        )?;
        unsafe {
            ptr::write_bytes(ring_buf.host_ptr, 0, AQL_RING_SIZE);
            // Initialize every 64-byte slot's header to HSA_PACKET_TYPE_INVALID (1).
            for i in 0..(AQL_RING_PACKETS as usize) {
                let hdr = ring_buf.host_ptr.add(i * 64) as *mut u16;
                ptr::write(hdr, HSA_PACKET_TYPE_INVALID);
            }
        }

        // 2. Control page: wptr (offset 0), rptr (offset 64), AmdSignal (offset 128).
        let ctrl_buf = dev.alloc_raw(4096, gtt_flags, true, false)?;
        unsafe {
            ptr::write_bytes(ctrl_buf.host_ptr, 0, 4096);
        }

        // 3. EOP (End-of-Pipe) buffer in VRAM (4 KiB).
        let eop_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let eop_buf = dev.alloc_raw(4096, eop_flags, false, false)?;

        // 4. CWSR (Context Wave Save/Restore) + debug memory area sized from KFD sysfs topology.
        // KFD's kfd_queue_acquire_buffers requires BO size >= cwsr_size + debug_memory_size * num_xcc.
        let wave_num = (dev.info.simd_count as usize) * (dev.info.max_waves_per_simd as usize);
        let debug_mem_size = align_up(wave_num * 32, 4096);
        let cwsr_total_size = align_up(
            (dev.info.cwsr_size as usize) + debug_mem_size * (dev.info.num_xcc as usize),
            4096,
        );
        let cwsr_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let cwsr_buf = dev.alloc_raw(cwsr_total_size, cwsr_flags, false, false)?;

        let mut qargs = KfdIoctlCreateQueueArgs {
            ring_base_address: ring_buf.gpu_va(),
            write_pointer_address: ctrl_buf.gpu_va(),
            read_pointer_address: ctrl_buf.gpu_va() + 64,
            doorbell_offset: 0,
            ring_size: AQL_RING_SIZE as u32,
            gpu_id: dev.info.gpu_id,
            queue_type: KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
            queue_percentage: KFD_MAX_QUEUE_PERCENTAGE,
            queue_priority: 7,
            queue_id: 0,
            eop_buffer_address: eop_buf.gpu_va(),
            eop_buffer_size: eop_buf.size() as u64,
            ctx_save_restore_address: cwsr_buf.gpu_va(),
            ctx_save_restore_size: dev.info.cwsr_size,
            ctl_stack_size: dev.info.ctl_stack_size,
            sdma_engine_id: 0,
            metadata_ring_size: 0,
        };
        kfd_ioctl(dev.ctx.kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &mut qargs)
            .map_err(|e| RuntimeError::Os("AMDKFD_IOC_CREATE_QUEUE", e))?;

        // Map the hardware doorbell page from /dev/kfd.
        let db_page_off = qargs.doorbell_offset & !((DOORBELL_MAP_SIZE as u64) - 1);
        let db_in_page = (qargs.doorbell_offset & ((DOORBELL_MAP_SIZE as u64) - 1)) as usize;
        let db_map = unsafe {
            mmap(
                ptr::null_mut(),
                DOORBELL_MAP_SIZE,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                dev.ctx.kfd_fd,
                db_page_off as i64,
            )
        };
        if db_map == MAP_FAILED {
            let err = last_errno();
            let mut dargs = KfdIoctlDestroyQueueArgs {
                queue_id: qargs.queue_id,
                pad: 0,
            };
            let _ = kfd_ioctl(dev.ctx.kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &mut dargs);
            return Err(RuntimeError::Os("mmap(kfd doorbell)", err));
        }

        let doorbell_ptr = unsafe { (db_map as *const u8).add(db_in_page) as *const AtomicU64 };

        Ok(Self {
            dev,
            queue_id: qargs.queue_id,
            doorbell_map: db_map,
            doorbell_ptr,
            next_packet_id: 0,
            ring_buf,
            ctrl_buf,
            _eop_buf: eop_buf,
            _cwsr_buf: cwsr_buf,
        })
    }

    fn wptr(&self) -> &AtomicU64 {
        unsafe { &*(self.ctrl_buf.host_ptr as *const AtomicU64) }
    }

    fn rptr(&self) -> &AtomicU64 {
        unsafe { &*(self.ctrl_buf.host_ptr.add(64) as *const AtomicU64) }
    }

    fn signal_mut(&mut self) -> (&mut AmdSignal, u64) {
        let ptr = unsafe { &mut *(self.ctrl_buf.host_ptr.add(128) as *mut AmdSignal) };
        let va = self.ctrl_buf.gpu_va() + 128;
        (ptr, va)
    }

    fn ring_doorbell(&mut self, packet_id: u64) {
        self.wptr().store(packet_id + 1, Ordering::Release);
        fence(Ordering::SeqCst);
        unsafe {
            (*self.doorbell_ptr).store(packet_id, Ordering::Release);
        }
        self.next_packet_id = packet_id + 1;
    }

    fn wait_signal(&self, timeout_ms: u32) -> Result<u64, RuntimeError> {
        let sig = unsafe { &*(self.ctrl_buf.host_ptr.add(128) as *const AmdSignal) };
        let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
        loop {
            if sig.value.load(Ordering::Acquire) == 0 {
                return Ok(self.rptr().load(Ordering::Acquire));
            }
            if Instant::now() >= deadline {
                return Err(RuntimeError::Timeout(
                    "GPU did not complete AQL packet before timeout",
                ));
            }
            std::hint::spin_loop();
        }
    }

    /// Submit a barrier-AND packet and wait for GPU CP completion (validates queue + doorbell).
    pub fn barrier_sync(&mut self, timeout_ms: u32) -> Result<u64, RuntimeError> {
        let idx = self.next_packet_id;
        let slot = (idx % AQL_RING_PACKETS) as usize;

        let (sig, sig_va) = self.signal_mut();
        sig.kind = AMD_SIGNAL_KIND_USER;
        sig.value.store(1, Ordering::Relaxed);
        sig.event_mailbox_ptr = 0;
        sig.event_id = 0;
        sig.start_ts = 0;
        sig.end_ts = 0;
        sig.queue_ptr = 0;

        unsafe {
            let pkt = &mut *(self.ring_buf.host_ptr.add(slot * 64) as *mut HsaBarrierAndPacket);
            pkt.reserved0 = 0;
            pkt.reserved1 = 0;
            pkt.dep_signal = [0; 5];
            pkt.reserved2 = 0;
            pkt.completion_signal = sig_va;
            // Write header LAST with release ordering.
            pkt.header.store(
                aql_header(HSA_PACKET_TYPE_BARRIER_AND, true),
                Ordering::Release,
            );
        }

        self.ring_doorbell(idx);
        self.wait_signal(timeout_ms)
    }

    /// Dispatch an RDNA4 kernel synchronously on this AQL queue.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_sync(
        &mut self,
        kernel: &Kernel,
        grid: [u32; 3],
        workgroup: [u16; 3],
        kernarg: Option<&[u8]>,
        timeout_ms: u32,
    ) -> Result<u64, RuntimeError> {
        // Optional kernarg buffer kept alive until dispatch completes.
        let kernarg_buf = if let Some(bytes) = kernarg {
            if !bytes.is_empty() {
                let buf = self.dev.alloc_buffer(bytes.len())?;
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), buf.host_ptr(), bytes.len());
                }
                fence(Ordering::SeqCst);
                Some(buf)
            } else {
                None
            }
        } else {
            None
        };

        let idx = self.next_packet_id;
        let slot = (idx % AQL_RING_PACKETS) as usize;

        let (sig, sig_va) = self.signal_mut();
        sig.kind = AMD_SIGNAL_KIND_USER;
        sig.value.store(1, Ordering::Relaxed);
        sig.event_mailbox_ptr = 0;
        sig.event_id = 0;
        sig.start_ts = 0;
        sig.end_ts = 0;
        sig.queue_ptr = 0;

        let dims: u16 = if grid[2] > 1 || workgroup[2] > 1 {
            3
        } else if grid[1] > 1 || workgroup[1] > 1 {
            2
        } else {
            1
        };

        unsafe {
            let pkt = &mut *(self.ring_buf.host_ptr.add(slot * 64) as *mut HsaKernelDispatchPacket);
            pkt.setup = dims;
            pkt.workgroup_size_x = workgroup[0];
            pkt.workgroup_size_y = workgroup[1];
            pkt.workgroup_size_z = workgroup[2];
            pkt.reserved0 = 0;
            pkt.grid_size_x = grid[0];
            pkt.grid_size_y = grid[1];
            pkt.grid_size_z = grid[2];
            pkt.private_segment_size = 0;
            pkt.group_segment_size = 0;
            pkt.kernel_object = kernel.descriptor_va();
            pkt.kernarg_address = kernarg_buf.as_ref().map_or(0, |b| b.gpu_va());
            pkt.reserved2 = 0;
            pkt.completion_signal = sig_va;
            // Write header LAST with release ordering.
            pkt.header.store(
                aql_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, true),
                Ordering::Release,
            );
        }

        self.ring_doorbell(idx);
        let rptr = self.wait_signal(timeout_ms)?;
        drop(kernarg_buf);
        Ok(rptr)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        let mut dargs = KfdIoctlDestroyQueueArgs {
            queue_id: self.queue_id,
            pad: 0,
        };
        let _ = kfd_ioctl(self.dev.ctx.kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &mut dargs);
        unsafe {
            munmap(self.doorbell_map, DOORBELL_MAP_SIZE);
        }
    }
}
