pub mod aql;
pub mod cpu;
pub mod kfd;
pub mod nv;
pub mod pm4;
pub mod topology;

/// Pre-recorded compute command buffer for zero-overhead replay (PM4 GPU or CPU).
pub enum CmdBuf {
    Pm4(pm4::Pm4CmdBuf),
    Cpu(cpu::CpuCmdBuf),
}

impl CmdBuf {
    pub fn dispatch_count(&self) -> u32 {
        match self {
            Self::Pm4(c) => c.dispatch_count(),
            Self::Cpu(c) => c.dispatch_count(),
        }
    }
}

use crate::aql::{
    aql_header, aql_header_scopes, AmdSignal, HsaBarrierAndPacket, HsaKernelDispatchPacket,
    AMD_SIGNAL_KIND_USER, HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_SYSTEM,
    HSA_PACKET_TYPE_BARRIER_AND, HSA_PACKET_TYPE_INVALID, HSA_PACKET_TYPE_KERNEL_DISPATCH,
};
use crate::kfd::*;
use crate::topology::{discover_gpus, GpuNodeInfo};
use spasm_isa::{rdna4, Arch, IsaError};
use std::ffi::CString;
use std::fmt;
use std::os::raw::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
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
    Unsupported(&'static str),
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
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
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
    va_next: AtomicU64,
    pub(crate) opened_gpus: Mutex<Vec<u32>>,
    pub(crate) signal_page: Mutex<Option<SignalPage>>,
}

impl Context {
    pub fn new() -> Result<Arc<Self>, RuntimeError> {
        let mut gpus = discover_gpus().unwrap_or_default();
        let mut kfd_fd: c_int = -1;
        let mut kfd_version = (0u32, 0u32);

        if !gpus.is_empty() {
            let path = CString::new("/dev/kfd").unwrap();
            if let Ok(fd) = open_rw_cloexec(&path) {
                let mut ver = KfdIoctlGetVersionArgs::default();
                if kfd_ioctl(fd, AMDKFD_IOC_GET_VERSION, &mut ver).is_ok() {
                    kfd_fd = fd;
                    kfd_version = (ver.major_version, ver.minor_version);
                } else {
                    unsafe {
                        close(fd);
                    }
                    gpus.clear();
                }
            } else {
                gpus.clear();
            }
        }

        for nv_gpu in nv::discover_nvidia_gpus() {
            gpus.push(nv_gpu);
        }

        if let Some(cpu_info) = cpu::discover_cpu() {
            gpus.push(cpu_info);
        }

        if gpus.is_empty() {
            return Err(RuntimeError::NoDevice);
        }

        Ok(Arc::new(Self {
            kfd_fd,
            kfd_version,
            gpus,
            va_next: AtomicU64::new(0),
            opened_gpus: Mutex::new(Vec::new()),
            signal_page: Mutex::new(None),
        }))
    }

    pub fn kfd_version(&self) -> (u32, u32) {
        self.kfd_version
    }

    pub fn gpus(&self) -> &[GpuNodeInfo] {
        &self.gpus
    }

    /// Query live free device memory in bytes for `index` (KFD VRAM/GTT on GPUs, `MemAvailable` on CPU).
    pub fn available_vram_bytes(&self, index: usize) -> Result<u64, RuntimeError> {
        let info = self.gpus.get(index).ok_or(RuntimeError::NoDevice)?;
        if info.is_cpu() {
            let avail = topology::system_mem_available();
            return Ok(if avail > 0 { avail } else { info.vram_bytes });
        }
        if info.is_nvidia() {
            return nv::query_available_vram(info.node_id, info.gpu_id).or(Ok(info.vram_bytes));
        }
        let mut args = KfdIoctlGetAvailableMemoryArgs {
            available: 0,
            gpu_id: info.gpu_id,
            pad: 0,
        };
        kfd_ioctl(self.kfd_fd, AMDKFD_IOC_AVAILABLE_MEMORY, &mut args)
            .map_err(|e| RuntimeError::Os("AMDKFD_IOC_AVAILABLE_MEMORY", e))?;
        if args.available == 0 && info.is_apu {
            return Ok(info.available_memory_apu());
        }
        Ok(args.available)
    }

    pub fn open_device(self: &Arc<Self>, index: usize) -> Result<Arc<Device>, RuntimeError> {
        let info = self.gpus.get(index).ok_or(RuntimeError::NoDevice)?.clone();
        Device::open(Arc::clone(self), info)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if self.kfd_fd >= 0 {
            if let Ok(mut guard) = self.signal_page.lock() {
                if let Some(mut sp) = guard.take() {
                    if !sp.mapped_gpus.is_empty() {
                        let mut unmap_args = KfdIoctlUnmapMemoryFromGpuArgs {
                            handle: sp.handle,
                            device_ids_array_ptr: sp.mapped_gpus.as_mut_ptr() as u64,
                            n_devices: sp.mapped_gpus.len() as u32,
                            n_success: 0,
                        };
                        let _ = kfd_ioctl(
                            self.kfd_fd,
                            AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU,
                            &mut unmap_args,
                        );
                    }
                    let mut free_args = KfdIoctlFreeMemoryOfGpuArgs { handle: sp.handle };
                    let _ = kfd_ioctl(
                        self.kfd_fd,
                        AMDKFD_IOC_FREE_MEMORY_OF_GPU,
                        &mut free_args,
                    );
                    unsafe {
                        if !sp.host_ptr.is_null() {
                            munmap(sp.host_ptr as *mut c_void, sp.size);
                        } else {
                            munmap(sp.gpu_va as *mut c_void, sp.size);
                        }
                    }
                }
            }
            unsafe {
                close(self.kfd_fd);
            }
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
    fn reserve(
        &mut self,
        shared_next: &AtomicU64,
        size: usize,
        align: usize,
    ) -> Result<u64, RuntimeError> {
        let align = align.max(4096) as u64;
        let size_u64 = align_up(size, 4096) as u64;
        let step = ((size_u64.max(align).max(0x20_0000)) + 0x1F_FFFF) & !0x1F_FFFF;

        let shared = shared_next.load(Ordering::Relaxed);
        if shared > self.next && shared < self.limit {
            self.next = shared;
        }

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
                shared_next.fetch_max(end, Ordering::Relaxed);
                return Ok(candidate);
            }
            // Region busy; jump past the colliding span and retry.
            let Some(next) = candidate.checked_add(step) else {
                return Err(RuntimeError::OutOfMemory("GPUVM VA overflow"));
            };
            self.next = next;
        }

        Err(RuntimeError::OutOfMemory(
            "failed to find free VA slot in GPUVM aperture",
        ))
    }
}

/// Semantic memory placement for GPU buffers (portable across vendors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MemKind {
    /// Fast device-local VRAM (on APUs/UMA, spills automatically to GPU-cached unified RAM).
    Device = 0,
    /// CPU-mappable VRAM (Resizable BAR) or GPU-cached unified RAM on APUs.
    DeviceVisible = 1,
    /// Pinned coherent uncached system RAM (staging, rings, sync).
    HostCoherent = 2,
    /// CPU+GPU cached shared RAM (APU GPU-L2-cached GTT / USM shared).
    HostCached = 3,
}

impl MemKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Device),
            1 => Some(Self::DeviceVisible),
            2 => Some(Self::HostCoherent),
            3 => Some(Self::HostCached),
            _ => None,
        }
    }
}

/// Queue engine class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum QueueKind {
    /// Compute queue (shader dispatches).
    Compute = 0,
    /// Dedicated DMA/copy queue (hardware SDMA / copy engine).
    Copy = 1,
}

impl QueueKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Compute),
            1 => Some(Self::Copy),
            _ => None,
        }
    }
}

pub(crate) struct SignalPage {
    pub(crate) handle: u64,
    pub(crate) gpu_va: u64,
    pub(crate) host_ptr: *mut u8,
    pub(crate) size: usize,
    pub(crate) registered: bool,
    pub(crate) mapped_gpus: Vec<u32>,
}

unsafe impl Send for SignalPage {}

/// An open GPU (KFD or NVIDIA) or host CPU device.
pub struct Device {
    ctx: Arc<Context>,
    info: GpuNodeInfo,
    drm_fd: c_int,
    va_alloc: Mutex<VaAllocator>,
    nv: Option<Arc<nv::NvDevice>>,
}

impl Device {
    fn open(ctx: Arc<Context>, info: GpuNodeInfo) -> Result<Arc<Self>, RuntimeError> {
        if info.is_cpu() {
            return Ok(Arc::new(Self {
                ctx,
                info,
                drm_fd: -1,
                va_alloc: Mutex::new(VaAllocator::new(0, 0)),
                nv: None,
            }));
        }
        if info.is_nvidia() {
            let nv_dev = nv::NvDevice::open(&info)?;
            return Ok(Arc::new(Self {
                ctx,
                info,
                drm_fd: -1,
                va_alloc: Mutex::new(VaAllocator::new(0, 0)),
                nv: Some(nv_dev),
            }));
        }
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
            default_policy: KFD_IOC_CACHE_POLICY_NONCOHERENT,
            alternate_policy: KFD_IOC_CACHE_POLICY_COHERENT,
            misc_process_flag: 0,
        };
        if let Err(e) = kfd_ioctl(ctx.kfd_fd, AMDKFD_IOC_SET_MEMORY_POLICY, &mut policy) {
            unsafe {
                close(drm_fd);
            }
            return Err(RuntimeError::Os("AMDKFD_IOC_SET_MEMORY_POLICY", e));
        }

        if let Ok(mut opened) = ctx.opened_gpus.lock() {
            if !opened.contains(&info.gpu_id) {
                opened.push(info.gpu_id);
            }
        }

        Ok(Arc::new(Self {
            ctx,
            info,
            drm_fd,
            va_alloc: Mutex::new(VaAllocator::new(ap.gpuvm_base, ap.gpuvm_limit)),
            nv: None,
        }))
    }

    pub fn info(&self) -> &GpuNodeInfo {
        &self.info
    }

    pub fn arch(&self) -> Option<Arch> {
        self.info.arch()
    }

    pub fn is_cpu(&self) -> bool {
        self.info.is_cpu()
    }

    pub fn is_nvidia(&self) -> bool {
        self.info.is_nvidia()
    }

    pub fn alloc_buffer(self: &Arc<Self>, size: usize) -> Result<GpuBuffer, RuntimeError> {
        self.alloc_buffer_ex(size, MemKind::HostCoherent)
    }

    fn alloc_cpu_buffer(self: &Arc<Self>, size: usize) -> Result<GpuBuffer, RuntimeError> {
        let alloc_size = align_up(size, 4096);
        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                alloc_size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(RuntimeError::Os("mmap(cpu buffer)", last_errno()));
        }
        Ok(GpuBuffer {
            dev: Arc::clone(self),
            handle: 0,
            gpu_va: ptr as u64,
            host_ptr: ptr as *mut u8,
            size: alloc_size,
            reserve_size: alloc_size,
            is_gtt: false,
            mapped_gpus: Mutex::new(Vec::new()),
            nv_buf: None,
        })
    }

    pub fn alloc_buffer_ex(
        self: &Arc<Self>,
        size: usize,
        kind: MemKind,
    ) -> Result<GpuBuffer, RuntimeError> {
        if size == 0 {
            return Err(RuntimeError::InvalidArg("buffer size must be > 0"));
        }
        if self.is_cpu() {
            return self.alloc_cpu_buffer(size);
        }
        if let Some(nv_dev) = &self.nv {
            let nb = nv_dev.alloc_buffer(size, kind)?;
            let gpu_va = nb.gpu_va;
            let host_ptr = nb.host_ptr;
            let actual_size = nb.size;
            return Ok(GpuBuffer {
                dev: Arc::clone(self),
                handle: 0,
                gpu_va,
                host_ptr,
                size: actual_size,
                reserve_size: actual_size,
                is_gtt: false,
                mapped_gpus: Mutex::new(Vec::new()),
                nv_buf: Some(nb),
            });
        }
        let gtt_cached_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let (flags, cpu_map, apu_gtt_fallback) = match kind {
            MemKind::Device => (
                KFD_IOC_ALLOC_MEM_FLAGS_VRAM
                    | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE,
                false,
                self.info.is_apu,
            ),
            MemKind::DeviceVisible => (
                KFD_IOC_ALLOC_MEM_FLAGS_VRAM
                    | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
                    | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE,
                true,
                self.info.is_apu,
            ),
            MemKind::HostCoherent => (
                KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
                    | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
                    | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE,
                true,
                false,
            ),
            MemKind::HostCached => (gtt_cached_flags, true, false),
        };
        let share_all = kind == MemKind::HostCoherent;
        match self.alloc_raw_ex(size, flags, cpu_map, false, share_all) {
            Ok(buf) => Ok(buf),
            Err(_) if apu_gtt_fallback => {
                self.alloc_raw_ex(size, gtt_cached_flags, cpu_map, false, false)
            }
            Err(e) => Err(e),
        }
    }

    pub(crate) fn alloc_raw(
        self: &Arc<Self>,
        size: usize,
        flags: u32,
        cpu_map: bool,
        double_map: bool,
    ) -> Result<GpuBuffer, RuntimeError> {
        self.alloc_raw_ex(size, flags, cpu_map, double_map, false)
    }

    pub(crate) fn alloc_raw_ex(
        self: &Arc<Self>,
        size: usize,
        flags: u32,
        cpu_map: bool,
        double_map: bool,
        share_all_gpus: bool,
    ) -> Result<GpuBuffer, RuntimeError> {
        let alloc_size = align_up(size, 4096);
        let reserve_size = if double_map {
            alloc_size * 2
        } else {
            alloc_size
        };

        // Align large GPUVM allocations to 2 MiB (or 64 KiB) boundaries so
        // amdgpu can populate 2 MiB huge PTEs / 64 KiB fragments and avoid
        // 4 KiB GPU TLB thrashing across multi-GiB model weight buffers.
        let va_align = if reserve_size >= (2 << 20) {
            2 << 20
        } else if reserve_size >= (64 << 10) {
            64 << 10
        } else {
            4096
        };
        let va = {
            let mut va_alloc = self.va_alloc.lock().unwrap();
            va_alloc.reserve(&self.ctx.va_next, reserve_size, va_align)?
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

        let is_gtt = (flags & KFD_IOC_ALLOC_MEM_FLAGS_GTT) != 0;
        let mut gpu_ids = vec![self.info.gpu_id];
        if share_all_gpus && is_gtt {
            if let Ok(opened) = self.ctx.opened_gpus.lock() {
                for &gid in opened.iter() {
                    if !gpu_ids.contains(&gid) {
                        gpu_ids.push(gid);
                    }
                }
            }
        }
        let mut map_args = KfdIoctlMapMemoryToGpuArgs {
            handle: args.handle,
            device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
            n_devices: gpu_ids.len() as u32,
            n_success: 0,
        };
        if let Err(e) = kfd_ioctl(self.ctx.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map_args) {
            if gpu_ids.len() > 1 {
                // Fall back to mapping only the owning GPU if multi-GPU map failed.
                gpu_ids.truncate(1);
                map_args.device_ids_array_ptr = gpu_ids.as_mut_ptr() as u64;
                map_args.n_devices = 1;
                map_args.n_success = 0;
                if let Err(e2) =
                    kfd_ioctl(self.ctx.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map_args)
                {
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
                    return Err(RuntimeError::Os("AMDKFD_IOC_MAP_MEMORY_TO_GPU", e2));
                }
            } else {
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
                    n_devices: gpu_ids.len() as u32,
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
            is_gtt,
            mapped_gpus: Mutex::new(gpu_ids),
            nv_buf: None,
        })
    }

    pub fn create_queue(self: &Arc<Self>) -> Result<Queue, RuntimeError> {
        Queue::new(Arc::clone(self), QueueKind::Compute)
    }

    pub fn create_queue_kind(self: &Arc<Self>, kind: QueueKind) -> Result<Queue, RuntimeError> {
        Queue::new(Arc::clone(self), kind)
    }

    pub fn create_sdma_queue(self: &Arc<Self>) -> Result<SdmaQueue, RuntimeError> {
        SdmaQueue::new(Arc::clone(self))
    }

    pub fn create_event(self: &Arc<Self>) -> Result<Event, RuntimeError> {
        Event::new(Arc::clone(self))
    }

    pub fn load_kernel(self: &Arc<Self>, bytecode: &[u8]) -> Result<Kernel, RuntimeError> {
        let l = spasm_isa::lower_detailed(bytecode)?;
        if let Some(dev_arch) = Arch::from_u32(self.info.gfx_target_version) {
            if !dev_arch.can_execute(l.arch) {
                return Err(RuntimeError::Isa(IsaError::UnsupportedArch(l.arch as u32)));
            }
        }
        if self.is_cpu() {
            let ck = cpu::CpuKernel::from_code(&l.code, l.lds_bytes)?;
            return Ok(Kernel {
                inner: KernelInner::Cpu(Arc::new(ck)),
                lds_bytes: l.lds_bytes,
            });
        }
        if let Some(nv_dev) = &self.nv {
            let nk = nv_dev.load_kernel(&l.words, l.vgpr_count, l.lds_bytes, l.kernarg_size)?;
            return Ok(Kernel {
                inner: KernelInner::Nv(nk),
                lds_bytes: l.lds_bytes,
            });
        }
        let code_obj = spasm_isa::build_code_object_for_arch_ex(
            l.arch,
            &l.words,
            l.vgpr_count,
            l.sgpr_count,
            l.lds_bytes,
            l.kernarg_size,
            l.kernel_flags,
        );
        let vram_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let gtt_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let rsrc3 = u32::from_le_bytes(code_obj[44..48].try_into().unwrap());
        let rsrc1 = u32::from_le_bytes(code_obj[48..52].try_into().unwrap());
        let rsrc2 = u32::from_le_bytes(code_obj[52..56].try_into().unwrap());
        let wave64 = (l.kernel_flags & rdna4::KERNEL_FLAG_WAVE64) != 0;
        let buf = self
            .alloc_raw(code_obj.len(), vram_flags, true, false)
            .or_else(|_| self.alloc_raw(code_obj.len(), gtt_flags, true, false))?;
        unsafe {
            ptr::copy_nonoverlapping(code_obj.as_ptr(), buf.host_ptr, code_obj.len());
        }
        fence(Ordering::SeqCst);
        Ok(Kernel {
            inner: KernelInner::Gpu {
                code_buf: buf,
                rsrc1,
                rsrc2,
                rsrc3,
                wave64,
            },
            lds_bytes: l.lds_bytes,
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if self.is_cpu() || self.is_nvidia() {
            return;
        }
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
    is_gtt: bool,
    mapped_gpus: Mutex<Vec<u32>>,
    nv_buf: Option<nv::NvBuffer>,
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

    pub(crate) fn ensure_mapped_on(&self, gpu_id: u32) -> bool {
        if self.dev.is_cpu() || !self.is_gtt {
            return self.dev.info.gpu_id == gpu_id;
        }
        let Ok(mut guard) = self.mapped_gpus.lock() else {
            return false;
        };
        if guard.contains(&gpu_id) {
            return true;
        }
        let mut ids = [gpu_id];
        let mut map_args = KfdIoctlMapMemoryToGpuArgs {
            handle: self.handle,
            device_ids_array_ptr: ids.as_mut_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        if kfd_ioctl(
            self.dev.ctx.kfd_fd,
            AMDKFD_IOC_MAP_MEMORY_TO_GPU,
            &mut map_args,
        )
        .is_ok()
        {
            guard.push(gpu_id);
            true
        } else {
            false
        }
    }

    pub(crate) fn into_signal_page(self) -> SignalPage {
        let mut md = std::mem::ManuallyDrop::new(self);
        let mapped_gpus = unsafe { ptr::read(&md.mapped_gpus) }
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        let sp = SignalPage {
            handle: md.handle,
            gpu_va: md.gpu_va,
            host_ptr: md.host_ptr,
            size: md.reserve_size,
            registered: false,
            mapped_gpus,
        };
        // Drop only the Arc<Device> reference; KFD handle + VA stay owned by Context::signal_page.
        unsafe {
            ptr::drop_in_place(&mut md.dev);
        }
        sp
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn upload(&self, offset: usize, src: &[u8]) -> Result<(), RuntimeError> {
        if self.host_ptr.is_null() {
            return Err(RuntimeError::InvalidArg("buffer is not CPU-mapped"));
        }
        let end = offset
            .checked_add(src.len())
            .ok_or(RuntimeError::InvalidArg("upload offset overflow"))?;
        if end > self.size {
            return Err(RuntimeError::InvalidArg("upload out of bounds"));
        }
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.host_ptr.add(offset), src.len());
        }
        fence(Ordering::SeqCst);
        if !self.dev.is_cpu() && !self.dev.info.is_apu && !src.is_empty() {
            // Drain PCIe BAR0 write-combining / HDP buffers on discrete GPUs.
            unsafe {
                let _ = ptr::read_volatile(self.host_ptr.add(offset));
            }
        }
        Ok(())
    }

    pub fn download(&self, offset: usize, dst: &mut [u8]) -> Result<(), RuntimeError> {
        if self.host_ptr.is_null() {
            return Err(RuntimeError::InvalidArg("buffer is not CPU-mapped"));
        }
        let end = offset
            .checked_add(dst.len())
            .ok_or(RuntimeError::InvalidArg("download offset overflow"))?;
        if end > self.size {
            return Err(RuntimeError::InvalidArg("download out of bounds"));
        }
        fence(Ordering::Acquire);
        unsafe {
            ptr::copy_nonoverlapping(self.host_ptr.add(offset), dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    pub fn memset(&self, offset: usize, value: u8, len: usize) -> Result<(), RuntimeError> {
        if self.host_ptr.is_null() {
            return Err(RuntimeError::InvalidArg("buffer is not CPU-mapped"));
        }
        let end = offset
            .checked_add(len)
            .ok_or(RuntimeError::InvalidArg("memset offset overflow"))?;
        if end > self.size {
            return Err(RuntimeError::InvalidArg("memset out of bounds"));
        }
        unsafe {
            ptr::write_bytes(self.host_ptr.add(offset), value, len);
        }
        fence(Ordering::SeqCst);
        if !self.dev.is_cpu() && !self.dev.info.is_apu && len > 0 {
            // Drain PCIe BAR0 write-combining / HDP buffers on discrete GPUs.
            unsafe {
                let _ = ptr::read_volatile(self.host_ptr.add(offset));
            }
        }
        Ok(())
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if self.nv_buf.is_some() {
            // NvBuffer's own Drop unmaps GPU/CPU VA and frees the RM handle.
            return;
        }
        if self.dev.is_cpu() {
            unsafe {
                munmap(self.host_ptr as *mut c_void, self.reserve_size);
            }
            return;
        }
        let mut gpu_ids = self
            .mapped_gpus
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| vec![self.dev.info.gpu_id]);
        if !gpu_ids.is_empty() {
            let mut unmap = KfdIoctlUnmapMemoryFromGpuArgs {
                handle: self.handle,
                device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
                n_devices: gpu_ids.len() as u32,
                n_success: 0,
            };
            let _ = kfd_ioctl(
                self.dev.ctx.kfd_fd,
                AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU,
                &mut unmap,
            );
        }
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

enum KernelInner {
    Gpu {
        code_buf: GpuBuffer,
        rsrc1: u32,
        rsrc2: u32,
        rsrc3: u32,
        wave64: bool,
    },
    Cpu(Arc<cpu::CpuKernel>),
    Nv(nv::NvKernel),
}

pub struct Kernel {
    inner: KernelInner,
    lds_bytes: u32,
}

impl Kernel {
    pub fn descriptor_va(&self) -> u64 {
        match &self.inner {
            KernelInner::Gpu { code_buf, .. } => code_buf.gpu_va(),
            KernelInner::Cpu(ck) => ck.entry_va(),
            KernelInner::Nv(nk) => nk.code_buf.gpu_va,
        }
    }

    pub fn code_entry_va(&self) -> u64 {
        match &self.inner {
            KernelInner::Gpu { code_buf, .. } => code_buf.gpu_va() + rdna4::CODE_ENTRY_OFFSET as u64,
            KernelInner::Cpu(ck) => ck.entry_va(),
            KernelInner::Nv(nk) => nk.code_buf.gpu_va,
        }
    }

    pub fn lds_bytes(&self) -> u32 {
        self.lds_bytes
    }

    pub fn rsrc1(&self) -> u32 {
        match &self.inner {
            KernelInner::Gpu { rsrc1, .. } => *rsrc1,
            KernelInner::Cpu(_) | KernelInner::Nv(_) => 0,
        }
    }

    pub fn rsrc2(&self) -> u32 {
        match &self.inner {
            KernelInner::Gpu { rsrc2, .. } => *rsrc2,
            KernelInner::Cpu(_) | KernelInner::Nv(_) => 0,
        }
    }

    pub fn rsrc3(&self) -> u32 {
        match &self.inner {
            KernelInner::Gpu { rsrc3, .. } => *rsrc3,
            KernelInner::Cpu(_) | KernelInner::Nv(_) => 0,
        }
    }

    pub fn is_wave64(&self) -> bool {
        match &self.inner {
            KernelInner::Gpu { wave64, .. } => *wave64,
            KernelInner::Cpu(_) | KernelInner::Nv(_) => false,
        }
    }

    pub(crate) fn as_cpu(&self) -> Option<&Arc<cpu::CpuKernel>> {
        match &self.inner {
            KernelInner::Cpu(ck) => Some(ck),
            _ => None,
        }
    }

    pub(crate) fn as_nv(&self) -> Option<&nv::NvKernel> {
        match &self.inner {
            KernelInner::Nv(nk) => Some(nk),
            _ => None,
        }
    }
}

/// User-mode execution queue (PM4 compute, HSA AQL compute, SDMA copy, NVIDIA GPFIFO, or host CPU pool).
pub enum Queue {
    Aql(AqlQueue),
    Pm4(pm4::Pm4Queue),
    Copy(SdmaQueue),
    Cpu(cpu::CpuQueue),
    Nv(nv::NvQueue),
}

impl Queue {
    fn new(dev: Arc<Device>, kind: QueueKind) -> Result<Self, RuntimeError> {
        if dev.is_cpu() {
            return Ok(Self::Cpu(cpu::CpuQueue::new(kind, dev.info.cu_count)));
        }
        if let Some(nv_dev) = &dev.nv {
            return Ok(Self::Nv(nv::NvQueue::new(Arc::clone(nv_dev), kind)?));
        }
        match kind {
            QueueKind::Compute => {
                let force_aql = std::env::var("SPASM_QUEUE")
                    .map(|v| v.eq_ignore_ascii_case("aql"))
                    .unwrap_or(false);
                if force_aql {
                    Ok(Self::Aql(AqlQueue::new(dev)?))
                } else {
                    Ok(Self::Pm4(pm4::Pm4Queue::new(dev)?))
                }
            }
            QueueKind::Copy => Ok(Self::Copy(SdmaQueue::new(dev)?)),
        }
    }

    pub fn flush(&mut self) {
        match self {
            Self::Aql(q) => q.flush(),
            Self::Pm4(q) => q.flush(),
            Self::Copy(q) => q.flush(),
            Self::Cpu(q) => q.flush(),
            Self::Nv(q) => q.flush(),
        }
    }

    pub fn barrier_sync(&mut self, timeout_ms: u32) -> Result<u64, RuntimeError> {
        match self {
            Self::Aql(q) => q.barrier_sync(timeout_ms),
            Self::Pm4(q) => q.barrier_sync(timeout_ms),
            Self::Copy(q) => {
                q.sync(timeout_ms)?;
                Ok(0)
            }
            Self::Cpu(q) => {
                q.sync(timeout_ms)?;
                Ok(0)
            }
            Self::Nv(q) => {
                q.sync(timeout_ms)?;
                Ok(0)
            }
        }
    }

    pub fn sync(&mut self, timeout_ms: u32) -> Result<(), RuntimeError> {
        match self {
            Self::Aql(q) => q.sync(timeout_ms),
            Self::Pm4(q) => q.sync(timeout_ms),
            Self::Copy(q) => q.sync(timeout_ms),
            Self::Cpu(q) => q.sync(timeout_ms),
            Self::Nv(q) => q.sync(timeout_ms),
        }
    }

    pub fn record_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        match self {
            Self::Aql(q) => q.record_event(ev),
            Self::Pm4(q) => q.record_event(ev),
            Self::Copy(q) => q.record_event(ev),
            Self::Cpu(q) => q.record_event(ev),
            Self::Nv(q) => q.record_event(ev),
        }
    }

    pub fn wait_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        match self {
            Self::Aql(q) => q.wait_event(ev),
            Self::Pm4(q) => q.wait_event(ev),
            Self::Copy(q) => q.wait_event(ev),
            Self::Cpu(q) => q.wait_event(ev),
            Self::Nv(q) => q.wait_event(ev),
        }
    }

    pub fn copy(&mut self, dst_va: u64, src_va: u64, size: usize) -> Result<(), RuntimeError> {
        match self {
            Self::Copy(q) => q.copy(dst_va, src_va, size),
            Self::Cpu(q) => q.copy(dst_va, src_va, size),
            Self::Nv(q) => q.copy(dst_va, src_va, size),
            Self::Aql(_) | Self::Pm4(_) => {
                Err(RuntimeError::Unsupported("queue copy requires SPASM_QUEUE_COPY"))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_async(
        &mut self,
        kernel: &Kernel,
        groups: [u32; 3],
        workgroup: [u16; 3],
        dynamic_lds_bytes: u32,
        kernarg: Option<&[u8]>,
    ) -> Result<(), RuntimeError> {
        self.dispatch_async_ex(kernel, groups, workgroup, dynamic_lds_bytes, kernarg, true, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_async_ex(
        &mut self,
        kernel: &Kernel,
        groups: [u32; 3],
        workgroup: [u16; 3],
        dynamic_lds_bytes: u32,
        kernarg: Option<&[u8]>,
        barrier: bool,
        defer_doorbell: bool,
    ) -> Result<(), RuntimeError> {
        match self {
            Self::Aql(q) => q.dispatch_async_ex(kernel, groups, workgroup, dynamic_lds_bytes, kernarg, barrier, defer_doorbell),
            Self::Pm4(q) => q.dispatch_async_ex(kernel, groups, workgroup, dynamic_lds_bytes, kernarg, barrier, defer_doorbell),
            Self::Nv(q) => {
                let nk = kernel
                    .as_nv()
                    .ok_or(RuntimeError::InvalidArg("non-NVIDIA kernel dispatched on NVIDIA queue"))?;
                q.dispatch_async_ex(nk, groups, workgroup, dynamic_lds_bytes, kernarg, barrier, defer_doorbell)
            }
            Self::Cpu(q) => {
                let ck = kernel
                    .as_cpu()
                    .ok_or(RuntimeError::InvalidArg("GPU kernel dispatched on CPU queue"))?;
                q.dispatch(ck, groups, kernarg)
            }
            Self::Copy(_) => Err(RuntimeError::Unsupported("dispatch requires SPASM_QUEUE_COMPUTE")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_sync(
        &mut self,
        kernel: &Kernel,
        groups: [u32; 3],
        workgroup: [u16; 3],
        kernarg: Option<&[u8]>,
        timeout_ms: u32,
    ) -> Result<u64, RuntimeError> {
        match self {
            Self::Aql(q) => q.dispatch_sync(kernel, groups, workgroup, kernarg, timeout_ms),
            Self::Pm4(q) => q.dispatch_sync(kernel, groups, workgroup, kernarg, timeout_ms),
            Self::Nv(q) => {
                let nk = kernel
                    .as_nv()
                    .ok_or(RuntimeError::InvalidArg("non-NVIDIA kernel dispatched on NVIDIA queue"))?;
                q.dispatch_async_ex(nk, groups, workgroup, 0, kernarg, true, false)?;
                q.sync(timeout_ms)?;
                Ok(0)
            }
            Self::Cpu(q) => {
                let ck = kernel
                    .as_cpu()
                    .ok_or(RuntimeError::InvalidArg("GPU kernel dispatched on CPU queue"))?;
                q.dispatch(ck, groups, kernarg)?;
                Ok(0)
            }
            Self::Copy(_) => Err(RuntimeError::Unsupported("dispatch requires SPASM_QUEUE_COMPUTE")),
        }
    }

    pub fn capture_begin(&mut self) -> Result<(), RuntimeError> {
        match self {
            Self::Aql(_) | Self::Copy(_) | Self::Nv(_) => Err(RuntimeError::Unsupported("capture requires PM4 or CPU compute queue")),
            Self::Pm4(q) => q.capture_begin(),
            Self::Cpu(q) => q.capture_begin(),
        }
    }

    pub fn capture_end(&mut self) -> Result<Option<CmdBuf>, RuntimeError> {
        match self {
            Self::Aql(_) | Self::Copy(_) | Self::Nv(_) => Ok(None),
            Self::Pm4(q) => Ok(q.capture_end()?.map(CmdBuf::Pm4)),
            Self::Cpu(q) => Ok(q.capture_end()?.map(CmdBuf::Cpu)),
        }
    }

    pub fn replay(&mut self, cmdbuf: &CmdBuf) -> Result<(), RuntimeError> {
        match (self, cmdbuf) {
            (Self::Pm4(q), CmdBuf::Pm4(c)) => q.replay(c),
            (Self::Cpu(q), CmdBuf::Cpu(c)) => q.replay(c),
            _ => Err(RuntimeError::InvalidArg("cmdbuf/queue device mismatch")),
        }
    }
}

const AQL_RING_SIZE: usize = 1024 * 1024; // 16384 packets of 64 bytes
const AQL_RING_PACKETS: u64 = (AQL_RING_SIZE / 64) as u64;
const KERNARG_RING_SIZE: usize = 4 * 1024 * 1024; // 4 MiB zero-syscall kernarg arena
const DOORBELL_MAP_SIZE: usize = 8192; // 2 pages on GFX10/11/12

/// User-mode HSA AQL compute queue on `/dev/kfd` with persistent kernarg ring.
pub struct AqlQueue {
    dev: Arc<Device>,
    queue_id: u32,
    doorbell_map: *mut c_void,
    doorbell_ptr: *const AtomicU64,
    next_packet_id: u64,
    in_flight: u64,
    unflushed_packets: u64,
    kernarg_cursor: usize,
    // Backing buffers MUST live longer than `queue_id` (destroyed first in Drop).
    ring_buf: GpuBuffer,
    ctrl_buf: GpuBuffer, // [0..8] wptr, [64..72] rptr, [128..192] AmdSignal
    kernarg_buf: GpuBuffer,
    _eop_buf: GpuBuffer,
    _cwsr_buf: GpuBuffer,
}

unsafe impl Send for AqlQueue {}

impl AqlQueue {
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

        // 2b. Persistent 4 MiB coherent GTT kernarg ring (avoids discrete GPU PCIe BAR0 HDP buffering).
        let kernarg_buf = dev.alloc_raw(KERNARG_RING_SIZE, gtt_flags, true, false)?;

        // 3. EOP (End-of-Pipe) buffer in VRAM (4 KiB), falling back to GTT on APUs if needed.
        let eop_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let eop_buf = dev
            .alloc_raw(4096, eop_flags, false, false)
            .or_else(|_| dev.alloc_raw(4096, gtt_flags, false, false))?;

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
            in_flight: 0,
            unflushed_packets: 0,
            kernarg_cursor: 0,
            ring_buf,
            ctrl_buf,
            kernarg_buf,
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

    /// Flush any batched AQL packets to the GPU Command Processor with a single doorbell write.
    pub fn flush(&mut self) {
        if self.unflushed_packets == 0 {
            return;
        }
        let last_pkt_id = self.next_packet_id - 1;
        self.wptr().store(self.next_packet_id, Ordering::Release);
        fence(Ordering::SeqCst);
        unsafe {
            (*self.doorbell_ptr).store(last_pkt_id, Ordering::Release);
        }
        self.unflushed_packets = 0;
    }

    fn finish_packet(&mut self, packet_id: u64, defer_doorbell: bool) {
        self.next_packet_id = packet_id + 1;
        self.in_flight += 1;
        self.unflushed_packets += 1;
        if !defer_doorbell || self.unflushed_packets >= 64 {
            self.flush();
        }
    }

    fn wait_signal(&self, timeout_ms: u32) -> Result<u64, RuntimeError> {
        let sig = unsafe { &*(self.ctrl_buf.host_ptr.add(128) as *const AmdSignal) };
        let start = Instant::now();
        let deadline = start + Duration::from_millis(timeout_ms as u64);
        let spin_until = start + Duration::from_micros(50);
        let mut spins: u32 = 0;
        let mut sleeping = false;
        loop {
            if sig.value.load(Ordering::Acquire) == 0 {
                return Ok(self.rptr().load(Ordering::Acquire));
            }
            if sleeping {
                if Instant::now() >= deadline {
                    return Err(RuntimeError::Timeout(
                        "GPU did not complete AQL packet before timeout",
                    ));
                }
                std::thread::sleep(Duration::from_micros(100));
                continue;
            }
            spins = spins.wrapping_add(1);
            if (spins & 63) == 0 {
                let now = Instant::now();
                if now >= deadline {
                    return Err(RuntimeError::Timeout(
                        "GPU did not complete AQL packet before timeout",
                    ));
                }
                if now >= spin_until {
                    sleeping = true;
                    continue;
                }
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

        self.finish_packet(idx, false);
        let rptr = self.wait_signal(timeout_ms)?;
        self.in_flight = 0;
        self.kernarg_cursor = 0;
        Ok(rptr)
    }

    /// Wait until all previously submitted async packets on this queue complete.
    pub fn sync(&mut self, timeout_ms: u32) -> Result<(), RuntimeError> {
        if self.in_flight == 0 {
            return Ok(());
        }
        self.barrier_sync(timeout_ms)?;
        Ok(())
    }

    /// Enqueue a kernel dispatch asynchronously using the persistent kernarg ring (zero syscalls).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_async(
        &mut self,
        kernel: &Kernel,
        groups: [u32; 3],
        workgroup: [u16; 3],
        dynamic_lds_bytes: u32,
        kernarg: Option<&[u8]>,
    ) -> Result<(), RuntimeError> {
        self.dispatch_async_ex(kernel, groups, workgroup, dynamic_lds_bytes, kernarg, true, false)
    }

    /// Enqueue a kernel dispatch asynchronously with explicit barrier and doorbell batching control.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_async_ex(
        &mut self,
        kernel: &Kernel,
        groups: [u32; 3],
        workgroup: [u16; 3],
        dynamic_lds_bytes: u32,
        kernarg: Option<&[u8]>,
        barrier: bool,
        defer_doorbell: bool,
    ) -> Result<(), RuntimeError> {
        let arg_bytes = kernarg.unwrap_or(&[]);
        let arg_aligned = align_up(arg_bytes.len(), 128);
        if arg_aligned > KERNARG_RING_SIZE {
            return Err(RuntimeError::InvalidArg("kernarg exceeds kernarg ring size"));
        }

        // Wrap kernarg ring only after full SYSTEM-scope barrier_sync so GPU L2 has no stale lines.
        if arg_aligned > 0 && self.kernarg_cursor + arg_aligned > KERNARG_RING_SIZE {
            self.barrier_sync(120_000)?;
            self.kernarg_cursor = 0;
        } else if self.in_flight >= AQL_RING_PACKETS - 4 {
            self.sync(120_000)?;
        }

        let kernarg_va = if !arg_bytes.is_empty() {
            let off = self.kernarg_cursor;
            unsafe {
                ptr::copy_nonoverlapping(
                    arg_bytes.as_ptr(),
                    self.kernarg_buf.host_ptr.add(off),
                    arg_bytes.len(),
                );
            }
            self.kernarg_cursor += arg_aligned;
            self.kernarg_buf.gpu_va() + off as u64
        } else {
            0
        };

        let idx = self.next_packet_id;
        let slot = (idx % AQL_RING_PACKETS) as usize;

        let wg_x = workgroup[0].max(1);
        let wg_y = workgroup[1].max(1);
        let wg_z = workgroup[2].max(1);
        let dims: u16 = if groups[2] > 1 || wg_z > 1 {
            3
        } else if groups[1] > 1 || wg_y > 1 {
            2
        } else {
            1
        };

        let total_lds = kernel.lds_bytes().saturating_add(dynamic_lds_bytes);

        unsafe {
            let pkt = &mut *(self.ring_buf.host_ptr.add(slot * 64) as *mut HsaKernelDispatchPacket);
            pkt.setup = dims;
            pkt.workgroup_size_x = wg_x;
            pkt.workgroup_size_y = wg_y;
            pkt.workgroup_size_z = wg_z;
            pkt.reserved0 = 0;
            pkt.grid_size_x = groups[0].max(1).saturating_mul(wg_x as u32);
            pkt.grid_size_y = groups[1].max(1).saturating_mul(wg_y as u32);
            pkt.grid_size_z = groups[2].max(1).saturating_mul(wg_z as u32);
            pkt.private_segment_size = 0;
            pkt.group_segment_size = total_lds;
            pkt.kernel_object = kernel.descriptor_va();
            pkt.kernarg_address = kernarg_va;
            pkt.reserved2 = 0;
            pkt.completion_signal = 0;
            let (pkt_barrier, acq_scope, rel_scope) = if self.in_flight == 0 {
                (true, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_AGENT)
            } else if barrier {
                (true, HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT)
            } else {
                (false, HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_NONE)
            };
            pkt.header.store(
                aql_header_scopes(
                    HSA_PACKET_TYPE_KERNEL_DISPATCH,
                    pkt_barrier,
                    acq_scope,
                    rel_scope,
                ),
                Ordering::Release,
            );
        }

        self.finish_packet(idx, defer_doorbell);
        Ok(())
    }

    /// Dispatch an RDNA4 kernel synchronously on this AQL queue (single-packet completion signal).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_sync(
        &mut self,
        kernel: &Kernel,
        groups: [u32; 3],
        workgroup: [u16; 3],
        kernarg: Option<&[u8]>,
        timeout_ms: u32,
    ) -> Result<u64, RuntimeError> {
        let arg_bytes = kernarg.unwrap_or(&[]);
        let arg_aligned = align_up(arg_bytes.len(), 128);
        if arg_aligned > KERNARG_RING_SIZE {
            return Err(RuntimeError::InvalidArg("kernarg exceeds kernarg ring size"));
        }
        if arg_aligned > 0 && self.kernarg_cursor + arg_aligned > KERNARG_RING_SIZE {
            self.barrier_sync(timeout_ms)?;
            self.kernarg_cursor = 0;
        } else if self.in_flight >= AQL_RING_PACKETS - 4 {
            self.sync(timeout_ms)?;
        }
        let kernarg_va = if !arg_bytes.is_empty() {
            let off = self.kernarg_cursor;
            unsafe {
                ptr::copy_nonoverlapping(
                    arg_bytes.as_ptr(),
                    self.kernarg_buf.host_ptr.add(off),
                    arg_bytes.len(),
                );
            }
            self.kernarg_cursor += arg_aligned;
            self.kernarg_buf.gpu_va() + off as u64
        } else {
            0
        };
        let idx = self.next_packet_id;
        let slot = (idx % AQL_RING_PACKETS) as usize;
        let wg_x = workgroup[0].max(1);
        let wg_y = workgroup[1].max(1);
        let wg_z = workgroup[2].max(1);
        let dims: u16 = if groups[2] > 1 || wg_z > 1 { 3 } else if groups[1] > 1 || wg_y > 1 { 2 } else { 1 };
        let (sig, sig_va) = self.signal_mut();
        sig.kind = AMD_SIGNAL_KIND_USER;
        sig.value.store(1, Ordering::Relaxed);
        sig.event_mailbox_ptr = 0;
        sig.event_id = 0;
        sig.start_ts = 0;
        sig.end_ts = 0;
        sig.queue_ptr = 0;
        unsafe {
            let pkt = &mut *(self.ring_buf.host_ptr.add(slot * 64) as *mut HsaKernelDispatchPacket);
            pkt.setup = dims;
            pkt.workgroup_size_x = wg_x;
            pkt.workgroup_size_y = wg_y;
            pkt.workgroup_size_z = wg_z;
            pkt.reserved0 = 0;
            pkt.grid_size_x = groups[0].max(1).saturating_mul(wg_x as u32);
            pkt.grid_size_y = groups[1].max(1).saturating_mul(wg_y as u32);
            pkt.grid_size_z = groups[2].max(1).saturating_mul(wg_z as u32);
            pkt.private_segment_size = 0;
            pkt.group_segment_size = kernel.lds_bytes();
            pkt.kernel_object = kernel.descriptor_va();
            pkt.kernarg_address = kernarg_va;
            pkt.reserved2 = 0;
            pkt.completion_signal = sig_va;
            pkt.header.store(
                aql_header_scopes(
                    HSA_PACKET_TYPE_KERNEL_DISPATCH,
                    true,
                    HSA_FENCE_SCOPE_SYSTEM,
                    HSA_FENCE_SCOPE_SYSTEM,
                ),
                Ordering::Release,
            );
        }
        self.finish_packet(idx, false);
        let rptr = self.wait_signal(timeout_ms)?;
        self.in_flight = 0;
        self.kernarg_cursor = 0;
        Ok(rptr)
    }

    pub fn record_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        self.barrier_sync(120_000)?;
        let seq = ev.next_target()?;
        ev.signal_host(seq);
        Ok(())
    }

    pub fn wait_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        ev.sync(120_000)
    }
}

/// Coherent GTT GPU timeline event for zero-CPU-stall PM4 / SDMA synchronization.
pub struct Event {
    _dev: Arc<Device>,
    buf: GpuBuffer,
    target_seq: AtomicU32,
}

unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    fn new(dev: Arc<Device>) -> Result<Self, RuntimeError> {
        let buf = if dev.is_cpu() {
            dev.alloc_cpu_buffer(4096)?
        } else if dev.is_nvidia() {
            dev.alloc_buffer_ex(4096, MemKind::HostCoherent)?
        } else {
            let gtt_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
                | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
                | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
                | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
            dev.alloc_raw_ex(4096, gtt_flags, true, false, true)?
        };
        unsafe {
            ptr::write_bytes(buf.host_ptr, 0, 4096);
        }
        Ok(Self {
            _dev: dev,
            buf,
            target_seq: AtomicU32::new(0),
        })
    }

    #[inline]
    pub(crate) fn ensure_mapped_on(&self, gpu_id: u32) -> bool {
        self.buf.ensure_mapped_on(gpu_id)
    }

    #[inline]
    pub(crate) fn gpu_va(&self) -> u64 {
        self.buf.gpu_va()
    }

    #[inline]
    pub(crate) fn fence_atomic(&self) -> &AtomicU32 {
        unsafe { &*(self.buf.host_ptr as *const AtomicU32) }
    }

    #[inline]
    pub(crate) fn target(&self) -> u32 {
        self.target_seq.load(Ordering::Acquire)
    }

    pub(crate) fn next_target(&self) -> Result<u32, RuntimeError> {
        let cur = self.target_seq.load(Ordering::Acquire);
        if cur == u32::MAX {
            self.sync(120_000)?;
            self.fence_atomic().store(0, Ordering::Release);
            self.target_seq.store(1, Ordering::Release);
            return Ok(1);
        }
        let next = cur + 1;
        self.target_seq.store(next, Ordering::Release);
        Ok(next)
    }

    #[inline]
    pub(crate) fn signal_host(&self, seq: u32) {
        self.fence_atomic().store(seq, Ordering::Release);
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        let t = self.target();
        t == 0 || self.fence_atomic().load(Ordering::Acquire) >= t
    }

    pub fn sync(&self, timeout_ms: u32) -> Result<(), RuntimeError> {
        let t = self.target();
        if t == 0 {
            return Ok(());
        }
        let f = self.fence_atomic();
        let start = Instant::now();
        let deadline = start + Duration::from_millis(timeout_ms as u64);
        let spin_until = start + Duration::from_micros(50);
        let mut spins: u32 = 0;
        let mut sleeping = false;
        loop {
            if f.load(Ordering::Acquire) >= t {
                return Ok(());
            }
            if sleeping {
                if Instant::now() >= deadline {
                    return Err(RuntimeError::Timeout(
                        "GPU event did not complete before timeout",
                    ));
                }
                std::thread::sleep(Duration::from_micros(100));
                continue;
            }
            spins = spins.wrapping_add(1);
            if (spins & 63) == 0 {
                let now = Instant::now();
                if now >= deadline {
                    return Err(RuntimeError::Timeout(
                        "GPU event did not complete before timeout",
                    ));
                }
                if now >= spin_until {
                    sleeping = true;
                    continue;
                }
            }
            std::hint::spin_loop();
        }
    }
}

impl Drop for AqlQueue {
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

const SDMA_RING_SIZE: usize = 256 * 1024; // 256 KiB SDMA ring
const SDMA_RING_DWORDS: u64 = (SDMA_RING_SIZE / 4) as u64;
const SDMA_MAX_COPY_BYTES: usize = (1 << 22) - 4096; // < 4 MiB per SDMA linear copy packet
const SDMA_OP_NOP: u32 = 0;
const SDMA_OP_COPY: u32 = 1;
const SDMA_OP_FENCE: u32 = 5;
const SDMA_OP_POLL_REGMEM: u32 = 8;
const SDMA_FENCE_MTYPE_UC: u32 = 3 << 16;
const SDMA_POLL_MEM_SPACE: u32 = 1 << 31;
const SDMA_POLL_FUNC_GE: u32 = 5 << 28;
const SDMA_POLL_DW5_INFINITE: u32 = (0xFFF << 16) | 10;

/// User-mode KFD hardware SDMA queue (SDMA 7.0 on RDNA4) for full-rate PCIe DMA copies.
pub struct SdmaQueue {
    dev: Arc<Device>,
    queue_id: u32,
    doorbell_map: *mut c_void,
    doorbell_ptr: *const AtomicU64,
    wptr_dwords: u64,
    last_synced_wptr: u64,
    next_seq: u32,
    pending_seq: u32,
    ring_buf: GpuBuffer,
    ctrl_buf: GpuBuffer, // [0..8] wptr (bytes), [64..72] rptr (bytes), [128..132] fence u32
}

unsafe impl Send for SdmaQueue {}

impl SdmaQueue {
    fn new(dev: Arc<Device>) -> Result<Self, RuntimeError> {
        let gtt_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;

        let ring_buf = dev.alloc_raw(SDMA_RING_SIZE, gtt_flags, true, false)?;
        unsafe {
            ptr::write_bytes(ring_buf.host_ptr, 0, SDMA_RING_SIZE);
        }

        let ctrl_buf = dev.alloc_raw(4096, gtt_flags, true, false)?;
        unsafe {
            ptr::write_bytes(ctrl_buf.host_ptr, 0, 4096);
        }

        let mut qargs = KfdIoctlCreateQueueArgs {
            ring_base_address: ring_buf.gpu_va(),
            write_pointer_address: ctrl_buf.gpu_va(),
            read_pointer_address: ctrl_buf.gpu_va() + 64,
            doorbell_offset: 0,
            ring_size: SDMA_RING_SIZE as u32,
            gpu_id: dev.info.gpu_id,
            queue_type: KFD_IOC_QUEUE_TYPE_SDMA,
            queue_percentage: KFD_MAX_QUEUE_PERCENTAGE,
            queue_priority: 7,
            queue_id: 0,
            eop_buffer_address: 0,
            eop_buffer_size: 0,
            ctx_save_restore_address: 0,
            ctx_save_restore_size: 0,
            ctl_stack_size: 0,
            sdma_engine_id: 0,
            metadata_ring_size: 0,
        };
        kfd_ioctl(dev.ctx.kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &mut qargs)
            .map_err(|e| RuntimeError::Os("AMDKFD_IOC_CREATE_QUEUE(SDMA)", e))?;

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
            return Err(RuntimeError::Os("mmap(kfd sdma doorbell)", err));
        }
        let doorbell_ptr = unsafe { (db_map as *const u8).add(db_in_page) as *const AtomicU64 };

        Ok(Self {
            dev,
            queue_id: qargs.queue_id,
            doorbell_map: db_map,
            doorbell_ptr,
            wptr_dwords: 0,
            last_synced_wptr: 0,
            next_seq: 1,
            pending_seq: 0,
            ring_buf,
            ctrl_buf,
        })
    }

    #[inline]
    fn write_dw(&mut self, val: u32) {
        let slot = (self.wptr_dwords % SDMA_RING_DWORDS) as usize;
        unsafe {
            ptr::write_volatile((self.ring_buf.host_ptr as *mut u32).add(slot), val);
        }
        self.wptr_dwords += 1;
    }

    #[inline]
    fn ensure_contiguous(&mut self, need_dwords: u64) {
        let rem = SDMA_RING_DWORDS - (self.wptr_dwords % SDMA_RING_DWORDS);
        if rem < need_dwords {
            for _ in 0..rem {
                self.write_dw(SDMA_OP_NOP);
            }
        }
    }

    #[inline]
    fn emit_fence_packet(&mut self, fence_va: u64, seq: u32) {
        self.ensure_contiguous(4);
        let hdr = if self.dev.arch().is_some_and(Arch::is_gcn5) {
            SDMA_OP_FENCE
        } else {
            SDMA_OP_FENCE | SDMA_FENCE_MTYPE_UC
        };
        self.write_dw(hdr);
        self.write_dw(fence_va as u32);
        self.write_dw((fence_va >> 32) as u32);
        self.write_dw(seq);
    }

    #[inline]
    fn emit_poll_mem_ge(&mut self, addr: u64, val: u32) {
        self.ensure_contiguous(6);
        self.write_dw(SDMA_OP_POLL_REGMEM | SDMA_POLL_MEM_SPACE | SDMA_POLL_FUNC_GE);
        self.write_dw(addr as u32);
        self.write_dw((addr >> 32) as u32);
        self.write_dw(val);
        self.write_dw(0xFFFF_FFFF);
        self.write_dw(SDMA_POLL_DW5_INFINITE);
    }

    #[inline]
    fn ring_doorbell(&mut self) {
        let wptr_bytes = self.wptr_dwords * 4;
        let wptr = unsafe { &*(self.ctrl_buf.host_ptr as *const AtomicU64) };
        wptr.store(wptr_bytes, Ordering::Release);
        fence(Ordering::SeqCst);
        unsafe {
            (*self.doorbell_ptr).store(wptr_bytes, Ordering::Release);
        }
    }

    /// Wait for all previously submitted SDMA copies on this queue to complete.
    pub fn sync(&mut self, timeout_ms: u32) -> Result<(), RuntimeError> {
        let target = self.pending_seq;
        if target == 0 {
            return Ok(());
        }
        let fence_atomic = unsafe { &*(self.ctrl_buf.host_ptr.add(128) as *const AtomicU32) };
        let start = Instant::now();
        let deadline = start + Duration::from_millis(timeout_ms as u64);
        let spin_until = start + Duration::from_micros(50);
        let mut spins: u32 = 0;
        let mut sleeping = false;
        loop {
            if fence_atomic.load(Ordering::Acquire) >= target {
                self.last_synced_wptr = self.wptr_dwords;
                return Ok(());
            }
            if sleeping {
                if Instant::now() >= deadline {
                    return Err(RuntimeError::Timeout("GPU did not complete SDMA copy before timeout"));
                }
                std::thread::sleep(Duration::from_micros(100));
                continue;
            }
            spins = spins.wrapping_add(1);
            if (spins & 63) == 0 {
                let now = Instant::now();
                if now >= deadline {
                    return Err(RuntimeError::Timeout("GPU did not complete SDMA copy before timeout"));
                }
                if now >= spin_until {
                    sleeping = true;
                    continue;
                }
            }
            std::hint::spin_loop();
        }
    }

    fn flush_and_sync_internal(&mut self, timeout_ms: u32) -> Result<(), RuntimeError> {
        if self.next_seq == u32::MAX {
            self.sync(timeout_ms)?;
            let fence_atomic = unsafe { &*(self.ctrl_buf.host_ptr.add(128) as *const AtomicU32) };
            fence_atomic.store(0, Ordering::Release);
            self.next_seq = 1;
            self.pending_seq = 0;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.pending_seq = seq;
        let fence_va = self.ctrl_buf.gpu_va() + 128;
        self.emit_fence_packet(fence_va, seq);
        self.ring_doorbell();
        self.sync(timeout_ms)
    }

    /// Enqueue a linear DMA copy asynchronously with optional GPU-side wait and signal events.
    pub fn copy_async(
        &mut self,
        dst_va: u64,
        src_va: u64,
        size: usize,
        wait_ev: Option<&Event>,
        signal_ev: Option<&Event>,
    ) -> Result<(), RuntimeError> {
        if size == 0 && wait_ev.is_none() && signal_ev.is_none() {
            return Ok(());
        }

        if let Some(ev) = wait_ev {
            let target = ev.target();
            if target > 0 && !ev.is_complete() {
                if ev.ensure_mapped_on(self.dev.info.gpu_id) {
                    if self.wptr_dwords - self.last_synced_wptr >= SDMA_RING_DWORDS - 64 {
                        self.flush_and_sync_internal(120_000)?;
                    }
                    self.emit_poll_mem_ge(ev.gpu_va(), target);
                } else {
                    ev.sync(120_000)?;
                }
            }
        }

        let mut done = 0usize;
        while done < size {
            if self.wptr_dwords - self.last_synced_wptr >= SDMA_RING_DWORDS - 64 {
                self.flush_and_sync_internal(120_000)?;
            }
            let chunk = (size - done).min(SDMA_MAX_COPY_BYTES);
            let s_va = src_va + done as u64;
            let d_va = dst_va + done as u64;
            self.ensure_contiguous(7);
            self.write_dw(SDMA_OP_COPY);
            self.write_dw((chunk - 1) as u32);
            self.write_dw(0);
            self.write_dw(s_va as u32);
            self.write_dw((s_va >> 32) as u32);
            self.write_dw(d_va as u32);
            self.write_dw((d_va >> 32) as u32);
            done += chunk;
        }

        if self.next_seq == u32::MAX || self.wptr_dwords - self.last_synced_wptr >= SDMA_RING_DWORDS - 32 {
            self.flush_and_sync_internal(120_000)?;
        }

        let seq = self.next_seq;
        self.next_seq += 1;
        self.pending_seq = seq;
        let fence_va = self.ctrl_buf.gpu_va() + 128;
        self.emit_fence_packet(fence_va, seq);

        if let Some(ev) = signal_ev {
            let ev_seq = ev.next_target()?;
            if ev.ensure_mapped_on(self.dev.info.gpu_id) {
                self.emit_fence_packet(ev.gpu_va(), ev_seq);
            } else {
                self.ring_doorbell();
                self.sync(120_000)?;
                ev.signal_host(ev_seq);
                return Ok(());
            }
        }

        self.ring_doorbell();
        Ok(())
    }

    /// Flush pending SDMA packets to hardware.
    pub fn flush(&mut self) {
        self.ring_doorbell();
    }

    /// Wait on a GPU timeline event before subsequent packets on this SDMA queue execute.
    pub fn wait_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        let target = ev.target();
        if target == 0 || ev.is_complete() {
            return Ok(());
        }
        if ev.ensure_mapped_on(self.dev.info.gpu_id) {
            if self.wptr_dwords - self.last_synced_wptr >= SDMA_RING_DWORDS - 64 {
                self.flush_and_sync_internal(120_000)?;
            }
            self.emit_poll_mem_ge(ev.gpu_va(), target);
            self.ring_doorbell();
            Ok(())
        } else {
            ev.sync(120_000)
        }
    }

    /// Signal `ev` once all previously enqueued packets on this SDMA queue have completed.
    pub fn record_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        if self.next_seq == u32::MAX
            || self.wptr_dwords - self.last_synced_wptr >= SDMA_RING_DWORDS - 32
        {
            self.flush_and_sync_internal(120_000)?;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.pending_seq = seq;
        let fence_va = self.ctrl_buf.gpu_va() + 128;
        self.emit_fence_packet(fence_va, seq);

        let ev_seq = ev.next_target()?;
        if ev.ensure_mapped_on(self.dev.info.gpu_id) {
            self.emit_fence_packet(ev.gpu_va(), ev_seq);
            self.ring_doorbell();
            Ok(())
        } else {
            self.ring_doorbell();
            self.sync(120_000)?;
            ev.signal_host(ev_seq);
            Ok(())
        }
    }

    /// Enqueue a linear DMA copy asynchronously on this SDMA queue.
    pub fn copy(&mut self, dst_va: u64, src_va: u64, size: usize) -> Result<(), RuntimeError> {
        if size == 0 {
            return Ok(());
        }
        self.copy_async(dst_va, src_va, size, None, None)
    }

    /// Copy `size` bytes linearly between GPU-accessible VAs (`src_va` -> `dst_va`) synchronously.
    pub fn copy_sync(
        &mut self,
        dst_va: u64,
        src_va: u64,
        size: usize,
        timeout_ms: u32,
    ) -> Result<(), RuntimeError> {
        if size == 0 {
            return Ok(());
        }
        self.copy_async(dst_va, src_va, size, None, None)?;
        self.sync(timeout_ms)
    }
}

impl Drop for SdmaQueue {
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
