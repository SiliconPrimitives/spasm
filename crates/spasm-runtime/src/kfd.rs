//! Zero-dependency Linux `/dev/kfd` ioctl definitions and raw POSIX wrappers.
//! Verified against `/usr/include/linux/kfd_ioctl.h` (KFD 1.23, Linux 7.3).

use std::ffi::CStr;
use std::mem::size_of;
use std::os::raw::{c_char, c_int, c_long, c_ulong, c_void};

// Linux x86_64 fcntl / mmap constants
pub const O_RDWR: c_int = 2;
pub const O_CLOEXEC: c_int = 0o2000000;

pub const PROT_NONE: c_int = 0x0;
pub const PROT_READ: c_int = 0x1;
pub const PROT_WRITE: c_int = 0x2;
pub const PROT_EXEC: c_int = 0x4;

pub const MAP_SHARED: c_int = 0x01;
pub const MAP_PRIVATE: c_int = 0x02;
pub const MAP_FIXED: c_int = 0x10;
pub const MAP_ANONYMOUS: c_int = 0x20;
pub const MAP_FIXED_NOREPLACE: c_int = 0x100000;
pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

extern "C" {
    pub fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    pub fn close(fd: c_int) -> c_int;
    pub fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    pub fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    pub fn munmap(addr: *mut c_void, length: usize) -> c_int;
    pub fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn __errno_location() -> *mut c_int;
}

#[inline]
pub fn last_errno() -> i32 {
    unsafe { *__errno_location() }
}

pub fn open_rw_cloexec(path: &CStr) -> Result<c_int, i32> {
    let fd = unsafe { open(path.as_ptr(), O_RDWR | O_CLOEXEC) };
    if fd < 0 {
        Err(last_errno())
    } else {
        Ok(fd)
    }
}

// Linux _IOC encoding (x86_64)
const IOC_NONE: c_ulong = 0;
const IOC_WRITE: c_ulong = 1;
const IOC_READ: c_ulong = 2;

const fn ioc(dir: c_ulong, ty: u8, nr: u8, size: usize) -> c_ulong {
    (dir << 30) | ((size as c_ulong) << 16) | ((ty as c_ulong) << 8) | (nr as c_ulong)
}

const AMDKFD_BASE: u8 = b'K';
const fn kfd_ior<T>(nr: u8) -> c_ulong {
    ioc(IOC_READ, AMDKFD_BASE, nr, size_of::<T>())
}
const fn kfd_iow<T>(nr: u8) -> c_ulong {
    ioc(IOC_WRITE, AMDKFD_BASE, nr, size_of::<T>())
}
const fn kfd_iowr<T>(nr: u8) -> c_ulong {
    ioc(IOC_READ | IOC_WRITE, AMDKFD_BASE, nr, size_of::<T>())
}

// Queue types
pub const KFD_IOC_QUEUE_TYPE_COMPUTE: u32 = 0x0;
pub const KFD_IOC_QUEUE_TYPE_SDMA: u32 = 0x1;
pub const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
pub const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;

// Memory policy
pub const KFD_IOC_CACHE_POLICY_COHERENT: u32 = 0;
pub const KFD_IOC_CACHE_POLICY_NONCOHERENT: u32 = 1;

// Allocation flags
pub const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
pub const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
pub const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
pub const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
pub const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
pub const KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM: u32 = 1 << 27;
pub const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
pub const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlGetVersionArgs {
    pub major_version: u32,
    pub minor_version: u32,
}
const _: () = assert!(size_of::<KfdIoctlGetVersionArgs>() == 8);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlCreateQueueArgs {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub doorbell_offset: u64,
    pub ring_size: u32,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub queue_percentage: u32,
    pub queue_priority: u32,
    pub queue_id: u32,
    pub eop_buffer_address: u64,
    pub eop_buffer_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub sdma_engine_id: u32,
    pub metadata_ring_size: u32,
}
const _: () = assert!(size_of::<KfdIoctlCreateQueueArgs>() == 96);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlDestroyQueueArgs {
    pub queue_id: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<KfdIoctlDestroyQueueArgs>() == 8);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlSetMemoryPolicyArgs {
    pub alternate_aperture_base: u64,
    pub alternate_aperture_size: u64,
    pub gpu_id: u32,
    pub default_policy: u32,
    pub alternate_policy: u32,
    pub misc_process_flag: u32,
}
const _: () = assert!(size_of::<KfdIoctlSetMemoryPolicyArgs>() == 32);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdProcessDeviceApertures {
    pub lds_base: u64,
    pub lds_limit: u64,
    pub scratch_base: u64,
    pub scratch_limit: u64,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
    pub gpu_id: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<KfdProcessDeviceApertures>() == 56);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlGetProcessAperturesNewArgs {
    pub kfd_process_device_apertures_ptr: u64,
    pub num_of_nodes: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<KfdIoctlGetProcessAperturesNewArgs>() == 16);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlAcquireVmArgs {
    pub drm_fd: u32,
    pub gpu_id: u32,
}
const _: () = assert!(size_of::<KfdIoctlAcquireVmArgs>() == 8);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlAllocMemoryOfGpuArgs {
    pub va_addr: u64,
    pub size: u64,
    pub handle: u64,
    pub mmap_offset: u64,
    pub gpu_id: u32,
    pub flags: u32,
}
const _: () = assert!(size_of::<KfdIoctlAllocMemoryOfGpuArgs>() == 40);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlFreeMemoryOfGpuArgs {
    pub handle: u64,
}
const _: () = assert!(size_of::<KfdIoctlFreeMemoryOfGpuArgs>() == 8);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlMapMemoryToGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}
const _: () = assert!(size_of::<KfdIoctlMapMemoryToGpuArgs>() == 24);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlUnmapMemoryFromGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}
const _: () = assert!(size_of::<KfdIoctlUnmapMemoryFromGpuArgs>() == 24);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlGetAvailableMemoryArgs {
    pub available: u64,
    pub gpu_id: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<KfdIoctlGetAvailableMemoryArgs>() == 16);

// Event types & wait results
pub const KFD_IOC_EVENT_SIGNAL: u32 = 0;
pub const KFD_IOC_WAIT_RESULT_COMPLETE: u32 = 0;
pub const KFD_IOC_WAIT_RESULT_TIMEOUT: u32 = 1;
pub const KFD_IOC_WAIT_RESULT_FAIL: u32 = 2;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlCreateEventArgs {
    pub event_page_offset: u64,
    pub event_trigger_data: u32,
    pub event_type: u32,
    pub auto_reset: u32,
    pub node_id: u32,
    pub event_id: u32,
    pub event_slot_index: u32,
}
const _: () = assert!(size_of::<KfdIoctlCreateEventArgs>() == 32);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlDestroyEventArgs {
    pub event_id: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<KfdIoctlDestroyEventArgs>() == 8);

/// Matches `struct kfd_event_data` (48 bytes) for `KFD_IOC_EVENT_SIGNAL`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdEventData {
    pub last_event_age: u64,
    pub _union_pad: [u64; 3],
    pub kfd_event_data_ext: u64,
    pub event_id: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<KfdEventData>() == 48);

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlWaitEventsArgs {
    pub events_ptr: u64,
    pub num_events: u32,
    pub wait_for_all: u32,
    pub timeout: u32,
    pub wait_result: u32,
}
const _: () = assert!(size_of::<KfdIoctlWaitEventsArgs>() == 24);

pub const AMDKFD_IOC_GET_VERSION: c_ulong = kfd_ior::<KfdIoctlGetVersionArgs>(0x01);
pub const AMDKFD_IOC_CREATE_QUEUE: c_ulong = kfd_iowr::<KfdIoctlCreateQueueArgs>(0x02);
pub const AMDKFD_IOC_DESTROY_QUEUE: c_ulong = kfd_iowr::<KfdIoctlDestroyQueueArgs>(0x03);
pub const AMDKFD_IOC_SET_MEMORY_POLICY: c_ulong = kfd_iow::<KfdIoctlSetMemoryPolicyArgs>(0x04);
pub const AMDKFD_IOC_CREATE_EVENT: c_ulong = kfd_iowr::<KfdIoctlCreateEventArgs>(0x08);
pub const AMDKFD_IOC_DESTROY_EVENT: c_ulong = kfd_iow::<KfdIoctlDestroyEventArgs>(0x09);
pub const AMDKFD_IOC_WAIT_EVENTS: c_ulong = kfd_iowr::<KfdIoctlWaitEventsArgs>(0x0C);
pub const AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: c_ulong =
    kfd_iowr::<KfdIoctlGetProcessAperturesNewArgs>(0x14);
pub const AMDKFD_IOC_ACQUIRE_VM: c_ulong = kfd_iow::<KfdIoctlAcquireVmArgs>(0x15);
pub const AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: c_ulong = kfd_iowr::<KfdIoctlAllocMemoryOfGpuArgs>(0x16);
pub const AMDKFD_IOC_FREE_MEMORY_OF_GPU: c_ulong = kfd_iow::<KfdIoctlFreeMemoryOfGpuArgs>(0x17);
pub const AMDKFD_IOC_MAP_MEMORY_TO_GPU: c_ulong = kfd_iowr::<KfdIoctlMapMemoryToGpuArgs>(0x18);
pub const AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: c_ulong =
    kfd_iowr::<KfdIoctlUnmapMemoryFromGpuArgs>(0x19);
pub const AMDKFD_IOC_AVAILABLE_MEMORY: c_ulong =
    kfd_iowr::<KfdIoctlGetAvailableMemoryArgs>(0x23);

pub fn kfd_ioctl<T>(fd: c_int, req: c_ulong, arg: &mut T) -> Result<(), i32> {
    let rc: c_long = unsafe { ioctl(fd, req, arg as *mut T) as c_long };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(())
    }
}

#[allow(dead_code)]
const _CHECK_IOC_NONE: c_ulong = IOC_NONE;
