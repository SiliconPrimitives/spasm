//! Direct NVIDIA RM (`/dev/nvidiactl` + `/dev/nvidia<N>`) user-mode GPFIFO / QMD / DMA runtime.
//!
//! Uses only the official MIT-licensed `NVIDIA/open-gpu-kernel-modules` ioctl and hardware class
//! definitions (`NV_ESC_*`, `TURING_CHANNEL_GPFIFO_A`, `TURING_COMPUTE_A`, `TURING_DMA_COPY_A`,
//! `TURING_USERMODE_A`, `NVC5C0_QMDV02_03`) — zero `libcuda.so` or CUDA toolkit dependency.

use crate::kfd::{
    close, last_errno, mmap, munmap, open_rw_cloexec, MAP_FAILED, MAP_SHARED, PROT_READ, PROT_WRITE,
};
use crate::topology::{render_node_has_connected_display, GpuNodeInfo};
use crate::{Event, MemKind, QueueKind, RuntimeError};
use spasm_isa::Arch;
use std::ffi::CString;
use std::fs;
use std::mem::size_of;
use std::os::raw::{c_int, c_ulong, c_void};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

// =========================================================================
// Official MIT NVIDIA RM ioctl & class constants (open-gpu-kernel-modules)
// =========================================================================

const NV_IOCTL_MAGIC: c_ulong = b'F' as c_ulong;
const NV_ESC_CARD_INFO: u32 = 200;
const NV_ESC_REGISTER_FD: u32 = 201;
const NV_ESC_CHECK_VERSION_STR: u32 = 210;

const NV_ESC_RM_FREE: u32 = 0x29;
const NV_ESC_RM_CONTROL: u32 = 0x2A;
const NV_ESC_RM_ALLOC: u32 = 0x2B;
const NV_ESC_RM_MAP_MEMORY: u32 = 0x4E;
const NV_ESC_RM_UNMAP_MEMORY: u32 = 0x4F;
const NV_ESC_RM_MAP_MEMORY_DMA: u32 = 0x57;
const NV_ESC_RM_UNMAP_MEMORY_DMA: u32 = 0x58;

const NV01_ROOT: u32 = 0x0000_0000;
const NV01_ROOT_CLIENT: u32 = 0x0000_0041;
const NV01_MEMORY_SYSTEM: u32 = 0x0000_003E;
const NV01_MEMORY_LOCAL_USER: u32 = 0x0000_0040;
const NV01_MEMORY_VIRTUAL: u32 = 0x0000_0070;
const NV01_DEVICE_0: u32 = 0x0000_0080;
const NV20_SUBDEVICE_0: u32 = 0x0000_2080;
const FERMI_VASPACE_A: u32 = 0x0000_90F1;
const KEPLER_CHANNEL_GROUP_A: u32 = 0x0000_A06C;
const TURING_USERMODE_A: u32 = 0x0000_C461;
const TURING_CHANNEL_GPFIFO_A: u32 = 0x0000_C46F;
const TURING_DMA_COPY_A: u32 = 0x0000_C5B5;
const TURING_COMPUTE_A: u32 = 0x0000_C5C0;

const NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: u32 = 0x0000_0205;
const NV0000_CTRL_CMD_GPU_ATTACH_IDS: u32 = 0x0000_0215;
const NV0000_CTRL_GPU_INVALID_ID: u32 = 0xFFFF_FFFF;

const NV2080_CTRL_CMD_GPU_GET_NAME_STRING: u32 = 0x2080_0110;
const NV2080_CTRL_CMD_GR_GET_INFO_V2: u32 = 0x2080_1228;
const NV2080_CTRL_CMD_FB_GET_INFO_V2: u32 = 0x2080_1303;
const NVA06C_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xA06C_0101;
const NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xC36F_0108;

const NV2080_ENGINE_TYPE_GRAPHICS: u32 = 0x01;
const NV2080_ENGINE_TYPE_COPY0: u32 = 0x09;

const NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE: u32 = 0x07;
const NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE: u32 = 0x16;
const NV2080_CTRL_FB_INFO_INDEX_L2CACHE_SIZE: u32 = 0x1B;

const NV2080_CTRL_GR_INFO_INDEX_SHADER_PIPE_SUB_COUNT: u32 = 0x09;
const NV2080_CTRL_GR_INFO_INDEX_SM_VERSION: u32 = 0x0C;
const NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC: u32 = 0x20;

const NVOS32_ATTR_PAGE_SIZE_4KB: u32 = 1 << 23;
const NVOS32_ATTR_LOCATION_VIDMEM: u32 = 0 << 25;
const NVOS32_ATTR_LOCATION_PCI: u32 = 1 << 25;
const NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS: u32 = 1 << 27;
const NVOS32_ATTR_PHYSICALITY_CONTIGUOUS: u32 = 2 << 27;
const NVOS32_ATTR_COHERENCY_CACHED: u32 = 1 << 29;
const NVOS32_ATTR2_GPU_CACHEABLE_YES: u32 = 1 << 2;
const NVOS32_ATTR2_GPU_CACHEABLE_NO: u32 = 2 << 2;
const NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE: u32 = 0x0000_0100;
const NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED: u32 = 0x0000_8000;
const NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM: u32 = 0x0001_0000;

const NVOS46_FLAGS_CACHE_SNOOP_ENABLE: u32 = 1 << 4;
const NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE: u32 = 1 << 15;

// Pushbuffer / GPFIFO / Compute / DMA method offsets
const SUBCH_COMPUTE: u32 = 1;
const SUBCH_DMA: u32 = 4;

const NVC46F_SEMAPHOREA: u32 = 0x0010;
const NVC46F_SEMAPHORED_OP_RELEASE: u32 = 0x02;
const NVC46F_SEMAPHORED_OP_ACQ_GEQ: u32 = 0x04;
const NVC46F_SEMAPHORED_RELEASE_SIZE_4BYTE: u32 = 1 << 24;

const NVC5C0_SET_OBJECT: u32 = 0x0000;
const NVC5C0_WAIT_FOR_IDLE: u32 = 0x0110;
const NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A: u32 = 0x02A0;
const NVC5C0_SEND_PCAS_A: u32 = 0x02B4;
const NVC5C0_SEND_SIGNALING_PCAS_B: u32 = 0x02BC;
const NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u32 = 0x02E4;
const NVC5C0_SET_SPA_VERSION: u32 = 0x0310;
const NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A: u32 = 0x07B0;
const NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI: u32 = 0x1698;

const NVC5B5_SET_OBJECT: u32 = 0x0000;
const NVC5B5_LAUNCH_DMA: u32 = 0x0300;
const NVC5B5_OFFSET_IN_UPPER: u32 = 0x0400;
const NVC5B5_LINE_LENGTH_IN: u32 = 0x0418;

const NV_USERMODE_SIZE: usize = 0x10000;
const NV_DOORBELL_DWORD_IDX: usize = 0x90 / 4;
const USERD_GPGET_DWORD_IDX: usize = 0x88 / 4;
const USERD_GPPUT_DWORD_IDX: usize = 0x8C / 4;

// =========================================================================
// C-layout RM ioctl structs
// =========================================================================

extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

#[inline]
fn nv_ioc<T>(fd: c_int, nr: u32, arg: &mut T) -> Result<(), i32> {
    let req: c_ulong = (3 << 30)
        | ((size_of::<T>() as c_ulong) << 16)
        | (NV_IOCTL_MAGIC << 8)
        | (nr as c_ulong);
    let rc = unsafe { ioctl(fd, req, arg as *mut T) };
    if rc < 0 {
        Err(last_errno())
    } else {
        Ok(())
    }
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvPciInfo {
    domain: u32,
    bus: u8,
    slot: u8,
    function: u8,
    vendor_id: u16,
    device_id: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvIoctlCardInfo {
    valid: u8,
    pci_info: NvPciInfo,
    gpu_id: u32,
    interrupt_line: u16,
    reg_address: u64,
    reg_size: u64,
    fb_address: u64,
    fb_size: u64,
    minor_number: u32,
    dev_name: [u8; 10],
}

#[repr(C)]
struct NvIoctlRmApiVersion {
    cmd: u32,
    reply: u32,
    version_string: [u8; 64],
}

impl Default for NvIoctlRmApiVersion {
    fn default() -> Self {
        Self {
            cmd: 0,
            reply: 0,
            version_string: [0; 64],
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct Nvos00Params {
    h_root: u32,
    h_object_parent: u32,
    h_object_old: u32,
    status: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nvos21Params {
    h_root: u32,
    h_object_parent: u32,
    h_object_new: u32,
    h_class: u32,
    p_alloc_parms: u64,
    params_size: u32,
    status: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nvos33Params {
    h_client: u32,
    h_device: u32,
    h_memory: u32,
    offset: u64,
    length: u64,
    p_linear_address: u64,
    status: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Default)]
struct NvIoctlNvos33WithFd {
    params: Nvos33Params,
    fd: i32,
}

#[repr(C)]
#[derive(Default)]
struct Nvos34Params {
    h_client: u32,
    h_device: u32,
    h_memory: u32,
    p_linear_address: u64,
    status: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nvos46Params {
    h_client: u32,
    h_device: u32,
    h_dma: u32,
    h_memory: u32,
    offset: u64,
    length: u64,
    flags: u32,
    flags2: u32,
    kind_override: u32,
    dma_offset: u64,
    status: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nvos47Params {
    h_client: u32,
    h_device: u32,
    h_dma: u32,
    h_memory: u32,
    flags: u32,
    dma_offset: u64,
    size: u64,
    status: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nvos54Params {
    h_client: u32,
    h_object: u32,
    cmd: u32,
    flags: u32,
    params: u64,
    params_size: u32,
    status: u32,
}

#[repr(C)]
struct Nv0000AttachIds {
    gpu_ids: [u32; 32],
    failed_id: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nv0000IdInfoV2 {
    gpu_id: u32,
    gpu_flags: u32,
    device_instance: u32,
    sub_device_instance: u32,
    sli_status: u32,
    board_id: u32,
    gpu_instance: u32,
    numa_id: i32,
}

#[repr(C)]
#[derive(Default)]
struct Nv0080AllocParams {
    device_id: u32,
    h_client_share: u32,
    h_target_client: u32,
    h_target_device: u32,
    flags: u32,
    va_space_size: u64,
    va_start_internal: u64,
    va_limit_internal: u64,
    va_mode: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nv2080AllocParams {
    sub_device_id: u32,
}

#[repr(C)]
#[derive(Default)]
struct NvVaspaceAllocParams {
    index: u32,
    flags: u32,
    va_size: u64,
    va_start_internal: u64,
    va_limit_internal: u64,
    big_page_size: u32,
    va_base: u64,
    pasid: u32,
}

#[repr(C)]
#[derive(Default)]
struct NvMemVirtParams {
    offset: u64,
    limit: u64,
    h_vaspace: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvMemAllocParams {
    owner: u32,
    mem_type: u32,
    flags: u32,
    width: u32,
    height: u32,
    pitch: i32,
    attr: u32,
    attr2: u32,
    format: u32,
    compr_covg: u32,
    zcull_covg: u32,
    range_lo: u64,
    range_hi: u64,
    size: u64,
    alignment: u64,
    offset: u64,
    limit: u64,
    address: u64,
    ctag_offset: u32,
    h_vaspace: u32,
    internal_flags: u32,
    tag: u32,
    numa_node: i32,
}

#[repr(C)]
#[derive(Default)]
struct NvChanGroupParams {
    h_object_error: u32,
    h_object_ecc_error: u32,
    h_vaspace: u32,
    engine_type: u32,
    b_is_vgpu_plugin: u8,
    reserved: u32,
    reserved2: u32,
    internal_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvMemDescParams {
    base: u64,
    size: u64,
    address_space: u32,
    cache_attrib: u32,
}

#[repr(C)]
#[derive(Default)]
struct NvChannelAllocParams {
    h_object_error: u32,
    h_object_buffer: u32,
    gp_fifo_offset: u64,
    gp_fifo_entries: u32,
    flags: u32,
    h_context_share: u32,
    h_vaspace: u32,
    h_handle_vaspace: u32,
    h_userd_memory: [u32; 8],
    userd_offset: [u64; 8],
    engine_type: u32,
    cid: u32,
    sub_device_id: u32,
    h_object_ecc_error: u32,
    instance_mem: NvMemDescParams,
    userd_mem: NvMemDescParams,
    ramfc_mem: NvMemDescParams,
    mthdbuf_mem: NvMemDescParams,
    h_phys_channel_group: u32,
    internal_flags: u32,
    error_notifier_mem: NvMemDescParams,
    ecc_error_notifier_mem: NvMemDescParams,
    process_id: u32,
    sub_process_id: u32,
    encrypt_iv: [u32; 3],
    decrypt_iv: [u32; 3],
    hmac_nonce: [u32; 8],
    tpc_config_id: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nvc5b5AllocParams {
    version: u32,
    engine_type: u32,
}

#[repr(C)]
#[derive(Default)]
struct Nva06fScheduleParams {
    b_enable: u8,
    b_skip_submit: u8,
    b_skip_enable: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvCtrlInfoPair {
    index: u32,
    data: u32,
}

#[repr(C)]
struct Nv2080FbGetInfoV2Params {
    list_size: u32,
    list: [NvCtrlInfoPair; 128],
}

impl Default for Nv2080FbGetInfoV2Params {
    fn default() -> Self {
        Self {
            list_size: 0,
            list: [NvCtrlInfoPair::default(); 128],
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct Nv0080GrRouteInfo {
    flags: u32,
    route: u64,
}

#[repr(C)]
struct Nv2080GrGetInfoV2Params {
    list_size: u32,
    list: [NvCtrlInfoPair; 63],
    route_info: Nv0080GrRouteInfo,
}

impl Default for Nv2080GrGetInfoV2Params {
    fn default() -> Self {
        Self {
            list_size: 0,
            list: [NvCtrlInfoPair::default(); 63],
            route_info: Nv0080GrRouteInfo::default(),
        }
    }
}

#[repr(C)]
struct Nv2080GetNameStringParams {
    flags: u32,
    ascii: [u8; 64],
}

impl Default for Nv2080GetNameStringParams {
    fn default() -> Self {
        Self {
            flags: 0,
            ascii: [0; 64],
        }
    }
}

// =========================================================================
// Low-level RM helpers
// =========================================================================

fn rm_alloc_raw(
    ctl: c_int,
    root: u32,
    parent: u32,
    obj: u32,
    cls: u32,
    params_ptr: u64,
    params_size: u32,
) -> Result<u32, RuntimeError> {
    let mut a = Nvos21Params {
        h_root: root,
        h_object_parent: parent,
        h_object_new: obj,
        h_class: cls,
        p_alloc_parms: params_ptr,
        params_size,
        status: 0,
    };
    nv_ioc(ctl, NV_ESC_RM_ALLOC, &mut a).map_err(|e| RuntimeError::Os("NV_ESC_RM_ALLOC", e))?;
    if a.status != 0 {
        return Err(RuntimeError::Os("NV_ESC_RM_ALLOC status", a.status as i32));
    }
    Ok(a.h_object_new)
}

fn rm_alloc<T>(
    ctl: c_int,
    root: u32,
    parent: u32,
    obj: u32,
    cls: u32,
    params: &mut T,
) -> Result<u32, RuntimeError> {
    rm_alloc_raw(
        ctl,
        root,
        parent,
        obj,
        cls,
        (params as *mut T) as u64,
        size_of::<T>() as u32,
    )
}

fn rm_ctrl<T>(
    ctl: c_int,
    client: u32,
    obj: u32,
    cmd: u32,
    params: &mut T,
) -> Result<(), RuntimeError> {
    let mut a = Nvos54Params {
        h_client: client,
        h_object: obj,
        cmd,
        flags: 0,
        params: (params as *mut T) as u64,
        params_size: size_of::<T>() as u32,
        status: 0,
    };
    nv_ioc(ctl, NV_ESC_RM_CONTROL, &mut a)
        .map_err(|e| RuntimeError::Os("NV_ESC_RM_CONTROL", e))?;
    if a.status != 0 {
        return Err(RuntimeError::Os("NV_ESC_RM_CONTROL status", a.status as i32));
    }
    Ok(())
}

fn rm_free(ctl: c_int, root: u32, parent: u32, obj: u32) {
    let mut a = Nvos00Params {
        h_root: root,
        h_object_parent: parent,
        h_object_old: obj,
        status: 0,
    };
    let _ = nv_ioc(ctl, NV_ESC_RM_FREE, &mut a);
}

fn rm_map_cpu(
    ctl: c_int,
    client: u32,
    dev: u32,
    mem: u32,
    len: usize,
    dev_path: &str,
) -> Result<*mut u8, RuntimeError> {
    let cpath = CString::new(dev_path).map_err(|_| RuntimeError::InvalidArg("nv dev path"))?;
    let mfd = open_rw_cloexec(&cpath).map_err(|e| RuntimeError::Os("open(nv mmap fd)", e))?;
    let mut m = NvIoctlNvos33WithFd {
        params: Nvos33Params {
            h_client: client,
            h_device: dev,
            h_memory: mem,
            offset: 0,
            length: len as u64,
            p_linear_address: 0,
            status: 0,
            flags: 0,
        },
        fd: mfd,
    };
    let rc = nv_ioc(ctl, NV_ESC_RM_MAP_MEMORY, &mut m);
    if rc.is_err() || m.params.status != 0 {
        unsafe {
            close(mfd);
        }
        return Err(RuntimeError::Os(
            "NV_ESC_RM_MAP_MEMORY",
            rc.err().unwrap_or(m.params.status as i32),
        ));
    }
    let ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0) };
    unsafe {
        close(mfd);
    }
    if ptr == MAP_FAILED {
        return Err(RuntimeError::Os("mmap(nv mem)", last_errno()));
    }
    Ok(ptr as *mut u8)
}

fn rm_map_gpu(
    ctl: c_int,
    client: u32,
    dev: u32,
    h_va: u32,
    h_mem: u32,
    len: usize,
    flags: u32,
    fixed_va: u64,
) -> Result<u64, RuntimeError> {
    let mut m = Nvos46Params {
        h_client: client,
        h_device: dev,
        h_dma: h_va,
        h_memory: h_mem,
        offset: 0,
        length: len as u64,
        flags,
        flags2: 0,
        kind_override: 0,
        dma_offset: fixed_va,
        status: 0,
    };
    nv_ioc(ctl, NV_ESC_RM_MAP_MEMORY_DMA, &mut m)
        .map_err(|e| RuntimeError::Os("NV_ESC_RM_MAP_MEMORY_DMA", e))?;
    if m.status != 0 {
        return Err(RuntimeError::Os(
            "NV_ESC_RM_MAP_MEMORY_DMA status",
            m.status as i32,
        ));
    }
    Ok(m.dma_offset)
}

fn open_ctl_fd() -> Result<c_int, RuntimeError> {
    let ctl_path = CString::new("/dev/nvidiactl").unwrap();
    let ctl = open_rw_cloexec(&ctl_path).map_err(|e| RuntimeError::Os("open(/dev/nvidiactl)", e))?;
    let mut ver = NvIoctlRmApiVersion {
        cmd: b'2' as u32, // NV_RM_API_VERSION_CMD_QUERY
        reply: 0,
        version_string: [0; 64],
    };
    if let Err(e) = nv_ioc(ctl, NV_ESC_CHECK_VERSION_STR, &mut ver) {
        unsafe {
            close(ctl);
        }
        return Err(RuntimeError::Os("NV_ESC_CHECK_VERSION_STR", e));
    }
    Ok(ctl)
}

fn alloc_root_client(ctl: c_int) -> Result<u32, RuntimeError> {
    rm_alloc_raw(ctl, 0, 0, 0, NV01_ROOT_CLIENT, 0, 0)
        .or_else(|_| rm_alloc_raw(ctl, 0, 0, 0, NV01_ROOT, 0, 0))
}

fn pci_drm_render_minor(domain: u32, bus: u8, slot: u8, func: u8) -> u32 {
    let dir = format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{slot:02x}.{func:x}/drm");
    let Ok(entries) = fs::read_dir(Path::new(&dir)) else {
        return 0;
    };
    for e in entries.flatten() {
        let name = e.file_name();
        if let Some(rest) = name.to_string_lossy().strip_prefix("renderD") {
            if let Ok(m) = rest.parse::<u32>() {
                return m;
            }
        }
    }
    0
}

fn sm_version_to_arch(sm_ver: u32) -> Option<Arch> {
    // NV0080_CTRL_GR_INFO_SM_VERSION_* encodes 7.0=0x700, 7.2=0x701, 7.3=0x702, 7.5=0x703.
    match sm_ver {
        0x0703 | 0x0705 | 75 => Some(Arch::NvTuringSm75),
        _ => None,
    }
}

// =========================================================================
// Topology discovery
// =========================================================================

/// Discover supported NVIDIA GPUs via `/dev/nvidiactl` (`nvidia-open` / `nvidia.ko`).
pub fn discover_nvidia_gpus() -> Vec<GpuNodeInfo> {
    let Ok(ctl) = open_ctl_fd() else {
        return Vec::new();
    };
    let mut cards = [NvIoctlCardInfo::default(); 32];
    if nv_ioc(ctl, NV_ESC_CARD_INFO, &mut cards).is_err() {
        unsafe {
            close(ctl);
        }
        return Vec::new();
    }

    let Ok(h_root) = alloc_root_client(ctl) else {
        unsafe {
            close(ctl);
        }
        return Vec::new();
    };

    let mut out = Vec::new();
    let mut next_h = 0xD15C_0001u32;

    for card in cards.iter().filter(|c| c.valid != 0) {
        let mut att = Nv0000AttachIds {
            gpu_ids: [NV0000_CTRL_GPU_INVALID_ID; 32],
            failed_id: 0,
        };
        att.gpu_ids[0] = card.gpu_id;
        if rm_ctrl(ctl, h_root, h_root, NV0000_CTRL_CMD_GPU_ATTACH_IDS, &mut att).is_err() {
            continue;
        }
        let dev_path_str = format!("/dev/nvidia{}", card.minor_number);
        let Ok(dev_cpath) = CString::new(dev_path_str.as_str()) else {
            continue;
        };
        let Ok(dev_fd) = open_rw_cloexec(&dev_cpath) else {
            continue;
        };
        let mut ctl_arg = ctl;
        if nv_ioc(dev_fd, NV_ESC_REGISTER_FD, &mut ctl_arg).is_err() {
            unsafe {
                close(dev_fd);
            }
            continue;
        }

        let mut id_info = Nv0000IdInfoV2 {
            gpu_id: card.gpu_id,
            ..Default::default()
        };
        if rm_ctrl(
            ctl,
            h_root,
            h_root,
            NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,
            &mut id_info,
        )
        .is_err()
        {
            unsafe {
                close(dev_fd);
            }
            continue;
        }

        let h_dev = next_h;
        next_h += 1;
        let h_sub = next_h;
        next_h += 1;
        let mut dp = Nv0080AllocParams {
            device_id: id_info.device_instance,
            h_client_share: h_root,
            va_mode: 2,
            ..Default::default()
        };
        if rm_alloc(ctl, h_root, h_root, h_dev, NV01_DEVICE_0, &mut dp).is_err() {
            unsafe {
                close(dev_fd);
            }
            continue;
        }
        let mut subp = Nv2080AllocParams {
            sub_device_id: id_info.sub_device_instance,
        };
        if rm_alloc(ctl, h_root, h_dev, h_sub, NV20_SUBDEVICE_0, &mut subp).is_err() {
            unsafe {
                close(dev_fd);
            }
            continue;
        }

        // Query SM version & SM count (TPC count * SMs per TPC)
        let mut gr = Nv2080GrGetInfoV2Params::default();
        gr.list_size = 3;
        gr.list[0].index = NV2080_CTRL_GR_INFO_INDEX_SM_VERSION;
        gr.list[1].index = NV2080_CTRL_GR_INFO_INDEX_SHADER_PIPE_SUB_COUNT;
        gr.list[2].index = NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC;
        let (sm_ver, sm_count) = if rm_ctrl(
            ctl,
            h_root,
            h_sub,
            NV2080_CTRL_CMD_GR_GET_INFO_V2,
            &mut gr,
        )
        .is_ok()
        {
            let smv = gr.list[0].data;
            let tpcs = gr.list[1].data.max(1);
            let sm_per_tpc = gr.list[2].data.max(1);
            (smv, tpcs * sm_per_tpc)
        } else {
            (0, 0)
        };

        let Some(arch) = sm_version_to_arch(sm_ver) else {
            unsafe {
                close(dev_fd);
            }
            continue;
        };

        // Query VRAM total & L2 cache
        let mut fb = Nv2080FbGetInfoV2Params::default();
        fb.list_size = 2;
        fb.list[0].index = NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE;
        fb.list[1].index = NV2080_CTRL_FB_INFO_INDEX_L2CACHE_SIZE;
        let (vram_bytes, l2_bytes) = if rm_ctrl(
            ctl,
            h_root,
            h_sub,
            NV2080_CTRL_CMD_FB_GET_INFO_V2,
            &mut fb,
        )
        .is_ok()
        {
            let ram_kb = fb.list[0].data as u64;
            let l2 = fb.list[1].data as u64;
            (ram_kb.saturating_mul(1024), l2)
        } else {
            (card.fb_size, 0)
        };

        // Query human-readable GPU name
        let mut name_p = Nv2080GetNameStringParams::default();
        let name = if rm_ctrl(
            ctl,
            h_root,
            h_sub,
            NV2080_CTRL_CMD_GPU_GET_NAME_STRING,
            &mut name_p,
        )
        .is_ok()
        {
            let end = name_p
                .ascii
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_p.ascii.len());
            let s = String::from_utf8_lossy(&name_p.ascii[..end]).trim().to_string();
            if s.is_empty() {
                format!("NVIDIA GPU ({:04x})", card.pci_info.device_id)
            } else {
                s
            }
        } else {
            format!("NVIDIA GPU ({:04x})", card.pci_info.device_id)
        };

        let drm_render_minor = pci_drm_render_minor(
            card.pci_info.domain,
            card.pci_info.bus,
            card.pci_info.slot,
            card.pci_info.function,
        );
        let has_display = if drm_render_minor > 0 {
            render_node_has_connected_display(drm_render_minor)
        } else {
            false
        };
        let pci_location_id = ((card.pci_info.bus as u32) << 8)
            | (((card.pci_info.slot as u32) & 0x1F) << 3)
            | ((card.pci_info.function as u32) & 0x07);

        out.push(GpuNodeInfo {
            node_id: card.minor_number,
            gpu_id: card.gpu_id,
            gfx_target_version: arch as u32,
            drm_render_minor,
            simd_count: sm_count * 4,
            max_waves_per_simd: 8,
            num_xcc: 1,
            cu_count: sm_count,
            wave_front_size: 32,
            lds_size_in_kb: 64,
            l2_bytes,
            cwsr_size: 0,
            ctl_stack_size: 0,
            vram_bytes,
            is_apu: false,
            pci_domain: card.pci_info.domain,
            pci_location_id,
            has_display,
            name,
        });
        unsafe {
            close(dev_fd);
        }
    }

    unsafe {
        close(ctl);
    }
    out
}

/// Query live free VRAM in bytes for an NVIDIA GPU (`minor`, `gpu_id`) from `Context::available_vram_bytes`.
pub fn query_available_vram(minor: u32, gpu_id: u32) -> Result<u64, RuntimeError> {
    let ctl = open_ctl_fd()?;
    let mut dev_fd: c_int = -1;
    let res = (|| -> Result<u64, RuntimeError> {
        let h_root = alloc_root_client(ctl)?;
        let mut att = Nv0000AttachIds {
            gpu_ids: [NV0000_CTRL_GPU_INVALID_ID; 32],
            failed_id: 0,
        };
        att.gpu_ids[0] = gpu_id;
        rm_ctrl(ctl, h_root, h_root, NV0000_CTRL_CMD_GPU_ATTACH_IDS, &mut att)?;
        let dev_cpath = CString::new(format!("/dev/nvidia{minor}"))
            .map_err(|_| RuntimeError::InvalidArg("nv path"))?;
        dev_fd = open_rw_cloexec(&dev_cpath).map_err(|e| RuntimeError::Os("open(/dev/nvidia*)", e))?;
        let mut ctl_arg = ctl;
        nv_ioc(dev_fd, NV_ESC_REGISTER_FD, &mut ctl_arg)
            .map_err(|e| RuntimeError::Os("NV_ESC_REGISTER_FD", e))?;
        let mut id_info = Nv0000IdInfoV2 {
            gpu_id,
            ..Default::default()
        };
        rm_ctrl(
            ctl,
            h_root,
            h_root,
            NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,
            &mut id_info,
        )?;
        let mut dp = Nv0080AllocParams {
            device_id: id_info.device_instance,
            h_client_share: h_root,
            va_mode: 2,
            ..Default::default()
        };
        rm_alloc(ctl, h_root, h_root, 0xA001, NV01_DEVICE_0, &mut dp)?;
        let mut subp = Nv2080AllocParams {
            sub_device_id: id_info.sub_device_instance,
        };
        rm_alloc(ctl, h_root, 0xA001, 0xA002, NV20_SUBDEVICE_0, &mut subp)?;
        let mut fb = Nv2080FbGetInfoV2Params::default();
        fb.list_size = 1;
        fb.list[0].index = NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE;
        rm_ctrl(ctl, h_root, 0xA002, NV2080_CTRL_CMD_FB_GET_INFO_V2, &mut fb)?;
        Ok((fb.list[0].data as u64).saturating_mul(1024))
    })();
    unsafe {
        if dev_fd >= 0 {
            close(dev_fd);
        }
        close(ctl);
    }
    res
}

// =========================================================================
// NvDevice & NvBuffer
// =========================================================================

pub(crate) struct NvDevice {
    ctl_fd: c_int,
    dev_fd: c_int,
    minor: u32,
    h_root: u32,
    h_dev: u32,
    h_subdev: u32,
    h_vas: u32,
    h_va: u32,
    h_usermode: u32,
    usermode_mmio: *mut u32,
    next_handle: AtomicU32,
    va_next: AtomicU64,
    sm_count: u32,
}

unsafe impl Send for NvDevice {}
unsafe impl Sync for NvDevice {}

impl NvDevice {
    pub fn open(info: &GpuNodeInfo) -> Result<Arc<Self>, RuntimeError> {
        let ctl_fd = open_ctl_fd()?;
        let minor = info.node_id;
        let dev_path_str = format!("/dev/nvidia{minor}");
        let dev_cpath =
            CString::new(dev_path_str.as_str()).map_err(|_| RuntimeError::InvalidArg("nv path"))?;

        let init = (|| -> Result<Arc<Self>, RuntimeError> {
            let h_root = alloc_root_client(ctl_fd)?;
            let mut att = Nv0000AttachIds {
                gpu_ids: [NV0000_CTRL_GPU_INVALID_ID; 32],
                failed_id: 0,
            };
            att.gpu_ids[0] = info.gpu_id;
            rm_ctrl(
                ctl_fd,
                h_root,
                h_root,
                NV0000_CTRL_CMD_GPU_ATTACH_IDS,
                &mut att,
            )?;

            let dev_fd = open_rw_cloexec(&dev_cpath)
                .map_err(|e| RuntimeError::Os("open(/dev/nvidia*)", e))?;
            let mut ctl_arg = ctl_fd;
            if let Err(e) = nv_ioc(dev_fd, NV_ESC_REGISTER_FD, &mut ctl_arg) {
                unsafe {
                    close(dev_fd);
                }
                return Err(RuntimeError::Os("NV_ESC_REGISTER_FD", e));
            }

            let mut id_info = Nv0000IdInfoV2 {
                gpu_id: info.gpu_id,
                ..Default::default()
            };
            rm_ctrl(
                ctl_fd,
                h_root,
                h_root,
                NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,
                &mut id_info,
            )?;

            let next_handle = AtomicU32::new(0xCAFE_0001);
            let h_dev = next_handle.fetch_add(1, Ordering::Relaxed);
            let h_subdev = next_handle.fetch_add(1, Ordering::Relaxed);
            let h_vas = next_handle.fetch_add(1, Ordering::Relaxed);
            let h_va = next_handle.fetch_add(1, Ordering::Relaxed);
            let h_usermode = next_handle.fetch_add(1, Ordering::Relaxed);

            let mut dp = Nv0080AllocParams {
                device_id: id_info.device_instance,
                h_client_share: h_root,
                va_mode: 2,
                ..Default::default()
            };
            rm_alloc(ctl_fd, h_root, h_root, h_dev, NV01_DEVICE_0, &mut dp)?;

            let mut subp = Nv2080AllocParams {
                sub_device_id: id_info.sub_device_instance,
            };
            rm_alloc(ctl_fd, h_root, h_dev, h_subdev, NV20_SUBDEVICE_0, &mut subp)?;

            let mut vasp = NvVaspaceAllocParams {
                va_base: 0x0001_0000_0000,
                va_size: 0x0010_0000_0000, // 64 GiB GPU VA range
                ..Default::default()
            };
            rm_alloc(ctl_fd, h_root, h_dev, h_vas, FERMI_VASPACE_A, &mut vasp)?;

            let mut virtp = NvMemVirtParams {
                offset: 0,
                limit: 0,
                h_vaspace: h_vas,
            };
            rm_alloc(
                ctl_fd,
                h_root,
                h_dev,
                h_va,
                NV01_MEMORY_VIRTUAL,
                &mut virtp,
            )?;

            rm_alloc_raw(ctl_fd, h_root, h_subdev, h_usermode, TURING_USERMODE_A, 0, 0)?;
            let usermode_mmio = rm_map_cpu(
                ctl_fd,
                h_root,
                h_subdev,
                h_usermode,
                NV_USERMODE_SIZE,
                &dev_path_str,
            )? as *mut u32;

            Ok(Arc::new(Self {
                ctl_fd,
                dev_fd,
                minor,
                h_root,
                h_dev,
                h_subdev,
                h_vas,
                h_va,
                h_usermode,
                usermode_mmio,
                next_handle,
                va_next: AtomicU64::new(0x0002_0000_0000),
                sm_count: info.cu_count.max(1),
            }))
        })();

        if init.is_err() {
            unsafe {
                close(ctl_fd);
            }
        }
        init
    }

    #[inline]
    fn alloc_handle(&self) -> u32 {
        self.next_handle.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    fn reserve_va(&self, size: usize) -> u64 {
        let sz = align_up_u64(size as u64, 0x10000);
        self.va_next.fetch_add(sz, Ordering::Relaxed)
    }

    #[inline]
    fn ring_doorbell(&self, token: u32) {
        fence(Ordering::SeqCst);
        unsafe {
            ptr::write_volatile(self.usermode_mmio.add(NV_DOORBELL_DWORD_IDX), token);
        }
    }

    pub fn alloc_buffer(
        self: &Arc<Self>,
        size: usize,
        kind: MemKind,
    ) -> Result<NvBuffer, RuntimeError> {
        let alloc_size = align_up(size, 0x1000);
        match kind {
            MemKind::Device => self.alloc_vram(alloc_size, false),
            MemKind::DeviceVisible => self
                .alloc_vram(alloc_size, true)
                .or_else(|_| self.alloc_sysmem(alloc_size)),
            MemKind::HostCoherent | MemKind::HostCached => self.alloc_sysmem(alloc_size),
        }
    }

    fn alloc_vram(
        self: &Arc<Self>,
        alloc_size: usize,
        cpu_map: bool,
    ) -> Result<NvBuffer, RuntimeError> {
        let h_mem = self.alloc_handle();
        let phys = if cpu_map {
            NVOS32_ATTR_PHYSICALITY_CONTIGUOUS
        } else {
            NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS
        };
        let mut p = NvMemAllocParams {
            owner: self.h_root,
            flags: NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE
                | NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM
                | if cpu_map {
                    0
                } else {
                    NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED
                },
            attr: NVOS32_ATTR_LOCATION_VIDMEM | NVOS32_ATTR_PAGE_SIZE_4KB | phys,
            attr2: NVOS32_ATTR2_GPU_CACHEABLE_YES,
            size: alloc_size as u64,
            alignment: 0x10000,
            ..Default::default()
        };
        rm_alloc(
            self.ctl_fd,
            self.h_root,
            self.h_dev,
            h_mem,
            NV01_MEMORY_LOCAL_USER,
            &mut p,
        )?;
        let actual_size = p.size.max(alloc_size as u64) as usize;
        let va = self.reserve_va(actual_size);
        let gpu_va = match rm_map_gpu(
            self.ctl_fd,
            self.h_root,
            self.h_dev,
            self.h_va,
            h_mem,
            actual_size,
            NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE,
            va,
        ) {
            Ok(v) => v,
            Err(e) => {
                rm_free(self.ctl_fd, self.h_root, self.h_dev, h_mem);
                return Err(e);
            }
        };
        let host_ptr = if cpu_map {
            let dev_path = format!("/dev/nvidia{}", self.minor);
            match rm_map_cpu(
                self.ctl_fd,
                self.h_root,
                self.h_dev,
                h_mem,
                actual_size,
                &dev_path,
            ) {
                Ok(ptr) => ptr,
                Err(e) => {
                    let mut unmap = Nvos47Params {
                        h_client: self.h_root,
                        h_device: self.h_dev,
                        h_dma: self.h_va,
                        h_memory: h_mem,
                        dma_offset: gpu_va,
                        size: actual_size as u64,
                        ..Default::default()
                    };
                    let _ = nv_ioc(self.ctl_fd, NV_ESC_RM_UNMAP_MEMORY_DMA, &mut unmap);
                    rm_free(self.ctl_fd, self.h_root, self.h_dev, h_mem);
                    return Err(e);
                }
            }
        } else {
            ptr::null_mut()
        };
        Ok(NvBuffer {
            dev: Arc::clone(self),
            h_mem,
            gpu_va,
            host_ptr,
            size: actual_size,
            gpu_mapped: true,
        })
    }

    fn alloc_sysmem(self: &Arc<Self>, alloc_size: usize) -> Result<NvBuffer, RuntimeError> {
        self.alloc_sysmem_ex(alloc_size, true, false)
    }

    fn alloc_sysmem_ex(
        self: &Arc<Self>,
        alloc_size: usize,
        gpu_map: bool,
        contiguous: bool,
    ) -> Result<NvBuffer, RuntimeError> {
        let h_mem = self.alloc_handle();
        let phys = if contiguous {
            NVOS32_ATTR_PHYSICALITY_CONTIGUOUS
        } else {
            NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS
        };
        let mut p = NvMemAllocParams {
            owner: self.h_root,
            flags: NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE,
            attr: NVOS32_ATTR_LOCATION_PCI
                | NVOS32_ATTR_COHERENCY_CACHED
                | phys
                | NVOS32_ATTR_PAGE_SIZE_4KB,
            attr2: NVOS32_ATTR2_GPU_CACHEABLE_NO,
            size: alloc_size as u64,
            alignment: 0x10000,
            ..Default::default()
        };
        rm_alloc(
            self.ctl_fd,
            self.h_root,
            self.h_dev,
            h_mem,
            NV01_MEMORY_SYSTEM,
            &mut p,
        )?;
        let actual_size = p.size.max(alloc_size as u64) as usize;
        let host_ptr = match rm_map_cpu(
            self.ctl_fd,
            self.h_root,
            self.h_dev,
            h_mem,
            actual_size,
            "/dev/nvidiactl",
        ) {
            Ok(ptr) => ptr,
            Err(e) => {
                rm_free(self.ctl_fd, self.h_root, self.h_dev, h_mem);
                return Err(e);
            }
        };
        let gpu_va = if gpu_map {
            let va = self.reserve_va(actual_size);
            match rm_map_gpu(
                self.ctl_fd,
                self.h_root,
                self.h_dev,
                self.h_va,
                h_mem,
                actual_size,
                NVOS46_FLAGS_CACHE_SNOOP_ENABLE | NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE,
                va,
            ) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        munmap(host_ptr as *mut c_void, actual_size);
                    }
                    rm_free(self.ctl_fd, self.h_root, self.h_dev, h_mem);
                    return Err(e);
                }
            }
        } else {
            0
        };
        Ok(NvBuffer {
            dev: Arc::clone(self),
            h_mem,
            gpu_va,
            host_ptr,
            size: actual_size,
            gpu_mapped: gpu_map,
        })
    }

    pub fn load_kernel(
        self: &Arc<Self>,
        words: &[u32],
        reg_count: u32,
        lds_bytes: u32,
        kernarg_size: u32,
    ) -> Result<NvKernel, RuntimeError> {
        let code_bytes = words.len() * 4;
        // Include a trailing 4 KiB guard page so Turing's SM instruction prefetcher
        // (GPCCLIENT_GCC) never faults past the end of the mapped code buffer.
        let buf_size = align_up(code_bytes + 4096, 4096);
        let code_buf = self.alloc_buffer(buf_size, MemKind::DeviceVisible)?;
        unsafe {
            ptr::write_bytes(code_buf.host_ptr, 0, buf_size);
            ptr::copy_nonoverlapping(words.as_ptr() as *const u8, code_buf.host_ptr, code_bytes);
            fence(Ordering::SeqCst);
            let _ = ptr::read_volatile(code_buf.host_ptr);
        }
        Ok(NvKernel {
            code_buf,
            reg_count: reg_count.max(16),
            lds_bytes,
            kernarg_size,
        })
    }
}

impl Drop for NvDevice {
    fn drop(&mut self) {
        if !self.usermode_mmio.is_null() {
            unsafe {
                munmap(self.usermode_mmio as *mut c_void, NV_USERMODE_SIZE);
            }
            let mut u = Nvos34Params {
                h_client: self.h_root,
                h_device: self.h_subdev,
                h_memory: self.h_usermode,
                ..Default::default()
            };
            let _ = nv_ioc(self.ctl_fd, NV_ESC_RM_UNMAP_MEMORY, &mut u);
        }
        rm_free(self.ctl_fd, self.h_root, self.h_subdev, self.h_usermode);
        rm_free(self.ctl_fd, self.h_root, self.h_dev, self.h_va);
        rm_free(self.ctl_fd, self.h_root, self.h_dev, self.h_vas);
        rm_free(self.ctl_fd, self.h_root, self.h_dev, self.h_subdev);
        rm_free(self.ctl_fd, self.h_root, self.h_root, self.h_dev);
        rm_free(self.ctl_fd, self.h_root, self.h_root, self.h_root);
        unsafe {
            close(self.dev_fd);
            close(self.ctl_fd);
        }
    }
}

pub(crate) struct NvBuffer {
    dev: Arc<NvDevice>,
    h_mem: u32,
    pub(crate) gpu_va: u64,
    pub(crate) host_ptr: *mut u8,
    pub(crate) size: usize,
    gpu_mapped: bool,
}

unsafe impl Send for NvBuffer {}
unsafe impl Sync for NvBuffer {}

impl Drop for NvBuffer {
    fn drop(&mut self) {
        if self.gpu_mapped && self.gpu_va != 0 {
            let mut unmap = Nvos47Params {
                h_client: self.dev.h_root,
                h_device: self.dev.h_dev,
                h_dma: self.dev.h_va,
                h_memory: self.h_mem,
                dma_offset: self.gpu_va,
                size: self.size as u64,
                ..Default::default()
            };
            let _ = nv_ioc(self.dev.ctl_fd, NV_ESC_RM_UNMAP_MEMORY_DMA, &mut unmap);
        }
        if !self.host_ptr.is_null() {
            unsafe {
                munmap(self.host_ptr as *mut c_void, self.size);
            }
            let mut u = Nvos34Params {
                h_client: self.dev.h_root,
                h_device: self.dev.h_dev,
                h_memory: self.h_mem,
                ..Default::default()
            };
            let _ = nv_ioc(self.dev.ctl_fd, NV_ESC_RM_UNMAP_MEMORY, &mut u);
        }
        rm_free(self.dev.ctl_fd, self.dev.h_root, self.dev.h_dev, self.h_mem);
    }
}

pub(crate) struct NvKernel {
    pub(crate) code_buf: NvBuffer,
    pub(crate) reg_count: u32,
    pub(crate) lds_bytes: u32,
    pub(crate) kernarg_size: u32,
}

// =========================================================================
// NVC5C0 QMD v2.3 builder
// =========================================================================

#[inline]
fn qmd_set_bits(w: &mut [u32; 64], lo: usize, hi: usize, val: u64) {
    for b in lo..=hi {
        let bit = ((val >> (b - lo)) & 1) as u32;
        if bit != 0 {
            w[b / 32] |= 1u32 << (b % 32);
        } else {
            w[b / 32] &= !(1u32 << (b % 32));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_qmd_v23(
    code_va: u64,
    reg_count: u32,
    groups: [u32; 3],
    workgroup: [u16; 3],
    smem_bytes: u32,
    cb0_va: u64,
    cb0_size: u32,
) -> [u32; 64] {
    let mut q = [0u32; 64];
    let smem_aligned = align_up(smem_bytes as usize, 0x100) as u32;
    let smem_kb = smem_aligned.div_ceil(1024);
    let (min_cfg, target_cfg, max_cfg) = if smem_kb == 0 {
        (1u64, 9u64, 17u64) // 0 KB min, 32 KB target, 64 KB max
    } else if smem_kb <= 12 {
        (9u64, 9u64, 17u64) // <= 12 KB/CTA: 2-3 CTAs fit in 32 KB SMEM + full 64 KB L1
    } else {
        (17u64, 17u64, 17u64) // > 12 KB/CTA: carve 64 KB SMEM so 3-4 CTAs/SM fit
    };

    qmd_set_bits(&mut q, 134, 134, 1); // SM_GLOBAL_CACHING_ENABLE
    qmd_set_bits(&mut q, 189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
    qmd_set_bits(&mut q, 190, 190, 1); // INVALIDATE_INSTRUCTION_CACHE
    qmd_set_bits(&mut q, 191, 191, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
    qmd_set_bits(&mut q, 366, 366, 1); // RELEASE_MEMBAR_TYPE = FE_SYSMEMBAR
    qmd_set_bits(&mut q, 368, 369, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR
    qmd_set_bits(&mut q, 378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
    qmd_set_bits(&mut q, 384, 415, groups[0].max(1) as u64);
    qmd_set_bits(&mut q, 416, 431, groups[1].max(1) as u64);
    qmd_set_bits(&mut q, 448, 463, groups[2].max(1) as u64);
    qmd_set_bits(&mut q, 544, 561, smem_aligned as u64);
    qmd_set_bits(&mut q, 562, 568, min_cfg);
    qmd_set_bits(&mut q, 569, 575, max_cfg);
    qmd_set_bits(&mut q, 576, 579, 3); // QMD_VERSION = 3
    qmd_set_bits(&mut q, 580, 583, 2); // QMD_MAJOR_VERSION = 2
    qmd_set_bits(&mut q, 592, 607, workgroup[0].max(1) as u64);
    qmd_set_bits(&mut q, 608, 623, workgroup[1].max(1) as u64);
    qmd_set_bits(&mut q, 624, 639, workgroup[2].max(1) as u64);
    qmd_set_bits(&mut q, 648, 656, reg_count.max(16) as u64);
    qmd_set_bits(&mut q, 657, 663, target_cfg);
    qmd_set_bits(&mut q, 955, 959, 1); // BARRIER_COUNT = 1
    qmd_set_bits(&mut q, 984, 991, reg_count.clamp(16, 255) as u64);

    if cb0_va != 0 && cb0_size > 0 {
        let cb_sz = align_up(cb0_size as usize, 256) as u64;
        qmd_set_bits(&mut q, 640, 640, 1); // CONSTANT_BUFFER_VALID(0)
        qmd_set_bits(&mut q, 1024, 1055, cb0_va & 0xFFFF_FFFF);
        qmd_set_bits(&mut q, 1056, 1072, (cb0_va >> 32) & 0x1_FFFF);
        qmd_set_bits(&mut q, 1074, 1074, 1); // INVALIDATE
        qmd_set_bits(&mut q, 1075, 1087, (cb_sz >> 4).min(0x1FFF));
    }

    qmd_set_bits(&mut q, 1536, 1567, code_va & 0xFFFF_FFFF);
    qmd_set_bits(&mut q, 1568, 1584, (code_va >> 32) & 0x1_FFFF);
    q
}

// =========================================================================
// NvQueue (GPFIFO + Pushbuffer + QMD + DMA Copy)
// =========================================================================

const GPFIFO_ENTRIES: usize = 4096;
const ARENA_GPFIFO_OFF: usize = 0x00_0000; // 32 KiB (4096 * 8 B)
const ARENA_SEM_OFF: usize = 0x00_8000; // 4 KiB
const ARENA_PB_OFF: usize = 0x01_0000; // 1 MiB
const ARENA_PB_DWORDS: usize = 0x10_0000 / 4;
const ARENA_PB_RESERVE_DWORDS: usize = 32; // Reserved for sync()'s ordered WFI + semaphore release
const ARENA_QMD_OFF: usize = 0x11_0000; // 1 MiB (4096 QMDs * 256 B)
const ARENA_QMD_SLOTS: usize = 4096;
const ARENA_CB_OFF: usize = 0x21_0000; // 4 MiB constant buffer arena
const ARENA_CB_SIZE: usize = 0x40_0000;
const ARENA_TOTAL_SIZE: usize = ARENA_CB_OFF + ARENA_CB_SIZE;
const MAX_DMA_CHUNK: usize = 256 * 1024 * 1024;

#[inline]
fn nv_method(subch: u32, mthd: u32, count: u32) -> u32 {
    (1u32 << 29) | (count << 16) | (subch << 13) | (mthd >> 2)
}

pub struct NvQueue {
    dev: Arc<NvDevice>,
    kind: QueueKind,
    h_tsg: u32,
    h_chan: u32,
    h_comp: u32,
    h_dma: u32,
    work_submit_token: u32,
    gp_put: u32,
    pb_cursor: usize,
    qmd_cursor: usize,
    cb_cursor: usize,
    next_seq: u32,
    has_pending_work: bool,
    unflushed: bool,
    // Backing sysmem MUST outlive channel objects (dropped after explicit rm_free in Drop).
    arena: NvBuffer,
    userd: NvBuffer,
}

unsafe impl Send for NvQueue {}

impl NvQueue {
    pub(crate) fn new(dev: Arc<NvDevice>, kind: QueueKind) -> Result<Self, RuntimeError> {
        let arena = dev.alloc_sysmem(ARENA_TOTAL_SIZE)?;
        unsafe {
            ptr::write_bytes(arena.host_ptr, 0, ARENA_TOTAL_SIZE);
        }
        let userd = dev.alloc_sysmem_ex(0x10000, false, true)?;
        unsafe {
            ptr::write_bytes(userd.host_ptr, 0, 0x10000);
        }

        let engine_type = match kind {
            QueueKind::Compute => NV2080_ENGINE_TYPE_GRAPHICS,
            QueueKind::Copy => NV2080_ENGINE_TYPE_COPY0,
        };
        let h_tsg = dev.alloc_handle();
        let h_chan = dev.alloc_handle();
        let h_comp = if kind == QueueKind::Compute {
            dev.alloc_handle()
        } else {
            0
        };
        let h_dma = dev.alloc_handle();

        let mut tsgp = NvChanGroupParams {
            h_vaspace: dev.h_vas,
            engine_type,
            ..Default::default()
        };
        rm_alloc(
            dev.ctl_fd,
            dev.h_root,
            dev.h_dev,
            h_tsg,
            KEPLER_CHANNEL_GROUP_A,
            &mut tsgp,
        )?;

        let mut chp = NvChannelAllocParams {
            gp_fifo_offset: arena.gpu_va + ARENA_GPFIFO_OFF as u64,
            gp_fifo_entries: GPFIFO_ENTRIES as u32,
            h_vaspace: 0, // Inherited from parent TSG
            engine_type,
            ..Default::default()
        };
        chp.h_userd_memory[0] = userd.h_mem;
        chp.userd_offset[0] = 0;
        if let Err(e) = rm_alloc(
            dev.ctl_fd,
            dev.h_root,
            h_tsg,
            h_chan,
            TURING_CHANNEL_GPFIFO_A,
            &mut chp,
        ) {
            rm_free(dev.ctl_fd, dev.h_root, dev.h_dev, h_tsg);
            return Err(e);
        }

        if h_comp != 0 {
            if let Err(e) = rm_alloc_raw(
                dev.ctl_fd,
                dev.h_root,
                h_chan,
                h_comp,
                TURING_COMPUTE_A,
                0,
                0,
            ) {
                rm_free(dev.ctl_fd, dev.h_root, h_tsg, h_chan);
                rm_free(dev.ctl_fd, dev.h_root, dev.h_dev, h_tsg);
                return Err(e);
            }
        }

        let mut dmap = Nvc5b5AllocParams {
            version: 1,
            engine_type: NV2080_ENGINE_TYPE_COPY0,
        };
        if let Err(e) = rm_alloc(
            dev.ctl_fd,
            dev.h_root,
            h_chan,
            h_dma,
            TURING_DMA_COPY_A,
            &mut dmap,
        ) {
            if h_comp != 0 {
                rm_free(dev.ctl_fd, dev.h_root, h_chan, h_comp);
            }
            rm_free(dev.ctl_fd, dev.h_root, h_tsg, h_chan);
            rm_free(dev.ctl_fd, dev.h_root, dev.h_dev, h_tsg);
            return Err(e);
        }

        let mut sched = Nva06fScheduleParams {
            b_enable: 1,
            b_skip_submit: 0,
            b_skip_enable: 0,
        };
        rm_ctrl(
            dev.ctl_fd,
            dev.h_root,
            h_tsg,
            NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
            &mut sched,
        )?;

        let mut token = 0u32;
        rm_ctrl(
            dev.ctl_fd,
            dev.h_root,
            h_chan,
            NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &mut token,
        )?;

        let mut q = Self {
            dev,
            kind,
            h_tsg,
            h_chan,
            h_comp,
            h_dma,
            work_submit_token: token,
            gp_put: 0,
            pb_cursor: 0,
            qmd_cursor: 0,
            cb_cursor: 0,
            next_seq: 1,
            has_pending_work: false,
            unflushed: false,
            arena,
            userd,
        };
        q.emit_init_subchannels()?;
        Ok(q)
    }

    #[inline]
    fn sem_atomic(&self) -> &AtomicU32 {
        unsafe { &*(self.arena.host_ptr.add(ARENA_SEM_OFF) as *const AtomicU32) }
    }

    #[inline]
    fn sem_va(&self) -> u64 {
        self.arena.gpu_va + ARENA_SEM_OFF as u64
    }

    fn ensure_gpfifo_space(&mut self) -> Result<(), RuntimeError> {
        let gp_get = unsafe {
            ptr::read_volatile((self.userd.host_ptr as *const u32).add(USERD_GPGET_DWORD_IDX))
        };
        let next1 = (self.gp_put + 1) % (GPFIFO_ENTRIES as u32);
        let next2 = (self.gp_put + 2) % (GPFIFO_ENTRIES as u32);
        if next1 == gp_get || next2 == gp_get {
            self.sync(120_000)?;
        }
        Ok(())
    }

    fn pb_slice_mut(&mut self, needed_dwords: usize) -> Result<(u64, *mut u32), RuntimeError> {
        let limit = ARENA_PB_DWORDS - ARENA_PB_RESERVE_DWORDS;
        if needed_dwords > limit {
            return Err(RuntimeError::InvalidArg("pushbuffer command too large"));
        }
        if self.pb_cursor + needed_dwords > limit {
            self.sync(120_000)?;
        }
        let start = self.pb_cursor;
        let va = self.arena.gpu_va + (ARENA_PB_OFF + start * 4) as u64;
        let ptr = unsafe { (self.arena.host_ptr.add(ARENA_PB_OFF) as *mut u32).add(start) };
        Ok((va, ptr))
    }

    fn push_gpfifo_raw(&mut self, pb_va: u64, dwords: usize, ring_now: bool) {
        let entry_ptr = unsafe {
            (self.arena.host_ptr.add(ARENA_GPFIFO_OFF) as *mut u32)
                .add((self.gp_put as usize) * 2)
        };
        let e0 = (pb_va as u32) & 0xFFFF_FFFC;
        let e1 = (((pb_va >> 32) as u32) & 0xFF) | ((dwords as u32) << 10) | (1u32 << 31);
        unsafe {
            ptr::write_volatile(entry_ptr, e0);
            ptr::write_volatile(entry_ptr.add(1), e1);
        }
        self.gp_put = (self.gp_put + 1) % (GPFIFO_ENTRIES as u32);
        self.unflushed = true;
        if ring_now {
            self.flush();
        }
    }

    fn submit_gpfifo(
        &mut self,
        pb_va: u64,
        dwords: usize,
        ring_now: bool,
        marks_work: bool,
    ) -> Result<(), RuntimeError> {
        self.push_gpfifo_raw(pb_va, dwords, ring_now);
        if marks_work {
            self.has_pending_work = true;
        }
        Ok(())
    }

    pub fn flush(&mut self) {
        if !self.unflushed {
            return;
        }
        fence(Ordering::SeqCst);
        unsafe {
            ptr::write_volatile(
                (self.userd.host_ptr as *mut u32).add(USERD_GPPUT_DWORD_IDX),
                self.gp_put,
            );
        }
        self.dev.ring_doorbell(self.work_submit_token);
        self.unflushed = false;
    }

    fn emit_init_subchannels(&mut self) -> Result<(), RuntimeError> {
        self.ensure_gpfifo_space()?;
        let (pb_va, pb) = self.pb_slice_mut(32)?;
        let mut n = 0usize;
        unsafe {
            if self.kind == QueueKind::Compute {
                *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_SET_OBJECT, 1); n += 1;
                *pb.add(n) = TURING_COMPUTE_A; n += 1;
                *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_SET_SPA_VERSION, 1); n += 1;
                *pb.add(n) = (7u32 << 8) | 5u32; n += 1;
                *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2); n += 1;
                *pb.add(n) = 0x7FFF; n += 1;
                *pb.add(n) = 0; n += 1;
                *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2); n += 1;
                *pb.add(n) = 0x7FFE; n += 1;
                *pb.add(n) = 0; n += 1;
                *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3); n += 1;
                *pb.add(n) = 0; n += 1;
                *pb.add(n) = 0; n += 1;
                *pb.add(n) = self.dev.sm_count.max(64); n += 1;
            }
            *pb.add(n) = nv_method(SUBCH_DMA, NVC5B5_SET_OBJECT, 1); n += 1;
            *pb.add(n) = TURING_DMA_COPY_A; n += 1;
        }
        self.pb_cursor += n;
        self.submit_gpfifo(pb_va, n, true, true)
    }

    pub fn sync(&mut self, timeout_ms: u32) -> Result<(), RuntimeError> {
        if !self.has_pending_work {
            self.flush();
            return Ok(());
        }
        // Emit an in-order WAIT_FOR_IDLE + host-channel semaphore release using the reserved
        // PB/GPFIFO tail slots. Because async QMDs can finish out of order when `barrier=false`,
        // releasing the timeline strictly from GPFIFO after WFI prevents backwards overwrites.
        let target = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let sva = self.sem_va();
        let start = self.pb_cursor;
        let pb_va = self.arena.gpu_va + (ARENA_PB_OFF + start * 4) as u64;
        let pb = unsafe { (self.arena.host_ptr.add(ARENA_PB_OFF) as *mut u32).add(start) };
        let mut n = 0usize;
        unsafe {
            if self.kind == QueueKind::Compute {
                *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_WAIT_FOR_IDLE, 1); n += 1;
                *pb.add(n) = 0; n += 1;
            }
            *pb.add(n) = nv_method(0, NVC46F_SEMAPHOREA, 4); n += 1;
            *pb.add(n) = ((sva >> 32) as u32) & 0xFF; n += 1;
            *pb.add(n) = (sva as u32) & 0xFFFF_FFFC; n += 1;
            *pb.add(n) = target; n += 1;
            *pb.add(n) = NVC46F_SEMAPHORED_OP_RELEASE | NVC46F_SEMAPHORED_RELEASE_SIZE_4BYTE; n += 1;
        }
        self.pb_cursor += n;
        self.push_gpfifo_raw(pb_va, n, true);

        let t0 = Instant::now();
        let deadline = t0 + Duration::from_millis(timeout_ms as u64);
        let spin_until = t0 + Duration::from_micros(50);
        let mut spins = 0u32;
        let mut sleeping = false;
        loop {
            let cur = self.sem_atomic().load(Ordering::Acquire);
            if cur.wrapping_sub(target) < 0x8000_0000 {
                self.has_pending_work = false;
                self.pb_cursor = 0;
                self.qmd_cursor = 0;
                self.cb_cursor = 0;
                return Ok(());
            }
            if sleeping {
                if Instant::now() >= deadline {
                    return Err(RuntimeError::Timeout(
                        "NVIDIA GPU did not complete GPFIFO work before timeout",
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
                        "NVIDIA GPU did not complete GPFIFO work before timeout",
                    ));
                }
                if now >= spin_until {
                    sleeping = true;
                }
            }
            std::hint::spin_loop();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_async_ex(
        &mut self,
        kernel: &NvKernel,
        groups: [u32; 3],
        workgroup: [u16; 3],
        dynamic_lds_bytes: u32,
        kernarg: Option<&[u8]>,
        barrier: bool,
        defer_doorbell: bool,
    ) -> Result<(), RuntimeError> {
        if self.kind != QueueKind::Compute {
            return Err(RuntimeError::Unsupported(
                "dispatch requires SPASM_QUEUE_COMPUTE",
            ));
        }
        let arg_bytes = kernarg.unwrap_or(&[]);
        let arg_aligned = align_up(arg_bytes.len().max(kernel.kernarg_size as usize), 256);
        if arg_aligned > ARENA_CB_SIZE {
            return Err(RuntimeError::InvalidArg("kernarg exceeds CB0 ring size"));
        }
        // Check ALL ring capacities BEFORE writing CB0/QMD/PB so any sync() cleanly resets them.
        if (arg_aligned > 0 && self.cb_cursor + arg_aligned > ARENA_CB_SIZE)
            || self.qmd_cursor >= ARENA_QMD_SLOTS
            || self.pb_cursor + 10 > ARENA_PB_DWORDS - ARENA_PB_RESERVE_DWORDS
        {
            self.sync(120_000)?;
        }
        self.ensure_gpfifo_space()?;

        let (cb0_va, cb0_sz) = if arg_aligned > 0 {
            let off = self.cb_cursor;
            unsafe {
                let dst = self.arena.host_ptr.add(ARENA_CB_OFF + off);
                ptr::write_bytes(dst, 0, arg_aligned);
                if !arg_bytes.is_empty() {
                    ptr::copy_nonoverlapping(arg_bytes.as_ptr(), dst, arg_bytes.len());
                }
            }
            self.cb_cursor += arg_aligned;
            (
                self.arena.gpu_va + (ARENA_CB_OFF + off) as u64,
                arg_aligned as u32,
            )
        } else {
            (0, 0)
        };

        let qmd = build_qmd_v23(
            kernel.code_buf.gpu_va,
            kernel.reg_count,
            groups,
            workgroup,
            kernel.lds_bytes.saturating_add(dynamic_lds_bytes),
            cb0_va,
            cb0_sz,
        );
        let qmd_off = ARENA_QMD_OFF + self.qmd_cursor * 256;
        self.qmd_cursor += 1;
        unsafe {
            ptr::copy_nonoverlapping(
                qmd.as_ptr() as *const u8,
                self.arena.host_ptr.add(qmd_off),
                256,
            );
        }
        let qmd_va = self.arena.gpu_va + qmd_off as u64;

        let (pb_va, pb) = self.pb_slice_mut(10)?;
        let mut n = 0usize;
        unsafe {
            if barrier {
                *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_WAIT_FOR_IDLE, 1); n += 1;
                *pb.add(n) = 0; n += 1;
            }
            *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1); n += 1;
            *pb.add(n) = (1u32 << 0) | (1u32 << 4) | (1u32 << 12); n += 1;
            *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_SEND_PCAS_A, 1); n += 1;
            *pb.add(n) = (qmd_va >> 8) as u32; n += 1;
            *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_SEND_SIGNALING_PCAS_B, 1); n += 1;
            *pb.add(n) = 3; n += 1;
        }
        self.pb_cursor += n;
        self.submit_gpfifo(pb_va, n, !defer_doorbell, true)
    }

    pub fn copy(&mut self, dst_va: u64, src_va: u64, size: usize) -> Result<(), RuntimeError> {
        if size == 0 {
            return Ok(());
        }
        let mut done = 0usize;
        while done < size {
            let chunk = (size - done).min(MAX_DMA_CHUNK);
            let is_last = done + chunk == size;
            let s_va = src_va + done as u64;
            let d_va = dst_va + done as u64;

            self.ensure_gpfifo_space()?;
            let (pb_va, pb) = self.pb_slice_mut(16)?;
            let mut n = 0usize;
            unsafe {
                *pb.add(n) = nv_method(SUBCH_DMA, NVC5B5_OFFSET_IN_UPPER, 4); n += 1;
                *pb.add(n) = (s_va >> 32) as u32; n += 1;
                *pb.add(n) = s_va as u32; n += 1;
                *pb.add(n) = (d_va >> 32) as u32; n += 1;
                *pb.add(n) = d_va as u32; n += 1;
                *pb.add(n) = nv_method(SUBCH_DMA, NVC5B5_LINE_LENGTH_IN, 1); n += 1;
                *pb.add(n) = chunk as u32; n += 1;
                let launch = 2u32 | (1u32 << 2) | (1u32 << 7) | (1u32 << 8);
                *pb.add(n) = nv_method(SUBCH_DMA, NVC5B5_LAUNCH_DMA, 1); n += 1;
                *pb.add(n) = launch; n += 1;
            }
            self.pb_cursor += n;
            self.submit_gpfifo(pb_va, n, is_last, true)?;
            done += chunk;
        }
        Ok(())
    }

    pub fn record_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        let ev_seq = ev.next_target()?;
        let ev_va = ev.gpu_va();

        self.ensure_gpfifo_space()?;
        let (pb_va, pb) = self.pb_slice_mut(16)?;
        let mut n = 0usize;
        unsafe {
            if self.kind == QueueKind::Compute {
                *pb.add(n) = nv_method(SUBCH_COMPUTE, NVC5C0_WAIT_FOR_IDLE, 1); n += 1;
                *pb.add(n) = 0; n += 1;
            }
            // Release user event semaphore (4-byte, WFI)
            *pb.add(n) = nv_method(0, NVC46F_SEMAPHOREA, 4); n += 1;
            *pb.add(n) = ((ev_va >> 32) as u32) & 0xFF; n += 1;
            *pb.add(n) = (ev_va as u32) & 0xFFFF_FFFC; n += 1;
            *pb.add(n) = ev_seq; n += 1;
            *pb.add(n) = NVC46F_SEMAPHORED_OP_RELEASE | NVC46F_SEMAPHORED_RELEASE_SIZE_4BYTE; n += 1;
        }
        self.pb_cursor += n;
        self.submit_gpfifo(pb_va, n, true, true)
    }

    pub fn wait_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        let target = ev.target();
        if target == 0 || ev.is_complete() {
            return Ok(());
        }
        let ev_va = ev.gpu_va();
        self.ensure_gpfifo_space()?;
        let (pb_va, pb) = self.pb_slice_mut(8)?;
        let mut n = 0usize;
        unsafe {
            *pb.add(n) = nv_method(0, NVC46F_SEMAPHOREA, 4); n += 1;
            *pb.add(n) = ((ev_va >> 32) as u32) & 0xFF; n += 1;
            *pb.add(n) = (ev_va as u32) & 0xFFFF_FFFC; n += 1;
            *pb.add(n) = target; n += 1;
            *pb.add(n) = NVC46F_SEMAPHORED_OP_ACQ_GEQ | (1u32 << 12); n += 1; // ACQUIRE_SWITCH_ENABLED
        }
        self.pb_cursor += n;
        self.submit_gpfifo(pb_va, n, true, true)
    }
}

impl Drop for NvQueue {
    fn drop(&mut self) {
        let _ = self.sync(5_000);
        rm_free(self.dev.ctl_fd, self.dev.h_root, self.h_chan, self.h_dma);
        if self.h_comp != 0 {
            rm_free(self.dev.ctl_fd, self.dev.h_root, self.h_chan, self.h_comp);
        }
        rm_free(self.dev.ctl_fd, self.dev.h_root, self.h_tsg, self.h_chan);
        rm_free(self.dev.ctl_fd, self.dev.h_root, self.dev.h_dev, self.h_tsg);
    }
}
