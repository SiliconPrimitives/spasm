//! Sysfs KFD topology and DRM display-connection discovery.

use crate::kfd::{close, kfd_ioctl, open_rw_cloexec};
use std::ffi::CString;
use std::fs;
use std::mem::size_of;
use std::os::raw::c_ulong;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GpuNodeInfo {
    pub node_id: u32,
    pub gpu_id: u32,
    pub gfx_target_version: u32,
    pub drm_render_minor: u32,
    pub simd_count: u32,
    pub max_waves_per_simd: u32,
    pub num_xcc: u32,
    pub cu_count: u32,
    pub wave_front_size: u32,
    pub lds_size_in_kb: u32,
    pub l2_bytes: u64,
    pub cwsr_size: u32,
    pub ctl_stack_size: u32,
    pub vram_bytes: u64,
    pub is_apu: bool,
    pub pci_domain: u32,
    pub pci_location_id: u32,
    pub has_display: bool,
    pub name: String,
}

impl GpuNodeInfo {
    /// Recognized ISA architecture for this device node (if supported).
    pub fn arch(&self) -> Option<spasm_isa::Arch> {
        spasm_isa::Arch::from_u32(self.gfx_target_version)
    }

    /// True if this device is a host CPU rather than a GPU.
    pub fn is_cpu(&self) -> bool {
        self.arch().is_some_and(spasm_isa::Arch::is_cpu)
    }

    /// True if this device is an NVIDIA GPU managed via `/dev/nvidiactl`.
    pub fn is_nvidia(&self) -> bool {
        self.arch().is_some_and(spasm_isa::Arch::is_nvidia)
    }

    /// Lowercase PCI bus ID formatted as `"domain:bus:device.function"` (e.g. `"0000:09:00.0"`),
    /// or `"cpu0"` for host CPU devices.
    pub fn pci_bus_id(&self) -> String {
        if self.is_cpu() {
            return "cpu0".to_owned();
        }
        let bus = (self.pci_location_id >> 8) & 0xFF;
        let dev = (self.pci_location_id >> 3) & 0x1F;
        let func = self.pci_location_id & 0x07;
        format!("{:04x}:{:02x}:{:02x}.{:x}", self.pci_domain, bus, dev, func)
    }

    /// Estimate available GPU-usable unified memory (VRAM carveout + GTT) on APUs
    /// where `AMDKFD_IOC_AVAILABLE_MEMORY` reports 0.
    pub fn available_memory_apu(&self) -> u64 {
        let (vram_total, vram_used, gtt_total, gtt_used) = drm_mem_info(self.drm_render_minor);
        let vram_free = vram_total.saturating_sub(vram_used);
        let gtt_free = gtt_total.saturating_sub(gtt_used);
        let sys_avail = system_mem_available();
        let gtt_usable = if sys_avail > 0 {
            gtt_free.min(sys_avail)
        } else {
            gtt_free
        };
        let combined = vram_free.saturating_add(gtt_usable);
        if combined > 0 {
            combined
        } else {
            self.vram_bytes
        }
    }
}

fn read_u64_file(path: &Path) -> u64 {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

/// Read `(vram_total, vram_used, gtt_total, gtt_used)` in bytes from DRM sysfs.
pub fn drm_mem_info(render_minor: u32) -> (u64, u64, u64, u64) {
    let dev_dir = format!("/sys/class/drm/renderD{render_minor}/device");
    let base = Path::new(&dev_dir);
    (
        read_u64_file(&base.join("mem_info_vram_total")),
        read_u64_file(&base.join("mem_info_vram_used")),
        read_u64_file(&base.join("mem_info_gtt_total")),
        read_u64_file(&base.join("mem_info_gtt_used")),
    )
}

/// Read Linux `MemAvailable` in bytes from `/proc/meminfo`.
pub fn system_mem_available() -> u64 {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<u64>() {
                    return kb.saturating_mul(1024);
                }
            }
        }
    }
    0
}

fn parse_kv_file(path: &Path) -> Vec<(String, u64)> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let k = parts.next()?.to_string();
            let v = parts.next()?.parse::<u64>().ok()?;
            Some((k, v))
        })
        .collect()
}

fn get_prop(props: &[(String, u64)], key: &str) -> u64 {
    props
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| *v)
        .unwrap_or(0)
}

// Linux DRM / AMDGPU UAPI (`<drm/amdgpu_drm.h>`):
//   DRM_IOCTL_AMDGPU_INFO = DRM_IOW(DRM_COMMAND_BASE + DRM_AMDGPU_INFO, struct drm_amdgpu_info)
//   DRM_IOCTL_BASE = 'd', DRM_COMMAND_BASE = 0x40, DRM_AMDGPU_INFO = 0x05 -> nr = 0x45.
const DRM_IOCTL_AMDGPU_INFO: c_ulong =
    (1 << 30) | ((size_of::<DrmAmdgpuInfo>() as c_ulong) << 16) | ((b'd' as c_ulong) << 8) | 0x45;
const AMDGPU_INFO_DEV_INFO: u32 = 0x16;
const AMDGPU_IDS_FLAGS_FUSION: u64 = 0x01;

#[repr(C)]
#[derive(Default)]
struct DrmAmdgpuInfo {
    return_pointer: u64,
    return_size: u32,
    query: u32,
    extra: [u32; 4],
}
const _: () = assert!(size_of::<DrmAmdgpuInfo>() == 32);

/// Prefix of `struct drm_amdgpu_info_device` through `ids_flags` (byte offset 136).
/// `AMDGPU_INFO_DEV_INFO` copies `min(return_size, sizeof(*dev_info))` bytes.
#[repr(C)]
#[derive(Default)]
struct DrmAmdgpuInfoDevicePrefix {
    device_id: u32,
    chip_rev: u32,
    external_rev: u32,
    pci_rev: u32,
    family: u32,
    num_shader_engines: u32,
    num_shader_arrays_per_engine: u32,
    gpu_counter_freq: u32,
    max_engine_clock: u64,
    max_memory_clock: u64,
    cu_active_number: u32,
    cu_ao_mask: u32,
    cu_bitmap: [[u32; 4]; 4],
    enabled_rb_pipes_mask: u32,
    num_rb_pipes: u32,
    num_hw_gfx_contexts: u32,
    pcie_gen: u32,
    ids_flags: u64,
}
const _: () = assert!(size_of::<DrmAmdgpuInfoDevicePrefix>() == 144);
const _: () = assert!(std::mem::offset_of!(DrmAmdgpuInfoDevicePrefix, ids_flags) == 136);

/// Query the kernel's authoritative `AMDGPU_IDS_FLAGS_FUSION` (`AMD_IS_APU`) flag
/// via `DRM_IOCTL_AMDGPU_INFO(AMDGPU_INFO_DEV_INFO)` on `/dev/dri/renderD<minor>`.
fn drm_query_is_apu(render_minor: u32) -> Option<bool> {
    let path = CString::new(format!("/dev/dri/renderD{render_minor}")).ok()?;
    let fd = open_rw_cloexec(&path).ok()?;
    let mut dev_info = DrmAmdgpuInfoDevicePrefix::default();
    let mut info = DrmAmdgpuInfo {
        return_pointer: (&mut dev_info as *mut DrmAmdgpuInfoDevicePrefix) as u64,
        return_size: size_of::<DrmAmdgpuInfoDevicePrefix>() as u32,
        query: AMDGPU_INFO_DEV_INFO,
        extra: [0; 4],
    };
    let rc = kfd_ioctl(fd, DRM_IOCTL_AMDGPU_INFO, &mut info);
    unsafe {
        close(fd);
    }
    rc.ok().map(|()| (dev_info.ids_flags & AMDGPU_IDS_FLAGS_FUSION) != 0)
}

/// Sysfs-only fallback when `/dev/dri/renderD<minor>` cannot be opened or queried.
fn is_apu_sysfs_fallback(
    has_vram_vendor: bool,
    has_uma_dir: bool,
    drm_vram_total: u64,
    kfd_vram_bytes: u64,
) -> bool {
    if has_vram_vendor {
        false
    } else if has_uma_dir || kfd_vram_bytes == 0 {
        true
    } else if drm_vram_total > 0 {
        kfd_vram_bytes > drm_vram_total
    } else {
        false
    }
}

/// Detect whether any DRM display connector attached to `renderD<minor>` is connected.
pub(crate) fn render_node_has_connected_display(render_minor: u32) -> bool {
    let drm_dir = format!("/sys/class/drm/renderD{render_minor}/device/drm");
    let Ok(entries) = fs::read_dir(&drm_dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("card") {
            continue;
        }
        let card_path = Path::new("/sys/class/drm").join(&name);
        let Ok(conns) = fs::read_dir(&card_path) else {
            continue;
        };
        let prefix = format!("{name_str}-");
        for conn in conns.flatten() {
            let cname = conn.file_name();
            if !cname.to_string_lossy().starts_with(&prefix) {
                continue;
            }
            let status_path = conn.path().join("status");
            if let Ok(status) = fs::read_to_string(status_path) {
                if status.trim() == "connected" {
                    return true;
                }
            }
        }
    }
    false
}

/// Discover all KFD GPU nodes sorted deterministically by `drm_render_minor`.
pub fn discover_gpus() -> Result<Vec<GpuNodeInfo>, std::io::Error> {
    let base = Path::new("/sys/class/kfd/kfd/topology/nodes");
    let mut gpus = Vec::new();

    for entry in fs::read_dir(base)? {
        let entry = entry?;
        let node_name = entry.file_name();
        let Ok(node_id) = node_name.to_string_lossy().parse::<u32>() else {
            continue;
        };
        let node_path = entry.path();
        let Ok(gpu_id_str) = fs::read_to_string(node_path.join("gpu_id")) else {
            continue;
        };
        let Ok(gpu_id) = gpu_id_str.trim().parse::<u32>() else {
            continue;
        };
        if gpu_id == 0 {
            continue; // Host CPU node
        }

        let props = parse_kv_file(&node_path.join("properties"));
        let simd_count = get_prop(&props, "simd_count") as u32;
        if simd_count == 0 {
            continue;
        }
        let simd_per_cu = get_prop(&props, "simd_per_cu").max(1) as u32;
        let drm_render_minor = get_prop(&props, "drm_render_minor") as u32;

        let (drm_vram_total, _, drm_gtt_total, _) = drm_mem_info(drm_render_minor);
        let drm_dev_dir = format!("/sys/class/drm/renderD{drm_render_minor}/device");

        let mut kfd_vram_bytes = 0u64;
        if let Ok(banks) = fs::read_dir(node_path.join("mem_banks")) {
            for b in banks.flatten() {
                let bprops = parse_kv_file(&b.path().join("properties"));
                let heap = get_prop(&bprops, "heap_type");
                if heap == 1 || heap == 2 {
                    kfd_vram_bytes += get_prop(&bprops, "size_in_bytes");
                }
            }
        }

        // Linux KFD reports `local_mem_size 0` for both APUs and discrete GPUs on modern kernels.
        // Prefer the kernel's authoritative `AMDGPU_IDS_FLAGS_FUSION` (`AMD_IS_APU`) flag from
        // `DRM_IOCTL_AMDGPU_INFO(AMDGPU_INFO_DEV_INFO)`, falling back to sysfs heuristics if the
        // render node cannot be opened.
        let is_apu = drm_query_is_apu(drm_render_minor).unwrap_or_else(|| {
            let has_vram_vendor = fs::read_to_string(format!("{drm_dev_dir}/mem_info_vram_vendor"))
                .ok()
                .is_some_and(|s| !s.trim().is_empty());
            let has_uma_dir = Path::new(&format!("{drm_dev_dir}/uma")).exists();
            is_apu_sysfs_fallback(has_vram_vendor, has_uma_dir, drm_vram_total, kfd_vram_bytes)
        });

        // On APUs, prefer DRM `mem_info_vram_total + mem_info_gtt_total` over KFD's `ttm.pages_limit`.
        // On discrete GPUs, prefer DRM `mem_info_vram_total` (matching KFD's physical VRAM bank).
        let vram_bytes = if is_apu {
            let combined = drm_vram_total.saturating_add(drm_gtt_total);
            if combined > 0 {
                combined
            } else {
                kfd_vram_bytes
            }
        } else if drm_vram_total > 0 {
            drm_vram_total
        } else {
            kfd_vram_bytes
        };

        let has_display = render_node_has_connected_display(drm_render_minor);

        let mut l2_bytes = 0u64;
        if let Ok(caches) = fs::read_dir(node_path.join("caches")) {
            for c in caches.flatten() {
                let cprops = parse_kv_file(&c.path().join("properties"));
                if get_prop(&cprops, "level") == 2 {
                    l2_bytes = l2_bytes.saturating_add(get_prop(&cprops, "size").saturating_mul(1024));
                }
            }
        }

        let gfx_target_version = get_prop(&props, "gfx_target_version") as u32;
        let name = fs::read_to_string(format!(
            "/sys/class/drm/renderD{drm_render_minor}/device/product_name"
        ))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if let Some(arch) = spasm_isa::Arch::from_u32(gfx_target_version) {
                format!("AMD Radeon ({})", arch.model())
            } else {
                format!("AMD GPU (gfx{gfx_target_version})")
            }
        });

        gpus.push(GpuNodeInfo {
            node_id,
            gpu_id,
            gfx_target_version,
            drm_render_minor,
            simd_count,
            max_waves_per_simd: get_prop(&props, "max_waves_per_simd") as u32,
            num_xcc: get_prop(&props, "num_xcc").max(1) as u32,
            cu_count: simd_count / simd_per_cu,
            wave_front_size: get_prop(&props, "wave_front_size") as u32,
            lds_size_in_kb: get_prop(&props, "lds_size_in_kb") as u32,
            l2_bytes,
            cwsr_size: get_prop(&props, "cwsr_size") as u32,
            ctl_stack_size: get_prop(&props, "ctl_stack_size") as u32,
            vram_bytes,
            is_apu,
            pci_domain: get_prop(&props, "domain") as u32,
            pci_location_id: get_prop(&props, "location_id") as u32,
            has_display,
            name,
        });
    }

    gpus.sort_by_key(|g| g.drm_render_minor);
    Ok(gpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amdgpu_info_ioctl_abi() {
        assert_eq!(DRM_IOCTL_AMDGPU_INFO, 0x4020_6445);
        assert_eq!(size_of::<DrmAmdgpuInfo>(), 32);
        assert_eq!(size_of::<DrmAmdgpuInfoDevicePrefix>(), 144);
        assert_eq!(std::mem::offset_of!(DrmAmdgpuInfoDevicePrefix, ids_flags), 136);
    }

    #[test]
    fn sysfs_fallback_distinguishes_dgpu_and_apu() {
        const GIB: u64 = 1 << 30;
        // Discrete GPU with VRAM vendor file (e.g. gfx1201 32 GiB).
        assert!(!is_apu_sysfs_fallback(true, false, 32 * GIB, 32 * GIB));
        // Discrete GPU without VRAM vendor file, KFD bank matches DRM VRAM total.
        assert!(!is_apu_sysfs_fallback(false, false, 32 * GIB, 32 * GIB));
        // APU with large BIOS carveout (e.g. Strix Halo 96 GiB carveout >= 64 GiB TTM limit)
        // where `uma/` sysfs directory is present.
        assert!(is_apu_sysfs_fallback(false, true, 96 * GIB, 64 * GIB));
        // APU with small BIOS carveout (512 MiB) and larger KFD TTM bank (48 GiB).
        assert!(is_apu_sysfs_fallback(false, false, 512 << 20, 48 * GIB));
        // APU with no KFD VRAM bank reported.
        assert!(is_apu_sysfs_fallback(false, false, 512 << 20, 0));
    }
}
