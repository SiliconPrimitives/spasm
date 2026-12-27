//! Sysfs KFD topology and DRM display-connection discovery.

use std::fs;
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

    /// True if this device is a host CPU rather than a KFD GPU.
    pub fn is_cpu(&self) -> bool {
        self.arch().is_some_and(spasm_isa::Arch::is_cpu)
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

/// Detect whether any DRM display connector attached to `renderD<minor>` is connected.
fn render_node_has_connected_display(render_minor: u32) -> bool {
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

        let local_mem_size = get_prop(&props, "local_mem_size");
        let is_apu = local_mem_size == 0;

        // Read primary VRAM bank size (heap_type 1 or 2).
        // On APUs (`local_mem_size == 0`), KFD's mem_banks often reflects `ttm.pages_limit`
        // rather than real physical VRAM+GTT; prefer DRM `mem_info_vram_total + mem_info_gtt_total`.
        let mut vram_bytes = 0u64;
        if is_apu {
            let (vram_total, _, gtt_total, _) = drm_mem_info(drm_render_minor);
            if vram_total > 0 || gtt_total > 0 {
                vram_bytes = vram_total.saturating_add(gtt_total);
            }
        }
        if vram_bytes == 0 {
            if let Ok(banks) = fs::read_dir(node_path.join("mem_banks")) {
                for b in banks.flatten() {
                    let bprops = parse_kv_file(&b.path().join("properties"));
                    let heap = get_prop(&bprops, "heap_type");
                    if heap == 1 || heap == 2 {
                        vram_bytes += get_prop(&bprops, "size_in_bytes");
                    }
                }
            }
        }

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
