//! Host x86-64 CPU execution backend for `spasm-runtime` (zero external dependencies).
//!
//! Calling convention (System V AMD64 ABI):
//! ```c
//! typedef void (*spasm_cpu_kernel_fn)(
//!     const void *kernarg, // rdi
//!     uint32_t gx,         // esi  (workgroup x: 0..groups_x-1)
//!     uint32_t gy,         // edx  (workgroup y: 0..groups_y-1)
//!     uint32_t gz,         // ecx  (workgroup z: 0..groups_z-1)
//!     uint32_t groups_x,   // r8d
//!     uint32_t groups_y    // r9d
//! );
//! ```

use crate::kfd::{
    last_errno, mmap, mprotect, munmap, MAP_ANONYMOUS, MAP_FAILED, MAP_PRIVATE, PROT_EXEC,
    PROT_READ, PROT_WRITE,
};
use crate::topology::{system_mem_available, GpuNodeInfo};
use crate::{align_up, Event, QueueKind, RuntimeError};
use spasm_isa::Arch;
use std::cell::UnsafeCell;
use std::fs;
use std::hint::spin_loop;
use std::os::raw::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub type CpuKernelFn = unsafe extern "C" fn(
    kernarg: *const u8,
    gx: u32,
    gy: u32,
    gz: u32,
    groups_x: u32,
    groups_y: u32,
);

/// Discover the host CPU as a SPASM compute device (x86-64 Linux).
pub fn discover_cpu() -> Option<GpuNodeInfo> {
    #[cfg(not(target_arch = "x86_64"))]
    {
        return None;
    }

    #[cfg(target_arch = "x86_64")]
    {
        let arch = if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            Arch::X86_64Avx512
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            Arch::X86_64Avx2
        } else {
            Arch::X86_64Baseline
        };

        let threads = read_cpu_physical_cores().unwrap_or_else(|| {
            thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(1)
        });
        let name = read_cpu_model_name().unwrap_or_else(|| "x86-64 CPU".to_owned());
        let mem_total = read_system_mem_total();
        let vram_bytes = if mem_total > 0 {
            mem_total
        } else {
            system_mem_available()
        };
        let l2_bytes = read_cpu_l2_bytes();
        let wave_front_size = match arch {
            Arch::X86_64Avx512 => 16,
            Arch::X86_64Avx2 => 8,
            _ => 4,
        };

        Some(GpuNodeInfo {
            node_id: u32::MAX,
            gpu_id: 0xFFFF_8664,
            gfx_target_version: arch as u32,
            drm_render_minor: u32::MAX,
            simd_count: threads,
            max_waves_per_simd: 1,
            num_xcc: 1,
            cu_count: threads,
            wave_front_size,
            lds_size_in_kb: 48,
            l2_bytes,
            cwsr_size: 0,
            ctl_stack_size: 0,
            vram_bytes,
            is_apu: true,
            pci_domain: 0,
            pci_location_id: 0,
            has_display: false,
            name,
        })
    }
}

fn read_cpu_physical_cores() -> Option<u32> {
    let entries = fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut cores: Vec<(u32, u32)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(rest) = s.strip_prefix("cpu") else { continue };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let topo = entry.path().join("topology");
        let Ok(pkg_s) = fs::read_to_string(topo.join("physical_package_id")) else {
            continue;
        };
        let Ok(core_s) = fs::read_to_string(topo.join("core_id")) else {
            continue;
        };
        let (Ok(pkg), Ok(core)) = (pkg_s.trim().parse::<u32>(), core_s.trim().parse::<u32>()) else {
            continue;
        };
        let pair = (pkg, core);
        if !cores.contains(&pair) {
            cores.push(pair);
        }
    }
    if cores.is_empty() {
        None
    } else {
        Some(cores.len() as u32)
    }
}

fn read_cpu_model_name() -> Option<String> {
    let text = fs::read_to_string("/proc/cpuinfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("model name") {
            if let Some((_, val)) = rest.split_once(':') {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
    }
    None
}

fn read_system_mem_total() -> u64 {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<u64>() {
                    return kb.saturating_mul(1024);
                }
            }
        }
    }
    0
}

fn read_cpu_l2_bytes() -> u64 {
    let dir = "/sys/devices/system/cpu/cpu0/cache";
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let level = fs::read_to_string(p.join("level"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        if level != 2 {
            continue;
        }
        if let Ok(sz_s) = fs::read_to_string(p.join("size")) {
            let s = sz_s.trim();
            if let Some(kb) = s.strip_suffix('K').and_then(|n| n.parse::<u64>().ok()) {
                return kb * 1024;
            }
            if let Some(mb) = s.strip_suffix('M').and_then(|n| n.parse::<u64>().ok()) {
                return mb * 1024 * 1024;
            }
        }
    }
    0
}

/// W^X executable code page holding a JIT-loaded x86-64 SPASM kernel.
pub struct CpuKernel {
    ptr: *mut c_void,
    map_size: usize,
    code_len: usize,
    lds_bytes: u32,
}

unsafe impl Send for CpuKernel {}
unsafe impl Sync for CpuKernel {}

impl CpuKernel {
    pub fn from_code(code: &[u8], lds_bytes: u32) -> Result<Self, RuntimeError> {
        if code.is_empty() {
            return Err(RuntimeError::InvalidArg("x86-64 kernel code is empty"));
        }
        let map_size = align_up(code.len(), 4096);
        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                map_size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(RuntimeError::Os("mmap(cpu kernel RW)", last_errno()));
        }
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), ptr as *mut u8, code.len());
            if mprotect(ptr, map_size, PROT_READ | PROT_EXEC) != 0 {
                let err = last_errno();
                munmap(ptr, map_size);
                return Err(RuntimeError::Os("mprotect(cpu kernel RX)", err));
            }
        }
        Ok(Self {
            ptr,
            map_size,
            code_len: code.len(),
            lds_bytes,
        })
    }

    #[inline]
    pub fn entry_va(&self) -> u64 {
        self.ptr as u64
    }

    #[inline]
    pub fn entry_fn(&self) -> CpuKernelFn {
        unsafe { std::mem::transmute::<*mut c_void, CpuKernelFn>(self.ptr) }
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    #[inline]
    pub fn lds_bytes(&self) -> u32 {
        self.lds_bytes
    }
}

impl Drop for CpuKernel {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr, self.map_size);
        }
    }
}

// =========================================================================
// Persistent zero-dependency worker pool for parallel workgroup execution
// =========================================================================

#[derive(Clone, Copy)]
struct DispatchJob {
    entry: CpuKernelFn,
    kernarg_ptr: usize,
    gx_dim: u32,
    gy_dim: u32,
    total_groups: u64,
    chunk: u64,
}

struct PoolShared {
    job_cell: UnsafeCell<DispatchJob>,
    generation: AtomicU64,
    next_group: AtomicU64,
    active_workers: AtomicUsize,
    sleeping_workers: AtomicUsize,
    shutdown: AtomicBool,
    sleep_mu: Mutex<()>,
    wake_workers: Condvar,
}

unsafe impl Sync for PoolShared {}

struct CpuPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

unsafe extern "C" fn dummy_kernel(
    _ka: *const u8,
    _gx: u32,
    _gy: u32,
    _gz: u32,
    _groups_x: u32,
    _groups_y: u32,
) {
}

impl CpuPool {
    fn new(num_threads: usize) -> Self {
        let worker_count = num_threads.saturating_sub(1);
        let shared = Arc::new(PoolShared {
            job_cell: UnsafeCell::new(DispatchJob {
                entry: dummy_kernel,
                kernarg_ptr: 0,
                gx_dim: 1,
                gy_dim: 1,
                total_groups: 0,
                chunk: 1,
            }),
            generation: AtomicU64::new(0),
            next_group: AtomicU64::new(0),
            active_workers: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            sleep_mu: Mutex::new(()),
            wake_workers: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let sh = Arc::clone(&shared);
            workers.push(thread::spawn(move || worker_loop(sh)));
        }
        Self { shared, workers }
    }

    fn execute(&self, mut job: DispatchJob) {
        if job.total_groups <= 1 || self.workers.is_empty() {
            run_job_inline(job);
            return;
        }

        let n_workers = self.workers.len();
        let n_threads = (n_workers + 1) as u64;
        job.chunk = (job.total_groups / (n_threads * 8)).clamp(1, 64);

        unsafe {
            *self.shared.job_cell.get() = job;
        }
        self.shared.next_group.store(0, Ordering::Relaxed);
        self.shared.active_workers.store(n_workers, Ordering::Release);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);

        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.sleep_mu.lock().unwrap();
            self.shared.wake_workers.notify_all();
        }

        // Calling thread participates in coarse-chunk work-stealing alongside workers.
        run_job_steal(&self.shared.next_group, job);

        // Wait until all worker threads have finished this generation.
        let mut spins = 0u32;
        while self.shared.active_workers.load(Ordering::Acquire) != 0 {
            if spins < 100_000 {
                spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        {
            let _g = self.shared.sleep_mu.lock().unwrap();
            self.shared.wake_workers.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    let mut seen_gen = 0u64;
    loop {
        // Fast lock-free spin (~50 us) to keep hot-loop dispatch latency sub-microsecond.
        let mut cur_gen = shared.generation.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            for _ in 0..20_000u32 {
                spin_loop();
                cur_gen = shared.generation.load(Ordering::Acquire);
                if cur_gen != seen_gen {
                    break;
                }
            }
        }
        if cur_gen == seen_gen {
            let mut guard = shared.sleep_mu.lock().unwrap();
            shared.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            loop {
                cur_gen = shared.generation.load(Ordering::SeqCst);
                if cur_gen != seen_gen || shared.shutdown.load(Ordering::Acquire) {
                    break;
                }
                guard = shared.wake_workers.wait(guard).unwrap();
            }
            shared.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        seen_gen = cur_gen;

        let j = unsafe { *shared.job_cell.get() };
        run_job_steal(&shared.next_group, j);
        shared.active_workers.fetch_sub(1, Ordering::Release);
    }
}

#[inline]
fn run_job_range(job: DispatchJob, start: u64, end: u64) {
    let ka = job.kernarg_ptr as *const u8;
    let gx_dim = job.gx_dim as u64;
    let gy_dim = job.gy_dim as u64;
    let xy = gx_dim * gy_dim;
    if job.total_groups == gx_dim {
        for idx in start..end {
            unsafe {
                (job.entry)(ka, idx as u32, 0, 0, job.gx_dim, job.gy_dim);
            }
        }
    } else if job.total_groups == xy {
        let mut gy = (start / gx_dim) as u32;
        let mut gx = (start % gx_dim) as u32;
        for _ in start..end {
            unsafe {
                (job.entry)(ka, gx, gy, 0, job.gx_dim, job.gy_dim);
            }
            gx += 1;
            if gx == job.gx_dim {
                gx = 0;
                gy += 1;
            }
        }
    } else {
        let mut gz = (start / xy) as u32;
        let rem = start % xy;
        let mut gy = (rem / gx_dim) as u32;
        let mut gx = (rem % gx_dim) as u32;
        for _ in start..end {
            unsafe {
                (job.entry)(ka, gx, gy, gz, job.gx_dim, job.gy_dim);
            }
            gx += 1;
            if gx == job.gx_dim {
                gx = 0;
                gy += 1;
                if gy == job.gy_dim {
                    gy = 0;
                    gz += 1;
                }
            }
        }
    }
}

#[inline]
fn run_job_inline(job: DispatchJob) {
    run_job_range(job, 0, job.total_groups);
}

#[inline]
fn run_job_steal(counter: &AtomicU64, job: DispatchJob) {
    let chunk = job.chunk.max(1);
    loop {
        let start = counter.fetch_add(chunk, Ordering::Relaxed);
        if start >= job.total_groups {
            break;
        }
        let end = (start + chunk).min(job.total_groups);
        run_job_range(job, start, end);
    }
}

// =========================================================================
// CpuCmdBuf & CpuQueue
// =========================================================================

struct CpuRecordedDispatch {
    kernel: Arc<CpuKernel>,
    groups: [u32; 3],
    kernarg: Vec<u8>,
}

/// Captured sequence of CPU kernel dispatches for zero-allocation replay.
pub struct CpuCmdBuf {
    dispatches: Vec<CpuRecordedDispatch>,
}

impl CpuCmdBuf {
    pub fn dispatch_count(&self) -> u32 {
        self.dispatches.len() as u32
    }
}

/// CPU compute/copy queue executing x86-64 JIT kernels across a persistent worker pool.
pub struct CpuQueue {
    kind: QueueKind,
    max_threads: usize,
    pool: Option<CpuPool>,
    capture: Option<Vec<CpuRecordedDispatch>>,
}

unsafe impl Send for CpuQueue {}

impl CpuQueue {
    pub fn new(kind: QueueKind, cu_count: u32) -> Self {
        let env_threads = std::env::var("SPASM_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0);
        let max_threads = env_threads.unwrap_or_else(|| (cu_count as usize).max(1));
        Self {
            kind,
            max_threads,
            pool: None,
            capture: None,
        }
    }

    fn run_kernel(&mut self, kernel: &Arc<CpuKernel>, groups: [u32; 3], kernarg: &[u8]) {
        let gx = groups[0].max(1);
        let gy = groups[1].max(1);
        let gz = groups[2].max(1);
        let total = (gx as u64) * (gy as u64) * (gz as u64);
        let ka_ptr = if kernarg.is_empty() {
            0usize
        } else {
            kernarg.as_ptr() as usize
        };
        let job = DispatchJob {
            entry: kernel.entry_fn(),
            kernarg_ptr: ka_ptr,
            gx_dim: gx,
            gy_dim: gy,
            total_groups: total,
            chunk: 1,
        };
        if total <= 1 || self.max_threads <= 1 {
            run_job_inline(job);
            return;
        }
        let threads = self.max_threads;
        let pool = self.pool.get_or_insert_with(|| CpuPool::new(threads));
        pool.execute(job);
    }

    pub fn dispatch(
        &mut self,
        kernel: &Arc<CpuKernel>,
        groups: [u32; 3],
        kernarg: Option<&[u8]>,
    ) -> Result<(), RuntimeError> {
        if self.kind != QueueKind::Compute {
            return Err(RuntimeError::Unsupported("dispatch requires SPASM_QUEUE_COMPUTE"));
        }
        let ka = kernarg.unwrap_or(&[]);
        self.run_kernel(kernel, groups, ka);
        if let Some(cap) = self.capture.as_mut() {
            cap.push(CpuRecordedDispatch {
                kernel: Arc::clone(kernel),
                groups,
                kernarg: ka.to_vec(),
            });
        }
        Ok(())
    }

    pub fn copy(&mut self, dst_va: u64, src_va: u64, size: usize) -> Result<(), RuntimeError> {
        if size == 0 {
            return Ok(());
        }
        if dst_va == 0 || src_va == 0 {
            return Err(RuntimeError::InvalidArg("copy pointer is NULL"));
        }
        unsafe {
            ptr::copy(src_va as *const u8, dst_va as *mut u8, size);
        }
        Ok(())
    }

    pub fn flush(&mut self) {}

    pub fn sync(&mut self, _timeout_ms: u32) -> Result<(), RuntimeError> {
        Ok(())
    }

    pub fn record_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        let seq = ev.next_target()?;
        ev.signal_host(seq);
        Ok(())
    }

    pub fn wait_event(&mut self, ev: &Event) -> Result<(), RuntimeError> {
        ev.sync(120_000)
    }

    pub fn capture_begin(&mut self) -> Result<(), RuntimeError> {
        if self.kind != QueueKind::Compute {
            return Err(RuntimeError::Unsupported("capture requires SPASM_QUEUE_COMPUTE"));
        }
        self.capture = Some(Vec::new());
        Ok(())
    }

    pub fn capture_end(&mut self) -> Result<Option<CpuCmdBuf>, RuntimeError> {
        let Some(dispatches) = self.capture.take() else {
            return Ok(None);
        };
        if dispatches.is_empty() {
            return Ok(None);
        }
        Ok(Some(CpuCmdBuf { dispatches }))
    }

    pub fn replay(&mut self, cmdbuf: &CpuCmdBuf) -> Result<(), RuntimeError> {
        if self.kind != QueueKind::Compute {
            return Err(RuntimeError::Unsupported("replay requires SPASM_QUEUE_COMPUTE"));
        }
        for d in &cmdbuf.dispatches {
            self.run_kernel(&d.kernel, d.groups, &d.kernarg);
        }
        Ok(())
    }
}
