//! Native GFX11.5 (RDNA 3.5) / GFX12 (RDNA4) PM4 compute queue over `/dev/kfd` (`KFD_IOC_QUEUE_TYPE_COMPUTE`).
//!
//! Bypasses AQL-to-PM4 MEC firmware translation and coarse `HSA_FENCE_SCOPE_AGENT` GL2 flushes:
//! inter-op barriers emit `EVENT_WRITE(CS_PARTIAL_FLUSH)` + `ACQUIRE_MEM(GLK|GLV|GL1_INV)`,
//! keeping GL2 hot across consecutive dispatches while preserving full L0/L1/K$ coherence.

use crate::kfd::*;
use crate::{align_up, GpuBuffer, Kernel, RuntimeError};
use std::os::raw::c_void;
use std::ptr;
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PM4_RING_SIZE: usize = 1024 * 1024; // 1 MiB PM4 ring (262,144 dwords)
const PM4_RING_DWORDS: u64 = (PM4_RING_SIZE / 4) as u64;
const PM4_MAX_CMDBUF_DWORDS: usize = (PM4_RING_DWORDS as usize) / 2 - 4096;
const PM4_MAX_CMDBUF_KERNARG: usize = 2 * 1024 * 1024;
const PM4_CMDBUF_KERNARG_ARENA_SIZE: usize = 8 * 1024 * 1024; // 8 MiB pooled VRAM arena for captured cmdbuf kernargs
const PM4_KERNARG_RING_SIZE: usize = 4 * 1024 * 1024;
const PM4_DOORBELL_MAP_SIZE: usize = 8192;
const PM4_INTERNAL_SYNC_TIMEOUT_MS: u32 = 120_000;

// PM4 Type-3 opcodes (GFX10/GFX11/GFX12)
const PACKET3_NOP_1DW: u32 = 0xFFFF_1000;
const PACKET3_DISPATCH_DIRECT: u32 = 0x15;
const PACKET3_WAIT_REG_MEM: u32 = 0x3C;
const PACKET3_EVENT_WRITE: u32 = 0x46;
const PACKET3_RELEASE_MEM: u32 = 0x49;
const PACKET3_ACQUIRE_MEM: u32 = 0x58;
const PACKET3_SET_SH_REG: u32 = 0x76;

// WAIT_REG_MEM DW1 bits (GFX10/11/12)
const WAIT_REG_MEM_FUNC_GE: u32 = 5;
const WAIT_REG_MEM_MEM_SPACE_MEM: u32 = 1 << 4;

// SH register offsets relative to SI_SH_REG_OFFSET (0xB000 -> dword 0x2C00)
const SH_COMPUTE_START_X: u32 = (0xB810 - 0xB000) >> 2;
const SH_COMPUTE_NUM_THREAD_X: u32 = (0xB81C - 0xB000) >> 2;
const SH_COMPUTE_PGM_LO: u32 = (0xB830 - 0xB000) >> 2;
const SH_COMPUTE_PGM_RSRC1: u32 = (0xB848 - 0xB000) >> 2;
const SH_COMPUTE_RESOURCE_LIMITS: u32 = (0xB854 - 0xB000) >> 2;
const SH_COMPUTE_PGM_RSRC3: u32 = (0xB8A0 - 0xB000) >> 2;
const SH_COMPUTE_USER_DATA_0: u32 = (0xB900 - 0xB000) >> 2;

// COMPUTE_DISPATCH_INITIATOR bits (GFX10/11/12)
const DISPATCH_COMPUTE_SHADER_EN: u32 = 1 << 0;
const DISPATCH_FORCE_START_AT_000: u32 = 1 << 2;
const DISPATCH_CS_W32_EN: u32 = 1 << 15;

// EVENT_WRITE(CS_PARTIAL_FLUSH = 7, EVENT_INDEX = 4)
const EVENT_CS_PARTIAL_FLUSH: u32 = (4 << 8) | 7;

// ACQUIRE_MEM GCR_CNTL bits (GFX10/11/12)
const ACQ_GCR_GLI_INV_ALL: u32 = 1 << 0;
const ACQ_GCR_GLM_INV: u32 = 1 << 5;
const ACQ_GCR_GLK_INV: u32 = 1 << 7;
const ACQ_GCR_GLV_INV: u32 = 1 << 8;
const ACQ_GCR_GL1_INV: u32 = 1 << 9;
const ACQ_GCR_GL2_INV: u32 = 1 << 14;

// GFX9 (Vega / GCN 5) ACQUIRE_MEM CP_COHER_CNTL bits (DW1)
const GFX9_COHER_TC_WB_ACTION_ENA: u32 = 1 << 18;
const GFX9_COHER_TCL1_ACTION_ENA: u32 = 1 << 22;
const GFX9_COHER_TC_ACTION_ENA: u32 = 1 << 23;
const GFX9_COHER_SH_KCACHE_ACTION_ENA: u32 = 1 << 27;
const GFX9_COHER_SH_ICACHE_ACTION_ENA: u32 = 1 << 29;
const GFX9_COHER_INTER_OP: u32 = GFX9_COHER_TCL1_ACTION_ENA | GFX9_COHER_SH_KCACHE_ACTION_ENA;
const GFX9_COHER_FULL: u32 = GFX9_COHER_TC_WB_ACTION_ENA
    | GFX9_COHER_TC_ACTION_ENA
    | GFX9_COHER_TCL1_ACTION_ENA
    | GFX9_COHER_SH_KCACHE_ACTION_ENA
    | GFX9_COHER_SH_ICACHE_ACTION_ENA;

// GFX9 (Vega / GCN 5) RELEASE_MEM DW1 cache-action bits (soc15d.h: EOP_TC_*_ACTION_EN)
const GFX9_REL_TC_WB_ACTION_ENA: u32 = 1 << 15;
const GFX9_REL_TCL1_ACTION_ENA: u32 = 1 << 16;
const GFX9_REL_TC_ACTION_ENA: u32 = 1 << 17;

// Fast inter-op barrier: invalidate L0/L1/K$ only, keeping GL2 hot!
const ACQ_GCR_INTER_OP: u32 = ACQ_GCR_GLK_INV | ACQ_GCR_GLV_INV | ACQ_GCR_GL1_INV;
// Start-of-graph acquire: ensure CPU uploads to VRAM/GTT are visible across all GPU caches.
const ACQ_GCR_FULL: u32 =
    ACQ_GCR_GLI_INV_ALL | ACQ_GCR_GLM_INV | ACQ_GCR_GLK_INV | ACQ_GCR_GLV_INV | ACQ_GCR_GL1_INV | ACQ_GCR_GL2_INV;

// RELEASE_MEM DW1 & DW2 bits (GFX10/11/12)
const REL_EVENT_CS_DONE: u32 = 0x2F;
const REL_EVENT_BOTTOM_OF_PIPE_TS: u32 = 0x28;
const REL_EVENT_INDEX_EOP: u32 = 5 << 8;
const REL_GCR_GLM_WB: u32 = 1 << 12;
const REL_GCR_GLM_INV: u32 = 1 << 13;
const REL_GCR_GLV_INV: u32 = 1 << 14;
const REL_GCR_GL1_INV: u32 = 1 << 15;
const REL_GCR_GL2_INV: u32 = 1 << 20;
const REL_GCR_GL2_WB: u32 = 1 << 21;
const REL_GCR_SEQ: u32 = 1 << 22;
const REL_INT_SEL_SEND_DATA_AFTER_WRITE_CONFIRM: u32 = 2 << 24;
const REL_DATA_SEL_IMM64: u32 = 2 << 29;
const PM4_SPIN_BEFORE_WAIT_US: u64 = 50;

#[inline]
const fn packet3(op: u32, payload_dwords: u32) -> u32 {
    (3u32 << 30) | (((payload_dwords - 1) & 0x3FFF) << 16) | ((op & 0xFF) << 8)
}

struct Pm4Capture {
    is_gcn5: bool,
    dwords: Vec<u32>,
    kernarg_bytes: Vec<u8>,
    kernarg_patches: Vec<(usize, u64)>,
    dispatch_count: u32,
    last_pgm_va: u64,
    last_rsrc1: u32,
    last_rsrc2: u32,
    last_rsrc3: u32,
    last_wg: [u16; 3],
    aborted: bool,
}

impl Pm4Capture {
    fn new(is_gcn5: bool) -> Self {
        let mut cap = Self {
            is_gcn5,
            dwords: Vec::with_capacity(4096),
            kernarg_bytes: Vec::with_capacity(16384),
            kernarg_patches: Vec::with_capacity(256),
            dispatch_count: 0,
            last_pgm_va: 0,
            last_rsrc1: 0,
            last_rsrc2: 0,
            last_rsrc3: u32::MAX,
            last_wg: [0; 3],
            aborted: false,
        };
        cap.emit_set_sh_reg(SH_COMPUTE_START_X, &[0, 0, 0]);
        cap.emit_set_sh_reg(SH_COMPUTE_RESOURCE_LIMITS, &[0]);
        cap.emit_acquire_mem(true);
        cap
    }

    #[inline]
    fn emit_set_sh_reg(&mut self, reg_off: u32, vals: &[u32]) {
        self.dwords.push(packet3(PACKET3_SET_SH_REG, 1 + vals.len() as u32));
        self.dwords.push(reg_off);
        self.dwords.extend_from_slice(vals);
    }

    #[inline]
    fn emit_cs_partial_flush(&mut self) {
        self.dwords.push(packet3(PACKET3_EVENT_WRITE, 1));
        self.dwords.push(EVENT_CS_PARTIAL_FLUSH);
    }

    #[inline]
    fn emit_acquire_mem(&mut self, full: bool) {
        if self.is_gcn5 {
            self.dwords.push(packet3(PACKET3_ACQUIRE_MEM, 6));
            self.dwords.push(if full { GFX9_COHER_FULL } else { GFX9_COHER_INTER_OP });
            self.dwords.push(0xFFFF_FFFF);
            self.dwords.push(0x0000_00FF);
            self.dwords.push(0);
            self.dwords.push(0);
            self.dwords.push(0x0000_000A);
        } else {
            self.dwords.push(packet3(PACKET3_ACQUIRE_MEM, 7));
            self.dwords.push(0);
            self.dwords.push(0xFFFF_FFFF);
            self.dwords.push(0x00FF_FFFF);
            self.dwords.push(0);
            self.dwords.push(0);
            self.dwords.push(0x0000_000A);
            self.dwords.push(if full { ACQ_GCR_FULL } else { ACQ_GCR_INTER_OP });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dispatch(
        &mut self,
        kernel: &Kernel,
        groups: [u32; 3],
        workgroup: [u16; 3],
        dynamic_lds_bytes: u32,
        arg_bytes: &[u8],
        barrier: bool,
    ) {
        if self.aborted {
            return;
        }
        if self.dispatch_count > 0 && barrier {
            self.emit_cs_partial_flush();
            self.emit_acquire_mem(false);
        }

        let wg_x = (workgroup[0] as u32).max(1);
        let wg_y = (workgroup[1] as u32).max(1);
        let wg_z = (workgroup[2] as u32).max(1);
        if workgroup != self.last_wg {
            self.emit_set_sh_reg(SH_COMPUTE_NUM_THREAD_X, &[wg_x, wg_y, wg_z]);
            self.last_wg = workgroup;
        }

        let pgm_va = kernel.code_entry_va();
        if pgm_va != self.last_pgm_va {
            self.emit_set_sh_reg(
                SH_COMPUTE_PGM_LO,
                &[(pgm_va >> 8) as u32, (pgm_va >> 40) as u32],
            );
            self.last_pgm_va = pgm_va;
        }

        let total_lds = kernel.lds_bytes().saturating_add(dynamic_lds_bytes);
        let lds_gran = ((total_lds + 511) / 512).min(0x1FF);
        let rsrc1 = kernel.rsrc1();
        let rsrc2 = (kernel.rsrc2() & !(0x1FF << 15)) | (lds_gran << 15);
        let rsrc3 = kernel.rsrc3();
        if rsrc1 != self.last_rsrc1 || rsrc2 != self.last_rsrc2 {
            self.emit_set_sh_reg(SH_COMPUTE_PGM_RSRC1, &[rsrc1, rsrc2]);
            self.last_rsrc1 = rsrc1;
            self.last_rsrc2 = rsrc2;
        }
        if !self.is_gcn5 && rsrc3 != self.last_rsrc3 {
            self.emit_set_sh_reg(SH_COMPUTE_PGM_RSRC3, &[rsrc3]);
            self.last_rsrc3 = rsrc3;
        }

        if !arg_bytes.is_empty() {
            let off = self.kernarg_bytes.len();
            let aligned = align_up(arg_bytes.len(), 128);
            if off + aligned > PM4_MAX_CMDBUF_KERNARG {
                self.aborted = true;
                return;
            }
            self.kernarg_bytes.extend_from_slice(arg_bytes);
            self.kernarg_bytes.resize(off + aligned, 0);
            let patch_dw_idx = self.dwords.len() + 2;
            self.emit_set_sh_reg(SH_COMPUTE_USER_DATA_0, &[0, 0]);
            self.kernarg_patches.push((patch_dw_idx, off as u64));
        } else {
            self.emit_set_sh_reg(SH_COMPUTE_USER_DATA_0, &[0, 0]);
        }

        let dim_x = groups[0].max(1);
        let dim_y = groups[1].max(1);
        let dim_z = groups[2].max(1);
        let mut init = DISPATCH_COMPUTE_SHADER_EN | DISPATCH_FORCE_START_AT_000;
        if !kernel.is_wave64() {
            init |= DISPATCH_CS_W32_EN;
        }
        self.dwords.push(packet3(PACKET3_DISPATCH_DIRECT, 4));
        self.dwords.push(dim_x);
        self.dwords.push(dim_y);
        self.dwords.push(dim_z);
        self.dwords.push(init);

        if self.dwords.len() > PM4_MAX_CMDBUF_DWORDS {
            self.aborted = true;
            return;
        }
        self.dispatch_count += 1;
    }
}

struct CmdBufArenaState {
    free: Vec<(usize, usize)>, // sorted, non-overlapping (offset, len)
    cursor: usize,             // next-fit hint to spread reuse across arena
}

struct CmdBufKernargArena {
    buf: GpuBuffer,
    state: Mutex<CmdBufArenaState>,
}

unsafe impl Send for CmdBufKernargArena {}
unsafe impl Sync for CmdBufKernargArena {}

impl CmdBufKernargArena {
    fn new(dev: &Arc<crate::Device>) -> Result<Arc<Self>, RuntimeError> {
        let vram_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let gtt_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let buf = dev
            .alloc_raw(PM4_CMDBUF_KERNARG_ARENA_SIZE, vram_flags, true, false)
            .or_else(|_| dev.alloc_raw(PM4_CMDBUF_KERNARG_ARENA_SIZE, gtt_flags, true, false))?;
        let cap = buf.size();
        Ok(Arc::new(Self {
            buf,
            state: Mutex::new(CmdBufArenaState {
                free: vec![(0, cap)],
                cursor: 0,
            }),
        }))
    }

    fn alloc(self: &Arc<Self>, size: usize) -> Option<CmdBufKernargSlice> {
        let need = align_up(size, 256);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let n = st.free.len();
        if n == 0 {
            return None;
        }
        // Next-fit scan starting from the first free block at/after cursor, wrapping once.
        let start = st
            .free
            .iter()
            .position(|&(off, _)| off >= st.cursor)
            .unwrap_or(0);
        for step in 0..n {
            let idx = (start + step) % n;
            let (off, len) = st.free[idx];
            if len >= need {
                if len == need {
                    st.free.remove(idx);
                } else {
                    st.free[idx] = (off + need, len - need);
                }
                st.cursor = off + need;
                if st.cursor >= self.buf.size() {
                    st.cursor = 0;
                }
                return Some(CmdBufKernargSlice {
                    arena: Arc::clone(self),
                    offset: off,
                    len: need,
                });
            }
        }
        None
    }

    fn free(&self, offset: usize, len: usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let pos = st
            .free
            .binary_search_by_key(&offset, |&(o, _)| o)
            .unwrap_or_else(|p| p);
        st.free.insert(pos, (offset, len));
        // Coalesce with next block
        if pos + 1 < st.free.len() && st.free[pos].0 + st.free[pos].1 == st.free[pos + 1].0 {
            st.free[pos].1 += st.free[pos + 1].1;
            st.free.remove(pos + 1);
        }
        // Coalesce with previous block
        if pos > 0 && st.free[pos - 1].0 + st.free[pos - 1].1 == st.free[pos].0 {
            st.free[pos - 1].1 += st.free[pos].1;
            st.free.remove(pos);
        }
    }
}

struct CmdBufKernargSlice {
    arena: Arc<CmdBufKernargArena>,
    offset: usize,
    len: usize,
}

impl CmdBufKernargSlice {
    #[inline]
    fn host_ptr(&self) -> *mut u8 {
        unsafe { self.arena.buf.host_ptr.add(self.offset) }
    }

    #[inline]
    fn gpu_va(&self) -> u64 {
        self.arena.buf.gpu_va() + self.offset as u64
    }
}

impl Drop for CmdBufKernargSlice {
    fn drop(&mut self) {
        self.arena.free(self.offset, self.len);
    }
}

#[allow(dead_code)]
enum CmdBufKernargStorage {
    Arena(CmdBufKernargSlice),
    Standalone(GpuBuffer),
}

/// Immutable, self-contained PM4 command buffer + persistent GPU kernarg buffer for fast replay.
pub struct Pm4CmdBuf {
    gpu_id: u32,
    dwords: Vec<u32>,
    dispatch_count: u32,
    _kernarg_storage: Option<CmdBufKernargStorage>,
}

unsafe impl Send for Pm4CmdBuf {}

impl Pm4CmdBuf {
    pub fn dispatch_count(&self) -> u32 {
        self.dispatch_count
    }
}

pub struct Pm4Queue {
    dev: Arc<crate::Device>,
    is_gcn5: bool,
    queue_id: u32,
    doorbell_map: *mut c_void,
    doorbell_ptr: *const AtomicU64,
    wptr_dwords: u64,
    last_synced_wptr: u64,
    in_flight: u64,
    unflushed_dispatches: u64,
    next_fence: u64,
    kernarg_cursor: usize,
    // Cached SH state to skip redundant SET_SH_REG packets
    init_sent: bool,
    need_full_acquire: bool,
    last_pgm_va: u64,
    last_rsrc1: u32,
    last_rsrc2: u32,
    last_rsrc3: u32,
    last_wg: [u16; 3],
    // Optional active PM4 tee-capture state
    capture: Option<Pm4Capture>,
    // Lazily allocated pooled VRAM arena for captured Pm4CmdBuf kernargs (avoids per-capture KFD map/unmap ioctls)
    cmdbuf_arena: Option<Arc<CmdBufKernargArena>>,
    // Hardware interrupt signal event for blocking waits after short spin
    sync_event_id: Option<u32>,
    sync_event_trigger: u32,
    sync_event_slot_va: u64,
    sync_event_age: u64,
    // Backing buffers (must outlive queue_id)
    ring_buf: GpuBuffer,
    ctrl_buf: GpuBuffer, // [0..8] wptr (dwords), [64..72] rptr (dwords), [128..136] fence u64
    kernarg_buf: GpuBuffer,
    _eop_buf: GpuBuffer,
    _cwsr_buf: GpuBuffer,
}

unsafe impl Send for Pm4Queue {}

impl Pm4Queue {
    pub(crate) fn new(dev: Arc<crate::Device>) -> Result<Self, RuntimeError> {
        let gtt_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;

        let ring_buf = dev.alloc_raw(PM4_RING_SIZE, gtt_flags, true, false)?;
        unsafe {
            ptr::write_bytes(ring_buf.host_ptr, 0, PM4_RING_SIZE);
        }

        let ctrl_buf = dev.alloc_raw(4096, gtt_flags, true, false)?;
        unsafe {
            ptr::write_bytes(ctrl_buf.host_ptr, 0, 4096);
        }

        // Allocate dynamic kernarg ring in coherent/uncached GTT so CPU writes never sit
        // in discrete GPU PCIe BAR0 HDP buffers and GFX12 GL2 never prefetches stale
        // adjacent kernarg lines between dispatches.
        let kernarg_buf = dev.alloc_raw(PM4_KERNARG_RING_SIZE, gtt_flags, true, false)?;

        let eop_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let eop_buf = dev
            .alloc_raw(4096, eop_flags, false, false)
            .or_else(|_| dev.alloc_raw(4096, gtt_flags, false, false))?;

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
            ring_size: PM4_RING_SIZE as u32,
            gpu_id: dev.info.gpu_id,
            queue_type: KFD_IOC_QUEUE_TYPE_COMPUTE,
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
            .map_err(|e| RuntimeError::Os("AMDKFD_IOC_CREATE_QUEUE(PM4)", e))?;

        let db_page_off = qargs.doorbell_offset & !((PM4_DOORBELL_MAP_SIZE as u64) - 1);
        let db_in_page = (qargs.doorbell_offset & ((PM4_DOORBELL_MAP_SIZE as u64) - 1)) as usize;
        let db_map = unsafe {
            mmap(
                ptr::null_mut(),
                PM4_DOORBELL_MAP_SIZE,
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
            return Err(RuntimeError::Os("mmap(kfd pm4 doorbell)", err));
        }
        let doorbell_ptr = unsafe { (db_map as *const u8).add(db_in_page) as *const AtomicU64 };

        // KFD >= 1.1 requires a single process-wide 32 KiB (KFD_SIGNAL_EVENT_LIMIT * 8)
        // GTT signal page BO handle passed in `event_page_offset` on the first
        // signal event creation; subsequent creations (including on other GPUs) reuse
        // the same signal page after mapping it into that GPU's VM.
        let (sync_event_id, sync_event_trigger, sync_event_slot_va) = {
            let mut sp_guard = dev.ctx.signal_page.lock().unwrap();
            if sp_guard.is_none() {
                if let Ok(ev_buf) = dev.alloc_raw(4096 * 8, gtt_flags, true, false) {
                    unsafe {
                        ptr::write_bytes(ev_buf.host_ptr, 0, 4096 * 8);
                    }
                    let sp = ev_buf.into_signal_page();
                    *sp_guard = Some(sp);
                }
            }
            if let Some(sp) = sp_guard.as_mut() {
                let mut mapped = sp.mapped_gpus.contains(&dev.info.gpu_id);
                if !mapped {
                    let mut gpu_ids = [dev.info.gpu_id];
                    let mut map_args = KfdIoctlMapMemoryToGpuArgs {
                        handle: sp.handle,
                        device_ids_array_ptr: gpu_ids.as_mut_ptr() as u64,
                        n_devices: 1,
                        n_success: 0,
                    };
                    if kfd_ioctl(dev.ctx.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map_args)
                        .is_ok()
                    {
                        sp.mapped_gpus.push(dev.info.gpu_id);
                        mapped = true;
                    }
                }
                if mapped {
                    let mut ev_args = KfdIoctlCreateEventArgs {
                        event_page_offset: if sp.registered { 0 } else { sp.handle },
                        event_type: KFD_IOC_EVENT_SIGNAL,
                        auto_reset: 1,
                        node_id: dev.info.gpu_id,
                        ..Default::default()
                    };
                    if kfd_ioctl(dev.ctx.kfd_fd, AMDKFD_IOC_CREATE_EVENT, &mut ev_args).is_ok() {
                        sp.registered = true;
                        let slot_va = sp.gpu_va + (ev_args.event_slot_index as u64) * 8;
                        (Some(ev_args.event_id), ev_args.event_trigger_data, slot_va)
                    } else {
                        (None, 0, 0)
                    }
                } else {
                    (None, 0, 0)
                }
            } else {
                (None, 0, 0)
            }
        };

        let is_gcn5 = dev.arch().is_some_and(spasm_isa::Arch::is_gcn5);
        Ok(Self {
            dev,
            is_gcn5,
            queue_id: qargs.queue_id,
            doorbell_map: db_map,
            doorbell_ptr,
            wptr_dwords: 0,
            last_synced_wptr: 0,
            in_flight: 0,
            unflushed_dispatches: 0,
            next_fence: 1,
            kernarg_cursor: 0,
            init_sent: false,
            need_full_acquire: false,
            last_pgm_va: 0,
            last_rsrc1: 0,
            last_rsrc2: 0,
            last_rsrc3: u32::MAX,
            last_wg: [0; 3],
            capture: None,
            cmdbuf_arena: None,
            sync_event_id,
            sync_event_trigger,
            sync_event_slot_va,
            sync_event_age: 1,
            ring_buf,
            ctrl_buf,
            kernarg_buf,
            _eop_buf: eop_buf,
            _cwsr_buf: cwsr_buf,
        })
    }

    #[inline]
    fn write_dw(&mut self, val: u32) {
        let slot = (self.wptr_dwords % PM4_RING_DWORDS) as usize;
        unsafe {
            ptr::write_volatile((self.ring_buf.host_ptr as *mut u32).add(slot), val);
        }
        self.wptr_dwords += 1;
    }

    #[inline]
    fn ensure_contiguous(&mut self, need_dwords: u64) {
        let rem = PM4_RING_DWORDS - (self.wptr_dwords % PM4_RING_DWORDS);
        if rem < need_dwords {
            for _ in 0..rem {
                self.write_dw(PACKET3_NOP_1DW);
            }
        }
    }

    #[inline]
    fn emit_set_sh_reg(&mut self, reg_off: u32, vals: &[u32]) {
        self.ensure_contiguous(2 + vals.len() as u64);
        self.write_dw(packet3(PACKET3_SET_SH_REG, 1 + vals.len() as u32));
        self.write_dw(reg_off);
        for &v in vals {
            self.write_dw(v);
        }
    }

    #[inline]
    fn emit_cs_partial_flush(&mut self) {
        self.ensure_contiguous(2);
        self.write_dw(packet3(PACKET3_EVENT_WRITE, 1));
        self.write_dw(EVENT_CS_PARTIAL_FLUSH);
    }

    #[inline]
    fn emit_acquire_mem(&mut self, full: bool) {
        if self.is_gcn5 {
            self.ensure_contiguous(7);
            self.write_dw(packet3(PACKET3_ACQUIRE_MEM, 6));
            self.write_dw(if full { GFX9_COHER_FULL } else { GFX9_COHER_INTER_OP });
            self.write_dw(0xFFFF_FFFF);
            self.write_dw(0x0000_00FF);
            self.write_dw(0);
            self.write_dw(0);
            self.write_dw(0x0000_000A);
        } else {
            self.ensure_contiguous(8);
            self.write_dw(packet3(PACKET3_ACQUIRE_MEM, 7));
            self.write_dw(0);
            self.write_dw(0xFFFF_FFFF);
            self.write_dw(0x00FF_FFFF);
            self.write_dw(0);
            self.write_dw(0);
            self.write_dw(0x0000_000A);
            self.write_dw(if full { ACQ_GCR_FULL } else { ACQ_GCR_INTER_OP });
        }
    }

    #[inline]
    fn emit_release_mem(&mut self, fence_va: u64, seq: u64, flush_gl2: bool, int_ctxid: Option<u32>) {
        let mut dw1 = if int_ctxid.is_some() && !flush_gl2 {
            REL_EVENT_BOTTOM_OF_PIPE_TS | REL_EVENT_INDEX_EOP
        } else if self.is_gcn5 {
            REL_EVENT_CS_DONE | REL_EVENT_INDEX_EOP | GFX9_REL_TCL1_ACTION_ENA
        } else {
            REL_EVENT_CS_DONE | REL_EVENT_INDEX_EOP | REL_GCR_GLV_INV | REL_GCR_GL1_INV
        };
        if flush_gl2 {
            if self.is_gcn5 {
                dw1 |= GFX9_REL_TC_WB_ACTION_ENA | GFX9_REL_TC_ACTION_ENA;
            } else {
                dw1 |= REL_GCR_GLM_WB | REL_GCR_GLM_INV | REL_GCR_GL2_INV | REL_GCR_GL2_WB | REL_GCR_SEQ;
            }
        }
        let mut dw2 = REL_DATA_SEL_IMM64;
        if int_ctxid.is_some() {
            dw2 |= REL_INT_SEL_SEND_DATA_AFTER_WRITE_CONFIRM;
        }
        self.ensure_contiguous(8);
        self.write_dw(packet3(PACKET3_RELEASE_MEM, 7));
        self.write_dw(dw1);
        self.write_dw(dw2);
        self.write_dw(fence_va as u32);
        self.write_dw((fence_va >> 32) as u32);
        self.write_dw(seq as u32);
        self.write_dw((seq >> 32) as u32);
        self.write_dw(int_ctxid.unwrap_or(0));
    }

    #[inline]
    fn emit_wait_reg_mem_ge(&mut self, addr: u64, val: u32) {
        self.ensure_contiguous(7);
        self.write_dw(packet3(PACKET3_WAIT_REG_MEM, 6));
        self.write_dw(WAIT_REG_MEM_MEM_SPACE_MEM | WAIT_REG_MEM_FUNC_GE);
        self.write_dw(addr as u32);
        self.write_dw((addr >> 32) as u32);
        self.write_dw(val);
        self.write_dw(0xFFFF_FFFF);
        self.write_dw(0x0000_000A);
    }

    pub fn record_event(&mut self, ev: &crate::Event) -> Result<(), RuntimeError> {
        if let Some(cap) = self.capture.as_mut() {
            cap.aborted = true;
        }
        if self.wptr_dwords - self.last_synced_wptr >= PM4_RING_DWORDS - 4096 {
            self.sync(PM4_INTERNAL_SYNC_TIMEOUT_MS)?;
        }
        let seq = ev.next_target()?;
        if ev.ensure_mapped_on(self.dev.info.gpu_id) {
            self.emit_release_mem(ev.gpu_va(), seq as u64, true, None);
            self.in_flight += 1;
            self.unflushed_dispatches += 1;
            self.flush();
            Ok(())
        } else {
            self.barrier_sync(PM4_INTERNAL_SYNC_TIMEOUT_MS)?;
            ev.signal_host(seq);
            Ok(())
        }
    }

    pub fn wait_event(&mut self, ev: &crate::Event) -> Result<(), RuntimeError> {
        if let Some(cap) = self.capture.as_mut() {
            cap.aborted = true;
        }
        let target = ev.target();
        if target == 0 {
            return Ok(());
        }
        self.need_full_acquire = true;
        if ev.is_complete() {
            return Ok(());
        }
        if ev.ensure_mapped_on(self.dev.info.gpu_id) {
            if self.wptr_dwords - self.last_synced_wptr >= PM4_RING_DWORDS - 4096 {
                self.sync(PM4_INTERNAL_SYNC_TIMEOUT_MS)?;
            }
            self.emit_wait_reg_mem_ge(ev.gpu_va(), target);
            self.emit_acquire_mem(true);
            self.need_full_acquire = false;
            self.in_flight += 1;
            self.unflushed_dispatches += 1;
            Ok(())
        } else {
            ev.sync(PM4_INTERNAL_SYNC_TIMEOUT_MS)
        }
    }

    pub fn flush(&mut self) {
        if self.unflushed_dispatches == 0 {
            return;
        }
        let wptr = unsafe { &*(self.ctrl_buf.host_ptr as *const AtomicU64) };
        wptr.store(self.wptr_dwords, Ordering::Release);
        fence(Ordering::SeqCst);
        unsafe {
            (*self.doorbell_ptr).store(self.wptr_dwords, Ordering::Release);
        }
        self.unflushed_dispatches = 0;
    }

    pub fn barrier_sync(&mut self, timeout_ms: u32) -> Result<u64, RuntimeError> {
        if let Some(cap) = self.capture.as_mut() {
            cap.aborted = true;
        }
        let seq = self.next_fence;
        self.next_fence += 1;
        let fence_va = self.ctrl_buf.gpu_va() + 128;
        self.emit_release_mem(fence_va, seq, true, None);
        if self.sync_event_id.is_some() && self.sync_event_slot_va != 0 {
            // Ensure fence_va == seq is globally visible before raising the KFD signal
            // interrupt so the CPU wakeup cannot race ahead of fence_atomic >= seq.
            self.emit_wait_reg_mem_ge(fence_va, seq as u32);
            self.emit_release_mem(
                self.sync_event_slot_va,
                1,
                false,
                Some(self.sync_event_trigger),
            );
        }
        self.unflushed_dispatches += 1;
        self.flush();

        let fence_atomic = unsafe { &*(self.ctrl_buf.host_ptr.add(128) as *const AtomicU64) };
        let start = Instant::now();
        let deadline = start + Duration::from_millis(timeout_ms as u64);
        let spin_until = start + Duration::from_micros(PM4_SPIN_BEFORE_WAIT_US);
        let mut spins: u32 = 0;

        // Fast path: short user-space spin for tiny micro-dispatches (~50 us).
        loop {
            if fence_atomic.load(Ordering::Acquire) >= seq {
                self.in_flight = 0;
                self.kernarg_cursor = 0;
                self.last_synced_wptr = self.wptr_dwords;
                let rptr = unsafe { &*(self.ctrl_buf.host_ptr.add(64) as *const AtomicU64) };
                return Ok(rptr.load(Ordering::Acquire));
            }
            spins = spins.wrapping_add(1);
            if (spins & 63) == 0 {
                let now = Instant::now();
                if now >= deadline {
                    return Err(RuntimeError::Timeout(
                        "GPU did not complete PM4 packet before timeout",
                    ));
                }
                if now >= spin_until {
                    break;
                }
            }
            std::hint::spin_loop();
        }

        // Blocking path: sleep on KFD hardware interrupt event (0% CPU usage).
        let mut wait_failed = false;
        loop {
            if fence_atomic.load(Ordering::Acquire) >= seq {
                self.in_flight = 0;
                self.kernarg_cursor = 0;
                self.last_synced_wptr = self.wptr_dwords;
                let rptr = unsafe { &*(self.ctrl_buf.host_ptr.add(64) as *const AtomicU64) };
                return Ok(rptr.load(Ordering::Acquire));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(RuntimeError::Timeout(
                    "GPU did not complete PM4 packet before timeout",
                ));
            }
            if let (Some(ev_id), false) = (self.sync_event_id, wait_failed) {
                let rem_ms = deadline
                    .saturating_duration_since(now)
                    .as_millis()
                    .clamp(1, 50) as u32;
                let mut ev_data = KfdEventData {
                    last_event_age: self.sync_event_age,
                    event_id: ev_id,
                    ..Default::default()
                };
                let mut wargs = KfdIoctlWaitEventsArgs {
                    events_ptr: (&mut ev_data as *mut KfdEventData) as u64,
                    num_events: 1,
                    wait_for_all: 1,
                    timeout: rem_ms,
                    wait_result: 0,
                };
                match kfd_ioctl(self.dev.ctx.kfd_fd, AMDKFD_IOC_WAIT_EVENTS, &mut wargs) {
                    Ok(()) => {
                        if ev_data.last_event_age != 0 {
                            self.sync_event_age = ev_data.last_event_age;
                        }
                        if wargs.wait_result == KFD_IOC_WAIT_RESULT_FAIL {
                            wait_failed = true;
                        }
                    }
                    Err(e) if e == 4 /* EINTR */ => continue,
                    Err(_) => {
                        wait_failed = true;
                    }
                }
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }

    pub fn sync(&mut self, timeout_ms: u32) -> Result<(), RuntimeError> {
        if self.in_flight == 0 {
            return Ok(());
        }
        self.barrier_sync(timeout_ms)?;
        Ok(())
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
        let arg_bytes = kernarg.unwrap_or(&[]);
        let arg_aligned = align_up(arg_bytes.len(), 128);
        if arg_aligned > PM4_KERNARG_RING_SIZE {
            return Err(RuntimeError::InvalidArg("kernarg exceeds kernarg ring size"));
        }

        if arg_aligned > 0 && self.kernarg_cursor + arg_aligned > PM4_KERNARG_RING_SIZE {
            self.barrier_sync(PM4_INTERNAL_SYNC_TIMEOUT_MS)?;
            self.kernarg_cursor = 0;
        } else if self.wptr_dwords - self.last_synced_wptr >= PM4_RING_DWORDS - 4096 {
            self.sync(PM4_INTERNAL_SYNC_TIMEOUT_MS)?;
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

        if !self.init_sent {
            self.emit_set_sh_reg(SH_COMPUTE_START_X, &[0, 0, 0]);
            self.emit_set_sh_reg(SH_COMPUTE_RESOURCE_LIMITS, &[0]);
            self.init_sent = true;
        }

        if self.in_flight == 0 || self.need_full_acquire {
            if self.in_flight > 0 && barrier {
                self.emit_cs_partial_flush();
            }
            self.emit_acquire_mem(true);
            self.need_full_acquire = false;
        } else if barrier {
            self.emit_cs_partial_flush();
            self.emit_acquire_mem(false);
        }

        let wg_x = (workgroup[0] as u32).max(1);
        let wg_y = (workgroup[1] as u32).max(1);
        let wg_z = (workgroup[2] as u32).max(1);
        if workgroup != self.last_wg {
            self.emit_set_sh_reg(SH_COMPUTE_NUM_THREAD_X, &[wg_x, wg_y, wg_z]);
            self.last_wg = workgroup;
        }

        let pgm_va = kernel.code_entry_va();
        if pgm_va != self.last_pgm_va {
            self.emit_set_sh_reg(
                SH_COMPUTE_PGM_LO,
                &[(pgm_va >> 8) as u32, (pgm_va >> 40) as u32],
            );
            self.last_pgm_va = pgm_va;
        }

        let total_lds = kernel.lds_bytes().saturating_add(dynamic_lds_bytes);
        let lds_gran = ((total_lds + 511) / 512).min(0x1FF);
        let rsrc1 = kernel.rsrc1();
        let rsrc2 = (kernel.rsrc2() & !(0x1FF << 15)) | (lds_gran << 15);
        let rsrc3 = kernel.rsrc3();
        if rsrc1 != self.last_rsrc1 || rsrc2 != self.last_rsrc2 {
            self.emit_set_sh_reg(SH_COMPUTE_PGM_RSRC1, &[rsrc1, rsrc2]);
            self.last_rsrc1 = rsrc1;
            self.last_rsrc2 = rsrc2;
        }
        if !self.is_gcn5 && rsrc3 != self.last_rsrc3 {
            self.emit_set_sh_reg(SH_COMPUTE_PGM_RSRC3, &[rsrc3]);
            self.last_rsrc3 = rsrc3;
        }

        self.emit_set_sh_reg(
            SH_COMPUTE_USER_DATA_0,
            &[kernarg_va as u32, (kernarg_va >> 32) as u32],
        );

        let dim_x = groups[0].max(1);
        let dim_y = groups[1].max(1);
        let dim_z = groups[2].max(1);
        let mut init = DISPATCH_COMPUTE_SHADER_EN | DISPATCH_FORCE_START_AT_000;
        if !kernel.is_wave64() {
            init |= DISPATCH_CS_W32_EN;
        }
        self.ensure_contiguous(5);
        self.write_dw(packet3(PACKET3_DISPATCH_DIRECT, 4));
        self.write_dw(dim_x);
        self.write_dw(dim_y);
        self.write_dw(dim_z);
        self.write_dw(init);

        self.in_flight += 1;
        self.unflushed_dispatches += 1;
        if let Some(cap) = self.capture.as_mut() {
            cap.record_dispatch(kernel, groups, workgroup, dynamic_lds_bytes, arg_bytes, barrier);
        }
        if !defer_doorbell || self.unflushed_dispatches >= 64 {
            self.flush();
        }
        Ok(())
    }

    pub fn capture_begin(&mut self) -> Result<(), RuntimeError> {
        self.capture = Some(Pm4Capture::new(self.is_gcn5));
        Ok(())
    }

    pub fn capture_end(&mut self) -> Result<Option<Pm4CmdBuf>, RuntimeError> {
        let Some(mut cap) = self.capture.take() else {
            return Ok(None);
        };
        if cap.aborted || cap.dispatch_count == 0 {
            return Ok(None);
        }
        let kernarg_storage = if !cap.kernarg_bytes.is_empty() {
            // Immutable captured kernarg buffer: written once before any replay, so
            // GPU-cached VRAM gives full GL2 hit rate (critical for tg128 replay speed);
            // suballocate from a per-queue VRAM arena to avoid per-capture KFD map/unmap
            // ioctls (which quiesce GPU queues), and drain PCIe BAR0 WC/HDP buffers right
            // after copying. Every Pm4CmdBuf starts with ACQUIRE_MEM(ACQ_GCR_FULL) which
            // invalidates GL2 before reading reused arena addresses.
            if self.cmdbuf_arena.is_none() {
                if let Ok(arena) = CmdBufKernargArena::new(&self.dev) {
                    self.cmdbuf_arena = Some(arena);
                }
            }
            let (storage, dst_ptr, base_va) = if let Some(slice) = self
                .cmdbuf_arena
                .as_ref()
                .and_then(|arena| arena.alloc(cap.kernarg_bytes.len()))
            {
                let p = slice.host_ptr();
                let va = slice.gpu_va();
                (CmdBufKernargStorage::Arena(slice), p, va)
            } else {
                let alloc_size = align_up(cap.kernarg_bytes.len(), 4096);
                let kernarg_vram_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
                    | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
                    | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
                let gtt_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
                    | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
                let buf = self
                    .dev
                    .alloc_raw(alloc_size, kernarg_vram_flags, true, false)
                    .or_else(|_| self.dev.alloc_raw(alloc_size, gtt_flags, true, false))?;
                let p = buf.host_ptr;
                let va = buf.gpu_va();
                (CmdBufKernargStorage::Standalone(buf), p, va)
            };
            unsafe {
                ptr::copy_nonoverlapping(
                    cap.kernarg_bytes.as_ptr(),
                    dst_ptr,
                    cap.kernarg_bytes.len(),
                );
            }
            fence(Ordering::SeqCst);
            if !self.dev.info.is_apu {
                unsafe {
                    let _ = ptr::read_volatile(dst_ptr);
                }
            }
            for &(dw_idx, off) in &cap.kernarg_patches {
                let va = base_va + off;
                cap.dwords[dw_idx] = va as u32;
                cap.dwords[dw_idx + 1] = (va >> 32) as u32;
            }
            Some(storage)
        } else {
            None
        };
        Ok(Some(Pm4CmdBuf {
            gpu_id: self.dev.info.gpu_id,
            dwords: cap.dwords,
            dispatch_count: cap.dispatch_count,
            _kernarg_storage: kernarg_storage,
        }))
    }

    pub fn replay(&mut self, cmdbuf: &Pm4CmdBuf) -> Result<(), RuntimeError> {
        if cmdbuf.gpu_id != self.dev.info.gpu_id {
            return Err(RuntimeError::InvalidArg("cmdbuf belongs to a different GPU"));
        }
        if let Some(cap) = self.capture.as_mut() {
            cap.aborted = true;
        }
        let n_dw = cmdbuf.dwords.len() as u64;
        if n_dw == 0 || n_dw > PM4_MAX_CMDBUF_DWORDS as u64 {
            return Err(RuntimeError::InvalidArg("cmdbuf size out of range"));
        }
        let extra_dw = 16u64;
        let rem = PM4_RING_DWORDS - (self.wptr_dwords % PM4_RING_DWORDS);
        let pad_dw = if rem < n_dw + extra_dw { rem } else { 0 };
        if self.wptr_dwords - self.last_synced_wptr + pad_dw + n_dw + extra_dw >= PM4_RING_DWORDS - 4096 {
            self.sync(PM4_INTERNAL_SYNC_TIMEOUT_MS)?;
        }
        let rem = PM4_RING_DWORDS - (self.wptr_dwords % PM4_RING_DWORDS);
        if rem < n_dw + extra_dw {
            if self.wptr_dwords - self.last_synced_wptr + rem + n_dw + extra_dw >= PM4_RING_DWORDS - 4096 {
                self.sync(PM4_INTERNAL_SYNC_TIMEOUT_MS)?;
            }
            let rem2 = PM4_RING_DWORDS - (self.wptr_dwords % PM4_RING_DWORDS);
            if rem2 < n_dw + extra_dw {
                let slot = (self.wptr_dwords % PM4_RING_DWORDS) as usize;
                unsafe {
                    let dst = (self.ring_buf.host_ptr as *mut u32).add(slot);
                    for i in 0..(rem2 as usize) {
                        ptr::write_volatile(dst.add(i), PACKET3_NOP_1DW);
                    }
                }
                self.wptr_dwords += rem2;
            }
        }
        if self.in_flight > 0 {
            self.emit_cs_partial_flush();
        }
        let slot = (self.wptr_dwords % PM4_RING_DWORDS) as usize;
        unsafe {
            ptr::copy_nonoverlapping(
                cmdbuf.dwords.as_ptr(),
                (self.ring_buf.host_ptr as *mut u32).add(slot),
                cmdbuf.dwords.len(),
            );
        }
        self.wptr_dwords += n_dw;
        self.in_flight += cmdbuf.dispatch_count as u64;
        self.unflushed_dispatches += cmdbuf.dispatch_count as u64;
        self.init_sent = true;
        self.need_full_acquire = false;
        self.last_pgm_va = 0;
        self.last_rsrc1 = 0;
        self.last_rsrc2 = 0;
        self.last_rsrc3 = u32::MAX;
        self.last_wg = [0; 3];
        self.flush();
        Ok(())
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
        self.dispatch_async_ex(kernel, groups, workgroup, 0, kernarg, true, true)?;
        self.barrier_sync(timeout_ms)
    }
}

impl Drop for Pm4Queue {
    fn drop(&mut self) {
        let mut dargs = KfdIoctlDestroyQueueArgs {
            queue_id: self.queue_id,
            pad: 0,
        };
        let _ = kfd_ioctl(self.dev.ctx.kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &mut dargs);
        if let Some(ev_id) = self.sync_event_id.take() {
            let mut ev_dargs = KfdIoctlDestroyEventArgs {
                event_id: ev_id,
                pad: 0,
            };
            let _ = kfd_ioctl(self.dev.ctx.kfd_fd, AMDKFD_IOC_DESTROY_EVENT, &mut ev_dargs);
        }
        unsafe {
            munmap(self.doorbell_map, PM4_DOORBELL_MAP_SIZE);
        }
    }
}
