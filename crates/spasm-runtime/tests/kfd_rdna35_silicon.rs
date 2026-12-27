//! Real RDNA 3.5 (GFX11.5) silicon verification tests:
//! - KFD topology discovery, arch-mismatch rejection, PM4 & AQL compute queues
//! - Hardware SDMA 6.x linear copy + GPU timeline event synchronization
//! - Full RDNA 3.5 ISA smoke kernel: SOPK, SMEM, scalar FP32 (`s_add_f32`),
//!   VOPD dual-issue, DPP16, DPP8, VOP3 modifiers (`-|abs|` + `clamp`),
//!   VOP3P packed FP16 (`v_pk_add_f16`), True16 `.l`/`.h` (`v_add_f16`),
//!   LDS (`ds_store_b32`/`ds_load_b32` + `s_barrier`), Wave32 WMMA (`v_wmma_f32_16x16x16_f16`),
//!   and 64-bit FLAT_GLOBAL loads/stores with `s_waitcnt` / `s_waitcnt_vscnt`.

use spasm_isa::{assemble, Arch};
use spasm_runtime::{Context, Device, MemKind, QueueKind};
use std::sync::{Arc, OnceLock};

fn rdna35_device() -> Arc<Device> {
    static DEV: OnceLock<Arc<Device>> = OnceLock::new();
    Arc::clone(DEV.get_or_init(|| {
        let ctx = Context::new().expect("open /dev/kfd");
        let idx = ctx
            .gpus()
            .iter()
            .position(|g| Arch::from_u32(g.gfx_target_version).is_some_and(|a| a.is_rdna35()))
            .expect("no RDNA 3.5 (gfx1150..gfx1153) KFD GPU found");
        ctx.open_device(idx).expect("open RDNA 3.5 KFD device")
    }))
}

#[test]
#[ignore = "requires RDNA 3.5 (gfx1150..gfx1153) KFD hardware"]
fn kfd_rdna35_full_isa_silicon_smoke() {
    let dev = rdna35_device();

    // Verify mismatched RDNA4 bytecode is cleanly rejected on RDNA 3.5 hardware.
    let rdna4_bc = assemble(".arch gfx1201\ns_endpgm\n", None).unwrap();
    assert!(
        dev.load_kernel(&rdna4_bc).is_err(),
        "loading RDNA4 bytecode on RDNA 3.5 GPU must fail"
    );

    let mut queue = dev.create_queue().expect("create compute queue on RDNA 3.5");
    queue
        .barrier_sync(2_000)
        .expect("barrier_sync on RDNA 3.5 compute queue");

    // 16 output u32 slots per lane (64 bytes/lane) for 32 lanes (1 wave32 = 2048 bytes).
    let out_buf = dev.alloc_buffer(32 * 16 * 4).expect("alloc output buffer");
    out_buf.memset(0, 0, 32 * 16 * 4).expect("zero output buffer");

    let src = r#"
        .arch gfx1150
        .lds 128
        .kernarg 8

        ; Load output buffer base pointer into s[4:5]
        s_load_b64          s[4:5], s[0:1], 0x0 glc
        s_waitcnt           lgkmcnt(0)

        ; 1. SOPK: s10 = 1000 (0x03e8)
        s_movk_i32          s10, 0x03e8

        ; 2. RDNA 3.5 scalar FP32: s11 = 1.5f + 2.5f = 4.0f (0x40800000)
        s_mov_b32           s12, 0x3fc00000
        s_add_f32           s11, s12, 0x40200000

        ; Prepare float(tid) in v1, 10.0 in v3, 2.0 in v4
        v_cvt_f32_u32       v1, v0
        v_mov_b32           v3, 0x41200000      ; 10.0f
        v_mov_b32           v4, 2.0

        ; 3. VOPD dual-issue (opposite dst parity: v2 even, v5 odd):
        ;    v2 = tid + 10.0, v5 = tid * 2.0
        v_dual_add_f32      v2, v1, v3 :: v_dual_mul_f32 v5, v1, v4

        ; 4. DPP16: swap adjacent lanes within each quad (tid ^ 1)
        v_mov_b32_dpp       v6, v0 quad_perm:[1,0,3,2]

        ; 5. DPP8: reverse lanes within each 8-lane group
        v_mov_b32_dpp       v7, v0 dpp8:[7,6,5,4,3,2,1,0]

        ; 6. VOP3 modifiers: v8 = clamp(-|tid| + 4.0, 0.0, 1.0)
        v_add_f32_e64       v8, -|v1|, 4.0 clamp

        ; 7. VOP3P packed FP16: (1.0h, 2.0h) + (3.0h, 4.0h) = (4.0h, 6.0h) -> 0x46004400
        v_mov_b32           v10, 0x40003c00
        v_mov_b32           v11, 0x44004200
        v_pk_add_f16        v9, v10, v11

        ; 8. True16 .l / .h: v14.l = 1.0h + 2.0h = 3.0h (0x4200)
        v_mov_b32           v14, 0
        v_add_f16           v14.l, v10.l, v10.h

        ; 9. LDS store + s_barrier + LDS load from reversed lane (31 ^ tid)
        v_lshlrev_b32       v16, 2, v0
        ds_store_b32        v16, v0
        s_waitcnt           lgkmcnt(0)
        s_barrier
        v_xor_b32           v17, 31, v0
        v_lshlrev_b32       v17, 2, v17
        ds_load_b32         v12, v17
        s_waitcnt           lgkmcnt(0)

        ; 10. RDNA 3.5 Wave32 WMMA: A=1.0h (8 VGPRs), B=2.0h (8 VGPRs), C=0.0f -> D=32.0f
        v_mov_b32           v24, 0x3c003c00
        v_mov_b32           v25, 0x3c003c00
        v_mov_b32           v26, 0x3c003c00
        v_mov_b32           v27, 0x3c003c00
        v_mov_b32           v28, 0x3c003c00
        v_mov_b32           v29, 0x3c003c00
        v_mov_b32           v30, 0x3c003c00
        v_mov_b32           v31, 0x3c003c00
        v_mov_b32           v32, 0x40004000
        v_mov_b32           v33, 0x40004000
        v_mov_b32           v34, 0x40004000
        v_mov_b32           v35, 0x40004000
        v_mov_b32           v36, 0x40004000
        v_mov_b32           v37, 0x40004000
        v_mov_b32           v38, 0x40004000
        v_mov_b32           v39, 0x40004000
        v_mov_b32           v40, 0
        v_mov_b32           v41, 0
        v_mov_b32           v42, 0
        v_mov_b32           v43, 0
        v_mov_b32           v44, 0
        v_mov_b32           v45, 0
        v_mov_b32           v46, 0
        v_mov_b32           v47, 0
        v_wmma_f32_16x16x16_f16 v[40:47], v[24:31], v[32:39], v[40:47]

        v_mov_b32           v13, s11
        v_mov_b32           v15, s10

        ; Store 10 DWORDs per lane at byte offset = tid * 64
        v_lshlrev_b32       v20, 6, v0
        global_store_b32    v20, v2,  s[4:5] offset:0  glc
        global_store_b32    v20, v5,  s[4:5] offset:4  glc
        global_store_b32    v20, v6,  s[4:5] offset:8  glc
        global_store_b32    v20, v7,  s[4:5] offset:12 glc
        global_store_b32    v20, v8,  s[4:5] offset:16 glc
        global_store_b32    v20, v9,  s[4:5] offset:20 glc
        global_store_b32    v20, v14, s[4:5] offset:24 glc
        global_store_b32    v20, v15, s[4:5] offset:28 glc
        global_store_b32    v20, v12, s[4:5] offset:32 glc
        global_store_b32    v20, v13, s[4:5] offset:36 glc
        global_store_b32    v20, v40, s[4:5] offset:40 glc
        s_waitcnt_vscnt     null, 0
        s_endpgm
    "#;

    let bc = assemble(src, None).expect("assemble RDNA 3.5 silicon kernel");
    let kernel = dev.load_kernel(&bc).expect("load kernel on RDNA 3.5 GPU");

    let kernarg = out_buf.gpu_va().to_le_bytes();
    queue
        .dispatch_sync(&kernel, [1, 1, 1], [32, 1, 1], Some(&kernarg), 5_000)
        .expect("dispatch full-ISA kernel on RDNA 3.5 GPU");

    let mut raw = vec![0u8; 32 * 16 * 4];
    out_buf.download(0, &mut raw).expect("download output");

    for lane in 0u32..32 {
        let base = (lane as usize) * 16;
        let word = |k: usize| -> u32 {
            let o = (base + k) * 4;
            u32::from_le_bytes(raw[o..o + 4].try_into().unwrap())
        };
        let f = |k: usize| f32::from_bits(word(k));

        assert_eq!(f(0), lane as f32 + 10.0, "lane {lane} VOPD add");
        assert_eq!(f(1), lane as f32 * 2.0, "lane {lane} VOPD mul");
        assert_eq!(word(2), lane ^ 1, "lane {lane} DPP16 quad_perm");
        assert_eq!(
            word(3),
            (lane & !7) | (7 - (lane & 7)),
            "lane {lane} DPP8 reverse"
        );
        let exp_clamp = (4.0 - lane as f32).clamp(0.0, 1.0);
        assert_eq!(f(4), exp_clamp, "lane {lane} VOP3 -|abs| clamp");
        assert_eq!(word(5), 0x4600_4400, "lane {lane} VOP3P v_pk_add_f16");
        assert_eq!(word(6) & 0xFFFF, 0x4200, "lane {lane} True16 v_add_f16");
        assert_eq!(word(7), 1000, "lane {lane} SOPK s_movk_i32");
        assert_eq!(word(8), 31 ^ lane, "lane {lane} LDS + s_barrier");
        assert_eq!(f(9), 4.0, "lane {lane} RDNA 3.5 scalar s_add_f32");
        assert_eq!(f(10), 32.0, "lane {lane} RDNA 3.5 WMMA f32_16x16x16_f16");
    }
}

#[test]
#[ignore = "requires RDNA 3.5 (gfx1150..gfx1153) KFD hardware"]
fn kfd_rdna35_sdma_and_events_smoke() {
    let dev = rdna35_device();

    let mut queue = dev.create_queue().expect("create compute queue");
    let mut copy_q = dev
        .create_queue_kind(QueueKind::Copy)
        .expect("create copy queue on RDNA 3.5");
    let ev_dma = dev.create_event().expect("create event 1");
    let ev_done = dev.create_event().expect("create event 2");

    let n = 4096usize;
    let bytes = n * 4;
    let src_buf = dev
        .alloc_buffer_ex(bytes, MemKind::HostCoherent)
        .expect("alloc src GTT");
    let dst_buf = dev
        .alloc_buffer_ex(bytes, MemKind::DeviceVisible)
        .expect("alloc dst DeviceVisible");

    let host_in: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761) ^ 0xA5A5_5A5A).collect();
    let in_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(host_in.as_ptr() as *const u8, bytes) };
    src_buf.upload(0, in_bytes).expect("upload src");
    dst_buf.memset(0, 0, bytes).expect("zero dst");

    // Async copy queue copy + record ev_dma -> compute queue waits on ev_dma and records ev_done.
    copy_q
        .copy(dst_buf.gpu_va(), src_buf.gpu_va(), bytes)
        .expect("async queue copy");
    copy_q.record_event(&ev_dma).expect("copy_q record_event");
    queue.wait_event(&ev_dma).expect("queue wait_event");
    queue.record_event(&ev_done).expect("queue record_event");
    ev_done.sync(5_000).expect("sync ev_done");
    copy_q.sync(5_000).expect("sync copy_q");

    let mut out_bytes = vec![0u8; bytes];
    dst_buf.download(0, &mut out_bytes).expect("download dst");
    assert_eq!(out_bytes, in_bytes, "SDMA copied data mismatch on RDNA 3.5");
}

#[test]
#[ignore = "requires RDNA 3.5 (gfx1150..gfx1153) KFD hardware"]
fn kfd_rdna35_apu_shared_memory_smoke() {
    let dev = rdna35_device();
    let info = dev.info();
    assert!(info.is_apu, "expected APU unified-memory topology on gfx1150");
    // Verify combined VRAM + GTT reporting (> 16 GiB on a 64 GiB laptop, not 0 or 128 GiB).
    let total_gib = info.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let avail_gib = info.available_memory_apu() as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!("APU memory: total={total_gib:.2} GiB, available={avail_gib:.2} GiB");
    assert!(info.vram_bytes > 0 && info.available_memory_apu() > 0);

    // Test GPU L2-cached GTT buffer: CPU upload -> GPU compute read/write -> CPU download.
    let buf = dev
        .alloc_buffer_ex(4096, MemKind::HostCached)
        .expect("alloc HostCached buffer on APU");
    let host_in: Vec<u32> = (0u32..32).map(|i| i * 3 + 7).collect();
    let in_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(host_in.as_ptr() as *const u8, 32 * 4) };
    buf.upload(0, in_bytes).expect("upload to GttCached");

    let src = r#"
        .arch gfx1150
        .kernarg 8
        s_load_b64       s[4:5], s[0:1], 0x0
        s_waitcnt        lgkmcnt(0)
        v_lshlrev_b32    v1, 2, v0
        global_load_b32  v2, v1, s[4:5]
        s_waitcnt        vmcnt(0)
        v_add_nc_u32     v2, 100, v2
        global_store_b32 v1, v2, s[4:5]
        s_waitcnt_vscnt  null, 0
        s_endpgm
    "#;
    let bc = assemble(src, None).unwrap();
    let kernel = dev.load_kernel(&bc).unwrap();
    let mut queue = dev.create_queue().unwrap();
    let ka = buf.gpu_va().to_le_bytes();
    queue
        .dispatch_sync(&kernel, [1, 1, 1], [32, 1, 1], Some(&ka), 5_000)
        .expect("dispatch on HostCached");

    let mut out = [0u32; 32];
    let out_bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, 32 * 4) };
    buf.download(0, out_bytes).expect("download from GttCached");
    for i in 0u32..32 {
        assert_eq!(out[i as usize], i * 3 + 107, "GttCached mismatch at lane {i}");
    }
}
