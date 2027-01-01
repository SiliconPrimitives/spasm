//! Real GCN 5 / Vega (`gfx90c`) silicon verification tests:
//! - KFD topology discovery, arch-mismatch rejection, PM4 compute queue + cmdbuf replay
//! - Hardware SDMA v4 linear copy + GPU timeline event sync
//! - Full GFX9 ISA smoke kernel: SOPK, SMEM (`s_load_dwordx2`), VOP1/VOP2/VOPC/VOP3/VOP3P
//!   (`v_pk_add_f16`), DPP16 (`quad_perm`), LDS (`ds_write_b32`/`ds_read_b32` + `s_barrier` +
//!   `ds_bpermute_b32`), and 64-bit `global_store_dword` with `s_waitcnt`.

use spasm_isa::{assemble, Arch};
use spasm_runtime::{Context, Device, MemKind, QueueKind};
use std::sync::{Arc, OnceLock};

fn gcn5_device() -> Arc<Device> {
    static DEV: OnceLock<Arc<Device>> = OnceLock::new();
    Arc::clone(DEV.get_or_init(|| {
        let ctx = Context::new().expect("open /dev/kfd");
        let idx = ctx
            .gpus()
            .iter()
            .position(|g| Arch::from_u32(g.gfx_target_version).is_some_and(|a| a.is_gcn5()))
            .expect("no GCN 5 (gfx90c) KFD GPU found");
        ctx.open_device(idx).expect("open GCN 5 KFD device")
    }))
}

#[test]
#[ignore = "requires GCN 5 (gfx90c / Vega) KFD hardware"]
fn kfd_gcn5_full_isa_silicon_smoke() {
    let dev = gcn5_device();

    // Reject mismatched RDNA4 bytecode
    let rdna4_bc = assemble(".arch gfx1201\ns_endpgm\n", None).unwrap();
    assert!(
        dev.load_kernel(&rdna4_bc).is_err(),
        "loading RDNA4 bytecode on GCN 5 GPU must fail"
    );

    let mut queue = dev.create_queue().expect("create PM4 compute queue on GCN 5");
    queue
        .barrier_sync(2_000)
        .expect("barrier_sync on GCN 5 compute queue");

    // 8 output u32 slots per lane for 64 lanes (1 Wave64 = 2048 bytes).
    let out_buf = dev.alloc_buffer(64 * 8 * 4).expect("alloc output buffer");
    out_buf.memset(0, 0, 64 * 8 * 4).expect("zero output buffer");

    let src = r#"
        .arch gfx90c
        .lds 256
        .kernarg 8

        ; Load output buffer base pointer into s[4:5]
        s_load_dwordx2      s[4:5], s[0:1], 0x0 glc
        s_waitcnt           lgkmcnt(0)

        ; 1. SOPK: s10 = 1000 (0x03e8)
        s_movk_i32          s10, 0x03e8

        ; 2. VOP1/VOP2: v1 = float(tid), v2 = float(tid) + 10.0f
        v_cvt_f32_u32       v1, v0
        v_mov_b32           v3, 0x41200000
        v_add_f32           v2, v1, v3

        ; 3. DPP16: swap adjacent lanes within each quad (tid ^ 1)
        v_mov_b32_dpp       v4, v0 quad_perm:[1,0,3,2]

        ; 4. VOP3 modifiers: v5 = clamp(-|tid| + 4.0, 0.0, 1.0)
        v_add_f32_e64       v5, -|v1|, 4.0 clamp

        ; 5. VOP3P packed FP16: (1.0h, 2.0h) + (3.0h, 4.0h) = (4.0h, 6.0h) -> 0x46004400
        v_mov_b32           v10, 0x40003c00
        v_mov_b32           v11, 0x44004200
        v_pk_add_f16        v6, v10, v11

        ; 6. LDS write + s_barrier + LDS read from reversed lane (63 ^ tid)
        v_lshlrev_b32       v16, 2, v0
        ds_write_b32        v16, v0
        s_waitcnt           lgkmcnt(0)
        s_barrier
        v_xor_b32           v17, 63, v0
        v_lshlrev_b32       v17, 2, v17
        ds_read_b32         v7, v17
        s_waitcnt           lgkmcnt(0)

        ; 7. ds_bpermute_b32: cross-lane XOR 32 (swap upper and lower 32 lanes)
        v_xor_b32           v18, 32, v0
        v_lshlrev_b32       v18, 2, v18
        ds_bpermute_b32     v8, v18, v0
        s_waitcnt           lgkmcnt(0)

        ; Store 8 u32 results at out[tid * 8 + slot]
        v_lshlrev_b32       v20, 5, v0
        v_mov_b32           v21, s10
        global_store_dword  v20, v0, s[4:5] offset:0
        global_store_dword  v20, v21, s[4:5] offset:4
        global_store_dword  v20, v2, s[4:5] offset:8
        global_store_dword  v20, v4, s[4:5] offset:12
        global_store_dword  v20, v5, s[4:5] offset:16
        global_store_dword  v20, v6, s[4:5] offset:20
        global_store_dword  v20, v7, s[4:5] offset:24
        global_store_dword  v20, v8, s[4:5] offset:28
        s_waitcnt           vmcnt(0)
        s_endpgm
    "#;

    let bc = assemble(src, None).expect("assemble GCN 5 smoke kernel");
    let kern = dev.load_kernel(&bc).expect("load GCN 5 smoke kernel");
    let kernarg = out_buf.gpu_va().to_le_bytes();

    queue
        .dispatch_sync(&kern, [1, 1, 1], [64, 1, 1], Some(&kernarg), 5_000)
        .expect("dispatch GCN 5 smoke kernel");

    let mut raw = vec![0u8; 64 * 8 * 4];
    out_buf.download(0, &mut raw).expect("download output");
    let out: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    for tid in 0u32..64 {
        let base = (tid * 8) as usize;
        assert_eq!(out[base + 0], tid, "slot 0 (tid) mismatch at lane {tid}");
        assert_eq!(out[base + 1], 1000, "slot 1 (SOPK) mismatch at lane {tid}");
        assert_eq!(
            f32::from_bits(out[base + 2]),
            tid as f32 + 10.0,
            "slot 2 (VOP2 add_f32) mismatch at lane {tid}"
        );
        assert_eq!(
            out[base + 3],
            tid ^ 1,
            "slot 3 (DPP16 quad_perm) mismatch at lane {tid}"
        );
        let expected_v5 = (-(tid as f32) + 4.0).clamp(0.0, 1.0);
        assert_eq!(
            f32::from_bits(out[base + 4]),
            expected_v5,
            "slot 4 (VOP3 -|abs| clamp) mismatch at lane {tid}"
        );
        assert_eq!(
            out[base + 5], 0x4600_4400,
            "slot 5 (VOP3P v_pk_add_f16) mismatch at lane {tid}"
        );
        assert_eq!(
            out[base + 6],
            63 ^ tid,
            "slot 6 (LDS + s_barrier) mismatch at lane {tid}"
        );
        assert_eq!(
            out[base + 7],
            tid ^ 32,
            "slot 7 (ds_bpermute_b32 XOR 32) mismatch at lane {tid}"
        );
    }

    // Also test PM4 command-buffer capture & replay
    out_buf.memset(0, 0, 64 * 8 * 4).unwrap();
    queue.capture_begin().expect("capture_begin");
    queue
        .dispatch_async_ex(&kern, [1, 1, 1], [64, 1, 1], 0, Some(&kernarg), true, true)
        .expect("captured dispatch");
    let cb = queue
        .capture_end()
        .expect("capture_end")
        .expect("non-empty cmdbuf");
    queue.sync(5_000).expect("sync after capture");
    out_buf.memset(0, 0, 64 * 8 * 4).unwrap();
    queue.replay(&cb).expect("replay cmdbuf");
    queue.sync(5_000).expect("sync after replay");
    out_buf.download(0, &mut raw).unwrap();
    let replay0 = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    assert_eq!(replay0, 1000, "PM4 cmdbuf replay mismatch");
}

#[test]
#[ignore = "requires GCN 5 (gfx90c / Vega) KFD hardware"]
fn kfd_gcn5_sdma_copy_silicon() {
    let dev = gcn5_device();
    let mut copy_q = dev
        .create_queue_kind(QueueKind::Copy)
        .expect("create SDMA copy queue on GCN 5");
    let src = dev
        .alloc_buffer_ex(65536, MemKind::HostCoherent)
        .expect("alloc src");
    let dst = dev
        .alloc_buffer_ex(65536, MemKind::HostCoherent)
        .expect("alloc dst");
    let pat: Vec<u8> = (0..65536).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    src.upload(0, &pat).unwrap();
    dst.memset(0, 0, 65536).unwrap();
    copy_q.copy(dst.gpu_va(), src.gpu_va(), 65536).expect("sdma copy");
    copy_q.sync(5_000).expect("sdma sync");
    let mut got = vec![0u8; 65536];
    dst.download(0, &mut got).unwrap();
    assert_eq!(got, pat, "SDMA v4 copy mismatch on GCN 5");
}

#[test]
#[ignore = "requires GCN 5 (gfx90c / Vega) KFD hardware"]
fn kfd_gcn5_spcl_wave32_and_ops_silicon() {
    let dev = gcn5_device();
    let mut queue = dev.create_queue().expect("create compute queue");

    // Tests W=32 (@waves(1), wg_x=32 -> HW Wave64 with EXEC=0xFFFF_FFFF):
    // reduce_sum/max/min, wave_shuffle_xor(1,2,4,8,16), mask_any/count/prefix_count/!mask,
    // dot4_u8_i8, dot4_i8_i8, pack_f16x2/hfma2/unpack, lut16_b8, svatomic_add.
    let spcl = r#"
        kernel gcn5_ops_w32(
            out_s: ptr<u32>,
            out_v: ptr<u32>,
            lut_p: ptr<u32>,
            n: u32,
        ) {
            shared atomic_cnt: [u32; 4];
            let l = lane_id();
            let lf = (l + splat(1)) as vec<f32>;

            // 1) Reduce sum/max/min over W=32 active lanes (1..=32)
            let r_sum = reduce_sum(lf);
            let r_max = reduce_max(lf);
            let r_min = reduce_min(lf);

            // 2) Mask ops including !m (must NOT count inactive lanes 32..63!)
            let m = l < splat(n);
            let nm = !m;
            let cnt_m = mask_count(m);
            let cnt_nm = mask_count(nm);
            let any_m = mask_any(m) as u32;
            let pfx = mask_prefix_count(m);

            // 3) wave_shuffle_xor across 1, 2, 4, 8, 16
            let s1 = wave_shuffle_xor(l, 1);
            let s2 = wave_shuffle_xor(l, 2);
            let s4 = wave_shuffle_xor(l, 4);
            let s16 = wave_shuffle_xor(l, 16);

            // 4) dot4_u8_i8 and dot4_i8_i8 emulation
            // a = [200, 10, 2, 1] (0x01020ac8), b = [-2, 3, -4, 5] (0x05fc03fe)
            // u8*i8 = 200*(-2) + 10*3 + 2*(-4) + 1*5 = -400 + 30 - 8 + 5 = -373
            // i8*i8 = (-56)*(-2) + 10*3 + 2*(-4) + 1*5 = 112 + 30 - 8 + 5 = 139
            let d_ui = dot4_u8_i8(splat(0x01020ac8), splat(0x05fc03fe), splat(1000 as i32));
            let d_ii = dot4_i8_i8(splat(0x01020ac8), splat(0x05fc03fe), splat(1000 as i32));

            // 5) packed f16x2
            let p0 = pack_f16x2(splat(2.0), splat(3.0));
            let p1 = pack_f16x2(splat(4.0), splat(5.0));
            let hf = hfma2(p0, p1, pack_f16x2(splat(1.0), splat(1.0))); // (9.0, 16.0)
            let hf_sum = unpack_f16x2_lo(hf) + unpack_f16x2_hi(hf); // 25.0

            // 6) lut16_b8
            let lut = vload(lut_p);
            let idx4 = (l & splat(15)) | (((l + splat(1)) & splat(15)) << splat(8));
            let lval = lut16_b8(lut, idx4);

            // 7) svatomic_add
            sstore(atomic_cnt, 0, 0);
            barrier();
            let _old = svatomic_add(atomic_cnt, splat(0), splat(1), m);
            barrier();
            let atom_tot = sload(atomic_cnt, 0);

            store(out_s + 0, bitcast_u32(r_sum));
            store(out_s + 1, bitcast_u32(r_max));
            store(out_s + 2, bitcast_u32(r_min));
            store(out_s + 3, cnt_m);
            store(out_s + 4, cnt_nm);
            store(out_s + 5, any_m);
            store(out_s + 6, atom_tot);

            vstore(out_v + 0, pfx);
            vstore(out_v + 32, s1 ^ (s2 << splat(8)) ^ (s4 << splat(16)) ^ (s16 << splat(24)));
            vstore(out_v + 64, d_ui as vec<u32>);
            vstore(out_v + 96, d_ii as vec<u32>);
            vstore(out_v + 128, bitcast_u32(hf_sum));
            vstore(out_v + 160, lval);
        }
    "#;

    let bc = spasm_lang::compile_to_bytecode(spcl, Arch::Gcn5Gfx90c, &[])
        .expect("compile gcn5_ops_w32.spcl");
    let kern = dev.load_kernel(&bc).expect("load gcn5_ops_w32");

    let out_s = dev.alloc_buffer(16 * 4).unwrap();
    let out_v = dev.alloc_buffer(256 * 4).unwrap();
    let lut_buf = dev.alloc_buffer(32 * 4).unwrap();
    // 16-byte LUT: entry i -> 100 + i
    let mut lut_bytes = vec![0u8; 32 * 4];
    for i in 0..16u8 {
        lut_bytes[i as usize] = 100 + i;
    }
    lut_buf.upload(0, &lut_bytes).unwrap();
    out_s.memset(0, 0, 16 * 4).unwrap();
    out_v.memset(0, 0, 256 * 4).unwrap();

    let mut ka = Vec::new();
    ka.extend_from_slice(&out_s.gpu_va().to_le_bytes());
    ka.extend_from_slice(&out_v.gpu_va().to_le_bytes());
    ka.extend_from_slice(&lut_buf.gpu_va().to_le_bytes());
    ka.extend_from_slice(&13u32.to_le_bytes());
    ka.extend_from_slice(&0u32.to_le_bytes());

    queue
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&ka), 5_000)
        .expect("dispatch gcn5_ops_w32");

    let mut rs = [0u8; 16 * 4];
    out_s.download(0, &mut rs).unwrap();
    let s: Vec<u32> = rs.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(f32::from_bits(s[0]), 528.0, "reduce_sum(1..=32)");
    assert_eq!(f32::from_bits(s[1]), 32.0, "reduce_max(1..=32)");
    assert_eq!(f32::from_bits(s[2]), 1.0, "reduce_min(1..=32)");
    assert_eq!(s[3], 13, "mask_count(l < 13)");
    assert_eq!(s[4], 19, "mask_count(!(l < 13)) with W=32");
    assert_eq!(s[5], 1, "mask_any");
    assert_eq!(s[6], 13, "svatomic_add");

    let mut rv = vec![0u8; 256 * 4];
    out_v.download(0, &mut rv).unwrap();
    let v: Vec<u32> = rv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for l in 0u32..32 {
        assert_eq!(v[l as usize], l.min(13), "mask_prefix_count at lane {l}");
        let exp_shuf = (l ^ 1) ^ ((l ^ 2) << 8) ^ ((l ^ 4) << 16) ^ ((l ^ 16) << 24);
        assert_eq!(v[32 + l as usize], exp_shuf, "wave_shuffle_xor at lane {l}");
        assert_eq!(v[64 + l as usize] as i32, 1000 - 373, "dot4_u8_i8 at lane {l}");
        assert_eq!(v[96 + l as usize] as i32, 1000 + 139, "dot4_i8_i8 at lane {l}");
        assert_eq!(f32::from_bits(v[128 + l as usize]), 25.0, "hfma2 at lane {l}");
        let b0 = 100 + (l & 15);
        let b1 = 100 + ((l + 1) & 15);
        let exp_lut = b0 | (b1 << 8) | (100 << 16) | (100 << 24);
        assert_eq!(v[160 + l as usize], exp_lut, "lut16_b8 at lane {l}");
    }
}

#[test]
#[ignore = "requires GCN 5 (gfx90c / Vega) KFD hardware"]
fn kfd_gcn5_spcl_wave64_multiwave_silicon() {
    let dev = gcn5_device();
    let mut queue = dev.create_queue().expect("create compute queue");

    // @waves(8) -> on gfx90c compiles to W=64, NUM_WAVES=4 (wg_x=256).
    // Tests multi-wave rms_norm with LDS barrier + Wave64 reduce_sum + wave_shuffle_xor(32).
    let spcl = r#"
        @waves(8)
        kernel rms_norm_w64(
            x: ptr<f32>,
            out: ptr<f32>,
            shuf_out: ptr<u32>,
            d: u32,
            eps: f32,
        ) {
            shared partial: [f32; 8];
            let wid = wave_id();
            let stride = NUM_WAVES * W;
            let start = wid * W;

            let mut acc = splat(0.0);
            for i in start..d step stride {
                let m = (i + lane_id()) < d;
                let v = vload_masked(x + i, m, 0.0);
                acc = fma(v, v, acc);
            }
            let wsum = reduce_sum(acc);
            sstore(partial, wid, wsum);
            barrier();
            let mut total = 0.0;
            @unroll for w in 0..NUM_WAVES {
                total = total + sload(partial, w);
            }
            let inv_rms = rsqrt(total / (d as f32) + eps);
            let vscale = splat(inv_rms);
            for i in start..d step stride {
                let m = (i + lane_id()) < d;
                let v = vload_masked(x + i, m, 0.0) * vscale;
                vstore_masked(out + i, v, m);
            }
            if wid == 0 {
                vstore(shuf_out, wave_shuffle_xor(lane_id(), 32));
            }
        }
    "#;

    let bc = spasm_lang::compile_to_bytecode(spcl, Arch::Gcn5Gfx90c, &[])
        .expect("compile rms_norm_w64.spcl");
    let kern = dev.load_kernel(&bc).expect("load rms_norm_w64");

    let d: usize = 300; // non-multiple of 256 to exercise masked tail!
    let eps: f32 = 1e-5;
    let x_host: Vec<f32> = (0..d).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
    let mean_sq = x_host.iter().map(|v| v * v).sum::<f32>() / (d as f32);
    let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();

    let x_buf = dev.alloc_buffer(d * 4).unwrap();
    let out_buf = dev.alloc_buffer(d * 4).unwrap();
    let shuf_buf = dev.alloc_buffer(64 * 4).unwrap();
    let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    x_buf.upload(0, &x_bytes).unwrap();
    out_buf.memset(0, 0, d * 4).unwrap();
    shuf_buf.memset(0, 0, 64 * 4).unwrap();

    let mut ka = Vec::new();
    ka.extend_from_slice(&x_buf.gpu_va().to_le_bytes());
    ka.extend_from_slice(&out_buf.gpu_va().to_le_bytes());
    ka.extend_from_slice(&shuf_buf.gpu_va().to_le_bytes());
    ka.extend_from_slice(&(d as u32).to_le_bytes());
    ka.extend_from_slice(&eps.to_le_bytes());

    queue
        .dispatch_sync(&kern, [1, 1, 1], [256, 1, 1], Some(&ka), 5_000)
        .expect("dispatch rms_norm_w64");

    let mut raw = vec![0u8; d * 4];
    out_buf.download(0, &mut raw).unwrap();
    let got: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for i in 0..d {
        let exp = x_host[i] * inv_rms;
        assert!(
            (got[i] - exp).abs() < 1e-4,
            "rms_norm_w64 mismatch at {i}: got {}, exp {exp}",
            got[i]
        );
    }

    let mut sraw = vec![0u8; 64 * 4];
    shuf_buf.download(0, &mut sraw).unwrap();
    let sgot: Vec<u32> = sraw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for l in 0u32..64 {
        assert_eq!(sgot[l as usize], l ^ 32, "Wave64 shuffle_xor(32) at lane {l}");
    }
}
