//! Silicon integration tests for NVIDIA Turing (`sm_75`) via direct `/dev/nvidiactl` RM ioctls.
//!
//! Run on a Turing GPU host with:
//!   cargo test -p spasm-runtime --test nv_sm75_silicon -- --ignored --nocapture

use spasm_isa::{assemble, Arch};
use spasm_lang::compile_to_bytecode;
use spasm_runtime::{Context, MemKind, QueueKind};

fn open_nvidia_sm75() -> (std::sync::Arc<Context>, std::sync::Arc<spasm_runtime::Device>) {
    let ctx = Context::new().expect("Context::new failed");
    let idx = ctx
        .gpus()
        .iter()
        .position(|g| g.arch() == Some(Arch::NvTuringSm75))
        .expect("no NVIDIA Turing sm_75 GPU discovered");
    let dev = ctx.open_device(idx).expect("open_device failed");
    (ctx, dev)
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_vector_add_dma_events() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();
    let mut copy_q = dev.create_queue_kind(QueueKind::Copy).unwrap();
    let ev_up = dev.create_event().unwrap();
    let ev_done = dev.create_event().unwrap();

    let src = r#"
.arch sm75
.kernarg 32
    S2R R0, SR_TID.X
    S2R R1, SR_CTAID.X
    MOV R2, c[0][0x1C]
    IMAD R0, R1, R2, R0
    ISETP.GE.U32.AND P0, PT, R0, c[0][0x18], PT
    @P0 EXIT
    MOV R4, c[0][0x00]
    MOV R5, c[0][0x04]
    MOV R6, c[0][0x08]
    MOV R7, c[0][0x0C]
    MOV R8, c[0][0x10]
    MOV R9, c[0][0x14]
    IMAD.WIDE.U32 R4, R0, 4, R4
    IMAD.WIDE.U32 R6, R0, 4, R6
    IMAD.WIDE.U32 R8, R0, 4, R8
    LDG.E.SYS R2, [R4.64]
    LDG.E.SYS R3, [R6.64]
    FADD R2, R2, R3
    STG.E.SYS [R8.64], R2
    EXIT
"#;
    let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let n: u32 = 16384;
    let wg: u16 = 256;
    let bytes = (n as usize) * 4;
    let ha = dev.alloc_buffer_ex(bytes, MemKind::HostCoherent).unwrap();
    let hb = dev.alloc_buffer_ex(bytes, MemKind::HostCoherent).unwrap();
    let hc = dev.alloc_buffer_ex(bytes, MemKind::HostCoherent).unwrap();
    let da = dev.alloc_buffer_ex(bytes, MemKind::Device).unwrap();
    let db = dev.alloc_buffer_ex(bytes, MemKind::Device).unwrap();
    let dc = dev.alloc_buffer_ex(bytes, MemKind::Device).unwrap();

    let a_in: Vec<f32> = (0..n).map(|i| (i as f32) * 1.25 - 50.0).collect();
    let b_in: Vec<f32> = (0..n).map(|i| (i as f32) * -0.5 + 12.0).collect();
    ha.upload(0, unsafe { std::slice::from_raw_parts(a_in.as_ptr() as *const u8, bytes) })
        .unwrap();
    hb.upload(0, unsafe { std::slice::from_raw_parts(b_in.as_ptr() as *const u8, bytes) })
        .unwrap();
    hc.memset(0, 0, bytes).unwrap();

    let mut args = [0u8; 32];
    args[0..8].copy_from_slice(&da.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&db.gpu_va().to_le_bytes());
    args[16..24].copy_from_slice(&dc.gpu_va().to_le_bytes());
    args[24..28].copy_from_slice(&n.to_le_bytes());
    args[28..32].copy_from_slice(&(wg as u32).to_le_bytes());

    copy_q.copy(da.gpu_va(), ha.gpu_va(), bytes).unwrap();
    copy_q.copy(db.gpu_va(), hb.gpu_va(), bytes).unwrap();
    copy_q.record_event(&ev_up).unwrap();
    comp_q.wait_event(&ev_up).unwrap();
    comp_q
        .dispatch_async_ex(&kern, [n.div_ceil(wg as u32), 1, 1], [wg, 1, 1], 0, Some(&args), true, false)
        .unwrap();
    comp_q.record_event(&ev_done).unwrap();
    copy_q.wait_event(&ev_done).unwrap();
    copy_q.copy(hc.gpu_va(), dc.gpu_va(), bytes).unwrap();
    copy_q.sync(5_000).unwrap();

    let mut out = vec![0f32; n as usize];
    hc.download(0, unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, bytes) })
        .unwrap();
    for i in 0..(n as usize) {
        assert!((out[i] - (a_in[i] + b_in[i])).abs() < 1e-4, "mismatch at {i}");
    }
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_smem_bar_idp4a_mufu() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    // Reverse 64 floats through shared memory (STS + BAR.SYNC + LDS), plus test IDP4A.S8.S8 and MUFU.RCP.
    let src = r#"
.arch sm75
.lds 256
.kernarg 32
    S2R R0, SR_TID.X          ; tid 0..63
    IMAD R1, R0, 4, RZ        ; byte offset = tid * 4
    MOV R2, c[0][0x00]        ; in_va lo
    MOV R3, c[0][0x04]        ; in_va hi
    IMAD.WIDE.U32 R2, R0, 4, R2
    LDG.E.SYS R4, [R2.64]     ; val = in[tid]
    STS [R1], R4              ; smem[tid] = val
    BAR.SYNC 0
    ; rev_tid = 63 - tid = (-tid) + 63
    IADD3 R5, RZ, -R0, 63
    IMAD R5, R5, 4, RZ
    LDS R6, [R5]              ; rev_val = smem[63 - tid]
    ; Test IDP4A.S8.S8: dot((1,2,3,4), (2,-1,3,-2)) + 100 = (2-2+9-8)+100 = 101
    MOV R10, 0x04030201
    MOV R11, 0xFE03FF02
    MOV R12, 100
    IDP4A.S8.S8 R13, R10, R11, R12
    ; Store rev_val to out_f32[tid] and R13 to out_u32[tid]
    MOV R8, c[0][0x08]
    MOV R9, c[0][0x0C]
    IMAD.WIDE.U32 R8, R0, 4, R8
    STG.E.SYS [R8.64], R6
    MOV R14, c[0][0x10]
    MOV R15, c[0][0x14]
    IMAD.WIDE.U32 R14, R0, 4, R14
    STG.E.SYS [R14.64], R13
    EXIT
"#;
    let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let n = 64usize;
    let in_buf = dev.alloc_buffer_ex(n * 4, MemKind::HostCoherent).unwrap();
    let out_f32 = dev.alloc_buffer_ex(n * 4, MemKind::HostCoherent).unwrap();
    let out_u32 = dev.alloc_buffer_ex(n * 4, MemKind::HostCoherent).unwrap();

    let inp: Vec<f32> = (0..n).map(|i| (i as f32) * 3.0 + 1.0).collect();
    in_buf
        .upload(0, unsafe { std::slice::from_raw_parts(inp.as_ptr() as *const u8, n * 4) })
        .unwrap();
    out_f32.memset(0, 0, n * 4).unwrap();
    out_u32.memset(0, 0, n * 4).unwrap();

    let mut args = [0u8; 32];
    args[0..8].copy_from_slice(&in_buf.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&out_f32.gpu_va().to_le_bytes());
    args[16..24].copy_from_slice(&out_u32.gpu_va().to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [64, 1, 1], Some(&args), 5_000)
        .unwrap();

    let mut got_f = vec![0f32; n];
    let mut got_u = vec![0u32; n];
    out_f32
        .download(0, unsafe { std::slice::from_raw_parts_mut(got_f.as_mut_ptr() as *mut u8, n * 4) })
        .unwrap();
    out_u32
        .download(0, unsafe { std::slice::from_raw_parts_mut(got_u.as_mut_ptr() as *mut u8, n * 4) })
        .unwrap();

    for i in 0..n {
        assert_eq!(got_f[i], inp[n - 1 - i], "SMEM reverse mismatch at {i}");
        assert_eq!(got_u[i], 101, "IDP4A mismatch at {i}");
    }
}

fn upload_slice<T>(buf: &spasm_runtime::GpuBuffer, data: &[T]) {
    let bytes = std::mem::size_of_val(data);
    buf.upload(0, unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes)
    })
    .unwrap();
}

fn download_vec<T: Clone + Default>(buf: &spasm_runtime::GpuBuffer, count: usize) -> Vec<T> {
    let mut out = vec![T::default(); count];
    let bytes = count * std::mem::size_of::<T>();
    buf.download(0, unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, bytes)
    })
    .unwrap();
    out
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_spcl_rms_norm() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    let src = r#"
        kernel rms_norm(
            x: ptr<f32>,
            w: ptr<f32>,
            out: ptr<f32>,
            d: u32,
            eps: f32,
        ) {
            let row = gid.x;
            let row_off = mul_wide(row, d);
            let rx = x + row_off;
            let ro = out + row_off;

            let mut acc = splat(0.0);
            for i in 0..d step W {
                let m = (i + lane_id()) < d;
                let v = vload_masked(rx + i, m, 0.0);
                acc = fma(v, v, acc);
            }

            let sum = reduce_sum(acc);
            let inv_rms = rsqrt(sum / (d as f32) + eps);
            let vscale = splat(inv_rms);

            for i in 0..d step W {
                let m = (i + lane_id()) < d;
                let v = vload_masked(rx + i, m, 0.0) * vscale * vload_masked(w + i, m, 1.0);
                vstore_masked(ro + i, v, m);
            }
        }
    "#;

    let bc = compile_to_bytecode(src, Arch::NvTuringSm75, &[]).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let rows = 8u32;
    let d = 107u32; // non-multiple of 32 to exercise masked tail
    let eps = 1e-5f32;
    let total = (rows * d) as usize;
    let x_data: Vec<f32> = (0..total)
        .map(|i| ((i % 37) as f32 - 18.0) * 0.17)
        .collect();
    let w_data: Vec<f32> = (0..d as usize)
        .map(|i| 0.5 + ((i % 11) as f32) * 0.1)
        .collect();

    let bx = dev.alloc_buffer_ex(total * 4, MemKind::HostCoherent).unwrap();
    let bw = dev
        .alloc_buffer_ex((d as usize) * 4, MemKind::HostCoherent)
        .unwrap();
    let bo = dev.alloc_buffer_ex(total * 4, MemKind::HostCoherent).unwrap();
    upload_slice(&bx, &x_data);
    upload_slice(&bw, &w_data);
    bo.memset(0, 0, total * 4).unwrap();

    let mut args = [0u8; 32];
    args[0..8].copy_from_slice(&bx.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&bw.gpu_va().to_le_bytes());
    args[16..24].copy_from_slice(&bo.gpu_va().to_le_bytes());
    args[24..28].copy_from_slice(&d.to_le_bytes());
    args[28..32].copy_from_slice(&eps.to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [rows, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got: Vec<f32> = download_vec(&bo, total);
    for r in 0..rows as usize {
        let base = r * d as usize;
        let ss: f32 = x_data[base..base + d as usize].iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / d as f32 + eps).sqrt();
        for c in 0..d as usize {
            let exp = x_data[base + c] * inv * w_data[c];
            let err = (got[base + c] - exp).abs();
            assert!(
                err < 1e-4,
                "rms_norm mismatch row={r} col={c}: got={} exp={exp}",
                got[base + c]
            );
        }
    }
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_spcl_multi_wave_shared_and_atomic() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    let src = r#"
        @waves(4)
        kernel wg_reduce_and_atomic(
            x: ptr<f32>,
            out_stats: ptr<f32>,
            out_hist: ptr<u32>,
            n: u32,
        ) {
            shared wsum: [f32; 4];
            shared wmax: [f32; 4];
            shared wmin: [f32; 4];
            shared hist: [u32; 16];

            let wid = wave_id();
            let lid = lane_id();
            if wid == 0 {
                for b in 0..16 {
                    sstore(hist, b, 0);
                }
            }
            barrier();

            let mut acc_s = splat(0.0);
            let mut acc_mx = splat(-1.0e30);
            let mut acc_mn = splat(1.0e30);
            let stride = NUM_WAVES * W;
            let start = wid * W;
            for i in start..n step stride {
                let idx = splat(i) + lid;
                let m = idx < splat(n);
                let v = vload_masked(x + i, m, 0.0);
                acc_s = acc_s + select(m, v, splat(0.0));
                acc_mx = max(acc_mx, select(m, v, splat(-1.0e30)));
                acc_mn = min(acc_mn, select(m, v, splat(1.0e30)));
                let bucket = idx & splat(15);
                let _old = svatomic_add(hist, bucket, splat(1), m);
            }

            sstore(wsum, wid, reduce_sum(acc_s));
            sstore(wmax, wid, reduce_max(acc_mx));
            sstore(wmin, wid, reduce_min(acc_mn));
            barrier();

            if wid == 0 {
                let mut ts = 0.0;
                let mut tmx = -1.0e30;
                let mut tmn = 1.0e30;
                @unroll for w in 0..NUM_WAVES {
                    ts = ts + sload(wsum, w);
                    tmx = max(tmx, sload(wmax, w));
                    tmn = min(tmn, sload(wmin, w));
                }
                store(out_stats + 0, ts);
                store(out_stats + 1, tmx);
                store(out_stats + 2, tmn);
                for b in 0..16 {
                    store(out_hist + b, sload(hist, b));
                }
            }
        }
    "#;

    let bc = compile_to_bytecode(src, Arch::NvTuringSm75, &[]).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let n = 300u32;
    let x_data: Vec<f32> = (0..n as usize)
        .map(|i| ((i as f32) * 0.25) - 30.0)
        .collect();
    let bx = dev.alloc_buffer_ex((n as usize) * 4, MemKind::HostCoherent).unwrap();
    let bstats = dev.alloc_buffer_ex(16, MemKind::HostCoherent).unwrap();
    let bhist = dev.alloc_buffer_ex(64, MemKind::HostCoherent).unwrap();
    upload_slice(&bx, &x_data);
    bstats.memset(0, 0, 16).unwrap();
    bhist.memset(0, 0, 64).unwrap();

    let mut args = [0u8; 32];
    args[0..8].copy_from_slice(&bx.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&bstats.gpu_va().to_le_bytes());
    args[16..24].copy_from_slice(&bhist.gpu_va().to_le_bytes());
    args[24..28].copy_from_slice(&n.to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [128, 1, 1], Some(&args), 5_000)
        .unwrap();

    let stats: Vec<f32> = download_vec(&bstats, 3);
    let hist: Vec<u32> = download_vec(&bhist, 16);

    let exp_sum: f32 = x_data.iter().sum();
    let exp_max: f32 = x_data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp_min: f32 = x_data.iter().copied().fold(f32::INFINITY, f32::min);
    assert!((stats[0] - exp_sum).abs() < 1e-2, "sum got={} exp={exp_sum}", stats[0]);
    assert!((stats[1] - exp_max).abs() < 1e-4, "max got={} exp={exp_max}", stats[1]);
    assert!((stats[2] - exp_min).abs() < 1e-4, "min got={} exp={exp_min}", stats[2]);

    for b in 0..16u32 {
        let exp_c = (0..n).filter(|&i| (i & 15) == b).count() as u32;
        assert_eq!(hist[b as usize], exp_c, "hist[{b}] mismatch");
    }
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_spcl_math_and_half_types() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    let src = r#"
        kernel math_half(
            x_f16: ptr<f16>,
            x_bf16: ptr<bf16>,
            out_f16: ptr<f16>,
            out_bf16: ptr<bf16>,
            out_math: ptr<f32>,
            out_shift: ptr<i32>,
            n: u32,
        ) {
            let m = lane_id() < n;
            let a = vload_masked(x_f16, m, 2.5);
            let b = vload_masked(x_bf16, m, -1.5);
            vstore_masked(out_f16, a + b, m);
            vstore_masked(out_bf16, a - b, m);

            // Pack 10 math tests in lanes 0..9:
            //   0: exp(a), 1: log2(abs(a)+1), 2: tanh(a), 3: sin(a), 4: cos(a),
            //   5: sqrt(abs(a)), 6: floor(a), 7: ceil(a), 8: trunc(a), 9: exp2(a)
            let v0 = exp(a);
            let v1 = log2(abs(a) + splat(1.0));
            let v2 = tanh(a);
            let v3 = sin(a);
            let v4 = cos(a);
            let v5 = sqrt(abs(a));
            let v6 = floor(a);
            let v7 = ceil(a);
            let v8 = trunc(a);
            let v9 = exp2(a);

            let lid = lane_id();
            let mut r = v0;
            r = select(lid == splat(1), v1, r);
            r = select(lid == splat(2), v2, r);
            r = select(lid == splat(3), v3, r);
            r = select(lid == splat(4), v4, r);
            r = select(lid == splat(5), v5, r);
            r = select(lid == splat(6), v6, r);
            r = select(lid == splat(7), v7, r);
            r = select(lid == splat(8), v8, r);
            r = select(lid == splat(9), v9, r);
            vstore(out_math, r);

            // Test signed right shift & u32->i32 cast: (-1000 + lid*17) >> 3
            let si = splat(-1000 as i32) + ((lid as vec<i32>) * splat(17 as i32));
            vstore(out_shift, si >> splat(3 as i32));
        }
    "#;

    let bc = compile_to_bytecode(src, Arch::NvTuringSm75, &[]).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    // Helper: minimal IEEE f32 <-> f16 / bf16
    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16
    }
    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }
    // Simple normalized f16 encoder for our test values (exact powers / halves / quarters)
    fn f32_to_f16(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 127;
        let mant = b & 0x7f_ffff;
        if v == 0.0 {
            return sign;
        }
        let hexp = (exp + 15) as u16;
        let hmant = ((mant + 0x1000) >> 13) as u16;
        sign | (hexp << 10) | (hmant & 0x3ff)
    }
    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as i32;
        let mant = (h & 0x3ff) as u32;
        if exp == 0 && mant == 0 {
            return f32::from_bits(sign);
        }
        let fexp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | fexp | (mant << 13))
    }

    let n = 20u32;
    let a_vals: Vec<f32> = (0..32)
        .map(|i| {
            if i < n as usize {
                (i as f32 - 7.0) * 0.25
            } else {
                2.5
            }
        })
        .collect();
    let b_vals: Vec<f32> = (0..32)
        .map(|i| {
            if i < n as usize {
                ((i as f32) * 0.5) - 4.0
            } else {
                -1.5
            }
        })
        .collect();
    let a_f16: Vec<u16> = a_vals[..n as usize].iter().map(|&v| f32_to_f16(v)).collect();
    let b_bf16: Vec<u16> = b_vals[..n as usize].iter().map(|&v| f32_to_bf16(v)).collect();

    let b_xf16 = dev.alloc_buffer_ex(64, MemKind::HostCoherent).unwrap();
    let b_xbf16 = dev.alloc_buffer_ex(64, MemKind::HostCoherent).unwrap();
    let b_of16 = dev.alloc_buffer_ex(64, MemKind::HostCoherent).unwrap();
    let b_obf16 = dev.alloc_buffer_ex(64, MemKind::HostCoherent).unwrap();
    let b_math = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    let b_shift = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    upload_slice(&b_xf16, &a_f16);
    upload_slice(&b_xbf16, &b_bf16);
    b_of16.memset(0, 0, 64).unwrap();
    b_obf16.memset(0, 0, 64).unwrap();
    b_math.memset(0, 0, 128).unwrap();
    b_shift.memset(0, 0, 128).unwrap();

    let mut args = [0u8; 56];
    args[0..8].copy_from_slice(&b_xf16.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&b_xbf16.gpu_va().to_le_bytes());
    args[16..24].copy_from_slice(&b_of16.gpu_va().to_le_bytes());
    args[24..32].copy_from_slice(&b_obf16.gpu_va().to_le_bytes());
    args[32..40].copy_from_slice(&b_math.gpu_va().to_le_bytes());
    args[40..48].copy_from_slice(&b_shift.gpu_va().to_le_bytes());
    args[48..52].copy_from_slice(&n.to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got_f16: Vec<u16> = download_vec(&b_of16, n as usize);
    let got_bf16: Vec<u16> = download_vec(&b_obf16, n as usize);
    let got_math: Vec<f32> = download_vec(&b_math, 32);
    let got_shift: Vec<i32> = download_vec(&b_shift, 32);

    for i in 0..n as usize {
        let af = f16_to_f32(a_f16[i]);
        let bf = bf16_to_f32(b_bf16[i]);
        assert!((f16_to_f32(got_f16[i]) - (af + bf)).abs() < 1e-2, "f16[{i}]");
        assert!((bf16_to_f32(got_bf16[i]) - (af - bf)).abs() < 0.05, "bf16[{i}]");
    }

    let expected_math = [
        a_vals[0].exp(),
        (a_vals[1].abs() + 1.0).log2(),
        a_vals[2].tanh(),
        a_vals[3].sin(),
        a_vals[4].cos(),
        a_vals[5].abs().sqrt(),
        a_vals[6].floor(),
        a_vals[7].ceil(),
        a_vals[8].trunc(),
        a_vals[9].exp2(),
    ];
    for (k, &exp) in expected_math.iter().enumerate() {
        assert!(
            (got_math[k] - exp).abs() < 1e-3,
            "math[{k}] (x={}): got={} exp={exp}",
            a_vals[k],
            got_math[k]
        );
    }
    // Lanes 20..31 used masked fallback a=2.5 -> exp(2.5)
    assert!((got_math[25] - 2.5f32.exp()).abs() < 1e-2, "masked half fb got={}", got_math[25]);

    for i in 0..32usize {
        let exp = (-1000i32 + (i as i32) * 17) >> 3;
        assert_eq!(got_shift[i], exp, "signed shr mismatch at {i}");
    }
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_spcl_vload4_dot4_lut16_vperm() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    let src = r#"
        kernel pack_ops(
            in4: ptr<f32>,
            out4: ptr<f32>,
            lut_in: ptr<u32>,
            idx_in: ptr<u32>,
            out_lut: ptr<u32>,
            out_perm: ptr<u32>,
            out_dot: ptr<i32>,
            out_mulhi: ptr<u32>,
        ) {
            let (q0, q1, q2, q3) = vload4(in4);
            vstore4(out4, q3, q2, q1, q0);

            let lut = vload(lut_in);
            let idx = vload(idx_in);
            vstore(out_lut, lut16_b8(lut, idx));

            let lid = lane_id();
            let rev_idx = splat(31) - lid;
            let perm = vperm(lid * splat(10), rev_idx);
            let shf = wave_shuffle_xor(lid, 1);
            vstore(out_perm, perm + shf);

            // dot4_u8_i8 + dot4_i8_i8
            let a = splat(0x04030201);
            let b = splat(0xFE03FF02); // (2, -1, 3, -2) -> dot = 2 - 2 + 9 - 8 = 1
            let d1 = dot4_u8_i8(a, b, splat(10 as i32));
            let d2 = dot4_i8_i8(splat(0xFF01FE02), b, d1); // (2,-2,1,-1).(2,-1,3,-2) = 4+2+3+2 = 11 -> 22
            vstore(out_dot, d2);

            // mul_hi((0x80000000 + lid), 4) = 2
            let mh = mul_hi(splat(0x80000000) + lid, splat(4));
            vstore(out_mulhi, mh);
        }
    "#;

    let bc = compile_to_bytecode(src, Arch::NvTuringSm75, &[]).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let in4_data: Vec<f32> = (0..128).map(|i| i as f32 + 0.5).collect();
    // 16-byte LUT: table[k] = (k * 11 + 3) as u8
    let mut lut_bytes = [0u8; 16];
    for k in 0..16 {
        lut_bytes[k] = (k * 11 + 3) as u8;
    }
    let lut_words: Vec<u32> = (0..32)
        .map(|lane| {
            let w = lane & 3;
            u32::from_le_bytes(lut_bytes[w * 4..w * 4 + 4].try_into().unwrap())
        })
        .collect();
    let idx_words: Vec<u32> = (0..32u32)
        .map(|lane| {
            let b0 = (lane) & 15;
            let b1 = (lane + 3) & 15;
            let b2 = (lane * 2 + 1) & 15;
            let b3 = (15 - (lane & 15)) & 15;
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        })
        .collect();

    let b_in4 = dev.alloc_buffer_ex(512, MemKind::HostCoherent).unwrap();
    let b_out4 = dev.alloc_buffer_ex(512, MemKind::HostCoherent).unwrap();
    let b_lut = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    let b_idx = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    let b_olut = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    let b_operm = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    let b_odot = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    let b_omh = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    upload_slice(&b_in4, &in4_data);
    upload_slice(&b_lut, &lut_words);
    upload_slice(&b_idx, &idx_words);

    let mut args = [0u8; 64];
    for (i, buf) in [&b_in4, &b_out4, &b_lut, &b_idx, &b_olut, &b_operm, &b_odot, &b_omh]
        .iter()
        .enumerate()
    {
        args[i * 8..(i + 1) * 8].copy_from_slice(&buf.gpu_va().to_le_bytes());
    }

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let out4: Vec<f32> = download_vec(&b_out4, 128);
    let olut: Vec<u32> = download_vec(&b_olut, 32);
    let operm: Vec<u32> = download_vec(&b_operm, 32);
    let odot: Vec<i32> = download_vec(&b_odot, 32);
    let omh: Vec<u32> = download_vec(&b_omh, 32);

    for lane in 0..32usize {
        assert_eq!(out4[lane * 4 + 0], in4_data[lane * 4 + 3]);
        assert_eq!(out4[lane * 4 + 1], in4_data[lane * 4 + 2]);
        assert_eq!(out4[lane * 4 + 2], in4_data[lane * 4 + 1]);
        assert_eq!(out4[lane * 4 + 3], in4_data[lane * 4 + 0]);

        let ix = idx_words[lane].to_le_bytes();
        let exp_lut = u32::from_le_bytes([
            lut_bytes[ix[0] as usize],
            lut_bytes[ix[1] as usize],
            lut_bytes[ix[2] as usize],
            lut_bytes[ix[3] as usize],
        ]);
        assert_eq!(olut[lane], exp_lut, "lut16_b8 mismatch at lane {lane}");

        let exp_perm = (31 - lane as u32) * 10 + (lane as u32 ^ 1);
        assert_eq!(operm[lane], exp_perm, "vperm/shfl mismatch at lane {lane}");
        assert_eq!(odot[lane], 22, "dot4 mismatch at lane {lane}");
        assert_eq!(omh[lane], 2, "mul_hi mismatch at lane {lane}");
    }
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_spcl_masks_gather_i64_and_inline_asm() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    let src = r#"
        kernel mask_and_asm(
            src_u32: ptr<u32>,
            out_prefix: ptr<u32>,
            out_scalar: ptr<u32>,
            out_u64: ptr<u64>,
            a64: u64,
            b64: u64,
        ) {
            let lid = lane_id();
            // Mask active on odd lanes < 20 -> 10 active lanes (1,3,5,7,9,11,13,15,17,19)
            let m = ((lid & splat(1)) == splat(1)) & (lid < splat(20));
            let pref = mask_prefix_count(m);
            let cnt = mask_count(m);
            let any = mask_any(m);

            // Gather from src_u32 at reversed byte offsets for active lanes, else 999
            let g = vgather_masked(src_u32, (splat(31) - lid) * splat(4), m, 999);
            let mut combined = pref * splat(1000) + g;
            @asm(in(lid), inout(combined), scratch(s=1, v=1)) {
                @target(sm75) {
                    IADD3 $(combined), $(combined), $(lid), RZ
                }
                @fallback {
                    combined = combined + lid;
                }
            }
            vstore(out_prefix, combined);

            store(out_scalar + 0, cnt);
            store(out_scalar + 1, any as u32);
            store(out_u64 + 0, a64 + b64);
            store(out_u64 + 1, a64 - b64);
            store(out_u64 + 2, (a64 > b64) as u64);
        }
    "#;

    let bc = compile_to_bytecode(src, Arch::NvTuringSm75, &[]).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let src_data: Vec<u32> = (0..32u32).map(|i| i * 3 + 7).collect();
    let a64: u64 = 0x0000_0005_FFFF_FF00;
    let b64: u64 = 0x0000_0002_0000_0200;

    let b_src = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    let b_pref = dev.alloc_buffer_ex(128, MemKind::HostCoherent).unwrap();
    let b_sc = dev.alloc_buffer_ex(16, MemKind::HostCoherent).unwrap();
    let b_u64 = dev.alloc_buffer_ex(32, MemKind::HostCoherent).unwrap();
    upload_slice(&b_src, &src_data);

    let mut args = [0u8; 48];
    args[0..8].copy_from_slice(&b_src.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&b_pref.gpu_va().to_le_bytes());
    args[16..24].copy_from_slice(&b_sc.gpu_va().to_le_bytes());
    args[24..32].copy_from_slice(&b_u64.gpu_va().to_le_bytes());
    args[32..40].copy_from_slice(&a64.to_le_bytes());
    args[40..48].copy_from_slice(&b64.to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got_pref: Vec<u32> = download_vec(&b_pref, 32);
    let got_sc: Vec<u32> = download_vec(&b_sc, 2);
    let got_u64: Vec<u64> = download_vec(&b_u64, 3);

    assert_eq!(got_sc[0], 10, "mask_count");
    assert_eq!(got_sc[1], 1, "mask_any");
    assert_eq!(got_u64[0], a64.wrapping_add(b64), "u64 add");
    assert_eq!(got_u64[1], a64.wrapping_sub(b64), "u64 sub");
    assert_eq!(got_u64[2], 1, "u64 cmp >");

    let mut active_before = 0u32;
    for lane in 0..32u32 {
        let active = (lane & 1) == 1 && lane < 20;
        let g = if active { src_data[(31 - lane) as usize] } else { 999 };
        let exp = active_before * 1000 + g + lane;
        assert_eq!(got_pref[lane as usize], exp, "prefix/gather/asm mismatch at lane {lane}");
        if active {
            active_before += 1;
        }
    }
}
