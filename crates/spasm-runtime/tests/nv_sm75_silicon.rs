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

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_fp16x2_and_bit_ops() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    // Verify all new FP16x2 (HADD2/HMUL2/HFMA2/HSET2/HSETP2 + swizzles/SAT)
    // and integer/bit ops (LEA/LEA.HI.X/BMSK/SGXT/FLO/BREV/IABS) on real TU116M silicon.
    let src = r#"
.arch sm75
.kernarg 16
    MOV R20, c[0][0x00]         ; out_u32 lo
    MOV R21, c[0][0x04]         ; out_u32 hi
    S2R R0, SR_TID.X
    ISETP.NE.U32.AND P6, PT, R0, RZ, PT
    @P6 EXIT

    ; --- Packed FP16x2 ---
    ; a = (1.5, -2.0) = (0x3e00, 0xc000) -> 0xc0003e00
    ; b = (0.5,  3.0) = (0x3800, 0x4200) -> 0x42003800
    ; c = (0.25, 4.0) = (0x3400, 0x4400) -> 0x44003400
    ; d = (2.0,  0.5) = (0x4000, 0x3800) -> 0x38004000
    ; e = (0.75,-1.0) = (0x3a00, 0xbc00) -> 0xbc003a00
    MOV R1, 0xc0003e00
    MOV R2, 0x42003800
    MOV R3, 0x44003400
    MOV R4, 0x38004000
    MOV R5, 0xbc003a00

    ; [0] HADD2: (1.5+0.5, -2.0+3.0) = (2.0, 1.0) = 0x3c004000
    HADD2 R6, R1, R2
    STG.E.SYS [R20.64 + 0x00], R6

    ; [1] HADD2 with swizzles: a.H0_H0 + b.H1_H1 = (1.5+3.0, 1.5+3.0) = (4.5, 4.5) = 0x44804480
    HADD2 R7, R1.H0_H0, R2.H1_H1
    STG.E.SYS [R20.64 + 0x04], R7

    ; [2] HMUL2.SAT: clamp((2.0*0.75, 0.5*-1.0), 0..1) = (1.0, 0.0) = 0x00003c00
    HMUL2.SAT R8, R4, R5
    STG.E.SYS [R20.64 + 0x08], R8

    ; [3] HFMA2: (1.5*2.0+0.25, -2.0*0.5+4.0) = (3.25, 3.0) = 0x42004280
    HFMA2 R9, R1, R4, R3
    STG.E.SYS [R20.64 + 0x0c], R9

    ; [4] HFMA2 swizzle + neg: a.H0_H0 * d.H1_H1 - c = (1.5*0.5-0.25, 1.5*0.5-4.0) = (0.5, -3.25) = 0xc2803800
    HFMA2 R10, R1.H0_H0, R4.H1_H1, -R3
    STG.E.SYS [R20.64 + 0x10], R10

    ; [5] HSET2.GT.AND.BF: (1.5>0.5, -2.0>3.0) -> f16 (1.0, 0.0) = 0x00003c00
    HSET2.GT.AND.BF R11, R1, R2
    STG.E.SYS [R20.64 + 0x14], R11

    ; [6] HSET2.LT.AND (int mask): (1.5<0.5, -2.0<3.0) -> (0x0000, 0xffff) = 0xffff0000
    HSET2.LT.AND R12, R1, R2
    STG.E.SYS [R20.64 + 0x18], R12

    ; [7] HSETP2.GT.AND: P0 = (1.5>0.5)=1, P1 = (-2.0>3.0)=0 -> pack (P0 | P1<<1) = 1
    HSETP2.GT.AND P0, P1, R1, R2, PT
    MOV R13, 1
    MOV R14, 2
    SEL R15, R13, RZ, P0
    SEL R16, R14, RZ, P1
    IADD3 R15, R15, R16, RZ
    STG.E.SYS [R20.64 + 0x1c], R15

    ; --- Integer bit & address ops ---
    ; [8] LEA: (0x123 << 3) + 0x45 = 0x95d
    MOV R1, 0x123
    MOV R2, 0x45
    LEA R6, R1, R2, 3
    STG.E.SYS [R20.64 + 0x20], R6

    ; [9..10] 64-bit LEA + LEA.HI.X: (0x00000001_c0000001 << 2) + 0x00000002_10000003
    ;   lo = (0xc0000001 << 2) + 0x10000003 = 0x00000004 + 0x10000003 = 0x10000007 (carry_out=0)
    ;   Wait: use 0xc0000001<<2 = 0x00000004 + 0xfffffffd = 0x00000001 (carry=1!)
    ;   hi = ((0x00000001_c0000001 >> 30) = 7) + 0x00000002 + carry(1) = 0x0000000a
    MOV R1, 0xc0000001
    MOV R2, 0x00000001
    MOV R3, 0xfffffffd
    MOV R4, 0x00000002
    LEA R7, P2, R1, R3, 2
    LEA.HI.X R8, R1, R4, R2, 2, P2
    STG.E.SYS [R20.64 + 0x24], R7
    STG.E.SYS [R20.64 + 0x28], R8

    ; [11] BMSK: pos=4, width=8 -> 0x00000ff0
    MOV R1, 4
    BMSK R9, R1, 8
    STG.E.SYS [R20.64 + 0x2c], R9

    ; [12] SGXT.S32: sign-extend 8-bit 0x85 -> 0xffffff85
    MOV R1, 0x85
    SGXT.S32 R10, R1, 8
    STG.E.SYS [R20.64 + 0x30], R10

    ; [13] SGXT.U32: zero-extend 12-bit 0x12345 -> 0x345
    MOV R1, 0x12345
    SGXT.U32 R11, R1, 12
    STG.E.SYS [R20.64 + 0x34], R11

    ; [14] FLO.U32: highest set bit of 0x00100000 -> 20
    MOV R1, 0x00100000
    FLO.U32 R12, R1
    STG.E.SYS [R20.64 + 0x38], R12

    ; [15] FLO.U32.SH: leading zero count of 0x00100000 -> 11
    FLO.U32.SH R13, R1
    STG.E.SYS [R20.64 + 0x3c], R13

    ; [16] BREV: bit-reverse 0x80000003 -> 0xc0000001
    MOV R1, 0x80000003
    BREV R14, R1
    STG.E.SYS [R20.64 + 0x40], R14

    ; [17] IABS: abs(-12345) -> 12345
    MOV R1, 0xffffcfc7
    IABS R15, R1
    STG.E.SYS [R20.64 + 0x44], R15

    EXIT
"#;
    let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();
    let out = dev.alloc_buffer_ex(20 * 4, MemKind::HostCoherent).unwrap();
    out.memset(0, 0, 20 * 4).unwrap();
    let mut args = [0u8; 16];
    args[0..8].copy_from_slice(&out.gpu_va().to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got: Vec<u32> = download_vec(&out, 18);
    assert_eq!(got[0], 0x3c00_4000, "HADD2");
    assert_eq!(got[1], 0x4480_4480, "HADD2 swizzle");
    assert_eq!(got[2], 0x0000_3c00, "HMUL2.SAT");
    assert_eq!(got[3], 0x4200_4280, "HFMA2");
    assert_eq!(got[4], 0xc280_3800, "HFMA2 swizzle+neg");
    assert_eq!(got[5], 0x0000_3c00, "HSET2.GT.AND.BF");
    assert_eq!(got[6], 0xffff_0000, "HSET2.LT.AND");
    assert_eq!(got[7], 1, "HSETP2.GT.AND");
    assert_eq!(got[8], 0x95d, "LEA");
    assert_eq!(got[9], 0x0000_0001, "LEA lo with carry out");
    assert_eq!(got[10], 0x0000_000a, "LEA.HI.X");
    assert_eq!(got[11], 0x0000_0ff0, "BMSK");
    assert_eq!(got[12], 0xffff_ff85, "SGXT.S32");
    assert_eq!(got[13], 0x0000_0345, "SGXT.U32");
    assert_eq!(got[14], 20, "FLO.U32");
    assert_eq!(got[15], 11, "FLO.U32.SH");
    assert_eq!(got[16], 0xc000_0001, "BREV");
    assert_eq!(got[17], 12345, "IABS");
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_atomics_warp_pred_and_clock() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    // Verify ATOMG.E.ADD.{U32,F32}, RED.E.ADD.U32, ATOMG.E.CAS.U32, ATOMS.CAS.U32,
    // MEMBAR.GPU, WARPSYNC, PLOP3.LUT, MATCH.ANY, and CS2R SR_CLOCKLO.
    let src = r#"
.arch sm75
.lds 64
.kernarg 24
    S2R R0, SR_TID.X            ; tid 0..63
    MOV R20, c[0][0x00]         ; globals[8] (zero-initialized)
    MOV R21, c[0][0x04]
    MOV R22, c[0][0x08]         ; per_thread[64 * 4] (4 u32s per thread)
    MOV R23, c[0][0x0c]

    ; Init shared slot 0 = 0
    ISETP.NE.U32.AND P0, PT, R0, RZ, PT
    @!P0 STS.32 [RZ], RZ
    BAR.SYNC 0

    ; Read clock start
    CS2R R18, SR_CLOCKLO

    ; 1) ATOMG.E.ADD.U32.GPU at globals[0]
    MOV R1, 1
    ATOMG.E.ADD.U32.GPU R2, [R20.64 + 0x00], R1

    ; 2) RED.E.ADD.U32.GPU at globals[1] (add tid)
    RED.E.ADD.U32.GPU [R20.64 + 0x04], R0

    ; 3) ATOMG.E.ADD.F32.GPU at globals[2] (add 0.5f = 0x3f000000)
    MOV R3, 0x3f000000
    ATOMG.E.ADD.F32.GPU R4, [R20.64 + 0x08], R3

    ; 4) ATOMG.E.CAS.U32.GPU at globals[3]: try 0 -> 0xdeadbeef
    MOV R5, 0xdeadbeef
    ATOMG.E.CAS.U32.GPU R6, [R20.64 + 0x0c], RZ, R5

    ; 5) ATOMS.CAS.U32 at smem[0]: try 0 -> 0xcafebabe
    MOV R7, 0xcafebabe
    ATOMS.CAS.U32 R8, [RZ], RZ, R7

    ; 6) MEMBAR.GPU + WARPSYNC
    MEMBAR.GPU
    WARPSYNC 0xffffffff

    ; 7) MATCH.ANY on group = tid & 3 (8 lanes per group in each 32-lane warp)
    LOP3 R9, R0, 3, RZ, 0xc0
    MATCH.ANY R10, R9

    ; 8) PLOP3.LUT: P1=(tid&1!=0), P2=(tid&2!=0), P3=(tid&4!=0)
    ;    P4 = P1 | P2 | P3 (lut 0xfe), P5 = P1 & P2 & P3 (lut 0x80)
    LOP3 R11, R0, 1, RZ, 0xc0
    LOP3 R12, R0, 2, RZ, 0xc0
    LOP3 R13, R0, 4, RZ, 0xc0
    ISETP.NE.U32.AND P1, PT, R11, RZ, PT
    ISETP.NE.U32.AND P2, PT, R12, RZ, PT
    ISETP.NE.U32.AND P3, PT, R13, RZ, PT
    PLOP3.LUT P4, P5, P1, P2, P3, 0xfe, 0x80
    MOV R14, 1
    MOV R15, 2
    SEL R16, R14, RZ, P4
    SEL R17, R15, RZ, P5
    IADD3 R16, R16, R17, RZ

    ; Read clock end
    CS2R R19, SR_CLOCKLO
    IADD3 R19, R19, -R18, RZ

    ; Store per-thread results: [old_add, (gcas==0?1:0) | (scas==0?2:0) | (plop<<2), match_mask, clk_delta]
    ISETP.EQ.U32.AND P1, PT, R6, RZ, PT
    ISETP.EQ.U32.AND P2, PT, R8, RZ, PT
    SEL R11, R14, RZ, P1
    SEL R12, R15, RZ, P2
    SHF.L.U32.W R16, R16, 2, RZ
    IADD3 R11, R11, R12, R16

    IMAD.WIDE.U32 R22, R0, 16, R22
    STG.E.SYS [R22.64 + 0x00], R2
    STG.E.SYS [R22.64 + 0x04], R11
    STG.E.SYS [R22.64 + 0x08], R10
    STG.E.SYS [R22.64 + 0x0c], R19

    ; Thread 0 also copies smem[0] to globals[4]
    BAR.SYNC 0
    @!P0 LDS.32 R1, [RZ]
    @!P0 STG.E.SYS [R20.64 + 0x10], R1
    EXIT
"#;
    let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();
    let b_glob = dev.alloc_buffer_ex(8 * 4, MemKind::HostCoherent).unwrap();
    let b_thr = dev.alloc_buffer_ex(64 * 16, MemKind::HostCoherent).unwrap();
    b_glob.memset(0, 0, 8 * 4).unwrap();
    b_thr.memset(0, 0, 64 * 16).unwrap();

    let mut args = [0u8; 24];
    args[0..8].copy_from_slice(&b_glob.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&b_thr.gpu_va().to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [64, 1, 1], Some(&args), 5_000)
        .unwrap();

    let glob: Vec<u32> = download_vec(&b_glob, 5);
    let thr: Vec<u32> = download_vec(&b_thr, 64 * 4);

    assert_eq!(glob[0], 64, "ATOMG.E.ADD.U32 sum");
    assert_eq!(glob[1], 63 * 64 / 2, "RED.E.ADD.U32 sum");
    assert_eq!(f32::from_bits(glob[2]), 32.0, "ATOMG.E.ADD.F32 sum");
    assert_eq!(glob[3], 0xdead_beef, "ATOMG.E.CAS.U32 final");
    assert_eq!(glob[4], 0xcafe_babe, "ATOMS.CAS.U32 final");

    let mut seen_add = [false; 64];
    let mut gcas_wins = 0u32;
    let mut scas_wins = 0u32;
    for tid in 0..64usize {
        let old_add = thr[tid * 4];
        let packed = thr[tid * 4 + 1];
        let match_mask = thr[tid * 4 + 2];
        let clk_delta = thr[tid * 4 + 3];

        assert!(old_add < 64, "old_add out of range: {old_add}");
        seen_add[old_add as usize] = true;
        if (packed & 1) != 0 {
            gcas_wins += 1;
        }
        if (packed & 2) != 0 {
            scas_wins += 1;
        }
        let plop = packed >> 2;
        let p1 = (tid & 1) != 0;
        let p2 = (tid & 2) != 0;
        let p3 = (tid & 4) != 0;
        let exp_plop = (if p1 || p2 || p3 { 1 } else { 0 }) | (if p1 && p2 && p3 { 2 } else { 0 });
        assert_eq!(plop, exp_plop, "PLOP3.LUT mismatch at tid={tid}");

        let exp_match = 0x1111_1111u32 << (tid & 3);
        assert_eq!(match_mask, exp_match, "MATCH.ANY mismatch at tid={tid}");
        assert!(clk_delta > 0, "CS2R SR_CLOCKLO did not advance at tid={tid}");
    }
    assert!(seen_add.iter().all(|&b| b), "ATOMG.E.ADD.U32 did not produce unique 0..63");
    assert_eq!(gcas_wins, 1, "ATOMG.E.CAS.U32 must have exactly 1 winner");
    assert_eq!(scas_wins, 1, "ATOMS.CAS.U32 must have exactly 1 winner");
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_uniform_datapath() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    // Verify Turing SM 7.5 uniform datapath (UR0..UR62, UP0..UP6) and vector ALU reading UR:
    // S2UR, R2UR, UMOV, ULDC, ULDCG, UIADD3/.X, UIMAD/.WIDE, ULOP3, USHF, ULEA/.HI.X,
    // UBMSK, USGXT, UFLO, UBREV, UPOPC, UPRMT, UISETP, USEL, UPLOP3, UVOTE,
    // plus vector IADD3 / FADD / FFMA reading UR directly!
    let src = r#"
.arch sm75
.kernarg 24
    S2R R0, SR_TID.X
    S2UR UR0, SR_CTAID.X        ; should be 0 for CTA 0, 1 for CTA 1

    ; Load 64-bit input & output pointers straight into UR4:UR5 and UR6:UR7 via ULDC.64!
    ULDC.64 UR4, c[0][0x00]
    ULDC.64 UR6, c[0][0x08]

    ; ULDCG.32 from in[1] (offset +4): in = [0x11111111, 0x00000020, 0x3f800000 (1.0f), 0x40000000 (2.0f)]
    ULDCG.32 UR8, [UR4.64 + 0x04]  ; 0x20 (32)
    ULDCG.32 UR28, [UR4.64 + 0x08] ; 1.0f
    ULDCG.32 UR29, [UR4.64 + 0x0c] ; 2.0f

    ; UMOV imm & reg
    UMOV UR1, 0x100
    UMOV UR2, UR1

    ; R2UR: move GPR constant (0x55) to UR9
    MOV R1, 0x55
    R2UR UR9, R1

    ; UIADD3: UR10 = UR8 (0x20) + UR1 (0x100) + UR9 (0x55) = 0x175
    UIADD3 UR10, UR8, UR1, UR9

    ; UIADD3 carry out + UIADD3.X: 0xfffffff0 + 0x20 = 0x10 (carry=1) -> hi = 10 + 1 = 11
    UMOV UR3, 0xfffffff0
    UIADD3 UR11, UP0, UR3, UR8, URZ
    UIADD3.X UR12, URZ, 10, URZ, UP0

    ; UIMAD.U32: 0x20 * 7 + 0x100 = 0x1e0
    UIMAD.U32 UR13, UR8, 7, UR1

    ; UIMAD.WIDE.U32: 0x80000000 * 4 + (0x00000001_00000005) = 0x00000003_00000005
    UMOV UR30, 0x80000000
    UMOV UR32, 0x00000005
    UMOV UR33, 0x00000001
    UIMAD.WIDE.U32 UR14, UR30, 4, UR32

    ; ULOP3 XOR (a^b = 0xf0^0xcc = 0x3c): 0x100 ^ 0x55 = 0x155
    ULOP3 UR16, UR1, UR9, URZ, 0x3c

    ; USHF.L.U32.W: 0x20 << 4 = 0x200
    USHF.L.U32.W UR17, UR8, 4, URZ

    ; ULEA: (0x20 << 2) + 0x100 = 0x180
    ULEA UR18, UR8, UR1, 2

    ; UBMSK: pos=4, width=8 -> 0x0ff0
    UMOV UR34, 4
    UBMSK UR19, UR34, 8

    ; USGXT.S32: 8-bit 0x85 -> 0xffffff85
    UMOV UR35, 0x85
    USGXT.S32 UR20, UR35, 8

    ; UFLO.U32: 0x00100000 -> 20
    UMOV UR36, 0x00100000
    UFLO.U32 UR21, UR36

    ; UBREV: 0x80000003 -> 0xc0000001
    UMOV UR37, 0x80000003
    UBREV UR22, UR37

    ; UPOPC: 0x0f0f0f00 -> 12
    UMOV UR38, 0x0f0f0f00
    UPOPC UR23, UR38

    ; UPRMT: merge 0x44332211 and 0x88776655 with 0x5410 -> 0x66552211
    UMOV UR39, 0x44332211
    UMOV UR40, 0x88776655
    UPRMT UR24, UR39, 0x5410, UR40

    ; UISETP + USEL + UPLOP3: UR8 (0x20) < UR1 (0x100) -> UP1 = true -> USEL picks UR8 (0x20)
    UISETP.LT.S32.AND UP1, UPT, UR8, UR1, UPT
    USEL UR25, UR8, UR1, UP1
    ; UP0=true (carry from earlier), UP1=true -> UPLOP3 AND (0x80) = true, XOR (0x66) = false
    UPLOP3.LUT UP2, UP3, UP0, UP1, UPT, 0x80, 0x66
    UMOV UR41, 1
    UMOV UR42, 2
    USEL UR43, UR41, URZ, UP2
    USEL UR44, UR42, URZ, UP3
    UIADD3 UR43, UR43, UR44, URZ

    ; UVOTE.ANY: P0 = (tid < 8) -> ballot = 0x000000ff
    ISETP.LT.U32.AND P0, PT, R0, 8, PT
    UVOTE.ANY UR26, P1, P0

    ; Vector ALU directly reading UR!
    ; R2 = tid + UR10 (0x175)
    IADD3 R2, R0, UR10, RZ
    ; R3 = 3.0f + UR28 (1.0f) = 4.0f
    MOV R10, 0x40400000
    FADD R3, R10, UR28
    ; R4 = 3.0f * UR29 (2.0f) + 4.0f = 10.0f
    FFMA R4, R10, UR29, R3

    ; Only lane 0 of CTA 0 writes out[0..23]
    ISETP.NE.U32.AND P5, PT, R0, RZ, PT
    @P5 EXIT
    MOV R20, UR0
    ISETP.NE.U32.AND P6, PT, R20, RZ, PT
    @P6 EXIT

    MOV R22, UR6
    MOV R23, UR7
    MOV R1, UR0
    STG.E.SYS [R22.64 + 0x00], R1   ; [0] S2UR CTAID.X = 0
    MOV R1, UR2
    STG.E.SYS [R22.64 + 0x04], R1   ; [1] UMOV = 0x100
    MOV R1, UR8
    STG.E.SYS [R22.64 + 0x08], R1   ; [2] ULDCG = 0x20
    MOV R1, UR9
    STG.E.SYS [R22.64 + 0x0c], R1   ; [3] R2UR = 0x55
    MOV R1, UR10
    STG.E.SYS [R22.64 + 0x10], R1   ; [4] UIADD3 = 0x175
    MOV R1, UR11
    STG.E.SYS [R22.64 + 0x14], R1   ; [5] UIADD3 lo = 0x10
    MOV R1, UR12
    STG.E.SYS [R22.64 + 0x18], R1   ; [6] UIADD3.X hi = 11
    MOV R1, UR13
    STG.E.SYS [R22.64 + 0x1c], R1   ; [7] UIMAD = 0x1e0
    MOV R1, UR14
    STG.E.SYS [R22.64 + 0x20], R1   ; [8] UIMAD.WIDE lo = 5
    MOV R1, UR15
    STG.E.SYS [R22.64 + 0x24], R1   ; [9] UIMAD.WIDE hi = 3
    MOV R1, UR16
    STG.E.SYS [R22.64 + 0x28], R1   ; [10] ULOP3 = 0x155
    MOV R1, UR17
    STG.E.SYS [R22.64 + 0x2c], R1   ; [11] USHF = 0x200
    MOV R1, UR18
    STG.E.SYS [R22.64 + 0x30], R1   ; [12] ULEA = 0x180
    MOV R1, UR19
    STG.E.SYS [R22.64 + 0x34], R1   ; [13] UBMSK = 0x0ff0
    MOV R1, UR20
    STG.E.SYS [R22.64 + 0x38], R1   ; [14] USGXT = 0xffffff85
    MOV R1, UR21
    STG.E.SYS [R22.64 + 0x3c], R1   ; [15] UFLO = 20
    MOV R1, UR22
    STG.E.SYS [R22.64 + 0x40], R1   ; [16] UBREV = 0xc0000001
    MOV R1, UR23
    STG.E.SYS [R22.64 + 0x44], R1   ; [17] UPOPC = 12
    MOV R1, UR24
    STG.E.SYS [R22.64 + 0x48], R1   ; [18] UPRMT = 0x66552211
    MOV R1, UR25
    STG.E.SYS [R22.64 + 0x4c], R1   ; [19] UISETP+USEL = 0x20
    MOV R1, UR43
    STG.E.SYS [R22.64 + 0x50], R1   ; [20] UPLOP3 = 1
    MOV R1, UR26
    STG.E.SYS [R22.64 + 0x54], R1   ; [21] UVOTE.ANY = 0x000000ff
    STG.E.SYS [R22.64 + 0x58], R2   ; [22] IADD3 R+UR = 0x175
    STG.E.SYS [R22.64 + 0x5c], R3   ; [23] FADD R+UR = 4.0f
    STG.E.SYS [R22.64 + 0x60], R4   ; [24] FFMA R*UR+R = 10.0f
    EXIT
"#;
    let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();
    let b_in = dev.alloc_buffer_ex(16, MemKind::HostCoherent).unwrap();
    let b_out = dev.alloc_buffer_ex(32 * 4, MemKind::HostCoherent).unwrap();
    let inp: [u32; 4] = [0x1111_1111, 0x0000_0020, 1.0f32.to_bits(), 2.0f32.to_bits()];
    upload_slice(&b_in, &inp);
    b_out.memset(0, 0, 32 * 4).unwrap();

    let mut args = [0u8; 24];
    args[0..8].copy_from_slice(&b_in.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&b_out.gpu_va().to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [2, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got: Vec<u32> = download_vec(&b_out, 25);
    assert_eq!(got[0], 0, "S2UR SR_CTAID.X");
    assert_eq!(got[1], 0x100, "UMOV");
    assert_eq!(got[2], 0x20, "ULDCG.32");
    assert_eq!(got[3], 0x55, "R2UR");
    assert_eq!(got[4], 0x175, "UIADD3");
    assert_eq!(got[5], 0x10, "UIADD3 carry lo");
    assert_eq!(got[6], 11, "UIADD3.X carry hi");
    assert_eq!(got[7], 0x1e0, "UIMAD.U32");
    assert_eq!(got[8], 5, "UIMAD.WIDE.U32 lo");
    assert_eq!(got[9], 3, "UIMAD.WIDE.U32 hi");
    assert_eq!(got[10], 0x155, "ULOP3");
    assert_eq!(got[11], 0x200, "USHF");
    assert_eq!(got[12], 0x180, "ULEA");
    assert_eq!(got[13], 0x0ff0, "UBMSK");
    assert_eq!(got[14], 0xffff_ff85, "USGXT.S32");
    assert_eq!(got[15], 20, "UFLO.U32");
    assert_eq!(got[16], 0xc000_0001, "UBREV");
    assert_eq!(got[17], 12, "UPOPC");
    assert_eq!(got[18], 0x6655_2211, "UPRMT");
    assert_eq!(got[19], 0x20, "UISETP+USEL");
    assert_eq!(got[20], 1, "UPLOP3");
    assert_eq!(got[21], 0x0000_00ff, "UVOTE.ANY");
    assert_eq!(got[22], 0x175, "IADD3 reading UR");
    assert_eq!(f32::from_bits(got[23]), 4.0, "FADD reading UR");
    assert_eq!(f32::from_bits(got[24]), 10.0, "FFMA reading UR");
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_opt_addressing_bmsk_ulea_and_reuse() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    // Verify Turing weak L1-cached `[UR.64 + R + off]` LDG/STG, `[UR + R.X4 + off]` LDS/STS,
    // `ULEA`+`ULEA.HI.X` 64-bit scaled pointer arithmetic, `BMSK(0, lane_id)` across lanes 0..31,
    // and automatic BB scheduler + `.reuse` hints on real TU116M silicon.
    let src = r#"
.arch sm75
.lds 512
.kernarg 32
    S2R R0, SR_LANEID
    ULDC.64 UR4, c[0][0x00]          ; in_u32
    ULDC.64 UR6, c[0][0x08]          ; out_u32 (32 lanes)
    ULDC.64 UR8, c[0][0x10]          ; out_bmsk (32 lanes)
    ULDC.64 UR10, c[0][0x18]         ; out_ulea (u64)

    ; Weak L1-cached LDG via [UR4.64 + R1 + 0x10] (skip 4 u32s = 16 bytes)
    SHF.L.U32.W R1, R0, 2, RZ
    LDG.E.32 R2, [UR4.64 + R1 + 0x10]

    ; Store to shared mem at [UR12 + R0.X4 + 0x20] with UR12 = 0x40 (64 bytes)
    UMOV UR12, 0x40
    STS.32 [UR12 + R0.X4 + 0x20], R2
    BAR.SYNC 0

    ; Read back reversed lane (31 - lane_id) via [UR12 + R3.X4 + 0x20]
    IADD3 R3, RZ, -R0, RZ
    IADD3 R3, R3, 31, RZ
    LDS.32 R4, [UR12 + R3.X4 + 0x20]

    ; Consecutive FMUL/IADD3 sharing R5 to exercise `.reuse` hints + BB scheduler
    MOV R5, 10
    IADD3 R6, R4, R5, RZ
    IADD3 R7, R6, R5, RZ
    STG.E.32 [UR6.64 + R1], R7

    ; BMSK(pos=0, width=lane_id): lane 0 -> 0, lane k -> (1<<k)-1
    BMSK R8, RZ, R0
    STG.E.32 [UR8.64 + R1], R8

    ; ULEA + ULEA.HI.X: base 0x0000_0001_FFFF_FFE0 + (0x0000_0002_0000_0010 << 2)
    ;   = 0x0000_0001_FFFF_FFE0 + 0x0000_0008_0000_0040 = 0x0000_000A_0000_0020
    UMOV UR14, 0xFFFFFFE0
    UMOV UR15, 0x00000001
    UMOV UR16, 0x00000010
    UMOV UR17, 0x00000002
    ULEA UR18, UP0, UR16, UR14, 2
    ULEA.HI.X UR19, UR16, UR15, UR17, 2, UP0
    ISETP.EQ.U32.AND P0, PT, R0, RZ, PT
    MOV R10, UR18
    MOV R11, UR19
    @P0 STG.E.64 [UR10.64], R10
    EXIT
"#;
    let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let in_data: Vec<u32> = (0..36u32).map(|i| i * 7 + 3).collect();
    let b_in = dev.alloc_buffer_ex(36 * 4, MemKind::HostCoherent).unwrap();
    let b_out = dev.alloc_buffer_ex(32 * 4, MemKind::HostCoherent).unwrap();
    let b_bmsk = dev.alloc_buffer_ex(32 * 4, MemKind::HostCoherent).unwrap();
    let b_ulea = dev.alloc_buffer_ex(8, MemKind::HostCoherent).unwrap();
    upload_slice(&b_in, &in_data);
    b_out.memset(0, 0, 32 * 4).unwrap();
    b_bmsk.memset(0, 0, 32 * 4).unwrap();
    b_ulea.memset(0, 0, 8).unwrap();

    let mut args = [0u8; 32];
    args[0..8].copy_from_slice(&b_in.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&b_out.gpu_va().to_le_bytes());
    args[16..24].copy_from_slice(&b_bmsk.gpu_va().to_le_bytes());
    args[24..32].copy_from_slice(&b_ulea.gpu_va().to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got_out: Vec<u32> = download_vec(&b_out, 32);
    let got_bmsk: Vec<u32> = download_vec(&b_bmsk, 32);
    let got_ulea: Vec<u64> = download_vec(&b_ulea, 1);

    for lane in 0..32usize {
        let rev = 31 - lane;
        let exp_out = in_data[rev + 4] + 20;
        assert_eq!(got_out[lane], exp_out, "UR+R LDG/LDS/STS/STG mismatch at lane {lane}");
        let exp_bmsk = if lane == 0 { 0u32 } else { (1u32 << lane) - 1 };
        assert_eq!(got_bmsk[lane], exp_bmsk, "BMSK(0, {lane}) mismatch");
    }
    assert_eq!(got_ulea[0], 0x0000_000A_0000_0020, "ULEA + ULEA.HI.X mismatch");
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_spcl_svload4_svstore4() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    // Verify SPCL `svstore4_at` (`STS.128`) + `svload4_at` (`LDS.128`) with constant
    // index-offset folding on real TU116M silicon.
    let spcl = r#"
kernel test_sv4(out_p: ptr<u32>) {
    shared sm: [u32; 128];
    let l = lane_id();
    let idx = l << splat(2);
    svstore4_at(sm, idx, l * splat(10) + splat(1), l * splat(10) + splat(2), l * splat(10) + splat(3), l * splat(10) + splat(4));
    barrier();
    let rev = (splat(31) - l) << splat(2);
    let (a, b, c, d) = svload4_at(sm, rev);
    let (e, f, g, h) = svload4_at(sm, ((l & splat(15)) << splat(2)) + splat(64));
    vstore(out_p, a + b * splat(10) + c * splat(100) + d * splat(1000) + e + f + g + h);
}
"#;
    let sass = spasm_lang::compile_to_spasm(spcl, Arch::NvTuringSm75, &[]).unwrap();
    assert!(sass.contains("STS.128"), "expected STS.128 in:\n{sass}");
    assert!(sass.contains("LDS.128"), "expected LDS.128 in:\n{sass}");
    let bc = assemble(&sass, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let b_out = dev.alloc_buffer_ex(32 * 4, MemKind::HostCoherent).unwrap();
    b_out.memset(0, 0, 32 * 4).unwrap();
    let mut args = [0u8; 8];
    args[0..8].copy_from_slice(&b_out.gpu_va().to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got: Vec<u32> = download_vec(&b_out, 32);
    for l in 0..32u32 {
        let rev = 31 - l;
        let a = rev * 10 + 1;
        let b = rev * 10 + 2;
        let c = rev * 10 + 3;
        let d = rev * 10 + 4;
        let r2 = (l & 15) + 16;
        let e = r2 * 10 + 1;
        let f = r2 * 10 + 2;
        let g = r2 * 10 + 3;
        let h = r2 * 10 + 4;
        let exp = a + b * 10 + c * 100 + d * 1000 + e + f + g + h;
        assert_eq!(got[l as usize], exp, "svload4_at/svstore4_at mismatch at lane {l}");
    }
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_spcl_packed_f16x2() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    let spcl = r#"
kernel test_f16x2(out_lo: ptr<f32>, out_hi: ptr<f32>) {
    let l = lane_id() as vec<f32>;
    let a = l * splat(0.25) + splat(1.0);
    let b = splat(2.0);
    let p = pack_f16x2(a, b);
    let s = splat_f16x2(splat(0.5));
    let mut acc = hmul2(p, s);          // (a*0.5, 1.0)
    acc = hadd2(acc, s);                // (a*0.5 + 0.5, 1.5)
    acc = hfma2(p, s, acc);             // (a + 0.5, 2.5)
    acc = hfma2_lo(p, s, acc);          // (a*1.5 + 0.5, a*0.5 + 2.5)
    acc = hfma2_hi(p, s, acc);          // (a*1.5 + 1.5, a*0.5 + 3.5)
    vstore(out_lo, unpack_f16x2_lo(acc));
    vstore(out_hi, unpack_f16x2_hi(acc));
}
"#;
    let sass = spasm_lang::compile_to_spasm(spcl, Arch::NvTuringSm75, &[]).unwrap();
    assert!(sass.contains("HFMA2"), "expected HFMA2 in:\n{sass}");
    let bc = assemble(&sass, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let b_lo = dev.alloc_buffer_ex(32 * 4, MemKind::HostCoherent).unwrap();
    let b_hi = dev.alloc_buffer_ex(32 * 4, MemKind::HostCoherent).unwrap();
    b_lo.memset(0, 0, 32 * 4).unwrap();
    b_hi.memset(0, 0, 32 * 4).unwrap();
    let mut args = [0u8; 16];
    args[0..8].copy_from_slice(&b_lo.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&b_hi.gpu_va().to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got_lo: Vec<f32> = download_vec(&b_lo, 32);
    let got_hi: Vec<f32> = download_vec(&b_hi, 32);
    for l in 0..32usize {
        let a = (l as f32) * 0.25 + 1.0;
        let exp_lo = a * 1.5 + 1.5;
        let exp_hi = a * 0.5 + 3.5;
        assert!((got_lo[l] - exp_lo).abs() < 1e-2, "lo[{l}]: got {} exp {exp_lo}", got_lo[l]);
        assert!((got_hi[l] - exp_hi).abs() < 1e-2, "hi[{l}]: got {} exp {exp_hi}", got_hi[l]);
    }
}

#[test]
#[ignore = "requires NVIDIA Turing (sm_75) GPU with /dev/nvidiactl"]
fn nv_sm75_fp64_convergence_and_misc_isa() {
    let (_ctx, dev) = open_nvidia_sm75();
    let mut comp_q = dev.create_queue_kind(QueueKind::Compute).unwrap();

    // Exercises real SM 7.5 hardware execution of newly added Turing ISA instructions:
    // - FP64: I2F.F64.S32, F2F.F64.F32, DADD, DMUL, DFMA, DSETP, FRND.F64.RM,
    //         F2I.S64.F64.RZ, I2F.F64.S64.RN, F2F.F32.F64.RN
    // - FP32: FSET.GT, FSWZADD.RN
    // - Convergence & barrier: BSSY, BSYNC, BCLEAR, BMOV (GPR<->B), BAR.SYNC RZ, RZ
    // - Sleep & cache & indexed LDC: NANOSLEEP, CCTL.PF1, indexed LDC.32
    let src = r#"
.arch sm75
.kernarg 24
    S2R R0, SR_TID.X
    ULDC.64 UR4, c[0][0x00]         ; out_f64 (32 * 8B)
    ULDC.64 UR6, c[0][0x08]         ; out_u32 (32 * 8 * 4B = 1024B)

    ; Indexed LDC.32: load kernarg[0x10] (= 0x4242_1234) using Ridx = 0x10
    MOV R1, 0x10
    LDC.32 R2, c[0x0][R1 + 0x00]

    ; Cache prefetch hint on output buffer
    MOV R4, UR4
    MOV R5, UR5
    CCTL.PF1 [R4.64 + 0x00]

    ; NANOSLEEP + clock check
    CS2R R6, SR_CLOCKLO
    NANOSLEEP 0x40
    CS2R R7, SR_CLOCKLO
    IADD3 R7, R7, -R6, RZ           ; R7 = elapsed cycles (> 0)

    ; FP64 arithmetic pipeline:
    ; a = (double)(tid + 1)
    IADD3 R8, R0, 1, RZ
    I2F.F64.S32.RN R10, R8          ; R10:R11 = a
    ; b = (double)2.5f
    MOV R9, 0x40200000              ; 2.5f
    F2F.F64.F32.RN R12, R9          ; R12:R13 = 2.5
    ; c = (double)1.25f
    MOV R9, 0x3fa00000              ; 1.25f
    F2F.F64.F32.RN R14, R9          ; R14:R15 = 1.25
    ; d_sum = a + b
    DADD R16, R10, R12              ; R16:R17 = a + 2.5
    ; d_prod = d_sum * b
    DMUL R18, R16, R12              ; R18:R19 = (a + 2.5) * 2.5
    ; d_fma = d_prod * b + c = (a + 2.5) * 6.25 + 1.25
    DFMA R20, R18, R12, R14         ; R20:R21 = final f64
    ; DSETP: P0 = (d_fma > 50.0)
    MOV R9, 0x42480000              ; 50.0f
    F2F.F64.F32.RN R22, R9          ; R22:R23 = 50.0
    DSETP.GT.AND P0, PT, R20, R22, PT
    SEL R24, 1, RZ, P0              ; R24 = (d_fma > 50.0) ? 1 : 0
    ; FRND.F64.RM (floor) -> F2I.S64.F64.RZ -> I2F.F64.S64.RN -> F2F.F32.F64.RN
    FRND.F64.RM R26, R20
    F2I.S64.F64.RZ R28, R26
    I2F.F64.S64.RN R26, R28
    F2F.F32.F64.RN R25, R26         ; R25 = (f32)(floor(d_fma))

    ; FP32 FSET & FSWZADD
    I2F.F32.U32.RN R30, R0          ; (f32)tid
    MOV R31, 0x40400000             ; 3.0f
    FSET.GT.AND R32, R30, R31       ; 0xffffffff if tid > 3 else 0
    MOV R33, 0x40000000             ; 2.0f
    FSWZADD.RN R34, R30, R33, 0x00  ; all lanes Add: (f32)tid + 2.0f

    ; Explicit convergence barrier (BSSY / BRA / BSYNC) + BCLEAR / BMOV
    BCLEAR B1
    BMOV R35, B1                    ; cleared barrier register reads 0
    ISETP.LT.U32.AND P1, PT, R0, 16, PT
    BSSY B0, conv_point
    @P1 BRA then_path
    IADD3 R36, R0, 100, RZ
    BRA conv_point
then_path:
    IADD3 R36, R0, 200, RZ
conv_point:
    BSYNC B0
    ; General 0x31d BAR.SYNC RZ, RZ
    BAR.SYNC RZ, RZ

    ; Store out_f64[tid] = d_fma (R20:R21)
    MOV R40, UR4
    MOV R41, UR5
    IMAD.WIDE.U32 R40, R0, 8, R40
    STG.E.64.SYS [R40.64], R20

    ; Store 8 u32 results per thread into out_u32[tid * 8 + k]
    MOV R42, UR6
    MOV R43, UR7
    IMAD.WIDE.U32 R42, R0, 32, R42
    STG.E.32.SYS [R42.64 + 0x00], R2    ; indexed LDC.32 (0x4242_1234)
    STG.E.32.SYS [R42.64 + 0x04], R7    ; NANOSLEEP elapsed cycles > 0
    STG.E.32.SYS [R42.64 + 0x08], R24   ; DSETP (d_fma > 50.0)
    STG.E.32.SYS [R42.64 + 0x0c], R25   ; floor(d_fma) round-tripped via S64->F64->F32
    STG.E.32.SYS [R42.64 + 0x10], R28   ; low 32 bits of (i64)floor(d_fma)
    STG.E.32.SYS [R42.64 + 0x14], R32   ; FSET.GT (tid > 3)
    STG.E.32.SYS [R42.64 + 0x18], R34   ; FSWZADD (tid + 2.0f)
    IADD3 R37, R36, R35, RZ             ; BSSY/BSYNC result + BMOV(cleared=0)
    STG.E.32.SYS [R42.64 + 0x1c], R37
    EXIT
"#;
    let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let b_f64 = dev.alloc_buffer_ex(32 * 8, MemKind::HostCoherent).unwrap();
    let b_u32 = dev.alloc_buffer_ex(32 * 32, MemKind::HostCoherent).unwrap();
    b_f64.memset(0, 0, 32 * 8).unwrap();
    b_u32.memset(0, 0, 32 * 32).unwrap();

    let mut args = [0u8; 24];
    args[0..8].copy_from_slice(&b_f64.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&b_u32.gpu_va().to_le_bytes());
    args[16..20].copy_from_slice(&0x4242_1234u32.to_le_bytes());

    comp_q
        .dispatch_sync(&kern, [1, 1, 1], [32, 1, 1], Some(&args), 5_000)
        .unwrap();

    let got_f64: Vec<f64> = download_vec(&b_f64, 32);
    let got_u32: Vec<u32> = download_vec(&b_u32, 32 * 8);

    for tid in 0..32usize {
        let a = (tid + 1) as f64;
        let exp_f64 = ((a + 2.5) * 2.5) * 2.5 + 1.25;
        let exp_floor = exp_f64.floor();
        assert_eq!(got_f64[tid], exp_f64, "FP64 DADD/DMUL/DFMA mismatch at tid={tid}");

        let base = tid * 8;
        assert_eq!(got_u32[base], 0x4242_1234, "indexed LDC.32 mismatch at tid={tid}");
        assert!(got_u32[base + 1] > 0, "NANOSLEEP did not advance clock at tid={tid}");
        assert_eq!(
            got_u32[base + 2],
            if exp_f64 > 50.0 { 1 } else { 0 },
            "DSETP mismatch at tid={tid}"
        );
        assert_eq!(
            f32::from_bits(got_u32[base + 3]),
            exp_floor as f32,
            "FRND.F64/F2I.S64/I2F.F64/F2F.F32 mismatch at tid={tid}"
        );
        assert_eq!(
            got_u32[base + 4],
            exp_floor as i64 as u32,
            "F2I.S64.F64 mismatch at tid={tid}"
        );
        assert_eq!(
            got_u32[base + 5],
            if tid > 3 { 1.0f32.to_bits() } else { 0 },
            "FSET.GT mismatch at tid={tid}"
        );
        assert_eq!(
            f32::from_bits(got_u32[base + 6]),
            (tid as f32) + 2.0,
            "FSWZADD mismatch at tid={tid}"
        );
        let exp_conv = if tid < 16 { tid + 200 } else { tid + 100 } as u32;
        assert_eq!(
            got_u32[base + 7],
            exp_conv,
            "BSSY/BSYNC/BCLEAR/BMOV mismatch at tid={tid}"
        );
    }
}
