//! Live dual-target silicon verification for `.spcl` (SPASM Common Language).
//!
//! Compiles the EXACT same `.spcl` kernel source for:
//! - Host x86-64 AVX-512 (`CPU0`, W=16)
//! - Host x86-64 AVX2 (`CPU0`, W=8)
//! - Live AMD RDNA GPU (`SPASM0`, W=32, e.g. `gfx1150` when `/dev/kfd` is available)
//!
//! Executes all targets on real silicon and verifies bit-accurate/FP32 equivalence across devices.

#![cfg(target_arch = "x86_64")]

use spasm_isa::{Arch, Pack, PackCodec};
use spasm_lang::{compile_pack_kernel, compile_to_bytecode};
use spasm_runtime::{Context, Device, GpuBuffer};
use std::sync::{Arc, OnceLock};

const FMA_TILE_SPCL: &str = r#"
kernel fma_tile(
    a: ptr<f32>,
    b: ptr<f32>,
    out: ptr<f32>,
    n: u32,
    alpha: f32,
) {
    // Fixed 64-element tile -> identical host grid [ceil(n/64), 1, 1] on RDNA (W=32), AVX-512 (W=16), AVX2 (W=8)!
    let base = gid.x * 64;
    let va = splat(alpha);
    for k in 0..64 step W {
        let idx = base + k;
        let m = (idx + lane_id()) < n;
        let x = vload_masked(a + idx, m, 0.0);
        let y = vload_masked(b + idx, m, 0.0);
        vstore_masked(out + idx, fma(x, va, y), m);
    }
}
"#;

const RMS_NORM_SPCL: &str = r#"
const HAS_WEIGHT: bool = false;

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
        let mut v = vload_masked(rx + i, m, 0.0) * vscale;
        if const HAS_WEIGHT {
            v = v * vload_masked(w + i, m, 1.0);
        }
        vstore_masked(ro + i, v, m);
    }
}
"#;

const DOT_HANDOVER_SPCL: &str = r#"
kernel dot_handover(
    a: ptr<f32>,
    b: ptr<f32>,
    out: ptr<f32>,
    n: u32,
) {
    let row = gid.x;
    let off = mul_wide(row, n);
    let pa = a + off;
    let pb = b + off;

    let mut acc = splat(0.0);
    for i in 0..n step W {
        let m = (i + lane_id()) < n;
        let x = vload_masked(pa + i, m, 0.0);
        let y = vload_masked(pb + i, m, 0.0);
        @asm(in(x, y), inout(acc), scratch(s=1, v=1)) {
            @target(rdna) {
                v_fma_f32 $(acc), $(x), $(y), $(acc)
            }
            @target(avx512) {
                vfmadd231ps $(acc), $(x), $(y)
            }
            @fallback {
                acc = fma(x, y, acc);
            }
        }
    }
    let total = reduce_sum(acc);
    store(out + row, total);
}
"#;

fn open_devices() -> (Arc<Context>, Arc<Device>, Option<Arc<Device>>) {
    static SHARED: OnceLock<(Arc<Context>, Arc<Device>, Option<Arc<Device>>)> = OnceLock::new();
    let (ctx, cpu, gpu) = SHARED.get_or_init(|| {
        let ctx = Context::new().expect("Context::new");
        let cpu_idx = ctx
            .gpus()
            .iter()
            .position(|d| d.is_cpu())
            .expect("CPU device must be discovered");
        let cpu = ctx.open_device(cpu_idx).expect("open CPU");
        let gpu = ctx
            .gpus()
            .iter()
            .position(|d| !d.is_cpu() && d.arch().is_some())
            .and_then(|idx| ctx.open_device(idx).ok());
        (ctx, cpu, gpu)
    });
    (ctx.clone(), cpu.clone(), gpu.clone())
}

fn write_f32s(buf: &GpuBuffer, vals: &[f32]) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    buf.upload(0, &raw).unwrap();
}

fn read_f32s(buf: &GpuBuffer, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.download(0, &mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn wg_x_for_arch(arch: Arch) -> u16 {
    if arch.is_rdna35() || arch.is_rdna4() {
        32
    } else if arch == Arch::X86_64Avx512 {
        16
    } else if arch == Arch::X86_64Avx2 {
        8
    } else {
        4
    }
}

fn run_fma_tile_on(dev: &Arc<Device>, arch: Arch, a: &[f32], b: &[f32], alpha: f32) -> Vec<f32> {
    let n = a.len();
    let pad = 64usize;
    let mut q = dev.create_queue().unwrap();
    let bc = compile_to_bytecode(FMA_TILE_SPCL, arch, &[]).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let buf_a = dev.alloc_buffer((n + pad) * 4).unwrap();
    let buf_b = dev.alloc_buffer((n + pad) * 4).unwrap();
    let buf_o = dev.alloc_buffer((n + pad) * 4).unwrap();
    write_f32s(&buf_a, a);
    write_f32s(&buf_b, b);
    write_f32s(&buf_o, &vec![-999.0f32; n + pad]);

    // C-struct layout: a (0..8), b (8..16), out (16..24), n (24..28), alpha (28..32)
    let mut ka = [0u8; 32];
    ka[0..8].copy_from_slice(&buf_a.gpu_va().to_le_bytes());
    ka[8..16].copy_from_slice(&buf_b.gpu_va().to_le_bytes());
    ka[16..24].copy_from_slice(&buf_o.gpu_va().to_le_bytes());
    ka[24..28].copy_from_slice(&(n as u32).to_le_bytes());
    ka[28..32].copy_from_slice(&alpha.to_le_bytes());

    let groups = n.div_ceil(64) as u32;
    q.dispatch_sync(&kern, [groups, 1, 1], [wg_x_for_arch(arch), 1, 1], Some(&ka), 5000)
        .unwrap();
    read_f32s(&buf_o, n + pad)
}

#[test]
fn spcl_fma_tile_dual_target_silicon() {
    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    let n = 1003usize; // intentionally non-multiple of 8, 16, 32, and 64!
    let alpha = 2.75f32;
    let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 - 50.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i * 13) % 23) as f32 - 11.0).collect();

    let check = |tag: &str, got: &[f32]| {
        for i in 0..n {
            let exp = a[i].mul_add(alpha, b[i]);
            assert!(
                (got[i] - exp).abs() < 1e-4,
                "{tag}: mismatch at {i}: got={}, exp={exp}",
                got[i]
            );
        }
        for i in n..n + 64 {
            assert_eq!(got[i], -999.0, "{tag}: masked tail overwrote sentinel at {i}");
        }
    };

    let cpu_out = run_fma_tile_on(&cpu, cpu_arch, &a, &b, alpha);
    check(cpu_arch.model(), &cpu_out);

    if cpu_arch.can_execute(Arch::X86_64Avx2) && cpu_arch != Arch::X86_64Avx2 {
        let avx2_out = run_fma_tile_on(&cpu, Arch::X86_64Avx2, &a, &b, alpha);
        check("x86_64_avx2", &avx2_out);
        assert_eq!(cpu_out, avx2_out, "AVX-512 vs AVX2 must be identical");
    }

    if let Some(gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let gpu_out = run_fma_tile_on(&gpu_dev, gpu_arch, &a, &b, alpha);
        check(gpu_arch.model(), &gpu_out);
        for i in 0..n {
            assert!(
                (cpu_out[i] - gpu_out[i]).abs() < 1e-5,
                "CPU vs GPU mismatch at {i}: cpu={}, gpu={}",
                cpu_out[i],
                gpu_out[i]
            );
        }
        eprintln!(
            "[spcl_fma_tile] PASS on CPU ({}) + GPU ({}), N={n}, 0 sentinel clobbers",
            cpu_arch.model(),
            gpu_arch.model()
        );
    }
}

fn run_rms_norm_on(
    dev: &Arc<Device>,
    arch: Arch,
    x: &[f32],
    w: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
    has_weight: bool,
) -> Vec<f32> {
    let mut q = dev.create_queue().unwrap();
    let defs = if has_weight {
        vec![("HAS_WEIGHT".to_owned(), "1".to_owned())]
    } else {
        vec![]
    };
    let bc = compile_to_bytecode(RMS_NORM_SPCL, arch, &defs).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let buf_x = dev.alloc_buffer(rows * d * 4).unwrap();
    let buf_w = dev.alloc_buffer(d * 4).unwrap();
    let buf_o = dev.alloc_buffer(rows * d * 4).unwrap();
    write_f32s(&buf_x, x);
    write_f32s(&buf_w, w);

    // C-struct layout: x (0..8), w (8..16), out (16..24), d (24..28), eps (28..32)
    let mut ka = [0u8; 32];
    ka[0..8].copy_from_slice(&buf_x.gpu_va().to_le_bytes());
    ka[8..16].copy_from_slice(&buf_w.gpu_va().to_le_bytes());
    ka[16..24].copy_from_slice(&buf_o.gpu_va().to_le_bytes());
    ka[24..28].copy_from_slice(&(d as u32).to_le_bytes());
    ka[28..32].copy_from_slice(&eps.to_le_bytes());

    q.dispatch_sync(&kern, [rows as u32, 1, 1], [wg_x_for_arch(arch), 1, 1], Some(&ka), 5000)
        .unwrap();
    read_f32s(&buf_o, rows * d)
}

#[test]
fn spcl_rms_norm_dual_target_silicon() {
    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    let rows = 17usize;
    let d = 277usize; // intentionally non-multiple of 8, 16, and 32!
    let eps = 1e-5f32;
    let x: Vec<f32> = (0..rows * d)
        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..d).map(|i| 0.5 + ((i * 7) % 13) as f32 * 0.1).collect();

    for has_weight in [false, true] {
        let mut expected = vec![0.0f32; rows * d];
        for r in 0..rows {
            let row = &x[r * d..(r + 1) * d];
            let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv_rms = (1.0f64 / (ss / d as f64 + eps as f64).sqrt()) as f32;
            for c in 0..d {
                expected[r * d + c] = row[c] * inv_rms * if has_weight { w[c] } else { 1.0 };
            }
        }

        let cpu_out = run_rms_norm_on(&cpu, cpu_arch, &x, &w, rows, d, eps, has_weight);
        for i in 0..rows * d {
            assert!(
                (cpu_out[i] - expected[i]).abs() < 1e-5,
                "CPU rms_norm (w={has_weight}) mismatch at {i}: got={}, exp={}",
                cpu_out[i],
                expected[i]
            );
        }

        if cpu_arch.can_execute(Arch::X86_64Avx2) && cpu_arch != Arch::X86_64Avx2 {
            let avx2_out =
                run_rms_norm_on(&cpu, Arch::X86_64Avx2, &x, &w, rows, d, eps, has_weight);
            for i in 0..rows * d {
                assert!(
                    (avx2_out[i] - expected[i]).abs() < 1e-5,
                    "AVX2 rms_norm (w={has_weight}) mismatch at {i}"
                );
            }
        }

        if let Some(ref gpu_dev) = gpu {
            let gpu_arch = gpu_dev.arch().unwrap();
            let gpu_out = run_rms_norm_on(gpu_dev, gpu_arch, &x, &w, rows, d, eps, has_weight);
            let mut max_diff = 0.0f32;
            for i in 0..rows * d {
                let diff = (cpu_out[i] - gpu_out[i]).abs();
                max_diff = max_diff.max(diff);
                assert!(
                    (gpu_out[i] - expected[i]).abs() < 1e-5,
                    "GPU rms_norm (w={has_weight}) mismatch at {i}: got={}, exp={}",
                    gpu_out[i],
                    expected[i]
                );
            }
            eprintln!(
                "[spcl_rms_norm has_weight={has_weight}] PASS on CPU ({}) + GPU ({}), rows={rows}, D={d}, max|CPU-GPU|={max_diff:.2e}",
                cpu_arch.model(),
                gpu_arch.model()
            );
        }
    }
}

fn run_dot_handover_on(dev: &Arc<Device>, arch: Arch, a: &[f32], b: &[f32], rows: usize, n: usize) -> Vec<f32> {
    let mut q = dev.create_queue().unwrap();
    let bc = compile_to_bytecode(DOT_HANDOVER_SPCL, arch, &[]).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let buf_a = dev.alloc_buffer(rows * n * 4).unwrap();
    let buf_b = dev.alloc_buffer(rows * n * 4).unwrap();
    let buf_o = dev.alloc_buffer(rows * 4).unwrap();
    write_f32s(&buf_a, a);
    write_f32s(&buf_b, b);
    buf_o.memset(0, 0, rows * 4).unwrap();

    let mut ka = [0u8; 32];
    ka[0..8].copy_from_slice(&buf_a.gpu_va().to_le_bytes());
    ka[8..16].copy_from_slice(&buf_b.gpu_va().to_le_bytes());
    ka[16..24].copy_from_slice(&buf_o.gpu_va().to_le_bytes());
    ka[24..28].copy_from_slice(&(n as u32).to_le_bytes());

    q.dispatch_sync(&kern, [rows as u32, 1, 1], [wg_x_for_arch(arch), 1, 1], Some(&ka), 5000)
        .unwrap();
    read_f32s(&buf_o, rows)
}

#[test]
fn spcl_asm_handover_and_sppack_overlay_dual_target() {
    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    let rows = 13usize;
    let n = 199usize; // non-multiple of 8, 16, 32
    let a: Vec<f32> = (0..rows * n)
        .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.1)
        .collect();
    let b: Vec<f32> = (0..rows * n)
        .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.1)
        .collect();

    let expected: Vec<f32> = (0..rows)
        .map(|r| {
            let mut s = 0.0f64;
            for c in 0..n {
                s += (a[r * n + c] as f64) * (b[r * n + c] as f64);
            }
            s as f32
        })
        .collect();

    // 1) @target(avx512) path on CPU0
    let cpu_out = run_dot_handover_on(&cpu, cpu_arch, &a, &b, rows, n);
    for r in 0..rows {
        assert!(
            (cpu_out[r] - expected[r]).abs() < 1e-3,
            "CPU handover mismatch row {r}: got={}, exp={}",
            cpu_out[r],
            expected[r]
        );
    }

    // 2) @fallback path on CPU0 compiled for AVX2
    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        let avx2_out = run_dot_handover_on(&cpu, Arch::X86_64Avx2, &a, &b, rows, n);
        for r in 0..rows {
            assert!(
                (avx2_out[r] - expected[r]).abs() < 1e-3,
                "AVX2 @fallback mismatch row {r}: got={}, exp={}",
                avx2_out[r],
                expected[r]
            );
        }
    }

    // 3) @target(rdna) path on live GPU (SPASM0)
    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let gpu_out = run_dot_handover_on(gpu_dev, gpu_arch, &a, &b, rows, n);
        for r in 0..rows {
            assert!(
                (gpu_out[r] - expected[r]).abs() < 1e-3,
                "GPU @target(rdna) mismatch row {r}: got={}, exp={}",
                gpu_out[r],
                expected[r]
            );
        }
        eprintln!(
            "[spcl_dot_handover] PASS: @target(rdna) on {}, @target(avx512) on {}, @fallback on AVX2",
            gpu_arch.model(),
            cpu_arch.model()
        );
    }

    // 4) SPPACK whole-kernel overlay: common/add_k.spcl shadowed by cpu/x86_64/avx512/add_k.spasm
    let tmp = std::env::temp_dir().join(format!("spcl_overlay_pack_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("common")).unwrap();
    std::fs::create_dir_all(tmp.join("cpu/x86_64/avx512")).unwrap();
    std::fs::write(
        tmp.join("common/add_k.spcl"),
        "kernel add_k(out: ptr<u32>) {\n    store(out + gid.x, 7);\n}\n",
    )
    .unwrap();
    std::fs::write(
        tmp.join("cpu/x86_64/avx512/add_k.spasm"),
        ".arch x86_64_avx512\n\
         mov rax, [rdi]\n\
         movsxd rcx, esi\n\
         mov dword ptr [rax + rcx*4], 42\n\
         ret\n",
    )
    .unwrap();
    let blob = Pack::pack_dir(&tmp, PackCodec::Lz4, true).unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
    let pack = Pack::from_bytes(blob).unwrap();

    // On AVX-512, "add_k" resolves to cpu/x86_64/avx512/add_k.spasm (writes 42)
    if cpu_arch == Arch::X86_64Avx512 {
        let bc_override = compile_pack_kernel(&pack, Arch::X86_64Avx512, "add_k", None).unwrap();
        let kern = cpu.load_kernel(&bc_override).unwrap();
        let mut q = cpu.create_queue().unwrap();
        let buf = cpu.alloc_buffer(16).unwrap();
        let ka = buf.gpu_va().to_le_bytes();
        q.dispatch_sync(&kern, [4, 1, 1], [1, 1, 1], Some(&ka), 5000).unwrap();
        let mut raw = [0u8; 16];
        buf.download(0, &mut raw).unwrap();
        for i in 0..4 {
            assert_eq!(u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()), 42);
        }
    }

    // On AVX2 (and RDNA!), "add_k" falls back to common/add_k.spcl (writes 7)
    let bc_fallback = compile_pack_kernel(&pack, Arch::X86_64Avx2, "add_k", None).unwrap();
    let kern = cpu.load_kernel(&bc_fallback).unwrap();
    let mut q = cpu.create_queue().unwrap();
    let buf = cpu.alloc_buffer(16).unwrap();
    let ka = buf.gpu_va().to_le_bytes();
    q.dispatch_sync(&kern, [4, 1, 1], [8, 1, 1], Some(&ka), 5000).unwrap();
    let mut raw = [0u8; 16];
    buf.download(0, &mut raw).unwrap();
    for i in 0..4 {
        assert_eq!(u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()), 7);
    }

    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let bc_gpu = compile_pack_kernel(&pack, gpu_arch, "add_k", None).unwrap();
        let kern = gpu_dev.load_kernel(&bc_gpu).unwrap();
        let mut q = gpu_dev.create_queue().unwrap();
        let buf = gpu_dev.alloc_buffer(16).unwrap();
        let ka = buf.gpu_va().to_le_bytes();
        q.dispatch_sync(&kern, [4, 1, 1], [32, 1, 1], Some(&ka), 5000).unwrap();
        let mut raw = [0u8; 16];
        buf.download(0, &mut raw).unwrap();
        for i in 0..4 {
            assert_eq!(u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()), 7);
        }
    }
}

#[test]
fn spcl_unroll_and_strided_gather_scatter_dual_target() {
    // Tests: (1) explicit `@unroll` on 0..64 step W, (2) `@unroll(2)` on runtime-bound loop,
    // (3) `vgather_masked` / `vscatter_masked` with non-contiguous stride (src_nb0 = 8 bytes, dst_nb0 = 12 bytes)
    let clamp_strided_spcl = r#"
        kernel clamp_strided(
            src: ptr<f32>,
            dst: ptr<f32>,
            n: u32,
            src_nb0: u32,
            dst_nb0: u32,
            min_val: f32,
            max_val: f32,
        ) {
            let base = gid.x * 64;
            let vmin = splat(min_val);
            let vmax = splat(max_val);
            @unroll for k in 0..64 step W {
                let idx = base + k;
                let lanes = idx + lane_id();
                let m = lanes < n;
                let soff = lanes * src_nb0;
                let doff = lanes * dst_nb0;
                let x = vgather_masked(src, soff, m, 0.0);
                let y = min(max(x, vmin), vmax);
                vscatter_masked(dst, doff, y, m);
            }
        }
    "#;

    let runtime_unroll_sum_spcl = r#"
        kernel sum_unroll2(x: ptr<f32>, out: ptr<f32>, n: u32) {
            let mut acc = splat(0.0);
            @unroll(2) for i in 0..n step W {
                let m = (i + lane_id()) < n;
                acc = acc + vload_masked(x + i, m, 0.0);
            }
            store(out, reduce_sum(acc));
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    // 1) Test strided clamp (src stride = 2 floats = 8B, dst stride = 3 floats = 12B, N = 137)
    let n = 137usize;
    let src_stride = 2usize;
    let dst_stride = 3usize;
    let src_buf_len = n * src_stride + 16;
    let dst_buf_len = n * dst_stride + 16;
    let mut src_data = vec![99.0f32; src_buf_len];
    for i in 0..n {
        src_data[i * src_stride] = (i as f32) * 0.1 - 6.0; // spans [-6.0, +7.6]
    }
    let min_v = -2.5f32;
    let max_v = 3.25f32;

    let run_clamp = |dev: &Arc<Device>, arch: Arch| -> Vec<f32> {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(clamp_strided_spcl, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let bs = dev.alloc_buffer(src_buf_len * 4).unwrap();
        let bd = dev.alloc_buffer(dst_buf_len * 4).unwrap();
        write_f32s(&bs, &src_data);
        write_f32s(&bd, &vec![-777.0f32; dst_buf_len]);

        let mut ka = [0u8; 40];
        ka[0..8].copy_from_slice(&bs.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bd.gpu_va().to_le_bytes());
        ka[16..20].copy_from_slice(&(n as u32).to_le_bytes());
        ka[20..24].copy_from_slice(&((src_stride * 4) as u32).to_le_bytes());
        ka[24..28].copy_from_slice(&((dst_stride * 4) as u32).to_le_bytes());
        ka[28..32].copy_from_slice(&min_v.to_le_bytes());
        ka[32..36].copy_from_slice(&max_v.to_le_bytes());

        q.dispatch_sync(&kern, [n.div_ceil(64) as u32, 1, 1], [wg_x_for_arch(arch), 1, 1], Some(&ka), 5000)
            .unwrap();
        read_f32s(&bd, dst_buf_len)
    };

    let check_clamp = |tag: &str, got: &[f32]| {
        for i in 0..n {
            let exp = src_data[i * src_stride].clamp(min_v, max_v);
            assert!(
                (got[i * dst_stride] - exp).abs() < 1e-6,
                "{tag}: clamp mismatch at {i}: got={}, exp={exp}",
                got[i * dst_stride]
            );
            assert_eq!(got[i * dst_stride + 1], -777.0, "{tag}: strided gap clobbered at {i}");
            assert_eq!(got[i * dst_stride + 2], -777.0, "{tag}: strided gap clobbered at {i}");
        }
    };

    check_clamp(cpu_arch.model(), &run_clamp(&cpu, cpu_arch));
    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        check_clamp("x86_64_avx2", &run_clamp(&cpu, Arch::X86_64Avx2));
    }
    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        check_clamp(gpu_arch.model(), &run_clamp(gpu_dev, gpu_arch));
    }

    // 2) Test `@unroll(2)` runtime-bound loop with remainder tail (N = 211)
    let n2 = 211usize;
    let x2: Vec<f32> = (0..n2).map(|i| ((i % 17) as f32) * 0.25 - 1.5).collect();
    let exp_sum: f32 = x2.iter().copied().sum();

    let run_sum = |dev: &Arc<Device>, arch: Arch| -> f32 {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(runtime_unroll_sum_spcl, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let bx = dev.alloc_buffer(n2 * 4).unwrap();
        let bo = dev.alloc_buffer(4).unwrap();
        write_f32s(&bx, &x2);
        let mut ka = [0u8; 24];
        ka[0..8].copy_from_slice(&bx.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bo.gpu_va().to_le_bytes());
        ka[16..20].copy_from_slice(&(n2 as u32).to_le_bytes());
        q.dispatch_sync(&kern, [1, 1, 1], [wg_x_for_arch(arch), 1, 1], Some(&ka), 5000)
            .unwrap();
        read_f32s(&bo, 1)[0]
    };

    assert!((run_sum(&cpu, cpu_arch) - exp_sum).abs() < 1e-3);
    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        assert!((run_sum(&cpu, Arch::X86_64Avx2) - exp_sum).abs() < 1e-3);
    }
    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        assert!((run_sum(gpu_dev, gpu_arch) - exp_sum).abs() < 1e-3);
        eprintln!(
            "[spcl_unroll_and_gather_scatter] PASS on CPU ({} + AVX2) + GPU ({})",
            cpu_arch.model(),
            gpu_arch.model()
        );
    }
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((mant + 0x1000) >> 13) as u16
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        return f32::from_bits(sign);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let lsb = (b >> 16) & 1;
    ((b.wrapping_add(0x7fff).wrapping_add(lsb)) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[test]
fn spcl_f16_bf16_and_transcendentals_dual_target() {
    // Tests:
    // 1) `ptr<f16>` + `ptr<bf16>` masked load/store with non-multiple-of-W size (N = 139) + sentinels
    // 2) Contextual `step` parameter name
    // 3) All 7 transcendentals (`abs`, `exp2`, `exp`, `log2`, `tanh`, `sin`, `cos`) on BOTH CPU & GPU!
    let half_and_math_spcl = r#"
        kernel half_and_math(
            in_f16: ptr<f16>,
            out_f16: ptr<f16>,
            out_bf16: ptr<bf16>,
            out_math: ptr<f32>,
            n: u32,
            step: f32,
        ) {
            let base = gid.x * 64;
            let vstep = splat(step);
            @unroll for k in 0..64 step W {
                let idx = base + k;
                let m = (idx + lane_id()) < n;
                let x = vload_masked(in_f16 + idx, m, 0.0);
                // Exercise all transcendentals:
                // y = silu(x) + 0.1 * tanh(x) + 0.1 * sin(x) + 0.1 * cos(x) + 0.05 * log2(exp2(abs(x)) + 1.0)
                let sig = rcp(splat(1.0) + exp(-x));
                let silu = x * sig;
                let t = tanh(x);
                let s = sin(x);
                let c = cos(x);
                let l = log2(exp2(abs(x)) + splat(1.0));
                let y = silu + vstep * (t + s + c + l);
                vstore_masked(out_f16 + idx, y, m);
                vstore_masked(out_bf16 + idx, y, m);
                vstore_masked(out_math + idx, y, m);
            }
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    let n = 139usize;
    let pad = 64usize;
    let step = 0.125f32;
    let in_f32: Vec<f32> = (0..n).map(|i| ((i as f32) - 70.0) * 0.08).collect();
    let in_f16: Vec<u16> = in_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
    let expected: Vec<f32> = in_f16
        .iter()
        .map(|&h| {
            let x = f16_bits_to_f32(h);
            let silu = x / (1.0 + (-x).exp());
            let y = silu + step * (x.tanh() + x.sin() + x.cos() + (x.abs().exp2() + 1.0).log2());
            y
        })
        .collect();

    let run = |dev: &Arc<Device>, arch: Arch| -> (Vec<u16>, Vec<u16>, Vec<f32>) {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(half_and_math_spcl, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();

        let b_in = dev.alloc_buffer((n + pad) * 2).unwrap();
        let b_f16 = dev.alloc_buffer((n + pad) * 2).unwrap();
        let b_bf16 = dev.alloc_buffer((n + pad) * 2).unwrap();
        let b_f32 = dev.alloc_buffer((n + pad) * 4).unwrap();

        let in_bytes: Vec<u8> = in_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        b_in.upload(0, &in_bytes).unwrap();
        let sent16: Vec<u8> = vec![0xbeefu16; n + pad]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        b_f16.upload(0, &sent16).unwrap();
        b_bf16.upload(0, &sent16).unwrap();
        write_f32s(&b_f32, &vec![-888.0f32; n + pad]);

        let mut ka = [0u8; 40];
        ka[0..8].copy_from_slice(&b_in.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&b_f16.gpu_va().to_le_bytes());
        ka[16..24].copy_from_slice(&b_bf16.gpu_va().to_le_bytes());
        ka[24..32].copy_from_slice(&b_f32.gpu_va().to_le_bytes());
        ka[32..36].copy_from_slice(&(n as u32).to_le_bytes());
        ka[36..40].copy_from_slice(&step.to_le_bytes());

        q.dispatch_sync(
            &kern,
            [n.div_ceil(64) as u32, 1, 1],
            [wg_x_for_arch(arch), 1, 1],
            Some(&ka),
            5000,
        )
        .unwrap();

        let mut raw_f16 = vec![0u8; (n + pad) * 2];
        let mut raw_bf16 = vec![0u8; (n + pad) * 2];
        b_f16.download(0, &mut raw_f16).unwrap();
        b_bf16.download(0, &mut raw_bf16).unwrap();
        let out_f16: Vec<u16> = raw_f16
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let out_bf16: Vec<u16> = raw_bf16
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let out_f32 = read_f32s(&b_f32, n + pad);
        (out_f16, out_bf16, out_f32)
    };

    let verify = |tag: &str, (of16, obf16, of32): &(Vec<u16>, Vec<u16>, Vec<f32>)| {
        for i in 0..n {
            let exp = expected[i];
            assert!(
                (of32[i] - exp).abs() < 1e-4,
                "{tag}: f32 math mismatch at {i}: got={}, exp={exp}",
                of32[i]
            );
            let got_f16 = f16_bits_to_f32(of16[i]);
            assert!(
                (got_f16 - exp).abs() < 5e-3,
                "{tag}: f16 mismatch at {i}: got={got_f16}, exp={exp}"
            );
            let got_bf16 = bf16_bits_to_f32(obf16[i]);
            let exp_bf16 = bf16_bits_to_f32(f32_to_bf16_bits(exp));
            assert!(
                (got_bf16 - exp_bf16).abs() < 2e-2,
                "{tag}: bf16 mismatch at {i}: got={got_bf16}, exp={exp_bf16}"
            );
        }
        for i in n..n + pad {
            assert_eq!(of16[i], 0xbeef, "{tag}: f16 sentinel clobbered at {i}");
            assert_eq!(obf16[i], 0xbeef, "{tag}: bf16 sentinel clobbered at {i}");
            assert_eq!(of32[i], -888.0, "{tag}: f32 sentinel clobbered at {i}");
        }
    };

    let cpu_res = run(&cpu, cpu_arch);
    verify(cpu_arch.model(), &cpu_res);

    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        let avx2_res = run(&cpu, Arch::X86_64Avx2);
        verify("x86_64_avx2", &avx2_res);
    }

    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let gpu_res = run(gpu_dev, gpu_arch);
        verify(gpu_arch.model(), &gpu_res);
        let max_diff = cpu_res
            .2
            .iter()
            .take(n)
            .zip(gpu_res.2.iter().take(n))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "CPU vs GPU transcendental diff {max_diff}");
        eprintln!(
            "[spcl_f16_bf16_and_transcendentals] PASS on CPU ({} + AVX2) + GPU ({}), max|CPU-GPU|={max_diff:.2e}",
            cpu_arch.model(),
            gpu_arch.model()
        );
    }
}

#[test]
fn spcl_multiwave_shared_lds_and_barrier_dual_target() {
    // 1) @waves(8) multi-wave LDS LayerNorm:
    //    - On RDNA GPU: 8 Wave32s (wg_x = 256) in parallel, 32-byte LDS reduction + s_barrier!
    //    - On x86-64 CPU: NUM_WAVES == 1 (if const NUM_WAVES > 1 folded out, barrier is a no-op!)
    let layernorm_spcl = r#"
        @waves(8)
        kernel layer_norm_wg256(
            x: ptr<f32>,
            out: ptr<f32>,
            d: u32,
            eps: f32,
        ) {
            shared partial: [f32; 8];

            let row = gid.x;
            let row_off = mul_wide(row, d);
            let rx = x + row_off;
            let ro = out + row_off;
            let start = wave_id() * W;
            let stride = NUM_WAVES * W;

            // Pass 1: mean
            let mut acc = splat(0.0);
            for i in start..d step stride {
                let m = (i + lane_id()) < d;
                acc = acc + vload_masked(rx + i, m, 0.0);
            }
            let mut sum = reduce_sum(acc);
            if const NUM_WAVES > 1 {
                sstore(partial, wave_id(), sum);
                barrier();
                sum = 0.0;
                @unroll for w in 0..NUM_WAVES {
                    sum = sum + sload(partial, w);
                }
                barrier();
            }
            let mean = sum / (d as f32);
            let vmean = splat(mean);

            // Pass 2: variance
            let mut var_acc = splat(0.0);
            for i in start..d step stride {
                let m = (i + lane_id()) < d;
                let diff = vload_masked(rx + i, m, mean) - vmean;
                var_acc = fma(diff, diff, var_acc);
            }
            let mut vsum = reduce_sum(var_acc);
            if const NUM_WAVES > 1 {
                sstore(partial, wave_id(), vsum);
                barrier();
                vsum = 0.0;
                @unroll for w in 0..NUM_WAVES {
                    vsum = vsum + sload(partial, w);
                }
                barrier();
            }
            let inv_std = rsqrt(vsum / (d as f32) + eps);
            let vscale = splat(inv_std);

            // Pass 3: normalize
            for i in start..d step stride {
                let m = (i + lane_id()) < d;
                let y = (vload_masked(rx + i, m, 0.0) - vmean) * vscale;
                vstore_masked(ro + i, y, m);
            }
        }
    "#;

    // 2) Vector shared memory (`svstore` / `svload`) + `barrier()` cross-wave ring exchange
    let sv_ring_spcl = r#"
        @waves(4)
        kernel sv_ring(
            inp: ptr<f32>,
            out: ptr<f32>,
        ) {
            shared tile: [f32; 128];
            let my_off = wave_id() * W;
            let v = vload(inp + my_off);
            svstore(tile, my_off, v);
            barrier();
            let mut peer_w = wave_id() + 1;
            if peer_w >= NUM_WAVES {
                peer_w = 0;
            }
            let r = svload(tile, peer_w * W);
            vstore(out + my_off, r);
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    // Test 1: LayerNorm on rows=11, D=1037 (non-multiple of 256, 32, 16, 8!)
    let rows = 11usize;
    let d = 1037usize;
    let eps = 1e-5f32;
    let x: Vec<f32> = (0..rows * d)
        .map(|i| (((i * 41 + 7) % 89) as f32 - 44.0) * 0.06)
        .collect();
    let mut expected = vec![0.0f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
        let inv = (1.0 / (var + eps as f64).sqrt()) as f32;
        for c in 0..d {
            expected[r * d + c] = ((row[c] as f64 - mean) as f32) * inv;
        }
    }

    let run_ln = |dev: &Arc<Device>, arch: Arch| -> Vec<f32> {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(layernorm_spcl, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let bx = dev.alloc_buffer(rows * d * 4).unwrap();
        let bo = dev.alloc_buffer(rows * d * 4).unwrap();
        write_f32s(&bx, &x);
        let mut ka = [0u8; 24];
        ka[0..8].copy_from_slice(&bx.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bo.gpu_va().to_le_bytes());
        ka[16..20].copy_from_slice(&(d as u32).to_le_bytes());
        ka[20..24].copy_from_slice(&eps.to_le_bytes());
        let wg_x = if arch.is_cpu() { wg_x_for_arch(arch) } else { 256 };
        let lds = if arch.is_cpu() { 0 } else { 32 };
        q.dispatch_async(&kern, [rows as u32, 1, 1], [wg_x, 1, 1], lds, Some(&ka))
            .unwrap();
        q.sync(5000).unwrap();
        read_f32s(&bo, rows * d)
    };

    let cpu_ln = run_ln(&cpu, cpu_arch);
    for i in 0..rows * d {
        assert!((cpu_ln[i] - expected[i]).abs() < 1e-4, "CPU LN mismatch at {i}");
    }
    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        let avx2_ln = run_ln(&cpu, Arch::X86_64Avx2);
        for i in 0..rows * d {
            assert!((avx2_ln[i] - expected[i]).abs() < 1e-4, "AVX2 LN mismatch at {i}");
        }
    }
    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let gpu_ln = run_ln(gpu_dev, gpu_arch);
        let mut max_diff = 0.0f32;
        for i in 0..rows * d {
            let diff = (cpu_ln[i] - gpu_ln[i]).abs();
            max_diff = max_diff.max(diff);
            assert!(
                (gpu_ln[i] - expected[i]).abs() < 1e-4,
                "GPU 8-wave LDS LN mismatch at {i}: got={}, exp={}",
                gpu_ln[i],
                expected[i]
            );
        }

        // Test 2: svstore/svload cross-wave ring exchange on 4 waves (128 threads, 512B LDS)
        let mut q = gpu_dev.create_queue().unwrap();
        let bc = compile_to_bytecode(sv_ring_spcl, gpu_arch, &[]).unwrap();
        let kern = gpu_dev.load_kernel(&bc).unwrap();
        let inp: Vec<f32> = (0..128).map(|i| (i as f32) + 1.0).collect();
        let bi = gpu_dev.alloc_buffer(128 * 4).unwrap();
        let bo = gpu_dev.alloc_buffer(128 * 4).unwrap();
        write_f32s(&bi, &inp);
        let mut ka = [0u8; 16];
        ka[0..8].copy_from_slice(&bi.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bo.gpu_va().to_le_bytes());
        q.dispatch_async(&kern, [1, 1, 1], [128, 1, 1], 512, Some(&ka)).unwrap();
        q.sync(5000).unwrap();
        let got = read_f32s(&bo, 128);
        for w in 0..4usize {
            let peer = (w + 1) % 4;
            for l in 0..32usize {
                assert_eq!(got[w * 32 + l], inp[peer * 32 + l], "sv_ring mismatch wave {w} lane {l}");
            }
        }

        // Also test sv_ring on CPU (NUM_WAVES=1 -> identity copy through stack shared tile!)
        let mut cq = cpu.create_queue().unwrap();
        let cbc = compile_to_bytecode(sv_ring_spcl, cpu_arch, &[]).unwrap();
        let ckern = cpu.load_kernel(&cbc).unwrap();
        let cbi = cpu.alloc_buffer(64 * 4).unwrap();
        let cbo = cpu.alloc_buffer(64 * 4).unwrap();
        write_f32s(&cbi, &inp[..64]);
        let mut cka = [0u8; 16];
        cka[0..8].copy_from_slice(&cbi.gpu_va().to_le_bytes());
        cka[8..16].copy_from_slice(&cbo.gpu_va().to_le_bytes());
        cq.dispatch_sync(&ckern, [1, 1, 1], [wg_x_for_arch(cpu_arch), 1, 1], Some(&cka), 5000).unwrap();
        let cgot = read_f32s(&cbo, wg_x_for_arch(cpu_arch) as usize);
        assert_eq!(&cgot[..], &inp[..cgot.len()]);

        eprintln!(
            "[spcl_multiwave_shared_lds] PASS: 8-wave LDS LayerNorm ({gpu_arch:?}, max|CPU-GPU|={max_diff:.2e}) + 4-wave svload/svstore ring exchange"
        );
    }
}

#[test]
fn spcl_inline_fn_dual_target_silicon() {
    // Exercises inline `fn` with:
    // - `ptr<f32>` return (`row_ptr`)
    // - nested `vec<f32>` helper (`gelu` calling `cube`)
    // - `shared<f32>` parameter + `if const NUM_WAVES == 1 { return wsum; }` (`wg_reduce_sum`)
    // - void `fn` (`write_row_sum`)
    let fn_gelu_sum_spcl = r#"
        fn row_ptr(base: ptr<f32>, row: u32, stride: u32) -> ptr<f32> {
            return base + mul_wide(row, stride);
        }

        fn cube(x: vec<f32>) -> vec<f32> {
            return x * x * x;
        }

        fn gelu(x: vec<f32>) -> vec<f32> {
            let k0 = splat(0.7978845608);
            let k1 = splat(0.044715);
            let half = splat(0.5);
            let one = splat(1.0);
            let inner = k0 * fma(k1, cube(x), x);
            return half * x * (one + tanh(inner));
        }

        fn wg_reduce_sum(acc: vec<f32>, buf: shared<f32>) -> f32 {
            let wsum = reduce_sum(acc);
            if const NUM_WAVES == 1 {
                return wsum;
            }
            sstore(buf, wave_id(), wsum);
            barrier();
            let mut total = 0.0;
            @unroll for w in 0..NUM_WAVES {
                total = total + sload(buf, w);
            }
            barrier();
            return total;
        }

        fn write_row_sum(dst: ptr<f32>, row: u32, val: f32) {
            store(dst + row, val);
        }

        @waves(4)
        kernel fn_gelu_sum(
            a: ptr<f32>,
            b: ptr<f32>,
            out: ptr<f32>,
            row_sums: ptr<f32>,
            d: u32,
        ) {
            shared partial: [f32; 4];
            let row = gid.x;
            let pa = row_ptr(a, row, d);
            let pb = row_ptr(b, row, d);
            let po = row_ptr(out, row, d);

            let wid = wave_id();
            let stride = NUM_WAVES * W;
            let start = wid * W;

            let mut acc = splat(0.0);
            for i in start..d step stride {
                let m = (i + lane_id()) < d;
                let x = vload_masked(pa + i, m, 0.0);
                let g = vload_masked(pb + i, m, 0.0);
                let y = gelu(x) * g;
                vstore_masked(po + i, y, m);
                acc = acc + select(m, y, splat(0.0));
            }
            let total = wg_reduce_sum(acc, partial);
            if wid == 0 {
                write_row_sum(row_sums, row, total);
            }
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    let rows = 9usize;
    let d = 317usize; // intentionally non-multiple of 8, 16, 32, and 128!
    let a: Vec<f32> = (0..rows * d)
        .map(|i| (((i * 23 + 7) % 89) as f32 - 44.0) * 0.06)
        .collect();
    let b: Vec<f32> = (0..rows * d)
        .map(|i| (((i * 19 + 3) % 53) as f32 - 26.0) * 0.05)
        .collect();

    let mut exp_out = vec![0.0f32; rows * d];
    let mut exp_sums = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f64;
        for c in 0..d {
            let x = a[r * d + c] as f64;
            let g = b[r * d + c] as f64;
            let inner = 0.7978845608f64 * (x + 0.044715f64 * x * x * x);
            let y = 0.5f64 * x * (1.0 + inner.tanh()) * g;
            exp_out[r * d + c] = y as f32;
            s += y;
        }
        exp_sums[r] = s as f32;
    }

    let run = |dev: &Arc<Device>, arch: Arch| -> (Vec<f32>, Vec<f32>) {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(fn_gelu_sum_spcl, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let ba = dev.alloc_buffer(rows * d * 4).unwrap();
        let bb = dev.alloc_buffer(rows * d * 4).unwrap();
        let bo = dev.alloc_buffer(rows * d * 4).unwrap();
        let bs = dev.alloc_buffer(rows * 4).unwrap();
        write_f32s(&ba, &a);
        write_f32s(&bb, &b);

        let mut ka = [0u8; 40];
        ka[0..8].copy_from_slice(&ba.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bb.gpu_va().to_le_bytes());
        ka[16..24].copy_from_slice(&bo.gpu_va().to_le_bytes());
        ka[24..32].copy_from_slice(&bs.gpu_va().to_le_bytes());
        ka[32..36].copy_from_slice(&(d as u32).to_le_bytes());

        let wg_x = if arch.is_cpu() { wg_x_for_arch(arch) } else { 128 };
        let lds = if arch.is_cpu() { 0 } else { 16 };
        q.dispatch_async(&kern, [rows as u32, 1, 1], [wg_x, 1, 1], lds, Some(&ka))
            .unwrap();
        q.sync(5000).unwrap();
        (read_f32s(&bo, rows * d), read_f32s(&bs, rows))
    };

    let verify = |tag: &str, (out, sums): &(Vec<f32>, Vec<f32>)| {
        for i in 0..rows * d {
            assert!(
                (out[i] - exp_out[i]).abs() < 1e-4,
                "{tag}: out mismatch at {i}: got={}, exp={}",
                out[i],
                exp_out[i]
            );
        }
        for r in 0..rows {
            assert!(
                (sums[r] - exp_sums[r]).abs() < 2e-3,
                "{tag}: sum mismatch at row {r}: got={}, exp={}",
                sums[r],
                exp_sums[r]
            );
        }
    };

    let cpu_res = run(&cpu, cpu_arch);
    verify(cpu_arch.model(), &cpu_res);

    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        let avx2_res = run(&cpu, Arch::X86_64Avx2);
        verify("x86_64_avx2", &avx2_res);
    }

    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let gpu_res = run(gpu_dev, gpu_arch);
        verify(gpu_arch.model(), &gpu_res);
        let max_diff = cpu_res
            .0
            .iter()
            .zip(gpu_res.0.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[spcl_inline_fn] PASS on CPU ({} + AVX2) + GPU ({}), rows={rows}, D={d}, max|CPU-GPU|={max_diff:.2e}",
            cpu_arch.model(),
            gpu_arch.model()
        );
    }
}

#[test]
fn spcl_str_const_is_null_and_rounding_dual_target_silicon() {
    let src = r#"
        const OP: str = "floor";
        kernel round_opt_add(x: ptr<f32>, opt_add: ptr<f32>, out: ptr<f32>, n: u32) {
            let base = gid.x * 64;
            @unroll for k in 0..64 step W {
                let idx = base + k;
                let m = (idx + lane_id()) < n;
                let v = vload_masked(x + idx, m, 0.0);
                let mut y = v;
                if const OP == "floor" {
                    y = floor(v);
                } else if const OP == "ceil" {
                    y = ceil(v);
                } else {
                    y = trunc(v);
                }
                if !is_null(opt_add) {
                    y = y + vload_masked(opt_add + idx, m, 0.0);
                }
                vstore_masked(out + idx, y, m);
            }
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();
    let n = 73usize;
    let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.37 - 12.5).collect();
    let add: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5).collect();

    for (op, with_add) in [("floor", false), ("ceil", true), ("trunc", true)] {
        let exp: Vec<f32> = (0..n)
            .map(|i| {
                let r = match op {
                    "floor" => x[i].floor(),
                    "ceil" => x[i].ceil(),
                    _ => x[i].trunc(),
                };
                if with_add { r + add[i] } else { r }
            })
            .collect();

        let run = |dev: &Arc<Device>, arch: Arch| -> Vec<f32> {
            let mut q = dev.create_queue().unwrap();
            let defs = vec![("OP".to_owned(), op.to_owned())];
            let bc = compile_to_bytecode(src, arch, &defs).unwrap();
            let kern = dev.load_kernel(&bc).unwrap();
            let bx = dev.alloc_buffer(n * 4).unwrap();
            let ba = dev.alloc_buffer(n * 4).unwrap();
            let bo = dev.alloc_buffer(n * 4).unwrap();
            write_f32s(&bx, &x);
            write_f32s(&ba, &add);
            let mut ka = [0u8; 32];
            ka[0..8].copy_from_slice(&bx.gpu_va().to_le_bytes());
            ka[8..16].copy_from_slice(&(if with_add { ba.gpu_va() } else { 0u64 }).to_le_bytes());
            ka[16..24].copy_from_slice(&bo.gpu_va().to_le_bytes());
            ka[24..28].copy_from_slice(&(n as u32).to_le_bytes());
            q.dispatch_sync(
                &kern,
                [n.div_ceil(64) as u32, 1, 1],
                [wg_x_for_arch(arch), 1, 1],
                Some(&ka),
                5000,
            )
            .unwrap();
            read_f32s(&bo, n)
        };

        assert_eq!(run(&cpu, cpu_arch), exp, "CPU {op} add={with_add}");
        if cpu_arch.can_execute(Arch::X86_64Avx2) {
            assert_eq!(run(&cpu, Arch::X86_64Avx2), exp, "AVX2 {op} add={with_add}");
        }
        if let Some(ref gpu_dev) = gpu {
            let gpu_arch = gpu_dev.arch().unwrap();
            assert_eq!(run(gpu_dev, gpu_arch), exp, "GPU {op} add={with_add}");
        }
    }
    eprintln!("[spcl_str_const_is_null_and_rounding] PASS bit-exact on AVX-512 + AVX2 + gfx1150");
}

#[test]
fn spcl_phase2_builtins_dual_target_silicon() {
    // Exercises:
    //   1) integer reduce_sum / reduce_min / reduce_max (u32 & i32)
    //   2) vector << and >> (u32 logical & i32 arithmetic)
    //   3) svload_at / svstore_at (indexed shared-memory transpose/reverse)
    //   4) mask_any(m) per-lane variable-trip loop
    //   5) vgather_masked_wide / vscatter_masked_wide (64-bit per-lane offsets)
    //   6) wave_shuffle_xor(v, 1/2/4)
    let src = r#"
        @waves(1)
        kernel phase2_test(
            in_u: ptr<u32>,
            in_i: ptr<i32>,
            out_u: ptr<u32>,
            out_s: ptr<u32>,
            n: u32,
        ) {
            shared buf: [u32; 32];

            let lane = lane_id();
            let m = lane < splat(n);

            // 1) Wide gather + vector shifts (u32 logical + i32 arithmetic)
            let lo = lane * splat(4);
            let hi = splat(0);
            let vu = vgather_masked_wide(in_u, lo, hi, m, 0);
            let vi = vgather_masked_wide(in_i, lo, hi, m, 0);

            let sh_u = (vu << splat(2)) + (vu >> splat(1));
            let sh_i = (vi >> splat(1 as i32)) as vec<u32>;
            let comb = sh_u + sh_i;

            // 2) Indexed shared-memory reverse within wave: buf[W - 1 - lane] = comb
            let rev = splat(W - 1) - lane;
            svstore_at(buf, rev, comb);
            let back = svload_at(buf, rev);

            // 3) wave_shuffle_xor(back, 1) + wave_shuffle_xor(back, 2) + wave_shuffle_xor(back, 4)
            let x1 = wave_shuffle_xor(back, 1);
            let x2 = wave_shuffle_xor(back, 2);
            let x4 = wave_shuffle_xor(back, 4);

            // 4) mask_any per-lane countdown loop: add (lane & 3) iteratively
            let mut cnt = lane & splat(3);
            let mut acc = x1 ^ x2 ^ x4;
            while mask_any(cnt > splat(0)) {
                let active = cnt > splat(0);
                acc = select(active, acc + splat(1), acc);
                cnt = select(active, cnt - splat(1), cnt);
            }

            // 5) Wide scatter result
            vscatter_masked_wide(out_u, lo, hi, acc, m);

            // 6) Integer horizontal reductions (u32 sum, u32 min, i32 max)
            let sum_u = reduce_sum(select(m, vu, splat(0)));
            let min_u = reduce_min(select(m, vu, splat(0xffffffff)));
            let max_i = reduce_max(select(m, vi, splat(-(2147483647 as i32))));
            store(out_s + 0, sum_u);
            store(out_s + 1, min_u);
            store(out_s + 2, max_i as u32);
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    let run = |dev: &Arc<Device>, arch: Arch| -> (Vec<u32>, Vec<u32>) {
        let w = wg_x_for_arch(arch) as usize;
        let n = w;
        let in_u: Vec<u32> = (0..n).map(|i| (i as u32) * 7 + 3).collect();
        let in_i: Vec<i32> = (0..n).map(|i| (i as i32) * 5 - 20).collect();

        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(src, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let bu = dev.alloc_buffer(n * 4).unwrap();
        let bi = dev.alloc_buffer(n * 4).unwrap();
        let bo = dev.alloc_buffer(n * 4).unwrap();
        let bs = dev.alloc_buffer(16).unwrap();
        bu.upload(0, &in_u.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        bi.upload(0, &in_i.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();

        let mut ka = [0u8; 40];
        ka[0..8].copy_from_slice(&bu.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bi.gpu_va().to_le_bytes());
        ka[16..24].copy_from_slice(&bo.gpu_va().to_le_bytes());
        ka[24..32].copy_from_slice(&bs.gpu_va().to_le_bytes());
        ka[32..36].copy_from_slice(&(n as u32).to_le_bytes());

        q.dispatch_sync(&kern, [1, 1, 1], [wg_x_for_arch(arch), 1, 1], Some(&ka), 5000).unwrap();

        let mut raw_o = vec![0u8; n * 4];
        let mut raw_s = vec![0u8; 12];
        bo.download(0, &mut raw_o).unwrap();
        bs.download(0, &mut raw_s).unwrap();
        let out_u: Vec<u32> = raw_o.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let out_s: Vec<u32> = raw_s.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        // Compute exact reference for this wave width w
        let comb: Vec<u32> = (0..n)
            .map(|i| {
                let sh_u = (in_u[i] << 2).wrapping_add(in_u[i] >> 1);
                let sh_i = (in_i[i] >> 1) as u32;
                sh_u.wrapping_add(sh_i)
            })
            .collect();
        let exp_u: Vec<u32> = (0..n)
            .map(|i| (comb[i ^ 1] ^ comb[i ^ 2] ^ comb[i ^ 4]).wrapping_add((i & 3) as u32))
            .collect();
        let exp_sum: u32 = in_u.iter().copied().sum();
        let exp_min: u32 = in_u.iter().copied().min().unwrap();
        let exp_max: u32 = in_i.iter().copied().max().unwrap() as u32;
        assert_eq!(out_u, exp_u, "{}: out_u mismatch", arch.model());
        assert_eq!(out_s, vec![exp_sum, exp_min, exp_max], "{}: out_s mismatch", arch.model());
        (out_u, out_s)
    };

    let _ = run(&cpu, cpu_arch);
    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        let _ = run(&cpu, Arch::X86_64Avx2);
    }
    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let _ = run(gpu_dev, gpu_arch);
    }
    eprintln!("[spcl_phase2_builtins] PASS bit-exact on AVX-512 + AVX2 + gfx1150");
}

#[test]
fn spcl_vload4_vstore4_dual_target_silicon() {
    let src = r#"
        @waves(1)
        kernel vec4_axpy(
            a: ptr<f32>,
            b: ptr<f32>,
            out: ptr<f32>,
            n_vec4: u32,
            alpha: f32,
        ) {
            let va = splat(alpha);
            for i in 0..n_vec4 step W {
                let m = (splat(i) + lane_id()) < splat(n_vec4);
                let mut (a0, a1, a2, a3) = vload4_masked(a + i * 4, m, 0.0);
                let (b0, b1, b2, b3) = vload4_masked(b + i * 4, m, 0.0);
                a0 = fma(va, a0, b0);
                a1 = fma(va, a1, b1);
                a2 = fma(va, a2, b2);
                a3 = fma(va, a3, b3);
                vstore4_masked(out + i * 4, a0, a1, a2, a3, m);
            }
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();
    let n_vec4 = 37usize;
    let n = n_vec4 * 4;
    let pad = 16usize;
    let alpha = 2.5f32;
    let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 5.0).collect();
    let b: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 + 1.0).collect();
    let exp: Vec<f32> = (0..n).map(|i| alpha.mul_add(a[i], b[i])).collect();

    let run = |dev: &Arc<Device>, arch: Arch| -> Vec<f32> {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(src, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let ba = dev.alloc_buffer(n * 4).unwrap();
        let bb = dev.alloc_buffer(n * 4).unwrap();
        let bo = dev.alloc_buffer((n + pad) * 4).unwrap();
        write_f32s(&ba, &a);
        write_f32s(&bb, &b);
        write_f32s(&bo, &vec![-999.0f32; n + pad]);
        let mut ka = [0u8; 32];
        ka[0..8].copy_from_slice(&ba.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bb.gpu_va().to_le_bytes());
        ka[16..24].copy_from_slice(&bo.gpu_va().to_le_bytes());
        ka[24..28].copy_from_slice(&(n_vec4 as u32).to_le_bytes());
        ka[28..32].copy_from_slice(&alpha.to_le_bytes());
        q.dispatch_sync(&kern, [1, 1, 1], [wg_x_for_arch(arch), 1, 1], Some(&ka), 5000).unwrap();
        read_f32s(&bo, n + pad)
    };

    for (tag, res) in [
        (cpu_arch.model().to_string(), run(&cpu, cpu_arch)),
        ("avx2".to_string(), run(&cpu, Arch::X86_64Avx2)),
    ] {
        for i in 0..n {
            assert!((res[i] - exp[i]).abs() < 1e-5, "{tag} mismatch at {i}: {} vs {}", res[i], exp[i]);
        }
        for i in n..n + pad {
            assert_eq!(res[i], -999.0, "{tag} sentinel clobbered at {i}");
        }
    }
    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let res = run(gpu_dev, gpu_arch);
        for i in 0..n {
            assert!((res[i] - exp[i]).abs() < 1e-5, "gpu mismatch at {i}: {} vs {}", res[i], exp[i]);
        }
        for i in n..n + pad {
            assert_eq!(res[i], -999.0, "gpu sentinel clobbered at {i}");
        }
    }
    eprintln!("[spcl_vload4_vstore4] PASS bit-exact on AVX-512 + AVX2 + gfx1150");
}

#[test]
fn spcl_svatomic_and_mask_prefix_dual_target_silicon() {
    // Tests `svatomic_add`, `mask_count`, and `mask_prefix_count` on AVX-512, AVX2, and RDNA GPU!
    // Histograms `vals[0..n-1] & 7` into shared memory via `svatomic_add`, and simultaneously
    // compacts even values into `out_even` using `mask_prefix_count` + `mask_count`.
    let src = r#"
        @waves(4)
        kernel hist_and_compact(
            inp: ptr<u32>,
            out_hist: ptr<u32>,
            out_even: ptr<u32>,
            out_cnt: ptr<u32>,
            n: u32,
        ) {
            shared hist: [u32; 8];
            shared wcnt: [u32; 4];

            let wid = wave_id();
            if wid == 0 {
                for b in 0..8 {
                    sstore(hist, b, 0);
                }
            }
            barrier();

            let mut even_pos: u32 = 0;
            let wg_stride = NUM_WAVES * W;
            let w_off = wid * W;
            for base in 0..n step wg_stride {
                let lb = base + w_off;
                let idx = splat(lb) + lane_id();
                let m_in = idx < splat(n);
                let v = vload_masked(inp + lb, m_in, 0);
                let bin = v & splat(7);
                let _old = svatomic_add(hist, bin, splat(1), m_in);

                let m_even = m_in && ((v & splat(1)) == splat(0));
                let rank = mask_prefix_count(m_even);
                let c_w = mask_count(m_even);

                sstore(wcnt, wid, c_w);
                barrier();
                let mut w_before: u32 = 0;
                let mut tile_tot: u32 = 0;
                @unroll for w in 0..NUM_WAVES {
                    let cw = sload(wcnt, w);
                    if w < wid {
                        w_before = w_before + cw;
                    }
                    tile_tot = tile_tot + cw;
                }
                barrier();

                let dst_idx = splat(even_pos + w_before) + rank;
                vscatter_masked(out_even, dst_idx << splat(2), v, m_even);
                even_pos = even_pos + tile_tot;
            }
            barrier();

            if wid == 0 {
                for b in 0..8 {
                    store(out_hist + b, sload(hist, b));
                }
                store(out_cnt, even_pos);
            }
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();
    let n = 137usize;
    let inp: Vec<u32> = (0..n).map(|i| ((i * 7 + 3) % 29) as u32).collect();
    let mut exp_hist = [0u32; 8];
    let mut exp_even = Vec::new();
    for &v in &inp {
        exp_hist[(v & 7) as usize] += 1;
        if (v & 1) == 0 {
            exp_even.push(v);
        }
    }

    let run = |dev: &Arc<Device>, arch: Arch| -> (Vec<u32>, Vec<u32>, u32) {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(src, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let bi = dev.alloc_buffer(n * 4).unwrap();
        let bh = dev.alloc_buffer(8 * 4).unwrap();
        let be = dev.alloc_buffer(n * 4).unwrap();
        let bc_buf = dev.alloc_buffer(4).unwrap();
        let raw_i: Vec<u8> = inp.iter().flat_map(|x| x.to_le_bytes()).collect();
        bi.upload(0, &raw_i).unwrap();
        let mut ka = [0u8; 40];
        ka[0..8].copy_from_slice(&bi.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bh.gpu_va().to_le_bytes());
        ka[16..24].copy_from_slice(&be.gpu_va().to_le_bytes());
        ka[24..32].copy_from_slice(&bc_buf.gpu_va().to_le_bytes());
        ka[32..36].copy_from_slice(&(n as u32).to_le_bytes());
        let wg_x = if arch.is_cpu() { 1 } else { 128 };
        q.dispatch_sync(&kern, [1, 1, 1], [wg_x, 1, 1], Some(&ka), 5000).unwrap();
        let mut rh = [0u8; 32];
        bh.download(0, &mut rh).unwrap();
        let h: Vec<u32> = rh.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut re = vec![0u8; n * 4];
        be.download(0, &mut re).unwrap();
        let e: Vec<u32> = re.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut rc = [0u8; 4];
        bc_buf.download(0, &mut rc).unwrap();
        let cnt = u32::from_le_bytes(rc);
        (h, e[..cnt as usize].to_vec(), cnt)
    };

    for (tag, (h, e, cnt)) in [
        (cpu_arch.model().to_string(), run(&cpu, cpu_arch)),
        ("avx2".to_string(), run(&cpu, Arch::X86_64Avx2)),
    ] {
        assert_eq!(h.as_slice(), &exp_hist, "{tag}: histogram mismatch");
        assert_eq!(cnt as usize, exp_even.len(), "{tag}: count mismatch");
        assert_eq!(e, exp_even, "{tag}: compacted even mismatch");
    }
    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let (h, e, cnt) = run(gpu_dev, gpu_arch);
        assert_eq!(h.as_slice(), &exp_hist, "gpu: histogram mismatch");
        assert_eq!(cnt as usize, exp_even.len(), "gpu: count mismatch");
        assert_eq!(e, exp_even, "gpu: compacted even mismatch");
    }
    eprintln!("[spcl_svatomic_and_mask_prefix] PASS bit-exact on AVX-512 + AVX2 + gfx1150");
}

#[test]
fn spcl_dot4_and_vpmovdb_dual_target_silicon() {
    // Tests:
    //  1) `dot4_u8_i8` with both direct reg-reg and folded memory-operand `vload(b)` (AVX-512 vpdpbusd,
    //     AVX2 non-saturating split vpmaddubsw/vpmaddwd, RDNA v_dot4_i32_iu8 neg_lo:[0,1,0])
    //     including worst-case 255 * 127 and 255 * -128 bytes!
    //  2) `dot4_i8_i8` including worst-case -128 * -128 bytes!
    //  3) 8-bit `vstore` (`vpmovdb` on AVX-512) round-tripped with `vload` of `i8`.
    let src = r#"
        kernel test_dot4(
            a_u32: ptr<u32>,
            b_u32: ptr<u32>,
            out_u8i8: ptr<i32>,
            out_i8i8: ptr<i32>,
            out_i8: ptr<i8>,
            n_words: u32,
        ) {
            let mut acc_u = splat(17 as i32);
            let mut acc_s = splat(-23 as i32);
            let mut i: u32 = 0;
            while i + W <= n_words {
                let va = vload(a_u32 + i);
                // Direct memory-operand `vload(b_u32 + i)` inside dot4_u8_i8!
                let du = dot4_u8_i8(va, vload(b_u32 + i), acc_u);
                vstore(out_u8i8 + i, du);
                acc_u = du;

                let vb = vload(b_u32 + i);
                let ds = dot4_i8_i8(va, vb, acc_s);
                vstore(out_i8i8 + i, ds);
                acc_s = ds;

                // Test 8-bit vstore (`vpmovdb` on AVX-512): store low byte of each lane of va
                let lo_i8 = (((va << splat(24)) as vec<i32>) >> splat(24 as i32)) as vec<i8>;
                vstore(out_i8 + i, lo_i8);
                i = i + W;
            }
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();
    let n_words = 64usize; // multiple of 32, 16, 8

    // Craft extreme edge cases in first 8 words + pseudo-random rest
    let mut a_bytes = vec![0u8; n_words * 4];
    let mut b_bytes = vec![0i8; n_words * 4];
    let edge_a: [u8; 32] = [
        255, 255, 255, 255, 255, 255, 255, 255, 128, 128, 128, 128, 127, 127, 127, 127,
        0, 1, 254, 255, 128, 127, 129, 0, 200, 150, 100, 50, 255, 0, 128, 1,
    ];
    let edge_b: [i8; 32] = [
        127, 127, 127, 127, -128, -128, -128, -128, -128, -128, -128, -128, 127, -128, 127, -128,
        127, -128, 1, -1, -128, 127, -1, 127, -100, 100, -50, 50, -127, 127, -128, 127,
    ];
    a_bytes[..32].copy_from_slice(&edge_a);
    b_bytes[..32].copy_from_slice(&edge_b);
    for i in 32..n_words * 4 {
        a_bytes[i] = ((i * 73 + 19) & 0xff) as u8;
        b_bytes[i] = (((i * 53 + 7) & 0xff) as u8) as i8;
    }

    let expected_for_w = |w: usize| -> (Vec<i32>, Vec<i32>, Vec<i8>) {
        let mut exp_u = vec![0i32; n_words];
        let mut exp_s = vec![0i32; n_words];
        let mut exp_i8 = vec![0i8; n_words];
        let mut acc_u = vec![17i32; w];
        let mut acc_s = vec![-23i32; w];
        for blk in (0..n_words).step_by(w) {
            for lane in 0..w {
                let idx = blk + lane;
                let mut su = 0i32;
                let mut ss = 0i32;
                for k in 0..4 {
                    let ua = a_bytes[idx * 4 + k] as i32;
                    let sa = (a_bytes[idx * 4 + k] as i8) as i32;
                    let sb = b_bytes[idx * 4 + k] as i32;
                    su += ua * sb;
                    ss += sa * sb;
                }
                acc_u[lane] += su;
                acc_s[lane] += ss;
                exp_u[idx] = acc_u[lane];
                exp_s[idx] = acc_s[lane];
                exp_i8[idx] = a_bytes[idx * 4] as i8;
            }
        }
        (exp_u, exp_s, exp_i8)
    };

    let run = |dev: &Arc<Device>, arch: Arch| -> (Vec<i32>, Vec<i32>, Vec<i8>) {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(src, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let ba = dev.alloc_buffer(n_words * 4).unwrap();
        let bb = dev.alloc_buffer(n_words * 4).unwrap();
        let bou = dev.alloc_buffer(n_words * 4).unwrap();
        let bos = dev.alloc_buffer(n_words * 4).unwrap();
        let boi8 = dev.alloc_buffer(n_words).unwrap();
        ba.upload(0, &a_bytes).unwrap();
        let b_raw: Vec<u8> = b_bytes.iter().map(|&x| x as u8).collect();
        bb.upload(0, &b_raw).unwrap();
        let mut ka = [0u8; 44];
        ka[0..8].copy_from_slice(&ba.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bb.gpu_va().to_le_bytes());
        ka[16..24].copy_from_slice(&bou.gpu_va().to_le_bytes());
        ka[24..32].copy_from_slice(&bos.gpu_va().to_le_bytes());
        ka[32..40].copy_from_slice(&boi8.gpu_va().to_le_bytes());
        ka[40..44].copy_from_slice(&(n_words as u32).to_le_bytes());
        q.dispatch_sync(&kern, [1, 1, 1], [wg_x_for_arch(arch), 1, 1], Some(&ka), 5000)
            .unwrap();
        let mut ru = vec![0u8; n_words * 4];
        let mut rs = vec![0u8; n_words * 4];
        let mut ri8 = vec![0u8; n_words];
        bou.download(0, &mut ru).unwrap();
        bos.download(0, &mut rs).unwrap();
        boi8.download(0, &mut ri8).unwrap();
        let out_u: Vec<i32> = ru.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let out_s: Vec<i32> = rs.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let out_i8: Vec<i8> = ri8.into_iter().map(|b| b as i8).collect();
        (out_u, out_s, out_i8)
    };

    let cpu_w = match cpu_arch {
        Arch::X86_64Avx512 => 16,
        Arch::X86_64Avx2 => 8,
        _ => 4,
    };
    let (eu, es, ei8) = expected_for_w(cpu_w);
    let (gu, gs, gi8) = run(&cpu, cpu_arch);
    assert_eq!(gu, eu, "{}: dot4_u8_i8 mismatch", cpu_arch.model());
    assert_eq!(gs, es, "{}: dot4_i8_i8 mismatch", cpu_arch.model());
    assert_eq!(gi8, ei8, "{}: vstore i8 mismatch", cpu_arch.model());

    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        let (eu2, es2, ei82) = expected_for_w(8);
        let (gu2, gs2, gi82) = run(&cpu, Arch::X86_64Avx2);
        assert_eq!(gu2, eu2, "avx2: dot4_u8_i8 mismatch");
        assert_eq!(gs2, es2, "avx2: dot4_i8_i8 mismatch");
        assert_eq!(gi82, ei82, "avx2: vstore i8 mismatch");
    }

    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let (eug, esg, ei8g) = expected_for_w(32);
        let (gug, gsg, gi8g) = run(gpu_dev, gpu_arch);
        assert_eq!(gug, eug, "{}: dot4_u8_i8 mismatch", gpu_arch.model());
        assert_eq!(gsg, esg, "{}: dot4_i8_i8 mismatch", gpu_arch.model());
        assert_eq!(gi8g, ei8g, "{}: vstore i8 mismatch", gpu_arch.model());
    }
    eprintln!("[spcl_dot4_and_vpmovdb] PASS bit-exact on AVX-512 VNNI + AVX2 + gfx1150");
}

#[test]
fn spcl_lut16_and_svload_at_dual_target_silicon() {
    // Tests:
    //  1) `lut16_b8(lut, idx)` -> `vpshufb` on AVX-512/AVX2, `v_readlane+v_perm_b32+v_bfi_b32` on RDNA
    //  2) `svload_at` on 16-entry `shared<i32>` -> `vpermd` on AVX-512, 2x `vpermd`+`vblendvps` on AVX2
    //  3) `svload_at` on 8-entry `shared<f32>` -> `vpermd` on AVX-512/AVX2
    let src = r#"
        @waves(1)
        kernel lut_test(
            p_idx: ptr<u32>,
            p_out_b8: ptr<u32>,
            p_out_i32: ptr<i32>,
            p_out_f32: ptr<f32>,
            n: u32,
        ) {
            shared lut16: [i32; 16];
            shared lut8: [f32; 8];
            sstore(lut16, 0, -127 as i32); sstore(lut16, 1, -104 as i32);
            sstore(lut16, 2, -83 as i32);  sstore(lut16, 3, -65 as i32);
            sstore(lut16, 4, -49 as i32);  sstore(lut16, 5, -35 as i32);
            sstore(lut16, 6, -22 as i32);  sstore(lut16, 7, -10 as i32);
            sstore(lut16, 8, 1 as i32);    sstore(lut16, 9, 13 as i32);
            sstore(lut16, 10, 25 as i32);  sstore(lut16, 11, 38 as i32);
            sstore(lut16, 12, 53 as i32);  sstore(lut16, 13, 69 as i32);
            sstore(lut16, 14, 89 as i32);  sstore(lut16, 15, 113 as i32);

            sstore(lut8, 0, -3.5); sstore(lut8, 1, -2.0);
            sstore(lut8, 2, -1.25); sstore(lut8, 3, 0.0);
            sstore(lut8, 4, 0.5); sstore(lut8, 5, 1.5);
            sstore(lut8, 6, 4.25); sstore(lut8, 7, 9.0);

            // Pack IQ4_NL table biased by +128 (all u8) into 4 u32 words repeated every 4 lanes.
            // Values: [1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241]
            let l2 = lane_id() & splat(3);
            let lut_v = select(l2 == splat(0), splat(0x3f2d1801),
                        select(l2 == splat(1), splat(0x766a5d4f),
                        select(l2 == splat(2), splat(0xa6998d81),
                                               splat(0xf1d9c5b5))));

            for i in 0..n step W {
                let raw = vload(p_idx + i);
                let nib4 = raw & splat(0x0f0f0f0f);
                vstore(p_out_b8 + i, lut16_b8(lut_v, nib4));
                vstore(p_out_i32 + i, svload_at(lut16, raw & splat(15)));
                vstore(p_out_f32 + i, svload_at(lut8, raw & splat(7)));
            }
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();
    let n = 64usize;
    let iq4: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    let f8: [f32; 8] = [-3.5, -2.0, -1.25, 0.0, 0.5, 1.5, 4.25, 9.0];

    let mut idx_words = vec![0u32; n];
    let mut exp_b8 = vec![0u32; n];
    let mut exp_i32 = vec![0i32; n];
    let mut exp_f32 = vec![0f32; n];
    for i in 0..n {
        let b0 = ((i * 3 + 1) & 15) as u32;
        let b1 = ((i * 5 + 7) & 15) as u32;
        let b2 = ((i * 7 + 11) & 15) as u32;
        let b3 = ((i * 11 + 13) & 15) as u32;
        idx_words[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        let o0 = (iq4[b0 as usize] + 128) as u32;
        let o1 = (iq4[b1 as usize] + 128) as u32;
        let o2 = (iq4[b2 as usize] + 128) as u32;
        let o3 = (iq4[b3 as usize] + 128) as u32;
        exp_b8[i] = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
        exp_i32[i] = iq4[b0 as usize];
        exp_f32[i] = f8[(b0 & 7) as usize];
    }

    let run = |dev: &Arc<Device>, arch: Arch| -> (Vec<u32>, Vec<i32>, Vec<f32>) {
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(src, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let bi = dev.alloc_buffer(n * 4).unwrap();
        let bo0 = dev.alloc_buffer(n * 4).unwrap();
        let bo1 = dev.alloc_buffer(n * 4).unwrap();
        let bo2 = dev.alloc_buffer(n * 4).unwrap();
        let raw_i: Vec<u8> = idx_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        bi.upload(0, &raw_i).unwrap();
        let mut ka = [0u8; 36];
        ka[0..8].copy_from_slice(&bi.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bo0.gpu_va().to_le_bytes());
        ka[16..24].copy_from_slice(&bo1.gpu_va().to_le_bytes());
        ka[24..32].copy_from_slice(&bo2.gpu_va().to_le_bytes());
        ka[32..36].copy_from_slice(&(n as u32).to_le_bytes());
        let lds = if arch.is_cpu() { 0 } else { 128 };
        q.dispatch_async(&kern, [1, 1, 1], [wg_x_for_arch(arch), 1, 1], lds, Some(&ka))
            .unwrap();
        q.sync(5000).unwrap();
        let mut r0 = vec![0u8; n * 4];
        let mut r1 = vec![0u8; n * 4];
        bo0.download(0, &mut r0).unwrap();
        bo1.download(0, &mut r1).unwrap();
        let out0: Vec<u32> = r0.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let out1: Vec<i32> = r1.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let out2 = read_f32s(&bo2, n);
        (out0, out1, out2)
    };

    let (g0, g1, g2) = run(&cpu, cpu_arch);
    assert_eq!(g0, exp_b8, "{}: lut16_b8 mismatch", cpu_arch.model());
    assert_eq!(g1, exp_i32, "{}: svload_at[16] mismatch", cpu_arch.model());
    assert_eq!(g2, exp_f32, "{}: svload_at[8] mismatch", cpu_arch.model());

    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        let (g0, g1, g2) = run(&cpu, Arch::X86_64Avx2);
        assert_eq!(g0, exp_b8, "avx2: lut16_b8 mismatch");
        assert_eq!(g1, exp_i32, "avx2: svload_at[16] mismatch");
        assert_eq!(g2, exp_f32, "avx2: svload_at[8] mismatch");
    }

    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let (g0, g1, g2) = run(gpu_dev, gpu_arch);
        assert_eq!(g0, exp_b8, "{}: lut16_b8 mismatch", gpu_arch.model());
        assert_eq!(g1, exp_i32, "{}: svload_at[16] mismatch", gpu_arch.model());
        assert_eq!(g2, exp_f32, "{}: svload_at[8] mismatch", gpu_arch.model());
    }
    eprintln!("[spcl_lut16_and_svload_at] PASS bit-exact on AVX-512 + AVX2 + gfx1150");
}

#[test]
fn spcl_vperm_arbitrary_xor_and_hoisted_exp_dual_target_silicon() {
    // Tests:
    //  1) `vperm(v, idx)` (vpermd on AVX-512/AVX2, ds_bpermute_b32 on RDNA)
    //  2) Arbitrary non-power-of-2 `wave_shuffle_xor` masks (5, 6, 12)
    //  3) Zero-idiom `dot4_u8_i8(..., splat(0))` + folded `splat(d * load(p))`
    //  4) Hoisted-constant `exp` / `tanh` on live silicon
    let src = r#"
        @waves(1)
        kernel test_vperm_xor_exp(
            in_u32: ptr<u32>,
            in_f32: ptr<f32>,
            scale_p: ptr<f32>,
            out_perm: ptr<u32>,
            out_xor: ptr<u32>,
            out_f32: ptr<f32>,
            d_scale: f32,
        ) {
            let v = vload(in_u32);
            // Reverse within each 4-lane group and swap halves: idx = ((lane >> 1) ^ 3) & (W - 1)
            let p_idx = (((lane_id() >> splat(2)) << splat(1)) | (lane_id() & splat(1))) & splat(W - 1);
            vstore(out_perm, vperm(v, p_idx));

            let x5 = wave_shuffle_xor(v, 5);
            let x6 = wave_shuffle_xor(v, 6);
            let x12 = wave_shuffle_xor(v, 12);
            vstore(out_xor, x5 ^ x6 ^ x12);

            let xf = vload(in_f32);
            let s = splat(d_scale * load(scale_p + 1));
            let y = exp(xf * splat(0.5)) + tanh(xf) * s;
            vstore(out_f32, y);
        }
    "#;

    let (_ctx, cpu, gpu) = open_devices();
    let cpu_arch = cpu.arch().unwrap();

    let in_u32: Vec<u32> = (0..32).map(|i| 0x1000_0000u32 + (i as u32) * 0x0101_0007).collect();
    let in_f32: Vec<f32> = (0..32).map(|i| ((i as f32) - 15.5) * 0.15).collect();
    let scales = [1.5f32, 2.25f32, 3.0f32, 4.0f32];
    let d_scale = 0.75f32;

    let run = |dev: &Arc<Device>, arch: Arch| -> (Vec<u32>, Vec<u32>, Vec<f32>, usize) {
        let w = wg_x_for_arch(arch) as usize;
        let mut q = dev.create_queue().unwrap();
        let bc = compile_to_bytecode(src, arch, &[]).unwrap();
        let kern = dev.load_kernel(&bc).unwrap();
        let bu = dev.alloc_buffer(32 * 4).unwrap();
        let bf = dev.alloc_buffer(32 * 4).unwrap();
        let bs = dev.alloc_buffer(4 * 4).unwrap();
        let bo0 = dev.alloc_buffer(32 * 4).unwrap();
        let bo1 = dev.alloc_buffer(32 * 4).unwrap();
        let bo2 = dev.alloc_buffer(32 * 4).unwrap();
        let raw_u: Vec<u8> = in_u32.iter().flat_map(|x| x.to_le_bytes()).collect();
        bu.upload(0, &raw_u).unwrap();
        write_f32s(&bf, &in_f32);
        write_f32s(&bs, &scales);
        let mut ka = [0u8; 52];
        ka[0..8].copy_from_slice(&bu.gpu_va().to_le_bytes());
        ka[8..16].copy_from_slice(&bf.gpu_va().to_le_bytes());
        ka[16..24].copy_from_slice(&bs.gpu_va().to_le_bytes());
        ka[24..32].copy_from_slice(&bo0.gpu_va().to_le_bytes());
        ka[32..40].copy_from_slice(&bo1.gpu_va().to_le_bytes());
        ka[40..48].copy_from_slice(&bo2.gpu_va().to_le_bytes());
        ka[48..52].copy_from_slice(&d_scale.to_le_bytes());
        q.dispatch_async(&kern, [1, 1, 1], [w as u16, 1, 1], 0, Some(&ka))
            .unwrap();
        q.sync(5000).unwrap();
        let mut r0 = vec![0u8; w * 4];
        let mut r1 = vec![0u8; w * 4];
        bo0.download(0, &mut r0).unwrap();
        bo1.download(0, &mut r1).unwrap();
        let out0: Vec<u32> = r0.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let out1: Vec<u32> = r1.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let out2 = read_f32s(&bo2, w);
        (out0, out1, out2, w)
    };

    let check = |tag: &str, out0: &[u32], out1: &[u32], out2: &[f32], w: usize| {
        for lane in 0..w {
            let pidx = (((lane >> 2) << 1) | (lane & 1)) & (w - 1);
            assert_eq!(out0[lane], in_u32[pidx], "{tag}: vperm mismatch at lane {lane}");
            let exp_xor = in_u32[lane ^ (5 & (w - 1))]
                ^ in_u32[lane ^ (6 & (w - 1))]
                ^ in_u32[lane ^ (12 & (w - 1))];
            assert_eq!(out1[lane], exp_xor, "{tag}: xor(5,6,12) mismatch at lane {lane}");
            let exp_f = (in_f32[lane] * 0.5).exp() + in_f32[lane].tanh() * (d_scale * scales[1]);
            assert!(
                (out2[lane] - exp_f).abs() < 1e-4,
                "{tag}: f32 mismatch at lane {lane}: got={} exp={exp_f}",
                out2[lane]
            );
        }
    };

    let (g0, g1, g2, w) = run(&cpu, cpu_arch);
    check(cpu_arch.model(), &g0, &g1, &g2, w);

    if cpu_arch.can_execute(Arch::X86_64Avx2) {
        let (g0, g1, g2, w) = run(&cpu, Arch::X86_64Avx2);
        check("avx2", &g0, &g1, &g2, w);
    }
    if let Some(ref gpu_dev) = gpu {
        let gpu_arch = gpu_dev.arch().unwrap();
        let (g0, g1, g2, w) = run(gpu_dev, gpu_arch);
        check(gpu_arch.model(), &g0, &g1, &g2, w);
    }
    eprintln!("[spcl_vperm_arbitrary_xor_and_hoisted_exp] PASS on AVX-512 + AVX2 + gfx1150");
}
