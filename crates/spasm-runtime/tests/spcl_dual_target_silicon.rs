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
