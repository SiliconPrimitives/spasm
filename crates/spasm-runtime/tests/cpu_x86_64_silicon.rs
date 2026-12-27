//! Live x86-64 CPU silicon tests for `spasm-runtime`.
//!
//! Executes hand-assembled x86-64 (scalar, AVX2, AVX-512) kernels via `spasm_runtime::Context`,
//! verifying the W^X JIT loader, parallel workgroup thread pool, opmask tail handling,
//! horizontal SIMD reductions, copy queues, events, command-buffer replay, and SPPACK overlays.

#![cfg(target_arch = "x86_64")]

use spasm_isa::{assemble, Arch, Pack, PackCodec};
use spasm_runtime::{Context, Device, MemKind, QueueKind};
use std::sync::Arc;

fn open_cpu_device() -> (Arc<Context>, Arc<Device>) {
    let ctx = Context::new().expect("Context::new should discover host CPU");
    let cpu_idx = ctx
        .gpus()
        .iter()
        .position(|d| d.is_cpu())
        .expect("host x86-64 CPU device should be registered");
    let dev = ctx.open_device(cpu_idx).expect("open CPU device");
    (ctx, dev)
}

fn read_f32s(buf: &spasm_runtime::GpuBuffer, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.download(0, &mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn write_f32s(buf: &spasm_runtime::GpuBuffer, vals: &[f32]) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    buf.upload(0, &raw).unwrap();
}

#[test]
fn cpu_3d_grid_parallel_pool() {
    let (_ctx, dev) = open_cpu_device();
    let mut q = dev.create_queue().unwrap();

    // System V ABI: rdi = kernarg, esi = gx, edx = gy, ecx = gz, r8d = groups_x, r9d = groups_y
    // kernarg[0..8] = out_ptr (u32*)
    // Computes flat_idx = (gz * groups_y + gy) * groups_x + gx
    // Writes out[flat_idx] = gx * 10000 + gy * 100 + gz
    let src = "
        .arch x86_64
        mov  r10, [rdi]             ; out_ptr
        mov  eax, ecx               ; gz
        imul eax, r9d               ; gz * groups_y
        add  eax, edx               ; gz * groups_y + gy
        imul eax, r8d               ; * groups_x
        add  eax, esi               ; + gx (flat_idx)
        movsxd rax, eax

        mov  r11d, esi
        imul r11d, r11d, 10000
        imul edx, edx, 100
        add  r11d, edx
        add  r11d, ecx
        mov  [r10 + rax*4], r11d
        ret
    ";
    let bc = assemble(src, None).unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let (gx, gy, gz) = (8u32, 4u32, 3u32);
    let total = (gx * gy * gz) as usize;
    let out_buf = dev.alloc_buffer_ex(total * 4, MemKind::Device).unwrap();
    out_buf.memset(0, 0, total * 4).unwrap();

    let ka = out_buf.gpu_va().to_le_bytes();
    q.dispatch_sync(&kern, [gx, gy, gz], [1, 1, 1], Some(&ka), 5000)
        .unwrap();

    let mut raw = vec![0u8; total * 4];
    out_buf.download(0, &mut raw).unwrap();
    for z in 0..gz {
        for y in 0..gy {
            for x in 0..gx {
                let idx = ((z * gy + y) * gx + x) as usize;
                let got = u32::from_le_bytes(raw[idx * 4..idx * 4 + 4].try_into().unwrap());
                let exp = x * 10000 + y * 100 + z;
                assert_eq!(got, exp, "mismatch at ({x},{y},{z})");
            }
        }
    }
}

#[test]
fn cpu_avx2_and_avx512_vec_fma_with_masked_tail() {
    let (_ctx, dev) = open_cpu_device();
    let arch = dev.arch().unwrap();
    if !arch.can_execute(Arch::X86_64Avx2) {
        return;
    }
    let mut q = dev.create_queue().unwrap();

    // 1) AVX2 vector add: out[i] = a[i] + b[i], 8 floats per workgroup
    let avx2_src = "
        .arch x86_64_avx2
        mov     rax, [rdi + 0x00]   ; a
        mov     rcx, [rdi + 0x08]   ; b
        mov     rdx, [rdi + 0x10]   ; out
        movsxd  r10, esi            ; gx
        shl     r10, 5              ; gx * 32 bytes (8 floats)
        vmovups ymm0, [rax + r10]
        vaddps  ymm0, ymm0, [rcx + r10]
        vmovups [rdx + r10], ymm0
        vzeroupper
        ret
    ";
    let n2 = 1024usize;
    let a2: Vec<f32> = (0..n2).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let b2: Vec<f32> = (0..n2).map(|i| ((i * 7) % 19) as f32 * 0.5).collect();
    let buf_a = dev.alloc_buffer(n2 * 4).unwrap();
    let buf_b = dev.alloc_buffer(n2 * 4).unwrap();
    let buf_o = dev.alloc_buffer(n2 * 4).unwrap();
    write_f32s(&buf_a, &a2);
    write_f32s(&buf_b, &b2);

    let kern2 = dev.load_kernel(&assemble(avx2_src, None).unwrap()).unwrap();
    let mut ka2 = [0u8; 24];
    ka2[0..8].copy_from_slice(&buf_a.gpu_va().to_le_bytes());
    ka2[8..16].copy_from_slice(&buf_b.gpu_va().to_le_bytes());
    ka2[16..24].copy_from_slice(&buf_o.gpu_va().to_le_bytes());
    q.dispatch_sync(&kern2, [(n2 / 8) as u32, 1, 1], [8, 1, 1], Some(&ka2), 5000)
        .unwrap();
    let got2 = read_f32s(&buf_o, n2);
    for i in 0..n2 {
        assert!((got2[i] - (a2[i] + b2[i])).abs() < 1e-6, "avx2 mismatch at {i}");
    }

    // 2) AVX-512 masked FMA with {1to16} broadcast & non-multiple-of-16 tail (N = 1003):
    //    out[i] = alpha * a[i] + b[i], using zmm16/zmm17 and opmask k1!
    if !arch.can_execute(Arch::X86_64Avx512) {
        return;
    }
    let avx512_src = "
        .arch x86_64_avx512
        mov     r10, [rdi + 0x00]   ; a
        mov     r11, [rdi + 0x08]   ; b
        mov     rdx, [rdi + 0x10]   ; out
        mov     r8d, [rdi + 0x18]   ; N (u32)
        ; alpha f32 lives at [rdi + 0x1c]

        mov     eax, esi
        shl     eax, 4              ; base = gx * 16
        mov     ecx, r8d
        sub     ecx, eax            ; rem = N - base
        jle     done
        cmp     ecx, 16
        jl      tail_mask
        mov     ecx, 0xffff
        jmp     have_mask
    tail_mask:
        mov     r9d, 1
        shl     r9d, cl             ; 1 << rem
        sub     r9d, 1              ; (1 << rem) - 1
        mov     ecx, r9d
    have_mask:
        kmovw   k1, ecx
        movsxd  rax, eax
        shl     rax, 2              ; byte offset = base * 4
        vmovups zmm16{k1}{z}, [r11 + rax]              ; b[base..base+16]
        vmovups zmm17{k1}{z}, [r10 + rax]              ; a[base..base+16]
        vfmadd231ps zmm16{k1}, zmm17, [rdi + 0x1c]{1to16} ; b + a * alpha
        vmovups [rdx + rax]{k1}, zmm16
    done:
        vzeroupper
        ret
    ";
    let n5 = 1003usize; // intentionally not divisible by 16!
    let alpha = 2.75f32;
    let a5: Vec<f32> = (0..n5).map(|i| (i as f32) * 0.1 - 50.0).collect();
    let b5: Vec<f32> = (0..n5).map(|i| ((i * 13) % 23) as f32 - 11.0).collect();

    let buf_a5 = dev.alloc_buffer((n5 + 16) * 4).unwrap();
    let buf_b5 = dev.alloc_buffer((n5 + 16) * 4).unwrap();
    let buf_o5 = dev.alloc_buffer((n5 + 16) * 4).unwrap();
    write_f32s(&buf_a5, &a5);
    write_f32s(&buf_b5, &b5);
    // Fill sentinel values past n5 to prove k1 mask prevents out-of-bounds writes!
    let sentinels = vec![-999.0f32; n5 + 16];
    write_f32s(&buf_o5, &sentinels);

    let kern5 = dev.load_kernel(&assemble(avx512_src, None).unwrap()).unwrap();
    let mut ka5 = [0u8; 32];
    ka5[0..8].copy_from_slice(&buf_a5.gpu_va().to_le_bytes());
    ka5[8..16].copy_from_slice(&buf_b5.gpu_va().to_le_bytes());
    ka5[16..24].copy_from_slice(&buf_o5.gpu_va().to_le_bytes());
    ka5[24..28].copy_from_slice(&(n5 as u32).to_le_bytes());
    ka5[28..32].copy_from_slice(&alpha.to_le_bytes());

    let groups = n5.div_ceil(16) as u32;
    q.dispatch_sync(&kern5, [groups, 1, 1], [16, 1, 1], Some(&ka5), 5000)
        .unwrap();

    let got5 = read_f32s(&buf_o5, n5 + 16);
    for i in 0..n5 {
        let exp = a5[i].mul_add(alpha, b5[i]);
        assert!(
            (got5[i] - exp).abs() < 1e-4,
            "avx512 fma mismatch at {i}: got={}, exp={exp}",
            got5[i]
        );
    }
    for i in n5..n5 + 16 {
        assert_eq!(got5[i], -999.0, "masked tail overwrote sentinel at {i}");
    }
}

#[test]
fn cpu_avx512_rms_norm_horizontal_reduction() {
    let (_ctx, dev) = open_cpu_device();
    if !dev.arch().unwrap().can_execute(Arch::X86_64Avx512) {
        return;
    }
    let mut q = dev.create_queue().unwrap();

    // 1 workgroup per row (gx = row_idx). Row length D is a multiple of 16.
    // kernarg: [0x00] x_ptr, [0x08] out_ptr, [0x10] D (u32), [0x14] eps (f32), [0x18] inv_D (f32)
    let rms_src = "
        .arch x86_64_avx512
        mov     r10, [rdi + 0x00]   ; x
        mov     r11, [rdi + 0x08]   ; out
        mov     r8d, [rdi + 0x10]   ; D
        movsxd  rax, esi            ; row
        movsxd  rcx, r8d            ; D
        imul    rax, rcx
        shl     rax, 2              ; row byte offset
        add     r10, rax            ; row_x
        add     r11, rax            ; row_out

        ; Pass 1: accumulate sum(x^2) in zmm0
        vxorps  zmm0, zmm0, zmm0
        xor     edx, edx
    sum_loop:
        vmovups     zmm1, [r10 + rdx*4]
        vfmadd231ps zmm0, zmm1, zmm1
        add         edx, 16
        cmp         edx, r8d
        jl          sum_loop

        ; Horizontal sum of 16 floats in zmm0 -> xmm0[0]
        vextractf32x8 ymm1, zmm0, 1
        vaddps        ymm0, ymm0, ymm1
        vextractf128  xmm1, ymm0, 1
        vaddps        xmm0, xmm0, xmm1
        vhaddps       xmm0, xmm0, xmm0
        vhaddps       xmm0, xmm0, xmm0

        ; inv_rms = 1.0 / sqrt(sum * inv_D + eps)
        vmulss        xmm0, xmm0, [rdi + 0x18]
        vaddss        xmm0, xmm0, [rdi + 0x14]
        vsqrtss       xmm0, xmm0, xmm0
        mov           eax, 0x3f800000
        vmovd         xmm1, eax
        vdivss        xmm0, xmm1, xmm0
        vbroadcastss  zmm2, xmm0

        ; Pass 2: out[i] = x[i] * inv_rms
        xor     edx, edx
    scale_loop:
        vmovups zmm1, [r10 + rdx*4]
        vmulps  zmm1, zmm1, zmm2
        vmovups [r11 + rdx*4], zmm1
        add     edx, 16
        cmp     edx, r8d
        jl      scale_loop

        vzeroupper
        ret
    ";

    let rows = 32usize;
    let d = 256usize;
    let eps = 1e-5f32;
    let x: Vec<f32> = (0..rows * d)
        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.05)
        .collect();

    let bx = dev.alloc_buffer(rows * d * 4).unwrap();
    let bo = dev.alloc_buffer(rows * d * 4).unwrap();
    write_f32s(&bx, &x);

    let kern = dev.load_kernel(&assemble(rms_src, None).unwrap()).unwrap();
    let mut ka = [0u8; 32];
    ka[0..8].copy_from_slice(&bx.gpu_va().to_le_bytes());
    ka[8..16].copy_from_slice(&bo.gpu_va().to_le_bytes());
    ka[16..20].copy_from_slice(&(d as u32).to_le_bytes());
    ka[20..24].copy_from_slice(&eps.to_le_bytes());
    ka[24..28].copy_from_slice(&(1.0f32 / d as f32).to_le_bytes());

    q.dispatch_sync(&kern, [rows as u32, 1, 1], [16, 1, 1], Some(&ka), 5000)
        .unwrap();

    let got = read_f32s(&bo, rows * d);
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let inv_rms = 1.0f32 / (ss / d as f32 + eps).sqrt();
        for c in 0..d {
            let exp = row[c] * inv_rms;
            let err = (got[r * d + c] - exp).abs();
            assert!(err < 1e-5, "rms_norm mismatch at ({r},{c}): got={}, exp={exp}", got[r * d + c]);
        }
    }
}

#[test]
fn cpu_copy_events_replay_and_sppack_overlay() {
    let (_ctx, dev) = open_cpu_device();
    let mut cq = dev.create_queue_kind(QueueKind::Compute).unwrap();
    let mut dq = dev.create_queue_kind(QueueKind::Copy).unwrap();
    let ev = dev.create_event().unwrap();

    // SPPACK overlay: baseline and avx512 variants add 1 vs 10 to every element in-place (1 elem/wg)
    let tmp = std::env::temp_dir().join(format!("spasm_cpu_silicon_pack_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("cpu/x86_64/avx512")).unwrap();
    std::fs::write(
        tmp.join("cpu/x86_64/inc_one.spasm"),
        "
        .arch x86_64
        mov    rax, [rdi]
        movsxd rcx, esi
        mov    edx, [rax + rcx*4]
        add    edx, 1
        mov    [rax + rcx*4], edx
        ret
        ",
    )
    .unwrap();
    std::fs::write(
        tmp.join("cpu/x86_64/avx512/inc_one.spasm"),
        "
        .arch x86_64_avx512
        mov    rax, [rdi]
        movsxd rcx, esi
        mov    edx, [rax + rcx*4]
        add    edx, 10
        mov    [rax + rcx*4], edx
        ret
        ",
    )
    .unwrap();
    let blob = Pack::pack_dir(&tmp, PackCodec::Lz4, true).unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
    let pack = Pack::from_bytes(blob).unwrap();
    let bc = pack
        .assemble_kernel(dev.arch().unwrap(), "inc_one.spasm", None)
        .unwrap();
    let kern = dev.load_kernel(&bc).unwrap();

    let n = 64usize;
    let src_buf = dev.alloc_buffer(n * 4).unwrap();
    let dst_buf = dev.alloc_buffer(n * 4).unwrap();
    let init: Vec<u8> = (0..n as u32).flat_map(|v| v.to_le_bytes()).collect();
    src_buf.upload(0, &init).unwrap();

    // Copy src -> dst via Copy queue + Event sync
    dq.copy(dst_buf.gpu_va(), src_buf.gpu_va(), n * 4).unwrap();
    dq.record_event(&ev).unwrap();
    cq.wait_event(&ev).unwrap();

    // Capture a 2-dispatch sequence into a CmdBuf, then replay it once more (4 dispatches total)
    let ka = dst_buf.gpu_va().to_le_bytes();
    cq.capture_begin().unwrap();
    cq.dispatch_async(&kern, [n as u32, 1, 1], [1, 1, 1], 0, Some(&ka))
        .unwrap();
    cq.dispatch_async(&kern, [n as u32, 1, 1], [1, 1, 1], 0, Some(&ka))
        .unwrap();
    let cmdbuf = cq.capture_end().unwrap().expect("should capture 2 dispatches");
    assert_eq!(cmdbuf.dispatch_count(), 2);

    cq.replay(&cmdbuf).unwrap();
    cq.sync(5000).unwrap();

    let delta = if dev.arch().unwrap() == Arch::X86_64Avx512 {
        10u32
    } else {
        1u32
    };
    let mut raw = vec![0u8; n * 4];
    dst_buf.download(0, &mut raw).unwrap();
    for i in 0..n {
        let got = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(got, (i as u32) + 4 * delta, "mismatch at {i}");
    }
}
