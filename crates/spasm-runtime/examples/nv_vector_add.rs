//! End-to-end Turing (`sm_75`) bring-up test using `spasm-isa` + `spasm-runtime`:
//! 1. Discovers the NVIDIA GPU via `/dev/nvidiactl` (no `libcuda.so`).
//! 2. Assembles two Turing `sm_75` SASS kernels (`vector_add` + `bra_loop_sum`).
//! 3. Allocates VRAM + HostCoherent buffers, uploads via `QueueKind::Copy` (`TURING_DMA_COPY_A`),
//!    synchronizes with a GPU-side `Event` (zero host stall), runs compute via QMD v2.3 +
//!    `TURING_USERMODE_A` doorbell, downloads back, and verifies every element.

use spasm_isa::{assemble, Arch};
use spasm_runtime::{Context, MemKind, QueueKind};
use std::time::Instant;

const SM75_VECTOR_ADD: &str = r#"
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

const SM75_BRA_LOOP: &str = r#"
.arch sm75
.kernarg 32
    ; Each thread computes sum_{k=0..iters-1} (gid + k) via a BRA loop and stores u32 to out[gid].
    S2R R0, SR_TID.X
    S2R R1, SR_CTAID.X
    MOV R2, c[0][0x10]
    IMAD R0, R1, R2, R0
    ISETP.GE.U32.AND P0, PT, R0, c[0][0x08], PT
    @P0 EXIT
    MOV R4, c[0][0x00]
    MOV R5, c[0][0x04]
    MOV R6, c[0][0x0C] ; iters
    MOV R7, 0          ; acc
    MOV R8, 0          ; k
loop:
    IADD3 R9, R0, R8, RZ
    IADD3 R7, R7, R9, RZ
    IADD3 R8, R8, 1, RZ
    ISETP.LT.U32.AND P1, PT, R8, R6, PT
    @P1 BRA loop
    IMAD.WIDE.U32 R4, R0, 4, R4
    STG.E.SYS [R4.64], R7
    EXIT
"#;

fn main() {
    let ctx = Context::new().expect("Context::new failed");
    println!("Discovered {} SPASM device(s):", ctx.gpus().len());
    let mut nv_idx = None;
    for (i, g) in ctx.gpus().iter().enumerate() {
        let avail = ctx.available_vram_bytes(i).unwrap_or(0);
        println!(
            "  [{i}] {} | arch={:?} | pci={} | SMs/CUs={} | VRAM={:.2} GiB (avail {:.2} GiB) | L2={} KiB",
            g.name,
            g.arch(),
            g.pci_bus_id(),
            g.cu_count,
            g.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            avail as f64 / (1024.0 * 1024.0 * 1024.0),
            g.l2_bytes / 1024
        );
        if g.is_nvidia() && nv_idx.is_none() {
            nv_idx = Some(i);
        }
    }

    let idx = nv_idx.expect("no NVIDIA GPU discovered");
    let dev = ctx.open_device(idx).expect("open_device failed");
    let mut comp_q = dev
        .create_queue_kind(QueueKind::Compute)
        .expect("create compute queue failed");
    let mut copy_q = dev
        .create_queue_kind(QueueKind::Copy)
        .expect("create copy queue failed");
    let ev_up = dev.create_event().expect("create event failed");
    let ev_done = dev.create_event().expect("create event failed");

    // --- Test 1: vector_add (65,536 floats) with VRAM + DMA + Event sync ---
    let n: u32 = 65536;
    let wg: u16 = 256;
    let grid: u32 = n.div_ceil(wg as u32);
    let bytes = (n as usize) * 4;

    let bc_add = assemble(SM75_VECTOR_ADD, Some(Arch::NvTuringSm75)).expect("assemble vector_add");
    let kern_add = dev.load_kernel(&bc_add).expect("load vector_add");

    let host_a = dev.alloc_buffer_ex(bytes, MemKind::HostCoherent).unwrap();
    let host_b = dev.alloc_buffer_ex(bytes, MemKind::HostCoherent).unwrap();
    let host_c = dev.alloc_buffer_ex(bytes, MemKind::HostCoherent).unwrap();
    let dev_a = dev.alloc_buffer_ex(bytes, MemKind::Device).unwrap();
    let dev_b = dev.alloc_buffer_ex(bytes, MemKind::Device).unwrap();
    let dev_c = dev.alloc_buffer_ex(bytes, MemKind::Device).unwrap();

    let a_in: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 100.0).collect();
    let b_in: Vec<f32> = (0..n).map(|i| ((n - i) as f32) * 0.25 + 7.5).collect();
    host_a
        .upload(0, unsafe {
            std::slice::from_raw_parts(a_in.as_ptr() as *const u8, bytes)
        })
        .unwrap();
    host_b
        .upload(0, unsafe {
            std::slice::from_raw_parts(b_in.as_ptr() as *const u8, bytes)
        })
        .unwrap();
    host_c.memset(0, 0, bytes).unwrap();

    let mut args = [0u8; 32];
    args[0..8].copy_from_slice(&dev_a.gpu_va().to_le_bytes());
    args[8..16].copy_from_slice(&dev_b.gpu_va().to_le_bytes());
    args[16..24].copy_from_slice(&dev_c.gpu_va().to_le_bytes());
    args[24..28].copy_from_slice(&n.to_le_bytes());
    args[28..32].copy_from_slice(&(wg as u32).to_le_bytes());

    let t0 = Instant::now();
    copy_q.copy(dev_a.gpu_va(), host_a.gpu_va(), bytes).unwrap();
    copy_q.copy(dev_b.gpu_va(), host_b.gpu_va(), bytes).unwrap();
    copy_q.record_event(&ev_up).unwrap();

    comp_q.wait_event(&ev_up).unwrap();
    comp_q
        .dispatch_async_ex(&kern_add, [grid, 1, 1], [wg, 1, 1], 0, Some(&args), true, false)
        .unwrap();
    comp_q.record_event(&ev_done).unwrap();

    copy_q.wait_event(&ev_done).unwrap();
    copy_q.copy(host_c.gpu_va(), dev_c.gpu_va(), bytes).unwrap();
    copy_q.sync(5_000).unwrap();
    let elapsed_us = t0.elapsed().as_micros();

    let mut c_out = vec![0f32; n as usize];
    host_c
        .download(0, unsafe {
            std::slice::from_raw_parts_mut(c_out.as_mut_ptr() as *mut u8, bytes)
        })
        .unwrap();

    let mut errs = 0usize;
    for i in 0..(n as usize) {
        let exp = a_in[i] + b_in[i];
        if (c_out[i] - exp).abs() > 1e-4 {
            if errs < 5 {
                eprintln!("vector_add mismatch [{i}]: got {} exp {exp}", c_out[i]);
            }
            errs += 1;
        }
    }
    assert_eq!(errs, 0, "vector_add failed with {errs} mismatches");
    println!(
        "PASS: vector_add ({n} floats, VRAM + DMA + Event + QMD) in {elapsed_us} us (c[0]={}, c[65535]={})",
        c_out[0],
        c_out[(n - 1) as usize]
    );

    // --- Test 2: BRA loop kernel (tests backward branch + IADD3 + auto-scheduler) ---
    let n2: u32 = 4096;
    let iters: u32 = 16;
    let bc_loop = assemble(SM75_BRA_LOOP, Some(Arch::NvTuringSm75)).expect("assemble bra_loop");
    let kern_loop = dev.load_kernel(&bc_loop).expect("load bra_loop");
    let out_buf = dev
        .alloc_buffer_ex((n2 as usize) * 4, MemKind::HostCoherent)
        .unwrap();
    out_buf.memset(0, 0, (n2 as usize) * 4).unwrap();

    let mut args2 = [0u8; 32];
    args2[0..8].copy_from_slice(&out_buf.gpu_va().to_le_bytes());
    args2[8..12].copy_from_slice(&n2.to_le_bytes());
    args2[12..16].copy_from_slice(&iters.to_le_bytes());
    args2[16..20].copy_from_slice(&(wg as u32).to_le_bytes());

    comp_q
        .dispatch_sync(&kern_loop, [n2.div_ceil(wg as u32), 1, 1], [wg, 1, 1], Some(&args2), 5_000)
        .unwrap();

    let mut u_out = vec![0u32; n2 as usize];
    out_buf
        .download(0, unsafe {
            std::slice::from_raw_parts_mut(u_out.as_mut_ptr() as *mut u8, (n2 as usize) * 4)
        })
        .unwrap();

    for i in 0..(n2 as usize) {
        let g = i as u32;
        let exp = (0..iters).map(|k| g + k).sum::<u32>();
        assert_eq!(u_out[i], exp, "bra_loop mismatch at [{i}]");
    }
    println!(
        "PASS: bra_loop ({n2} threads x {iters} iters) out[0]={} out[4095]={}",
        u_out[0],
        u_out[(n2 - 1) as usize]
    );
}
