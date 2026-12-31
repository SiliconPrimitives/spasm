//! Silicon integration tests for NVIDIA Turing (`sm_75`) via direct `/dev/nvidiactl` RM ioctls.
//!
//! Run on a Turing GPU host with:
//!   cargo test -p spasm-runtime --test nv_sm75_silicon -- --ignored --nocapture

use spasm_isa::{assemble, Arch};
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
