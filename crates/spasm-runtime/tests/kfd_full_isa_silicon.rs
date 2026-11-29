//! Real RDNA4 silicon verification test for newly added GFX12 ISA formats:
//! SOPK, VOPD dual-issue, DPP16, DPP8, VOP3 modifiers (`-|abs|` + `clamp`),
//! VOP3P packed FP16 (`v_pk_add_f16`), True16 `.l`/`.h` (`v_add_f16`), and `v_cvt_f32_ubyte0`.
//!
//! Strictly targets device index 1 (`SPASM1`) to avoid the display GPU (`SPASM0`).

use spasm_isa::assemble;
use spasm_runtime::Context;

#[test]
#[ignore = "requires RDNA4 KFD hardware (targets SPASM1 / device index 1)"]
fn kfd_rdna4_full_isa_silicon_smoke() {
    let ctx = Context::new().expect("open /dev/kfd");
    assert!(
        ctx.gpus().len() >= 2,
        "need at least 2 GPUs so we can safely target device index 1 (SPASM1)"
    );
    let dev = ctx.open_device(1).expect("open SPASM1 (device 1)");
    let mut queue = dev.create_queue().expect("create AQL queue on SPASM1");

    // 8 output u32 slots per lane for 32 lanes (1 wave32 = 1024 bytes).
    let out_buf = dev.alloc_buffer(32 * 8 * 4).expect("alloc output buffer");
    out_buf.memset(0, 0, 32 * 8 * 4).expect("zero output buffer");

    let src = r#"
        .arch gfx1201
        .kernarg 8

        ; Load output buffer base pointer into s[4:5]
        s_load_b64          s[4:5], s[0:1], 0x0 scope:SCOPE_SYS
        s_wait_kmcnt        0

        ; 1. SOPK: s10 = 1000 (0x03e8)
        s_movk_i32          s10, 0x03e8

        ; Prepare float(tid) in v1, 10.0 in v3, 2.0 in v4
        v_cvt_f32_u32       v1, v0
        v_mov_b32           v3, 0x41200000      ; 10.0f
        v_mov_b32           v4, 2.0

        ; 2. VOPD dual-issue (opposite dst parity: v2 even, v5 odd):
        ;    v2 = tid + 10.0, v5 = tid * 2.0
        v_dual_add_f32      v2, v1, v3 :: v_dual_mul_f32 v5, v1, v4

        ; 3. DPP16: swap adjacent lanes within each quad (tid ^ 1)
        v_mov_b32_dpp       v6, v0 quad_perm:[1,0,3,2]

        ; 4. DPP8: reverse lanes within each 8-lane group
        v_mov_b32_dpp       v7, v0 dpp8:[7,6,5,4,3,2,1,0]

        ; 5. VOP3 modifiers: v8 = clamp(-|tid| + 4.0, 0.0, 1.0)
        v_add_f32_e64       v8, -|v1|, 4.0 clamp

        ; 6. VOP3P packed FP16: (1.0h, 2.0h) + (3.0h, 4.0h) = (4.0h, 6.0h)
        ;    1.0h = 0x3c00, 2.0h = 0x4000 -> 0x40003c00
        ;    3.0h = 0x4200, 4.0h = 0x4400 -> 0x44004200
        ;    expected: 4.0h (0x4400) in lo, 6.0h (0x4600) in hi -> 0x46004400
        v_mov_b32           v10, 0x40003c00
        v_mov_b32           v11, 0x44004200
        v_pk_add_f16        v9, v10, v11

        ; 7. True16 .l / .h: v14.l = 1.0h + 2.0h = 3.0h (0x4200)
        v_mov_b32           v14, 0
        v_add_f16           v14.l, v10.l, v10.h

        ; 8. VOP1 v_cvt_f32_ubyte0 + SOPK s10: v12 = float(0x07) = 7.0f, plus s10 in slot 7
        v_mov_b32           v13, 0x04030207
        v_cvt_f32_ubyte0    v12, v13
        v_mov_b32           v15, s10

        ; Store 8 DWORDs per lane at byte offset = tid * 32
        v_lshlrev_b32       v20, 5, v0
        global_store_b32    v20, v2,  s[4:5] offset:0  scope:SCOPE_SYS
        global_store_b32    v20, v5,  s[4:5] offset:4  scope:SCOPE_SYS
        global_store_b32    v20, v6,  s[4:5] offset:8  scope:SCOPE_SYS
        global_store_b32    v20, v7,  s[4:5] offset:12 scope:SCOPE_SYS
        global_store_b32    v20, v8,  s[4:5] offset:16 scope:SCOPE_SYS
        global_store_b32    v20, v9,  s[4:5] offset:20 scope:SCOPE_SYS
        global_store_b32    v20, v14, s[4:5] offset:24 scope:SCOPE_SYS
        global_store_b32    v20, v15, s[4:5] offset:28 scope:SCOPE_SYS
        s_wait_storecnt     0
        s_endpgm
    "#;

    let bc = assemble(src, None).expect("assemble full-ISA silicon kernel");
    let kernel = dev.load_kernel(&bc).expect("load kernel on SPASM1");

    let kernarg = out_buf.gpu_va().to_le_bytes();
    queue
        .dispatch_sync(&kernel, [32, 1, 1], [32, 1, 1], Some(&kernarg), 5_000)
        .expect("dispatch full-ISA kernel on SPASM1");

    let mut raw = vec![0u8; 32 * 8 * 4];
    out_buf.download(0, &mut raw).expect("download output");

    for lane in 0u32..32 {
        let base = (lane as usize) * 8;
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
    }
}
