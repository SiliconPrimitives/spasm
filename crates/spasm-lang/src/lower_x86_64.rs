//! `.spcl` -> x86-64 (`x86_64_avx512` `W=16`, `x86_64_avx2` `W=8`, `x86_64` `W=4`) `.spasm` lowering.
//!
//! System V AMD64 ABI (matching `crates/spasm-runtime/src/cpu.rs`):
//! - `rdi`: kernarg pointer (`*const u8`) -> saved in `r12`
//! - `esi`: `gid.x` (`u32`) -> stored in `[rbp - 48]`
//! - `edx`: `gid.y` (`u32`) -> stored in `[rbp - 56]`
//! - `ecx`: `gid.z` (`u32`) -> stored in `[rbp - 64]`
//! - `r8d`: `gdim.x` (`u32`) -> stored in `[rbp - 72]`
//! - `r9d`: `gdim.y` (`u32`) -> stored in `[rbp - 80]`
//!
//! Storage layout:
//! - Callee-saved GPRs pushed: `rbp`, `rbx`, `r12`, `r13`, `r14`, `r15` (48 bytes; `[rbp - 40]` is `r15`).
//! - Scalar variables & AVX-512 masks live in 8-byte stack slots `[rbp - off]` (unlimited locals,
//!   zero GPR pressure; L1-cached with 1-cycle store-to-load forwarding).
//! - Vector variables (`vec<T>`) & AVX2 masks live directly in SIMD registers (`zmm4..zmm31` on
//!   AVX-512, `ymm4..ymm15` on AVX2, `xmm4..xmm15` on baseline), with `0..3` reserved as scratch.
//! - `lane_id()` vector `[0, 1, ..., W-1]` is initialized once on stack at `[rbp - 144]` (64 bytes)
//!   whenever needed.

use crate::ast::*;
use crate::lower_rdna::expand_asm_placeholders;
use crate::typeck::{select_asm_target, CheckedProgram};
use crate::LangError;
use spasm_isa::Arch;
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Debug, Clone, Copy)]
enum Loc {
    /// 8-byte stack slot at `[rbp - off]` (holds u8..u64, f32, ptr, bool, or AVX-512 mask bitfield).
    Slot(u32),
    /// Vector register index (`zmm{idx}` / `ymm{idx}` / `xmm{idx}`).
    VReg(u8),
    /// Spilled full-width vector on stack at `[rbp - off]` (64 bytes reserved).
    VSlot(u32),
}

const SLOT_GIDX: u32 = 48;
const SLOT_GIDY: u32 = 56;
const SLOT_GIDZ: u32 = 64;
const SLOT_GDIMX: u32 = 72;
const SLOT_GDIMY: u32 = 80;
const SLOT_LANE_VEC: u32 = 144; // 64 bytes: [rbp - 144 .. rbp - 80]
const SLOT_GATHER_OFF: u32 = 208; // 64 bytes: [rbp - 208 .. rbp - 144]
const SLOT_GATHER_VAL: u32 = 272; // 64 bytes: [rbp - 272 .. rbp - 208]
const SLOT_GATHER_OFF_HI: u32 = 336; // 64 bytes: [rbp - 336 .. rbp - 272]
const SLOT_VEC4_0: u32 = 400; // 64 bytes: [rbp - 400 .. rbp - 336]
const SLOT_VEC4_1: u32 = 464; // 64 bytes: [rbp - 464 .. rbp - 400]
const SLOT_VEC4_2: u32 = 528; // 64 bytes: [rbp - 528 .. rbp - 464]
const SLOT_VEC4_3: u32 = 592; // 64 bytes: [rbp - 592 .. rbp - 528]

const ASM_GPRS: &[(&str, &str)] = &[
    ("r8", "r8d"),
    ("r9", "r9d"),
    ("r10", "r10d"),
    ("r11", "r11d"),
    ("rcx", "ecx"),
    ("rdx", "edx"),
    ("rsi", "esi"),
    ("rdi", "edi"),
    ("rbx", "ebx"),
    ("r13", "r13d"),
    ("r14", "r14d"),
    ("r15", "r15d"),
];

struct X86Lower<'a> {
    arch: Arch,
    prog: &'a CheckedProgram,
    body_out: String,
    // Stack slot watermark (positive offset from rbp, grows by 8)
    lds_base_off: u32,
    perm_slot: u32,
    temp_slot: u32,
    max_slot: u32,
    // Vector register watermark (4..max_vreg)
    perm_v: u8,
    temp_v: u8,
    max_vreg: u8,
    uses_lane_id: bool,
    scopes: Vec<HashMap<String, (Loc, Type)>>,
    next_label: u32,
}

pub fn lower_to_x86_64(prog: &CheckedProgram, arch: Arch) -> Result<String, LangError> {
    let max_vreg = if arch == Arch::X86_64Avx512 { 32 } else { 16 };
    // Reserve `prog.lds_bytes` on the stack at `[rbp - lds_base_off .. rbp - SLOT_VEC4_3)`
    let lds_base_off = SLOT_VEC4_3 + ((prog.lds_bytes + 15) & !15);
    let first_slot = lds_base_off + 8;
    let mut ctx = X86Lower {
        arch,
        prog,
        body_out: String::with_capacity(4096),
        lds_base_off,
        perm_slot: first_slot,
        temp_slot: first_slot,
        max_slot: first_slot,
        perm_v: 4,
        temp_v: 4,
        max_vreg,
        uses_lane_id: false,
        scopes: vec![HashMap::new()],
        next_label: 0,
    };
    ctx.emit_body()?;
    Ok(ctx.assemble_full())
}

impl<'a> X86Lower<'a> {
    fn is_avx512(&self) -> bool {
        self.arch == Arch::X86_64Avx512
    }

    fn is_avx2(&self) -> bool {
        self.arch == Arch::X86_64Avx2
    }

    fn width(&self) -> u32 {
        match self.arch {
            Arch::X86_64Avx512 => 16,
            Arch::X86_64Avx2 => 8,
            _ => 4,
        }
    }

    fn vreg(&self, idx: u8) -> String {
        match self.arch {
            Arch::X86_64Avx512 => format!("zmm{idx}"),
            Arch::X86_64Avx2 => format!("ymm{idx}"),
            _ => format!("xmm{idx}"),
        }
    }

    fn vmov_int(&self) -> &'static str {
        if self.is_avx512() {
            "vmovdqu32"
        } else {
            "vmovdqu"
        }
    }

    fn half_vreg(&self, idx: u8) -> String {
        match self.arch {
            Arch::X86_64Avx512 => format!("ymm{idx}"),
            _ => format!("xmm{idx}"),
        }
    }

    fn emit_vbroadcast_f32(&mut self, v_idx: u8, bits: u32) {
        let rv = self.vreg(v_idx);
        self.line(format!("mov eax, 0x{bits:08x}"));
        self.line(format!("vmovd xmm{v_idx}, eax"));
        self.line(format!("vbroadcastss {rv}, xmm{v_idx}"));
    }

    fn emit_vbroadcast_i32(&mut self, v_idx: u8, bits: u32) {
        let rv = self.vreg(v_idx);
        self.line(format!("mov eax, 0x{bits:08x}"));
        self.line(format!("vmovd xmm{v_idx}, eax"));
        self.line(format!("vpbroadcastd {rv}, xmm{v_idx}"));
    }

    /// Narrow `f32`/`u16`/`i16` vector `src_v` into half-width `half_vreg(dst_half)`.
    /// May clobber `vreg(0)`, `vreg(1)`, `vreg(2)`, and `SLOT_GATHER_OFF`/`SLOT_GATHER_VAL` on AVX2.
    fn emit_narrow_half_x86(&mut self, dst_half: u8, src_v: u8, elem: ScalarType) {
        let rs = self.vreg(src_v);
        let rh = self.half_vreg(dst_half);
        match elem {
            ScalarType::F16 => {
                // imm8 = 4: round-to-nearest-even
                self.line(format!("vcvtps2ph {rh}, {rs}, 4"));
            }
            ScalarType::BF16 => {
                let (r0, r1, r2) = (self.vreg(0), self.vreg(1), self.vreg(2));
                let and_op = if self.is_avx512() { "vpandd" } else { "vpand" };
                self.line(format!("vpsrld {r1}, {rs}, 16"));
                self.emit_vbroadcast_i32(2, 1);
                self.line(format!("{and_op} {r1}, {r1}, {r2}"));
                self.emit_vbroadcast_i32(2, 0x7fff);
                self.line(format!("vpaddd {r0}, {rs}, {r2}"));
                self.line(format!("vpaddd {r0}, {r0}, {r1}"));
                self.line(format!("vpsrld {r0}, {r0}, 16"));
                if self.is_avx512() {
                    self.line(format!("vpmovdw {rh}, {r0}"));
                } else {
                    // Spill 32-bit lanes and pack low 16 bits into [rbp - SLOT_GATHER_VAL]
                    let mov_int = self.vmov_int();
                    self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {r0}"));
                    let w = self.width();
                    let lbl = self.new_label("pack_bf16");
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl}:"));
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                    self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*2], ax"));
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl}"));
                    self.line(format!("vmovdqu {rh}, [rbp - {SLOT_GATHER_VAL}]"));
                }
            }
            ScalarType::U16 | ScalarType::I16 => {
                if self.is_avx512() {
                    self.line(format!("vpmovdw {rh}, {rs}"));
                } else {
                    let mov_int = self.vmov_int();
                    self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {rs}"));
                    let w = self.width();
                    let lbl = self.new_label("pack_u16");
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl}:"));
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                    self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*2], ax"));
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl}"));
                    self.line(format!("vmovdqu {rh}, [rbp - {SLOT_GATHER_VAL}]"));
                }
            }
            _ => unreachable!(),
        }
    }

    /// Widen half-width `f16`/`bf16`/`u16`/`i16` in `half_vreg(src_half)` to full 32-bit lanes in `vreg(dst_v)`.
    fn emit_widen_half_x86(&mut self, dst_v: u8, src_half: u8, elem: ScalarType) {
        let rd = self.vreg(dst_v);
        let rh = self.half_vreg(src_half);
        match elem {
            ScalarType::F16 => self.line(format!("vcvtph2ps {rd}, {rh}")),
            ScalarType::BF16 => {
                self.line(format!("vpmovzxwd {rd}, {rh}"));
                self.line(format!("vpslld {rd}, {rd}, 16"));
            }
            ScalarType::U16 => self.line(format!("vpmovzxwd {rd}, {rh}")),
            ScalarType::I16 => self.line(format!("vpmovsxwd {rd}, {rh}")),
            _ => unreachable!(),
        }
    }

    /// Emit high-precision SIMD `2^x` from `vreg(src_v)` into `vreg(dst_v)`.
    /// Clobbers `vreg(0)`, `vreg(1)`, `vreg(2)`. (`src_v` may equal `dst_v` or `3`, NOT `0..=2`.)
    fn emit_vec_exp2(&mut self, dst_v: u8, src_v: u8) {
        let (rd, ra, r0, r1, r2) = (
            self.vreg(dst_v),
            self.vreg(src_v),
            self.vreg(0),
            self.vreg(1),
            self.vreg(2),
        );
        self.emit_vbroadcast_f32(1, 129.0f32.to_bits());
        self.line(format!("vminps {r0}, {r1}, {ra}"));
        self.emit_vbroadcast_f32(1, (-150.0f32).to_bits());
        self.line(format!("vmaxps {r0}, {r1}, {r0}"));
        self.line(format!("vcvtps2dq {r1}, {r0}"));
        self.line(format!("vcvtdq2ps {r2}, {r1}"));
        self.line(format!("vsubps {r0}, {r0}, {r2}"));
        // Degree-7 Taylor polynomial for 2^f on [-0.5, 0.5] -> max rel err < 9.1e-8 (< 0.8 ULP)
        self.emit_vbroadcast_f32(dst_v, 0x377f_e5fe); // c7 = (ln2)^7 / 7!
        for coeff in [
            0x3921_8489u32, // c6 = (ln2)^6 / 6!
            0x3aae_c3ffu32, // c5 = (ln2)^5 / 5!
            0x3c1d_955bu32, // c4 = (ln2)^4 / 4!
            0x3d63_5847u32, // c3 = (ln2)^3 / 3!
            0x3e75_fdf0u32, // c2 = (ln2)^2 / 2!
            0x3f31_7218u32, // c1 = ln2
            0x3f80_0000u32, // c0 = 1.0
        ] {
            self.emit_vbroadcast_f32(2, coeff);
            self.line(format!("vfmadd213ps {rd}, {r0}, {r2}"));
        }
        // Split 2^k = 2^(k/2) * 2^(k - k/2) so normals up to FLT_MAX, subnormals,
        // overflow (>= 128 -> +inf), and underflow (< -149 -> 0) all match IEEE-754.
        self.line(format!("vpsrad {r0}, {r1}, 1"));
        self.line(format!("vpsubd {r1}, {r1}, {r0}"));
        self.emit_vbroadcast_i32(2, 127);
        self.line(format!("vpaddd {r0}, {r0}, {r2}"));
        self.line(format!("vpslld {r0}, {r0}, 23"));
        self.line(format!("vpaddd {r1}, {r1}, {r2}"));
        self.line(format!("vpslld {r1}, {r1}, 23"));
        self.line(format!("vmulps {rd}, {rd}, {r0}"));
        self.line(format!("vmulps {rd}, {rd}, {r1}"));
    }

    /// Emit full-precision SIMD unary math (`sqrt`, `rsqrt`, `rcp`, `abs`, `exp2`, `exp`, `log2`,
    /// `tanh`, `sin`, `cos`) from `vreg(src_v)` into `vreg(dst_v)` (`dst_v` != `0..=3`, `src_v` may be `3` or >=4).
    fn emit_unary_f32_vec(&mut self, name: &str, dst_v: u8, src_v: u8) {
        let (rd, ra, r0, r1, r2, r3) = (
            self.vreg(dst_v),
            self.vreg(src_v),
            self.vreg(0),
            self.vreg(1),
            self.vreg(2),
            self.vreg(3),
        );
        match name {
            "sqrt" => self.line(format!("vsqrtps {rd}, {ra}")),
            "rsqrt" => {
                self.emit_vbroadcast_f32(0, 0x3f80_0000);
                self.line(format!("vsqrtps {rd}, {ra}"));
                self.line(format!("vdivps {rd}, {r0}, {rd}"));
            }
            "rcp" => {
                self.emit_vbroadcast_f32(0, 0x3f80_0000);
                self.line(format!("vdivps {rd}, {r0}, {ra}"));
            }
            "abs" => {
                self.emit_vbroadcast_i32(0, 0x7fff_ffff);
                self.line(format!("vandps {rd}, {ra}, {r0}"));
            }
            "exp2" => self.emit_vec_exp2(dst_v, src_v),
            "exp" => {
                self.emit_vbroadcast_f32(0, 0x3fb8_aa3b); // log2(e)
                self.line(format!("vmulps {r3}, {ra}, {r0}"));
                self.emit_vec_exp2(dst_v, 3);
            }
            "tanh" => {
                self.emit_vbroadcast_f32(0, 0x4120_0000); // 10.0
                self.line(format!("vminps {r3}, {ra}, {r0}"));
                self.emit_vbroadcast_f32(0, 0xc120_0000); // -10.0
                self.line(format!("vmaxps {r3}, {r3}, {r0}"));
                self.emit_vbroadcast_f32(0, 0x4038_aa3b); // 2 * log2(e)
                self.line(format!("vmulps {r3}, {r3}, {r0}"));
                self.emit_vec_exp2(dst_v, 3);
                self.emit_vbroadcast_f32(0, 0x3f80_0000); // 1.0
                self.line(format!("vsubps {r1}, {rd}, {r0}"));
                self.line(format!("vaddps {r2}, {rd}, {r0}"));
                self.line(format!("vdivps {rd}, {r1}, {r2}"));
            }
            "log2" => {
                // e = floor(log2(x)) in r1, m in [1, 2) in r0
                self.line(format!("vpsrld {r1}, {ra}, 23"));
                self.emit_vbroadcast_i32(2, 127);
                self.line(format!("vpsubd {r1}, {r1}, {r2}"));
                self.line(format!("vcvtdq2ps {r1}, {r1}"));
                self.emit_vbroadcast_i32(2, 0x007f_ffff);
                self.line(format!("vandps {r0}, {ra}, {r2}"));
                self.emit_vbroadcast_i32(2, 0x3f80_0000);
                self.line(format!("vorps {r0}, {r0}, {r2}"));
                // t = (m - 1) / (m + 1) in r0, t^2 in r3
                self.line(format!("vsubps {r3}, {r0}, {r2}"));
                self.line(format!("vaddps {r2}, {r0}, {r2}"));
                self.line(format!("vdivps {r0}, {r3}, {r2}"));
                self.line(format!("vmulps {r3}, {r0}, {r0}"));
                self.emit_vbroadcast_f32(dst_v, 0x3e86_4d42); // 2/(11*ln2)
                for coeff in [
                    0x3ea4_258au32, // 2/(9*ln2)
                    0x3ed3_0be6u32, // 2/(7*ln2)
                    0x3f13_bbcdu32, // 2/(5*ln2)
                    0x3f76_384fu32, // 2/(3*ln2)
                    0x4038_aa3bu32, // 2/ln2
                ] {
                    self.emit_vbroadcast_f32(2, coeff);
                    self.line(format!("vfmadd213ps {rd}, {r3}, {r2}"));
                }
                self.line(format!("vfmadd213ps {rd}, {r0}, {r1}"));
            }
            "sin" | "cos" => {
                // Cody-Waite 3-part range reduction by pi/2 into y in [-pi/4, pi/4]:
                //   ki = round(x * (2/pi)), y = ((x - ki*P1) - ki*P2) - ki*P3
                // Quadrant q = (ki + (cos ? 1 : 0)) & 3:
                //   bit 0 -> select cos(y) vs sin(y); bit 1 -> negate result.
                // Achieves < 8e-8 (< 0.67 ULP) max error across [-10000, 10000].
                self.line(format!("vmovups {r3}, {ra}"));
                self.emit_vbroadcast_f32(0, 0x3f22_f983); // 2/pi
                self.line(format!("vmulps {r1}, {r3}, {r0}"));
                self.line(format!("vcvtps2dq {r1}, {r1}")); // ki
                self.line(format!("vcvtdq2ps {r2}, {r1}")); // kf
                self.emit_vbroadcast_f32(0, 0x3fc9_0000); // P1 (8-bit mantissa)
                self.line(format!("vfnmadd231ps {r3}, {r2}, {r0}"));
                self.emit_vbroadcast_f32(0, 0x39fd_0000); // P2 (8-bit mantissa)
                self.line(format!("vfnmadd231ps {r3}, {r2}, {r0}"));
                self.emit_vbroadcast_f32(0, 0x35aa_2217); // P3 (full f32 remainder)
                self.line(format!("vfnmadd231ps {r3}, {r2}, {r0}"));
                if name == "cos" {
                    self.emit_vbroadcast_i32(0, 1);
                    self.line(format!("vpaddd {r1}, {r1}, {r0}"));
                }
                // r0 = y^2
                self.line(format!("vmulps {r0}, {r3}, {r3}"));
                // rd = sin(y) = y * (1 + y^2*(-1/3! + y^2*(1/5! + y^2*(-1/7! + y^2*(1/9!)))))
                self.emit_vbroadcast_f32(dst_v, 0x3638_ef1d); //  1/9!
                for coeff in [
                    0xb950_0d01u32, // -1/7!
                    0x3c08_8889u32, //  1/5!
                    0xbe2a_aaabu32, // -1/3!
                    0x3f80_0000u32, //  1
                ] {
                    self.emit_vbroadcast_f32(2, coeff);
                    self.line(format!("vfmadd213ps {rd}, {r0}, {r2}"));
                }
                self.line(format!("vmulps {rd}, {rd}, {r3}"));
                // r3 = cos(y) = 1 + y^2*(-1/2! + y^2*(1/4! + y^2*(-1/6! + y^2*(1/8! + y^2*(-1/10!)))))
                self.emit_vbroadcast_f32(3, 0xb493_f27e); // -1/10!
                for coeff in [
                    0x37d0_0d01u32, //  1/8!
                    0xbab6_0b61u32, // -1/6!
                    0x3d2a_aaabu32, //  1/4!
                    0xbf00_0000u32, // -1/2!
                    0x3f80_0000u32, //  1
                ] {
                    self.emit_vbroadcast_f32(2, coeff);
                    self.line(format!("vfmadd213ps {r3}, {r0}, {r2}"));
                }
                // Branchless select: (q & 1) != 0 ? cos(y) : sin(y), then flip sign if (q & 2) != 0
                let xor_op = if self.is_avx512() { "vpxord" } else { "vpxor" };
                let and_op = if self.is_avx512() { "vpandd" } else { "vpand" };
                self.line(format!("vpslld {r0}, {r1}, 31"));
                self.line(format!("vpsrad {r0}, {r0}, 31"));
                self.line(format!("{xor_op} {r3}, {r3}, {rd}"));
                self.line(format!("{and_op} {r3}, {r3}, {r0}"));
                self.line(format!("{xor_op} {rd}, {rd}, {r3}"));
                self.line(format!("vpslld {r0}, {r1}, 30"));
                self.emit_vbroadcast_i32(2, 0x8000_0000);
                self.line(format!("{and_op} {r0}, {r0}, {r2}"));
                self.line(format!("{xor_op} {rd}, {rd}, {r0}"));
            }
            "floor" | "ceil" | "trunc" => {
                let imm = match name {
                    "floor" => 0x09,
                    "ceil" => 0x0A,
                    _ => 0x0B,
                };
                let op = if self.is_avx512() {
                    "vrndscaleps"
                } else {
                    "vroundps"
                };
                self.line(format!("{op} {rd}, {ra}, {imm}"));
            }
            _ => unreachable!(),
        }
    }

    fn line(&mut self, s: impl AsRef<str>) {
        self.body_out.push_str("    ");
        self.body_out.push_str(s.as_ref());
        self.body_out.push('\n');
    }

    fn raw(&mut self, s: impl AsRef<str>) {
        self.body_out.push_str(s.as_ref());
        self.body_out.push('\n');
    }

    fn new_label(&mut self, prefix: &str) -> String {
        let id = self.next_label;
        self.next_label += 1;
        format!(".L_{prefix}_{id}")
    }

    fn reset_temps(&mut self) {
        self.temp_slot = self.perm_slot;
        self.temp_v = self.perm_v;
    }

    fn alloc_perm_vslot(&mut self) -> u32 {
        // `perm_slot` points to the base of the next 8-byte slot (`[rbp - perm_slot .. rbp - perm_slot + 8)`).
        // So 64 bytes below `rbp - perm_slot + 8` starts at `rbp - (perm_slot + 56)`.
        let base = self.perm_slot + 56;
        self.perm_slot += 64;
        self.max_slot = self.max_slot.max(self.perm_slot);
        if self.temp_slot < self.perm_slot {
            self.temp_slot = self.perm_slot;
        }
        base
    }

    fn alloc_perm(&mut self, ty: Type) -> Result<Loc, LangError> {
        let perm_v_cap = self.max_vreg.saturating_sub(7);
        let loc = match ty {
            Type::Vec(_) => {
                if self.perm_v < perm_v_cap {
                    let r = self.perm_v;
                    self.perm_v = r + 1;
                    Loc::VReg(r)
                } else {
                    Loc::VSlot(self.alloc_perm_vslot())
                }
            }
            Type::Mask if !self.is_avx512() => {
                // On AVX2 / baseline, masks live natively in vector registers (sign-bit per lane)
                if self.perm_v < perm_v_cap {
                    let r = self.perm_v;
                    self.perm_v = r + 1;
                    Loc::VReg(r)
                } else {
                    Loc::VSlot(self.alloc_perm_vslot())
                }
            }
            _ => {
                let s = self.perm_slot;
                self.perm_slot += 8;
                self.max_slot = self.max_slot.max(self.perm_slot);
                Loc::Slot(s)
            }
        };
        if self.temp_slot < self.perm_slot {
            self.temp_slot = self.perm_slot;
        }
        if self.temp_v < self.perm_v {
            self.temp_v = self.perm_v;
        }
        Ok(loc)
    }

    fn alloc_temp_slot(&mut self) -> u32 {
        let s = self.temp_slot;
        self.temp_slot += 8;
        self.max_slot = self.max_slot.max(self.temp_slot);
        s
    }

    fn alloc_temp_v(&mut self) -> Result<u8, LangError> {
        let r = self.temp_v;
        if r >= self.max_vreg {
            return Err(LangError::new(0, 0, "x86-64 temporary SIMD register limit exceeded"));
        }
        self.temp_v = r + 1;
        Ok(r)
    }

    fn lookup(&self, name: &str) -> Option<(Loc, Type)> {
        for sc in self.scopes.iter().rev() {
            if let Some(&v) = sc.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn bind(&mut self, name: &str, loc: Loc, ty: Type) {
        self.scopes
            .last_mut()
            .unwrap()
            .insert(name.to_owned(), (loc, ty));
    }

    fn assemble_full(&self) -> String {
        let mut out = String::with_capacity(self.body_out.len() + 512);
        let max_off = self.max_slot.max(self.perm_slot).max(self.temp_slot) + 128;
        // After `push rbp` + 5 callee-saved pushes = 48 bytes from entry rsp (which was 8 mod 16).
        // So rsp is currently 8 mod 16; subtracting `(frame - 40)` rounded so rsp is 16-byte aligned.
        let mut sub_bytes = max_off.saturating_sub(40);
        sub_bytes = ((sub_bytes + 15) & !15) + 8;

        let _ = writeln!(
            out,
            "; Generated by spasm-lang (.spcl -> .spasm)\n\
             ; kernel {} (kernarg_size={}, W={})\n\
             .arch {}\n",
            self.prog.kernel_name,
            self.prog.kernarg_size,
            self.width(),
            self.arch.model()
        );
        out.push_str("    push rbp\n");
        out.push_str("    mov rbp, rsp\n");
        out.push_str("    push rbx\n");
        out.push_str("    push r12\n");
        out.push_str("    push r13\n");
        out.push_str("    push r14\n");
        out.push_str("    push r15\n");
        let _ = writeln!(out, "    sub rsp, {sub_bytes}");
        out.push_str("    mov r12, rdi\n");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GIDX}], esi");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GIDY}], edx");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GIDZ}], ecx");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GDIMX}], r8d");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GDIMY}], r9d");

        if self.uses_lane_id {
            let w = self.width();
            out.push_str("    xor eax, eax\n");
            out.push_str(".L_init_lanes:\n");
            let _ = writeln!(out, "    mov [rbp - {SLOT_LANE_VEC} + rax*4], eax");
            out.push_str("    inc eax\n");
            let _ = writeln!(out, "    cmp eax, {w}");
            out.push_str("    jl .L_init_lanes\n");
        }

        out.push_str(&self.body_out);
        out.push_str(".L_epilogue:\n");
        if self.is_avx512() || self.is_avx2() {
            out.push_str("    vzeroupper\n");
        }
        let _ = writeln!(out, "    add rsp, {sub_bytes}");
        out.push_str("    pop r15\n");
        out.push_str("    pop r14\n");
        out.push_str("    pop r13\n");
        out.push_str("    pop r12\n");
        out.push_str("    pop rbx\n");
        out.push_str("    pop rbp\n");
        out.push_str("    ret\n");
        out
    }

    fn emit_body(&mut self) -> Result<(), LangError> {
        // Load referenced kernarg parameters into local slots (skipping unused/dead-branch params
        // so polymorphic kernels with `if const` struct variants never read past the smaller ABI).
        let used_idents = crate::ast::used_idents_in_stmts(&self.prog.body);
        for p in &self.prog.params {
            if !used_idents.contains(&p.name) {
                continue;
            }
            let loc = self.alloc_perm(p.ty)?;
            self.bind(&p.name, loc, p.ty);
            let Loc::Slot(slot) = loc else { unreachable!() };
            match p.ty {
                Type::Ptr(_) | Type::Scalar(ScalarType::U64 | ScalarType::I64) => {
                    self.line(format!("mov rax, [r12 + 0x{:x}]", p.offset));
                    self.line(format!("mov [rbp - {slot}], rax"));
                }
                Type::Scalar(ScalarType::U8 | ScalarType::Bool) => {
                    self.line(format!("movzx eax, byte ptr [r12 + 0x{:x}]", p.offset));
                    self.line(format!("mov [rbp - {slot}], eax"));
                }
                Type::Scalar(ScalarType::I8) => {
                    self.line(format!("movsx eax, byte ptr [r12 + 0x{:x}]", p.offset));
                    self.line(format!("mov [rbp - {slot}], eax"));
                }
                Type::Scalar(ScalarType::U16) => {
                    self.line(format!("movzx eax, word ptr [r12 + 0x{:x}]", p.offset));
                    self.line(format!("mov [rbp - {slot}], eax"));
                }
                Type::Scalar(ScalarType::I16) => {
                    self.line(format!("movsx eax, word ptr [r12 + 0x{:x}]", p.offset));
                    self.line(format!("mov [rbp - {slot}], eax"));
                }
                Type::Scalar(_) => {
                    self.line(format!("mov eax, [r12 + 0x{:x}]", p.offset));
                    self.line(format!("mov [rbp - {slot}], eax"));
                }
                _ => unreachable!(),
            }
        }
        self.lower_block(&self.prog.body)
    }

    fn lower_block(&mut self, stmts: &[Stmt]) -> Result<(), LangError> {
        let saved_slot = self.perm_slot;
        let saved_v = self.perm_v;
        self.scopes.push(HashMap::new());
        for st in stmts {
            self.reset_temps();
            self.lower_stmt(st)?;
        }
        self.scopes.pop();
        self.perm_slot = saved_slot;
        self.perm_v = saved_v;
        self.reset_temps();
        Ok(())
    }

    fn emit_move(&mut self, dst: Loc, src: Loc, ty: Type) {
        match (dst, src) {
            (Loc::Slot(d), Loc::Slot(s)) if d != s => {
                if matches!(ty, Type::Ptr(_) | Type::Scalar(ScalarType::U64 | ScalarType::I64)) {
                    self.line(format!("mov rax, [rbp - {s}]"));
                    self.line(format!("mov [rbp - {d}], rax"));
                } else {
                    self.line(format!("mov eax, [rbp - {s}]"));
                    self.line(format!("mov [rbp - {d}], eax"));
                }
            }
            (Loc::VReg(d), Loc::VReg(s)) if d != s => {
                let rd = self.vreg(d);
                let rs = self.vreg(s);
                self.line(format!("vmovups {rd}, {rs}"));
            }
            (Loc::VSlot(d), Loc::VReg(s)) => {
                let rs = self.vreg(s);
                self.line(format!("vmovups [rbp - {d}], {rs}"));
            }
            (Loc::VReg(d), Loc::VSlot(s)) => {
                let rd = self.vreg(d);
                self.line(format!("vmovups {rd}, [rbp - {s}]"));
            }
            (Loc::VSlot(d), Loc::VSlot(s)) if d != s => {
                let r0 = self.vreg(0);
                self.line(format!("vmovups {r0}, [rbp - {s}]"));
                self.line(format!("vmovups [rbp - {d}], {r0}"));
            }
            _ => {}
        }
    }

    fn lower_stmt(&mut self, st: &Stmt) -> Result<(), LangError> {
        match &st.kind {
            StmtKind::Shared(_) => {}
            StmtKind::Block(inner) => {
                self.lower_block(inner)?;
            }
            StmtKind::DeclUninit { name, ty } => {
                let dst = self.alloc_perm(*ty)?;
                self.bind(name, dst, *ty);
            }
            StmtKind::Let { name, ty, init, .. } => {
                let ty = ty.expect("typeck annotates let");
                let dst = self.alloc_perm(ty)?;
                self.reset_temps();
                let (src, _) = self.lower_expr(init, Some(ty))?;
                self.emit_move(dst, src, ty);
                self.bind(name, dst, ty);
            }
            StmtKind::LetQuad {
                names,
                elem_ty,
                init,
                ..
            } => {
                let elem = elem_ty.expect("typeck annotates LetQuad");
                let vty = Type::Vec(elem);
                let dsts = [
                    self.alloc_perm(vty)?,
                    self.alloc_perm(vty)?,
                    self.alloc_perm(vty)?,
                    self.alloc_perm(vty)?,
                ];
                self.reset_temps();
                let ExprKind::Call { name: cname, args } = &init.kind else {
                    unreachable!()
                };
                let (Loc::Slot(p), _) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let bufs = [SLOT_VEC4_0, SLOT_VEC4_1, SLOT_VEC4_2, SLOT_VEC4_3];
                let w = self.width();
                let r0 = self.vreg(0);
                match cname.as_str() {
                    "vload4" => {
                        self.line(format!("mov r9, [rbp - {p}]"));
                        let lbl = self.new_label("vld4");
                        self.line("xor ecx, ecx");
                        self.raw(format!("{lbl}:"));
                        self.line("mov rdx, rcx");
                        self.line("shl rdx, 4");
                        for (k, &b) in bufs.iter().enumerate() {
                            self.line(format!("mov eax, [r9 + rdx + {}]", k * 4));
                            self.line(format!("mov [rbp - {b} + rcx*4], eax"));
                        }
                        self.line("inc ecx");
                        self.line(format!("cmp ecx, {w}"));
                        self.line(format!("jl {lbl}"));
                    }
                    "vload4_masked" | "vgather4_masked" => {
                        let is_gather = cname == "vgather4_masked";
                        let (m_idx, fb_idx) = if is_gather { (2, 3) } else { (1, 2) };
                        if is_gather {
                            let (Loc::VReg(ov), _) =
                                self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?
                            else {
                                unreachable!()
                            };
                            let ro = self.vreg(ov);
                            let mov_int = self.vmov_int();
                            self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ro}"));
                        }
                        let (mloc, _) = self.lower_expr(&args[m_idx], Some(Type::Mask))?;
                        let (Loc::Slot(fb), _) =
                            self.lower_expr(&args[fb_idx], Some(Type::Scalar(elem)))?
                        else {
                            unreachable!()
                        };
                        if elem == ScalarType::F32 {
                            self.line(format!("vbroadcastss {r0}, [rbp - {fb}]"));
                        } else {
                            self.line(format!("vpbroadcastd {r0}, [rbp - {fb}]"));
                        }
                        for &b in &bufs {
                            self.line(format!("vmovups [rbp - {b}], {r0}"));
                        }
                        self.line(format!("mov r9, [rbp - {p}]"));
                        if self.is_avx512() {
                            let Loc::Slot(ms) = mloc else { unreachable!() };
                            self.line(format!("mov r10d, [rbp - {ms}]"));
                        } else {
                            let Loc::VReg(mv) = mloc else { unreachable!() };
                            let rm = self.vreg(mv);
                            self.line(format!("vmovmskps r10d, {rm}"));
                        }
                        let lbl = self.new_label("vld4m");
                        let lbl_skip = self.new_label("vld4m_skip");
                        self.line("xor ecx, ecx");
                        self.raw(format!("{lbl}:"));
                        self.line("test r10d, 1");
                        self.line(format!("jz {lbl_skip}"));
                        if is_gather {
                            self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                        } else {
                            self.line("mov rdx, rcx");
                            self.line("shl rdx, 4");
                        }
                        for (k, &b) in bufs.iter().enumerate() {
                            self.line(format!("mov eax, [r9 + rdx + {}]", k * 4));
                            self.line(format!("mov [rbp - {b} + rcx*4], eax"));
                        }
                        self.raw(format!("{lbl_skip}:"));
                        self.line("shr r10d, 1");
                        self.line("inc ecx");
                        self.line(format!("cmp ecx, {w}"));
                        self.line(format!("jl {lbl}"));
                    }
                    _ => unreachable!(),
                }
                for (k, &b) in bufs.iter().enumerate() {
                    self.line(format!("vmovups {r0}, [rbp - {b}]"));
                    self.emit_move(dsts[k], Loc::VReg(0), vty);
                    self.bind(&names[k], dsts[k], vty);
                }
            }
            StmtKind::Assign { name, value } => {
                let (dst, ty) = self.lookup(name).ok_or_else(|| {
                    LangError::new(st.span.line, st.span.col, format!("unknown var '{name}'"))
                })?;
                let (src, _) = self.lower_expr(value, Some(ty))?;
                self.emit_move(dst, src, ty);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let (Loc::Slot(cs), _) =
                    self.lower_expr(cond, Some(Type::Scalar(ScalarType::Bool)))?
                else {
                    unreachable!()
                };
                let lbl_else = self.new_label("else");
                let lbl_end = self.new_label("endif");
                self.line(format!("mov eax, [rbp - {cs}]"));
                self.line("test eax, eax");
                if else_body.is_empty() {
                    self.line(format!("jz {lbl_end}"));
                    self.lower_block(then_body)?;
                    self.raw(format!("{lbl_end}:"));
                } else {
                    self.line(format!("jz {lbl_else}"));
                    self.lower_block(then_body)?;
                    self.line(format!("jmp {lbl_end}"));
                    self.raw(format!("{lbl_else}:"));
                    self.lower_block(else_body)?;
                    self.raw(format!("{lbl_end}:"));
                }
            }
            StmtKind::For {
                var,
                start,
                end,
                step,
                unroll,
                body,
            } => {
                let (sloc, sty) = self.lower_expr(start, Some(Type::Scalar(ScalarType::U32)))?;
                let signed = matches!(sty, Type::Scalar(ScalarType::I32));
                let var_loc = self.alloc_perm(sty)?;
                let end_loc = self.alloc_perm(sty)?;
                let step_loc = self.alloc_perm(sty)?;
                self.emit_move(var_loc, sloc, sty);

                self.reset_temps();
                let (eloc, _) = self.lower_expr(end, Some(sty))?;
                self.emit_move(end_loc, eloc, sty);

                self.reset_temps();
                if let Some(se) = step {
                    let (stloc, _) = self.lower_expr(se, Some(sty))?;
                    self.emit_move(step_loc, stloc, sty);
                } else if let Loc::Slot(s) = step_loc {
                    self.line(format!("mov dword ptr [rbp - {s}], 1"));
                }

                let (Loc::Slot(vs), Loc::Slot(es), Loc::Slot(sts)) = (var_loc, end_loc, step_loc) else {
                    unreachable!()
                };
                let unroll_n = match unroll {
                    UnrollHint::Resolved(n) => (*n).max(1),
                    _ => 1,
                };
                let done_jcc = if signed { "jge" } else { "jae" };

                self.scopes.push(HashMap::new());
                self.bind(var, var_loc, sty);

                if unroll_n > 1 {
                    let Loc::Slot(nsts) = self.alloc_perm(sty)? else { unreachable!() };
                    self.line(format!("mov eax, [rbp - {sts}]"));
                    self.line(format!("imul eax, eax, {unroll_n}"));
                    self.line(format!("mov [rbp - {nsts}], eax"));

                    let lbl_main = self.new_label("for_unroll");
                    let lbl_tail = self.new_label("for_tail");
                    let lbl_done = self.new_label("endfor");
                    self.raw(format!("{lbl_main}:"));
                    self.line(format!("mov eax, [rbp - {vs}]"));
                    self.line(format!("cmp eax, [rbp - {es}]"));
                    self.line(format!("{done_jcc} {lbl_done}"));
                    self.line(format!("mov ecx, [rbp - {es}]"));
                    self.line("sub ecx, eax");
                    self.line(format!("cmp ecx, [rbp - {nsts}]"));
                    self.line(format!("{} {lbl_tail}", if signed { "jl" } else { "jb" }));

                    for _ in 0..unroll_n {
                        self.lower_block(body)?;
                        self.line(format!("mov eax, [rbp - {vs}]"));
                        self.line(format!("add eax, [rbp - {sts}]"));
                        self.line(format!("mov [rbp - {vs}], eax"));
                    }
                    self.line(format!("jmp {lbl_main}"));

                    self.raw(format!("{lbl_tail}:"));
                    self.line(format!("mov eax, [rbp - {vs}]"));
                    self.line(format!("cmp eax, [rbp - {es}]"));
                    self.line(format!("{done_jcc} {lbl_done}"));
                    self.lower_block(body)?;
                    self.line(format!("mov eax, [rbp - {vs}]"));
                    self.line(format!("add eax, [rbp - {sts}]"));
                    self.line(format!("mov [rbp - {vs}], eax"));
                    self.line(format!("jmp {lbl_tail}"));
                    self.raw(format!("{lbl_done}:"));
                } else {
                    let lbl_loop = self.new_label("for");
                    let lbl_done = self.new_label("endfor");
                    self.raw(format!("{lbl_loop}:"));
                    self.line(format!("mov eax, [rbp - {vs}]"));
                    self.line(format!("cmp eax, [rbp - {es}]"));
                    self.line(format!("{done_jcc} {lbl_done}"));
                    self.lower_block(body)?;
                    self.line(format!("mov eax, [rbp - {vs}]"));
                    self.line(format!("add eax, [rbp - {sts}]"));
                    self.line(format!("mov [rbp - {vs}], eax"));
                    self.line(format!("jmp {lbl_loop}"));
                    self.raw(format!("{lbl_done}:"));
                }
                self.scopes.pop();
            }
            StmtKind::While { cond, body } => {
                let lbl_loop = self.new_label("while");
                let lbl_done = self.new_label("endwhile");
                self.raw(format!("{lbl_loop}:"));
                self.reset_temps();
                let (Loc::Slot(cs), _) =
                    self.lower_expr(cond, Some(Type::Scalar(ScalarType::Bool)))?
                else {
                    unreachable!()
                };
                self.line(format!("mov eax, [rbp - {cs}]"));
                self.line("test eax, eax");
                self.line(format!("jz {lbl_done}"));
                self.lower_block(body)?;
                self.line(format!("jmp {lbl_loop}"));
                self.raw(format!("{lbl_done}:"));
            }
            StmtKind::Expr(e) => {
                let _ = self.lower_expr(e, None)?;
            }
            StmtKind::Asm(ab) => {
                if let Some(raw_asm) = select_asm_target(self.arch, &ab.targets) {
                    self.lower_asm_block(ab, raw_asm, st.span)?;
                } else if let Some(fb) = &ab.fallback {
                    self.lower_block(fb)?;
                } else {
                    return Err(LangError::new(
                        st.span.line,
                        st.span.col,
                        "no matching @target or @fallback in @asm",
                    ));
                }
            }
            StmtKind::Return(_) => {
                self.line("jmp .L_epilogue");
            }
            StmtKind::IfConst { .. } => unreachable!(),
        }
        Ok(())
    }

    fn lower_asm_block(&mut self, ab: &AsmBlock, raw_asm: &str, sp: Span) -> Result<(), LangError> {
        let mut subs: HashMap<String, String> = HashMap::new();
        let mut gpr_idx = 0usize;
        let mut writebacks: Vec<(u32, &'static str, bool, Option<u8>, Option<u8>)> = Vec::new(); // (slot, gpr_name, is64, opt_xmm, opt_vslot_vreg)

        let bind_var = |this: &mut Self,
                        name: &str,
                        is_inout: bool,
                        gpr_idx: &mut usize,
                        subs: &mut HashMap<String, String>,
                        writebacks: &mut Vec<(u32, &'static str, bool, Option<u8>, Option<u8>)>|
         -> Result<(), LangError> {
            let (loc, ty) = this.lookup(name).ok_or_else(|| {
                LangError::new(sp.line, sp.col, format!("@asm var '{name}' not in scope"))
            })?;
            match loc {
                Loc::VReg(v) => {
                    subs.insert(name.to_owned(), this.vreg(v));
                }
                Loc::VSlot(slot) => {
                    let tv = this.alloc_temp_v()?;
                    let rt = this.vreg(tv);
                    this.line(format!("vmovups {rt}, [rbp - {slot}]"));
                    subs.insert(name.to_owned(), rt);
                    if is_inout {
                        writebacks.push((slot, "", false, None, Some(tv)));
                    }
                }
                Loc::Slot(slot) => {
                    if ty == Type::Scalar(ScalarType::F32) {
                        let xv = this.alloc_temp_v()?;
                        this.line(format!("vmovss xmm{xv}, [rbp - {slot}]"));
                        subs.insert(name.to_owned(), format!("xmm{xv}"));
                        if is_inout {
                            writebacks.push((slot, "", false, Some(xv), None));
                        }
                    } else {
                        if *gpr_idx >= ASM_GPRS.len() {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                "@asm exceeds available scalar GPRs on x86-64",
                            ));
                        }
                        let (r64, r32) = ASM_GPRS[*gpr_idx];
                        *gpr_idx += 1;
                        let is64 = matches!(
                            ty,
                            Type::Ptr(_) | Type::Scalar(ScalarType::U64 | ScalarType::I64)
                        );
                        if is64 {
                            this.line(format!("mov {r64}, [rbp - {slot}]"));
                            subs.insert(name.to_owned(), r64.to_owned());
                        } else {
                            this.line(format!("mov {r32}, [rbp - {slot}]"));
                            subs.insert(name.to_owned(), r32.to_owned());
                        }
                        if is_inout {
                            writebacks.push((slot, if is64 { r64 } else { r32 }, is64, None, None));
                        }
                    }
                }
            }
            Ok(())
        };

        for name in &ab.inputs {
            bind_var(self, name, false, &mut gpr_idx, &mut subs, &mut writebacks)?;
        }
        for name in &ab.inouts {
            bind_var(self, name, true, &mut gpr_idx, &mut subs, &mut writebacks)?;
        }
        for i in 0..ab.scratch_s {
            if gpr_idx >= ASM_GPRS.len() {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    "@asm scratch(s=...) exceeds available x86-64 GPRs",
                ));
            }
            let (r64, _) = ASM_GPRS[gpr_idx];
            gpr_idx += 1;
            subs.insert(format!("s{i}"), r64.to_owned());
        }
        for i in 0..ab.scratch_v {
            let v = self.alloc_temp_v()?;
            subs.insert(format!("v{i}"), self.vreg(v));
        }
        for (k, (_, cv)) in &self.prog.consts {
            let val_s = match cv {
                ConstVal::Int(i) => i.to_string(),
                ConstVal::Float(f) => format!("0x{:08x}", f.to_bits()),
                ConstVal::Bool(b) => if *b { "1" } else { "0" }.to_owned(),
                ConstVal::Str(s) => s.clone(),
            };
            subs.entry(k.clone()).or_insert(val_s);
        }

        self.raw("    ; --- begin @asm ---");
        for raw_line in raw_asm.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let expanded = expand_asm_placeholders(trimmed, &subs, sp)?;
            if expanded.ends_with(':') {
                self.raw(expanded);
            } else {
                self.line(expanded);
            }
        }
        self.raw("    ; --- end @asm ---");

        for (slot, reg, _is64, opt_xmm, opt_vreg) in writebacks {
            if let Some(xv) = opt_xmm {
                self.line(format!("vmovss [rbp - {slot}], xmm{xv}"));
            } else if let Some(tv) = opt_vreg {
                let rt = self.vreg(tv);
                self.line(format!("vmovups [rbp - {slot}], {rt}"));
            } else {
                self.line(format!("mov [rbp - {slot}], {reg}"));
            }
        }
        Ok(())
    }

    fn lower_expr(&mut self, e: &Expr, hint: Option<Type>) -> Result<(Loc, Type), LangError> {
        let sp = e.span;
        match &e.kind {
            ExprKind::IntLit(v) => {
                let st = match hint {
                    Some(Type::Scalar(s)) if s.is_int() => s,
                    _ => ScalarType::U32,
                };
                let slot = self.alloc_temp_slot();
                if st.is_64bit() {
                    self.line(format!("mov rax, 0x{:x}", *v as u64));
                    self.line(format!("mov [rbp - {slot}], rax"));
                } else {
                    self.line(format!("mov eax, 0x{:x}", *v as u32));
                    self.line(format!("mov [rbp - {slot}], eax"));
                }
                Ok((Loc::Slot(slot), Type::Scalar(st)))
            }
            ExprKind::FloatLit(f) => {
                let slot = self.alloc_temp_slot();
                self.line(format!("mov eax, 0x{:08x}", f.to_bits()));
                self.line(format!("mov [rbp - {slot}], eax"));
                Ok((Loc::Slot(slot), Type::Scalar(ScalarType::F32)))
            }
            ExprKind::BoolLit(b) => {
                let slot = self.alloc_temp_slot();
                self.line(format!("mov dword ptr [rbp - {slot}], {}", if *b { 1 } else { 0 }));
                Ok((Loc::Slot(slot), Type::Scalar(ScalarType::Bool)))
            }
            ExprKind::StrLit(_) => unreachable!("string literals are compile-time only"),
            ExprKind::Ident(name) => {
                if let Some((loc, ty)) = self.lookup(name) {
                    if let Loc::VSlot(slot) = loc {
                        let tv = self.alloc_temp_v()?;
                        let rt = self.vreg(tv);
                        self.line(format!("vmovups {rt}, [rbp - {slot}]"));
                        return Ok((Loc::VReg(tv), ty));
                    }
                    return Ok((loc, ty));
                }
                if let Some((ConstType::Scalar(cty), cv)) = self.prog.consts.get(name) {
                    let cty = *cty;
                    let slot = self.alloc_temp_slot();
                    match cv {
                        ConstVal::Int(v) if cty.is_64bit() => {
                            self.line(format!("mov rax, 0x{:x}", *v as u64));
                            self.line(format!("mov [rbp - {slot}], rax"));
                        }
                        ConstVal::Int(v) => {
                            self.line(format!("mov eax, 0x{:x}", *v as u32));
                            self.line(format!("mov [rbp - {slot}], eax"));
                        }
                        ConstVal::Float(f) => {
                            self.line(format!("mov eax, 0x{:08x}", f.to_bits()));
                            self.line(format!("mov [rbp - {slot}], eax"));
                        }
                        ConstVal::Bool(b) => {
                            self.line(format!(
                                "mov dword ptr [rbp - {slot}], {}",
                                if *b { 1 } else { 0 }
                            ));
                        }
                        ConstVal::Str(_) => unreachable!(),
                    }
                    return Ok((Loc::Slot(slot), Type::Scalar(cty)));
                }
                Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("undeclared identifier '{name}'"),
                ))
            }
            ExprKind::Field { base, field } => {
                let slot = match (base.as_str(), field.as_str()) {
                    ("gid", "x") => SLOT_GIDX,
                    ("gid", "y") => SLOT_GIDY,
                    ("gid", "z") => SLOT_GIDZ,
                    ("gdim", "x") => SLOT_GDIMX,
                    ("gdim", "y") => SLOT_GDIMY,
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unknown field '{base}.{field}'"),
                        ))
                    }
                };
                Ok((Loc::Slot(slot), Type::Scalar(ScalarType::U32)))
            }
            ExprKind::Unary { op, expr } => {
                let (loc, ty) = self.lower_expr(expr, hint)?;
                match (op, ty) {
                    (UnOp::Neg, Type::Scalar(ScalarType::F32)) => {
                        let Loc::Slot(s) = loc else { unreachable!() };
                        let d = self.alloc_temp_slot();
                        self.line(format!("mov eax, [rbp - {s}]"));
                        self.line("xor eax, 0x80000000");
                        self.line(format!("mov [rbp - {d}], eax"));
                        Ok((Loc::Slot(d), ty))
                    }
                    (UnOp::Neg, Type::Scalar(ScalarType::I32)) => {
                        let Loc::Slot(s) = loc else { unreachable!() };
                        let d = self.alloc_temp_slot();
                        self.line(format!("mov eax, [rbp - {s}]"));
                        self.line("neg eax");
                        self.line(format!("mov [rbp - {d}], eax"));
                        Ok((Loc::Slot(d), ty))
                    }
                    (UnOp::Neg, Type::Scalar(ScalarType::I64)) => {
                        let Loc::Slot(s) = loc else { unreachable!() };
                        let d = self.alloc_temp_slot();
                        self.line(format!("mov rax, [rbp - {s}]"));
                        self.line("neg rax");
                        self.line(format!("mov [rbp - {d}], rax"));
                        Ok((Loc::Slot(d), ty))
                    }
                    (UnOp::Neg, Type::Vec(ScalarType::F32)) => {
                        let Loc::VReg(s) = loc else { unreachable!() };
                        let d = self.alloc_temp_v()?;
                        let (rd, rs, r0) = (self.vreg(d), self.vreg(s), self.vreg(0));
                        self.line(format!("vxorps {r0}, {r0}, {r0}"));
                        self.line(format!("vsubps {rd}, {r0}, {rs}"));
                        Ok((Loc::VReg(d), ty))
                    }
                    (UnOp::Neg, Type::Vec(ScalarType::I32)) => {
                        let Loc::VReg(s) = loc else { unreachable!() };
                        let d = self.alloc_temp_v()?;
                        let (rd, rs, r0) = (self.vreg(d), self.vreg(s), self.vreg(0));
                        let xor_op = if self.is_avx512() { "vpxord" } else { "vpxor" };
                        self.line(format!("{xor_op} {r0}, {r0}, {r0}"));
                        self.line(format!("vpsubd {rd}, {r0}, {rs}"));
                        Ok((Loc::VReg(d), ty))
                    }
                    (UnOp::Not, Type::Scalar(ScalarType::Bool)) => {
                        let Loc::Slot(s) = loc else { unreachable!() };
                        let d = self.alloc_temp_slot();
                        self.line(format!("mov eax, [rbp - {s}]"));
                        self.line("xor eax, 1");
                        self.line(format!("mov [rbp - {d}], eax"));
                        Ok((Loc::Slot(d), ty))
                    }
                    (UnOp::Not, Type::Mask) => {
                        if self.is_avx512() {
                            let Loc::Slot(s) = loc else { unreachable!() };
                            let d = self.alloc_temp_slot();
                            self.line(format!("mov eax, [rbp - {s}]"));
                            self.line("not eax");
                            self.line("and eax, 0xffff");
                            self.line(format!("mov [rbp - {d}], eax"));
                            Ok((Loc::Slot(d), Type::Mask))
                        } else {
                            let Loc::VReg(s) = loc else { unreachable!() };
                            let d = self.alloc_temp_v()?;
                            let (rd, rs, r0) = (self.vreg(d), self.vreg(s), self.vreg(0));
                            self.line(format!("vpcmpeqd {r0}, {r0}, {r0}"));
                            self.line(format!("vpxor {rd}, {rs}, {r0}"));
                            Ok((Loc::VReg(d), Type::Mask))
                        }
                    }
                    _ => Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported unary op {op:?} on {ty}"),
                    )),
                }
            }
            ExprKind::Cast { expr, ty: dst_ty } => {
                let (loc, src_ty) = self.lower_expr(expr, None)?;
                match (src_ty, *dst_ty) {
                    (Type::Ptr(_), Type::Ptr(dst_elem)) => Ok((loc, Type::Ptr(dst_elem))),
                    (_, Type::Scalar(dst_st)) | (_, Type::Vec(dst_st)) => {
                        self.lower_cast(loc, src_ty, dst_st, sp)
                    }
                    _ => Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("cannot cast {src_ty} to {dst_ty}"),
                    )),
                }
            }
            ExprKind::Binary { op, lhs, rhs } => self.lower_binary(*op, lhs, rhs, sp),
            ExprKind::Call { name, args } => self.lower_call(name, args, sp),
        }
    }

    fn lower_cast(
        &mut self,
        loc: Loc,
        src_ty: Type,
        dst_st: ScalarType,
        sp: Span,
    ) -> Result<(Loc, Type), LangError> {
        match src_ty {
            Type::Scalar(src_st) => {
                if src_st == dst_st {
                    return Ok((loc, Type::Scalar(dst_st)));
                }
                let Loc::Slot(s) = loc else { unreachable!() };
                let d = self.alloc_temp_slot();
                match (src_st, dst_st) {
                    (ScalarType::U32, ScalarType::U64 | ScalarType::I64) => {
                        self.line(format!("mov eax, [rbp - {s}]")); // zero-extends to rax
                        self.line(format!("mov [rbp - {d}], rax"));
                    }
                    (ScalarType::I32, ScalarType::U64 | ScalarType::I64) => {
                        self.line(format!("movsxd rax, [rbp - {s}]"));
                        self.line(format!("mov [rbp - {d}], rax"));
                    }
                    (ScalarType::U64 | ScalarType::I64, ScalarType::U32 | ScalarType::I32) => {
                        self.line(format!("mov eax, [rbp - {s}]"));
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    (ScalarType::U32, ScalarType::F32) => {
                        // Zero-extend u32 -> i64 so full 32-bit unsigned range converts accurately via vcvtsi2ss r64
                        self.line(format!("mov eax, [rbp - {s}]"));
                        self.line("vxorps xmm0, xmm0, xmm0");
                        self.line("vcvtsi2ss xmm0, xmm0, rax");
                        self.line(format!("vmovss [rbp - {d}], xmm0"));
                    }
                    (ScalarType::I32, ScalarType::F32) => {
                        self.line(format!("mov eax, [rbp - {s}]"));
                        self.line("vxorps xmm0, xmm0, xmm0");
                        self.line("vcvtsi2ss xmm0, xmm0, eax");
                        self.line(format!("vmovss [rbp - {d}], xmm0"));
                    }
                    (ScalarType::F32, ScalarType::I32) => {
                        self.line(format!("vmovss xmm0, [rbp - {s}]"));
                        self.line("vcvttss2si eax, xmm0");
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    (ScalarType::F32, ScalarType::U32) => {
                        self.line(format!("vmovss xmm0, [rbp - {s}]"));
                        self.line("vcvttss2si rax, xmm0");
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    (a, b) if a.is_int() && b.is_int() && !a.is_64bit() && !b.is_64bit() => {
                        self.line(format!("mov eax, [rbp - {s}]"));
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported cast {src_st} -> {dst_st} on x86-64"),
                        ));
                    }
                }
                Ok((Loc::Slot(d), Type::Scalar(dst_st)))
            }
            Type::Vec(src_st) => {
                if src_st == dst_st {
                    return Ok((loc, Type::Vec(dst_st)));
                }
                let Loc::VReg(s) = loc else { unreachable!() };
                let d = self.alloc_temp_v()?;
                let (rd, rs) = (self.vreg(d), self.vreg(s));
                match (src_st, dst_st) {
                    (ScalarType::I32 | ScalarType::U32, ScalarType::F32) => {
                        self.line(format!("vcvtdq2ps {rd}, {rs}"));
                    }
                    (ScalarType::F32, ScalarType::I32 | ScalarType::U32) => {
                        self.line(format!("vcvttps2dq {rd}, {rs}"));
                    }
                    (a, b) if a.is_int() && b.is_int() && !a.is_64bit() && !b.is_64bit() => {
                        self.line(format!("vmovups {rd}, {rs}"));
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported vector cast vec<{src_st}> -> vec<{dst_st}>"),
                        ));
                    }
                }
                Ok((Loc::VReg(d), Type::Vec(dst_st)))
            }
            _ => Err(LangError::new(sp.line, sp.col, format!("cannot cast {src_ty}"))),
        }
    }

    fn lower_binary(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        sp: Span,
    ) -> Result<(Loc, Type), LangError> {
        if op == BinOp::Add && matches!(rhs.kind, ExprKind::IntLit(0)) {
            return self.lower_expr(lhs, None);
        }
        let saved_temp_v = self.temp_v;
        let (lloc, lty) = self.lower_expr(lhs, None)?;

        // Pointer + integer element offset
        if let (BinOp::Add, Type::Ptr(elem)) = (op, lty) {
            let (Loc::Slot(ps), (rloc, rty)) =
                (lloc, self.lower_expr(rhs, Some(Type::Scalar(ScalarType::U32)))?)
            else {
                unreachable!()
            };
            let Loc::Slot(os) = rloc else { unreachable!() };
            let Type::Scalar(ost) = rty else { unreachable!() };
            let d = self.alloc_temp_slot();
            self.line(format!("mov rax, [rbp - {ps}]"));
            if ost.is_64bit() {
                self.line(format!("mov rcx, [rbp - {os}]"));
            } else if ost.is_signed() {
                self.line(format!("movsxd rcx, [rbp - {os}]"));
            } else {
                self.line(format!("mov ecx, [rbp - {os}]"));
            }
            match elem.size_bytes() {
                1 => self.line("add rax, rcx"),
                2 => self.line("lea rax, [rax + rcx*2]"),
                4 => self.line("lea rax, [rax + rcx*4]"),
                8 => self.line("lea rax, [rax + rcx*8]"),
                _ => unreachable!(),
            }
            self.line(format!("mov [rbp - {d}], rax"));
            return Ok((Loc::Slot(d), Type::Ptr(elem)));
        }

        let (rloc, rty) = self.lower_expr(rhs, Some(lty))?;

        // Mask logical ops
        if lty == Type::Mask && rty == Type::Mask {
            if self.is_avx512() {
                let (Loc::Slot(ls), Loc::Slot(rs)) = (lloc, rloc) else { unreachable!() };
                let d = self.alloc_temp_slot();
                self.line(format!("mov eax, [rbp - {ls}]"));
                match op {
                    BinOp::LogAnd => self.line(format!("and eax, [rbp - {rs}]")),
                    BinOp::LogOr => self.line(format!("or eax, [rbp - {rs}]")),
                    _ => return Err(LangError::new(sp.line, sp.col, "invalid mask operator")),
                }
                self.line(format!("mov [rbp - {d}], eax"));
                return Ok((Loc::Slot(d), Type::Mask));
            } else {
                let (Loc::VReg(lv), Loc::VReg(rv)) = (lloc, rloc) else { unreachable!() };
                let d = self.alloc_temp_v()?;
                let (rd, rl, rr) = (self.vreg(d), self.vreg(lv), self.vreg(rv));
                match op {
                    BinOp::LogAnd => self.line(format!("vpand {rd}, {rl}, {rr}")),
                    BinOp::LogOr => self.line(format!("vpor {rd}, {rl}, {rr}")),
                    _ => return Err(LangError::new(sp.line, sp.col, "invalid mask operator")),
                }
                return Ok((Loc::VReg(d), Type::Mask));
            }
        }

        // Vector / mixed scalar+vector ops
        if lty.is_vec() || rty.is_vec() {
            let elem = match (lty, rty) {
                (Type::Vec(e), _) | (_, Type::Vec(e)) => e,
                _ => unreachable!(),
            };
            let lv = self.ensure_vreg(lloc, elem)?;
            let rv = self.ensure_vreg(rloc, elem)?;

            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                let res = self.lower_vec_cmp(op, elem, lv, rv)?;
                if let Loc::VReg(res_v) = res.0 {
                    // Recycle temps allocated for lhs/rhs while keeping result at saved_temp_v
                    if res_v > saved_temp_v {
                        let rd = self.vreg(saved_temp_v);
                        let rs = self.vreg(res_v);
                        self.line(format!("vmovups {rd}, {rs}"));
                        self.temp_v = saved_temp_v + 1;
                        return Ok((Loc::VReg(saved_temp_v), res.1));
                    }
                } else {
                    self.temp_v = saved_temp_v;
                }
                return Ok(res);
            }

            // Recycle dead sub-expression vector temps: write result directly into saved_temp_v!
            self.temp_v = saved_temp_v;
            let d = self.alloc_temp_v()?;
            let (rd, rl, rr) = (self.vreg(d), self.vreg(lv), self.vreg(rv));
            match (op, elem) {
                (BinOp::Add, ScalarType::F32) => self.line(format!("vaddps {rd}, {rl}, {rr}")),
                (BinOp::Sub, ScalarType::F32) => self.line(format!("vsubps {rd}, {rl}, {rr}")),
                (BinOp::Mul, ScalarType::F32) => self.line(format!("vmulps {rd}, {rl}, {rr}")),
                (BinOp::Div, ScalarType::F32) => self.line(format!("vdivps {rd}, {rl}, {rr}")),
                (BinOp::Add, _) => self.line(format!("vpaddd {rd}, {rl}, {rr}")),
                (BinOp::Sub, _) => self.line(format!("vpsubd {rd}, {rl}, {rr}")),
                (BinOp::Mul, _) => self.line(format!("vpmulld {rd}, {rl}, {rr}")),
                (BinOp::BitAnd, _) => {
                    let mop = if self.is_avx512() { "vpandd" } else { "vpand" };
                    self.line(format!("{mop} {rd}, {rl}, {rr}"));
                }
                (BinOp::BitOr, _) => {
                    let mop = if self.is_avx512() { "vpord" } else { "vpor" };
                    self.line(format!("{mop} {rd}, {rl}, {rr}"));
                }
                (BinOp::BitXor, _) => {
                    let mop = if self.is_avx512() { "vpxord" } else { "vpxor" };
                    self.line(format!("{mop} {rd}, {rl}, {rr}"));
                }
                (BinOp::Shl, ScalarType::U32 | ScalarType::I32) => {
                    self.line(format!("vpsllvd {rd}, {rl}, {rr}"));
                }
                (BinOp::Shr, ScalarType::U32) => {
                    self.line(format!("vpsrlvd {rd}, {rl}, {rr}"));
                }
                (BinOp::Shr, ScalarType::I32) => {
                    self.line(format!("vpsravd {rd}, {rl}, {rr}"));
                }
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported vector binary op {op:?} on vec<{elem}>"),
                    ));
                }
            }
            return Ok((Loc::VReg(d), Type::Vec(elem)));
        }

        // Scalar ops
        let (Loc::Slot(ls), Loc::Slot(rs)) = (lloc, rloc) else { unreachable!() };
        let Type::Scalar(st) = lty else {
            return Err(LangError::new(sp.line, sp.col, format!("unsupported binary type {lty}")));
        };
        let d = self.alloc_temp_slot();

        if st == ScalarType::F32 {
            self.line(format!("vmovss xmm0, [rbp - {ls}]"));
            self.line(format!("vmovss xmm1, [rbp - {rs}]"));
            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                self.line("vucomiss xmm0, xmm1");
                let setcc = match op {
                    BinOp::Eq => "sete",
                    BinOp::Ne => "setne",
                    BinOp::Lt => "setb",
                    BinOp::Le => "setbe",
                    BinOp::Gt => "seta",
                    BinOp::Ge => "setae",
                    _ => unreachable!(),
                };
                self.line(format!("{setcc} al"));
                self.line("movzx eax, al");
                self.line(format!("mov [rbp - {d}], eax"));
                return Ok((Loc::Slot(d), Type::Scalar(ScalarType::Bool)));
            }
            let fop = match op {
                BinOp::Add => "vaddss",
                BinOp::Sub => "vsubss",
                BinOp::Mul => "vmulss",
                BinOp::Div => "vdivss",
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported f32 scalar op {op:?}"),
                    ))
                }
            };
            self.line(format!("{fop} xmm0, xmm0, xmm1"));
            self.line(format!("vmovss [rbp - {d}], xmm0"));
            return Ok((Loc::Slot(d), Type::Scalar(ScalarType::F32)));
        }

        // Integer / bool scalar ops
        let is64 = st.is_64bit();
        let (ra, rc) = if is64 { ("rax", "rcx") } else { ("eax", "ecx") };
        self.line(format!("mov {ra}, [rbp - {ls}]"));
        self.line(format!("mov {rc}, [rbp - {rs}]"));
        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            self.line(format!("cmp {ra}, {rc}"));
            let setcc = match (op, st.is_signed()) {
                (BinOp::Eq, _) => "sete",
                (BinOp::Ne, _) => "setne",
                (BinOp::Lt, true) => "setl",
                (BinOp::Le, true) => "setle",
                (BinOp::Gt, true) => "setg",
                (BinOp::Ge, true) => "setge",
                (BinOp::Lt, false) => "setb",
                (BinOp::Le, false) => "setbe",
                (BinOp::Gt, false) => "seta",
                (BinOp::Ge, false) => "setae",
                _ => unreachable!(),
            };
            self.line(format!("{setcc} al"));
            self.line("movzx eax, al");
            self.line(format!("mov [rbp - {d}], eax"));
            return Ok((Loc::Slot(d), Type::Scalar(ScalarType::Bool)));
        }
        match op {
            BinOp::Add => self.line(format!("add {ra}, {rc}")),
            BinOp::Sub => self.line(format!("sub {ra}, {rc}")),
            BinOp::Mul => self.line(format!("imul {ra}, {rc}")),
            BinOp::Div => {
                if st.is_signed() {
                    self.line(if is64 { "cqo" } else { "cdq" });
                    self.line(format!("idiv {rc}"));
                } else {
                    self.line("xor edx, edx");
                    self.line(format!("div {rc}"));
                }
            }
            BinOp::BitAnd | BinOp::LogAnd => self.line(format!("and {ra}, {rc}")),
            BinOp::BitOr | BinOp::LogOr => self.line(format!("or {ra}, {rc}")),
            BinOp::BitXor => self.line(format!("xor {ra}, {rc}")),
            BinOp::Shl => self.line(format!("shl {ra}, cl")),
            BinOp::Shr => {
                self.line(format!("{} {ra}, cl", if st.is_signed() { "sar" } else { "shr" }));
            }
            _ => unreachable!(),
        }
        self.line(format!("mov [rbp - {d}], {ra}"));
        Ok((Loc::Slot(d), lty))
    }

    fn ensure_vreg(&mut self, loc: Loc, elem: ScalarType) -> Result<u8, LangError> {
        match loc {
            Loc::VReg(v) => Ok(v),
            Loc::VSlot(slot) => {
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                self.line(format!("vmovups {rd}, [rbp - {slot}]"));
                Ok(d)
            }
            Loc::Slot(slot) => {
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                if elem == ScalarType::F32 {
                    self.line(format!("vbroadcastss {rd}, [rbp - {slot}]"));
                } else {
                    self.line(format!("vpbroadcastd {rd}, [rbp - {slot}]"));
                }
                Ok(d)
            }
        }
    }

    fn lower_vec_cmp(&mut self, op: BinOp, elem: ScalarType, lv: u8, rv: u8) -> Result<(Loc, Type), LangError> {
        let (rl, rr) = (self.vreg(lv), self.vreg(rv));
        if self.is_avx512() {
            let slot = self.alloc_temp_slot();
            if elem == ScalarType::F32 {
                // vcmpps predicates: 0=EQ, 1=LT, 2=LE, 4=NEQ, 13=GE, 14=GT
                let pred = match op {
                    BinOp::Eq => 0,
                    BinOp::Lt => 1,
                    BinOp::Le => 2,
                    BinOp::Ne => 4,
                    BinOp::Ge => 13,
                    BinOp::Gt => 14,
                    _ => unreachable!(),
                };
                self.line(format!("vcmpps k1, {rl}, {rr}, {pred}"));
            } else {
                // vpcmpd / vpcmpud predicates: 0=EQ, 1=LT, 2=LE, 4=NE, 5=GE(NLT), 6=GT(NLE)
                let pred = match op {
                    BinOp::Eq => 0,
                    BinOp::Lt => 1,
                    BinOp::Le => 2,
                    BinOp::Ne => 4,
                    BinOp::Ge => 5,
                    BinOp::Gt => 6,
                    _ => unreachable!(),
                };
                let cop = if elem.is_signed() { "vpcmpd" } else { "vpcmpud" };
                self.line(format!("{cop} k1, {rl}, {rr}, {pred}"));
            }
            self.line("kmovw eax, k1");
            self.line(format!("mov [rbp - {slot}], eax"));
            Ok((Loc::Slot(slot), Type::Mask))
        } else {
            // AVX2 / baseline: vector mask with 0xffffffff / 0x00000000 per lane
            let d = self.alloc_temp_v()?;
            let (rd, r0, r1, r2) = (self.vreg(d), self.vreg(0), self.vreg(1), self.vreg(2));
            if elem == ScalarType::F32 {
                let pred = match op {
                    BinOp::Eq => 0,
                    BinOp::Lt => 1,
                    BinOp::Le => 2,
                    BinOp::Ne => 4,
                    BinOp::Ge => 13,
                    BinOp::Gt => 14,
                    _ => unreachable!(),
                };
                self.line(format!("vcmpps {rd}, {rl}, {rr}, {pred}"));
            } else {
                // For unsigned int ordering, flip sign bit with 0x80000000 so signed vpcmpgtd works for full u32!
                let (cl, cr) = if !elem.is_signed() && !matches!(op, BinOp::Eq | BinOp::Ne) {
                    self.line("mov eax, 0x80000000");
                    self.line("vmovd xmm2, eax");
                    self.line(format!("vpbroadcastd {r2}, xmm2"));
                    self.line(format!("vpxor {r0}, {rl}, {r2}"));
                    self.line(format!("vpxor {r1}, {rr}, {r2}"));
                    (r0.clone(), r1.clone())
                } else {
                    (rl, rr)
                };
                match op {
                    BinOp::Eq => self.line(format!("vpcmpeqd {rd}, {cl}, {cr}")),
                    BinOp::Ne => {
                        self.line(format!("vpcmpeqd {rd}, {cl}, {cr}"));
                        self.line(format!("vpcmpeqd {r2}, {r2}, {r2}"));
                        self.line(format!("vpxor {rd}, {rd}, {r2}"));
                    }
                    BinOp::Gt => self.line(format!("vpcmpgtd {rd}, {cl}, {cr}")),
                    BinOp::Lt => self.line(format!("vpcmpgtd {rd}, {cr}, {cl}")),
                    BinOp::Ge => {
                        self.line(format!("vpcmpgtd {rd}, {cr}, {cl}"));
                        self.line(format!("vpcmpeqd {r2}, {r2}, {r2}"));
                        self.line(format!("vpxor {rd}, {rd}, {r2}"));
                    }
                    BinOp::Le => {
                        self.line(format!("vpcmpgtd {rd}, {cl}, {cr}"));
                        self.line(format!("vpcmpeqd {r2}, {r2}, {r2}"));
                        self.line(format!("vpxor {rd}, {rd}, {r2}"));
                    }
                    _ => unreachable!(),
                }
            }
            Ok((Loc::VReg(d), Type::Mask))
        }
    }

    fn lower_call(&mut self, name: &str, args: &[Expr], sp: Span) -> Result<(Loc, Type), LangError> {
        match name {
            "lane_id" => {
                self.uses_lane_id = true;
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                let mov = self.vmov_int();
                self.line(format!("{mov} {rd}, [rbp - {SLOT_LANE_VEC}]"));
                Ok((Loc::VReg(d), Type::Vec(ScalarType::U32)))
            }
            "wave_id" => {
                let d = self.alloc_temp_slot();
                self.line(format!("mov dword ptr [rbp - {d}], 0"));
                Ok((Loc::Slot(d), Type::Scalar(ScalarType::U32)))
            }
            "barrier" => {
                // Single wave per workgroup on CPU -> barrier is a zero-cost no-op!
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "sload" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let elem = sh.elem_ty;
                let (Loc::Slot(is), _) =
                    self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let d = self.alloc_temp_slot();
                self.line(format!("mov ecx, [rbp - {is}]"));
                self.line(format!("mov eax, [rbp - {buf_rbp_off} + rcx*4]"));
                self.line(format!("mov [rbp - {d}], eax"));
                Ok((Loc::Slot(d), Type::Scalar(elem)))
            }
            "sstore" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let elem = sh.elem_ty;
                let (Loc::Slot(is), _) =
                    self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (Loc::Slot(vs), _) = self.lower_expr(&args[2], Some(Type::Scalar(elem)))? else {
                    unreachable!()
                };
                self.line(format!("mov ecx, [rbp - {is}]"));
                self.line(format!("mov eax, [rbp - {vs}]"));
                self.line(format!("mov [rbp - {buf_rbp_off} + rcx*4], eax"));
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "svload" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let elem = sh.elem_ty;
                let (Loc::Slot(is), _) =
                    self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                self.line(format!("mov ecx, [rbp - {is}]"));
                self.line(format!("vmovups {rd}, [rbp - {buf_rbp_off} + rcx*4]"));
                Ok((Loc::VReg(d), Type::Vec(elem)))
            }
            "svstore" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let elem = sh.elem_ty;
                let (Loc::Slot(is), _) =
                    self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (Loc::VReg(vv), _) = self.lower_expr(&args[2], Some(Type::Vec(elem)))? else {
                    unreachable!()
                };
                let rv = self.vreg(vv);
                self.line(format!("mov ecx, [rbp - {is}]"));
                self.line(format!("vmovups [rbp - {buf_rbp_off} + rcx*4], {rv}"));
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "svload_at" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let elem = sh.elem_ty;
                let (Loc::VReg(iv), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let d = self.alloc_temp_v()?;
                let (rd, ri) = (self.vreg(d), self.vreg(iv));
                let mov_int = self.vmov_int();
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ri}"));
                let lbl = self.new_label("svld");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov eax, [rbp - {buf_rbp_off} + rdx*4]"));
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                Ok((Loc::VReg(d), Type::Vec(elem)))
            }
            "svstore_at" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let elem = sh.elem_ty;
                let (Loc::VReg(iv), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (Loc::VReg(vv), _) = self.lower_expr(&args[2], Some(Type::Vec(elem)))? else {
                    unreachable!()
                };
                let (ri, rv) = (self.vreg(iv), self.vreg(vv));
                let mov_int = self.vmov_int();
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ri}"));
                self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
                let lbl = self.new_label("svst");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                self.line(format!("mov [rbp - {buf_rbp_off} + rdx*4], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "svatomic_add" => {
                let saved_temp_v = self.temp_v;
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let elem = sh.elem_ty;
                let (iloc, _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let iv = self.ensure_vreg(iloc, ScalarType::U32)?;
                let (vloc, _) = self.lower_expr(&args[2], Some(Type::Vec(elem)))?;
                let vv = self.ensure_vreg(vloc, elem)?;
                let (mloc, _) = self.lower_expr(&args[3], Some(Type::Mask))?;
                let (ri, rv) = (self.vreg(iv), self.vreg(vv));
                let mov_int = self.vmov_int();
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ri}"));
                self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov r8d, [rbp - {ms}]"));
                } else {
                    let mv = self.ensure_vreg(mloc, ScalarType::F32)?;
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps r8d, {rm}"));
                }
                self.temp_v = saved_temp_v;
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                let lbl = self.new_label("svat");
                let lbl_skip = self.new_label("svat_sk");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line("xor r9d, r9d");
                self.line("test r8d, 1");
                self.line(format!("jz {lbl_skip}"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                self.line(format!("mov r9d, [rbp - {buf_rbp_off} + rdx*4]"));
                self.line("add eax, r9d");
                self.line(format!("mov [rbp - {buf_rbp_off} + rdx*4], eax"));
                self.raw(format!("{lbl_skip}:"));
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], r9d"));
                self.line("shr r8d, 1");
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                Ok((Loc::VReg(d), Type::Vec(elem)))
            }
            "mask_any" => {
                let saved_temp_v = self.temp_v;
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                let d = self.alloc_temp_slot();
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov eax, [rbp - {ms}]"));
                } else {
                    let mv = self.ensure_vreg(mloc, ScalarType::F32)?;
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps eax, {rm}"));
                }
                self.temp_v = saved_temp_v;
                self.line("test eax, eax");
                self.line("setne al");
                self.line("movzx eax, al");
                self.line(format!("mov [rbp - {d}], eax"));
                Ok((Loc::Slot(d), Type::Scalar(ScalarType::Bool)))
            }
            "mask_count" => {
                let saved_temp_v = self.temp_v;
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                let d = self.alloc_temp_slot();
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov eax, [rbp - {ms}]"));
                } else {
                    let mv = self.ensure_vreg(mloc, ScalarType::F32)?;
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps eax, {rm}"));
                }
                self.temp_v = saved_temp_v;
                self.line("popcnt eax, eax");
                self.line(format!("mov [rbp - {d}], eax"));
                Ok((Loc::Slot(d), Type::Scalar(ScalarType::U32)))
            }
            "mask_prefix_count" => {
                let saved_temp_v = self.temp_v;
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov r8d, [rbp - {ms}]"));
                } else {
                    let mv = self.ensure_vreg(mloc, ScalarType::F32)?;
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps r8d, {rm}"));
                }
                self.temp_v = saved_temp_v;
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                let lbl = self.new_label("mpfx");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.line("xor eax, eax");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                self.line("mov edx, r8d");
                self.line("and edx, 1");
                self.line("add eax, edx");
                self.line("shr r8d, 1");
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                Ok((Loc::VReg(d), Type::Vec(ScalarType::U32)))
            }
            "wave_shuffle_xor" => {
                let saved_temp_v = self.temp_v;
                let (Loc::VReg(sv), vty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let ExprKind::IntLit(mask_i) = args[1].kind else { unreachable!() };
                let mask = (mask_i as u32) & (self.width() - 1);
                let rs = self.vreg(sv);
                let r0 = self.vreg(0);
                match mask {
                    0 => self.line(format!("vmovups {r0}, {rs}")),
                    1 => self.line(format!("vshufps {r0}, {rs}, {rs}, 0xb1")),
                    2 => self.line(format!("vshufps {r0}, {rs}, {rs}, 0x4e")),
                    3 => self.line(format!("vshufps {r0}, {rs}, {rs}, 0x1b")),
                    4 if self.is_avx2() => self.line(format!("vperm2f128 {r0}, {rs}, {rs}, 0x01")),
                    4 if self.is_avx512() => {
                        self.line(format!("vshuff32x4 {r0}, {rs}, {rs}, 0xb1"))
                    }
                    8 if self.is_avx512() => {
                        self.line(format!("vshuff32x4 {r0}, {rs}, {rs}, 0x4e"))
                    }
                    m => {
                        self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rs}"));
                        let lbl = self.new_label("shuf");
                        let w = self.width();
                        self.line("xor ecx, ecx");
                        self.raw(format!("{lbl}:"));
                        self.line("mov edx, ecx");
                        self.line(format!("xor edx, {m}"));
                        self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rdx*4]"));
                        self.line(format!("mov [rbp - {SLOT_GATHER_OFF} + rcx*4], eax"));
                        self.line("inc ecx");
                        self.line(format!("cmp ecx, {w}"));
                        self.line(format!("jl {lbl}"));
                        self.line(format!("vmovups {r0}, [rbp - {SLOT_GATHER_OFF}]"));
                    }
                }
                self.temp_v = saved_temp_v;
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                self.line(format!("vmovups {rd}, {r0}"));
                Ok((Loc::VReg(d), vty))
            }
            "splat" => {
                let (sloc, sty) = self.lower_expr(&args[0], None)?;
                let Type::Scalar(st) = sty else { unreachable!() };
                let v = self.ensure_vreg(sloc, st)?;
                Ok((Loc::VReg(v), Type::Vec(st)))
            }
            "mul_wide" => {
                let (Loc::Slot(a), _) =
                    self.lower_expr(&args[0], Some(Type::Scalar(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (Loc::Slot(b), _) =
                    self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let d = self.alloc_temp_slot();
                self.line(format!("mov eax, [rbp - {a}]")); // zero-extended to rax
                self.line(format!("mov ecx, [rbp - {b}]")); // zero-extended to rcx
                self.line("imul rax, rcx");
                self.line(format!("mov [rbp - {d}], rax"));
                Ok((Loc::Slot(d), Type::Scalar(ScalarType::U64)))
            }
            "mul_hi" => {
                let saved_temp_v = self.temp_v;
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                let (bloc, _) = self.lower_expr(&args[1], Some(ty))?;
                match ty {
                    Type::Scalar(ScalarType::U32) => {
                        let (Loc::Slot(a), Loc::Slot(b)) = (aloc, bloc) else { unreachable!() };
                        let d = self.alloc_temp_slot();
                        self.line(format!("mov eax, [rbp - {a}]"));
                        self.line(format!("mov ecx, [rbp - {b}]"));
                        self.line("imul rax, rcx");
                        self.line("shr rax, 32");
                        self.line(format!("mov [rbp - {d}], eax"));
                        Ok((Loc::Slot(d), ty))
                    }
                    Type::Vec(ScalarType::U32) => {
                        let (Loc::VReg(av), Loc::VReg(bv)) = (aloc, bloc) else { unreachable!() };
                        let (ra, rb) = (self.vreg(av), self.vreg(bv));
                        let mov_int = self.vmov_int();
                        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ra}"));
                        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_VAL}], {rb}"));
                        let lbl = self.new_label("vmulhi");
                        let w = self.width();
                        self.line("xor ecx, ecx");
                        self.raw(format!("{lbl}:"));
                        self.line(format!("mov eax, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                        self.line(format!("mov edx, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                        self.line("imul rax, rdx");
                        self.line("shr rax, 32");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                        self.line("inc ecx");
                        self.line(format!("cmp ecx, {w}"));
                        self.line(format!("jl {lbl}"));
                        self.temp_v = saved_temp_v;
                        let d = self.alloc_temp_v()?;
                        let rd = self.vreg(d);
                        self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                        Ok((Loc::VReg(d), ty))
                    }
                    _ => unreachable!(),
                }
            }
            "byte_offset" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let (Loc::Slot(o), oty) =
                    self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U64)))?
                else {
                    unreachable!()
                };
                let Type::Scalar(ost) = oty else { unreachable!() };
                let d = self.alloc_temp_slot();
                self.line(format!("mov rax, [rbp - {p}]"));
                if ost.is_64bit() {
                    self.line(format!("add rax, [rbp - {o}]"));
                } else if ost.is_signed() {
                    self.line(format!("movsxd rcx, [rbp - {o}]"));
                    self.line("add rax, rcx");
                } else {
                    self.line(format!("mov ecx, [rbp - {o}]"));
                    self.line("add rax, rcx");
                }
                self.line(format!("mov [rbp - {d}], rax"));
                Ok((Loc::Slot(d), pty))
            }
            "is_null" => {
                let (Loc::Slot(p), _) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let d = self.alloc_temp_slot();
                self.line(format!("mov rax, [rbp - {p}]"));
                self.line("test rax, rax");
                self.line("sete al");
                self.line("movzx eax, al");
                self.line(format!("mov [rbp - {d}], eax"));
                Ok((Loc::Slot(d), Type::Scalar(ScalarType::Bool)))
            }
            "load" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let d = self.alloc_temp_slot();
                self.line(format!("mov rax, [rbp - {p}]"));
                match elem {
                    ScalarType::U8 | ScalarType::Bool => {
                        self.line("movzx eax, byte ptr [rax]");
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    ScalarType::I8 => {
                        self.line("movsx eax, byte ptr [rax]");
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    ScalarType::U16 => {
                        self.line("movzx eax, word ptr [rax]");
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    ScalarType::I16 => {
                        self.line("movsx eax, word ptr [rax]");
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    ScalarType::F16 => {
                        self.line("movzx eax, word ptr [rax]");
                        self.line("vmovd xmm0, eax");
                        self.line("vcvtph2ps xmm0, xmm0");
                        self.line(format!("vmovss [rbp - {d}], xmm0"));
                    }
                    ScalarType::BF16 => {
                        self.line("movzx eax, word ptr [rax]");
                        self.line("shl eax, 16");
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => {
                        self.line("mov eax, [rax]");
                        self.line(format!("mov [rbp - {d}], eax"));
                    }
                    ScalarType::U64 | ScalarType::I64 => {
                        self.line("mov rax, [rax]");
                        self.line(format!("mov [rbp - {d}], rax"));
                    }
                }
                Ok((Loc::Slot(d), Type::Scalar(elem.value_type())))
            }
            "store" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let (Loc::Slot(v), _) =
                    self.lower_expr(&args[1], Some(Type::Scalar(elem.value_type())))?
                else {
                    unreachable!()
                };
                self.line(format!("mov rax, [rbp - {p}]"));
                match elem {
                    ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => {
                        self.line(format!("mov ecx, [rbp - {v}]"));
                        self.line("mov [rax], cl");
                    }
                    ScalarType::U16 | ScalarType::I16 => {
                        self.line(format!("mov ecx, [rbp - {v}]"));
                        self.line("mov [rax], cx");
                    }
                    ScalarType::F16 => {
                        self.line(format!("vmovss xmm0, [rbp - {v}]"));
                        self.line("vcvtps2ph xmm0, xmm0, 4");
                        self.line("vmovd ecx, xmm0");
                        self.line("mov [rax], cx");
                    }
                    ScalarType::BF16 => {
                        self.line(format!("mov ecx, [rbp - {v}]"));
                        self.line("mov edx, ecx");
                        self.line("shr edx, 16");
                        self.line("and edx, 1");
                        self.line("add ecx, 0x7fff");
                        self.line("add ecx, edx");
                        self.line("shr ecx, 16");
                        self.line("mov [rax], cx");
                    }
                    ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => {
                        self.line(format!("mov ecx, [rbp - {v}]"));
                        self.line("mov [rax], ecx");
                    }
                    ScalarType::U64 | ScalarType::I64 => {
                        self.line(format!("mov rcx, [rbp - {v}]"));
                        self.line("mov [rax], rcx");
                    }
                }
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "vload" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                self.line(format!("mov rax, [rbp - {p}]"));
                if elem.size_bytes() == 1 {
                    let w = self.width();
                    let lbl = self.new_label("bload");
                    let ext = if elem == ScalarType::I8 { "movsx" } else { "movzx" };
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl}:"));
                    self.line(format!("{ext} edx, byte ptr [rax + rcx]"));
                    self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], edx"));
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl}"));
                    self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                } else if elem.size_bytes() == 2 {
                    let rh = self.half_vreg(0);
                    let mov16 = if self.is_avx512() { "vmovdqu16" } else { "vmovdqu" };
                    self.line(format!("{mov16} {rh}, [rax]"));
                    self.emit_widen_half_x86(d, 0, elem);
                } else if elem.size_bytes() == 4 {
                    self.line(format!("vmovups {rd}, [rax]"));
                } else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("x86-64 vload supports 8/16/32-bit element types, got '{elem}'"),
                    ));
                }
                Ok((Loc::VReg(d), Type::Vec(elem.value_type())))
            }
            "vload_masked" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let val_ty = elem.value_type();
                let (mloc, _) = self.lower_expr(&args[1], Some(Type::Mask))?;
                let (Loc::Slot(fb), _) = self.lower_expr(&args[2], Some(Type::Scalar(val_ty)))? else {
                    unreachable!()
                };
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                let is_lit_zero = matches!(
                    args[2].kind,
                    ExprKind::FloatLit(f) if f.to_bits() == 0
                ) || matches!(args[2].kind, ExprKind::IntLit(0));

                self.line(format!("mov rax, [rbp - {p}]"));
                if elem.size_bytes() == 1 {
                    self.line(format!("vpbroadcastd {rd}, [rbp - {fb}]"));
                    self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rd}"));
                    if self.is_avx512() {
                        let Loc::Slot(ms) = mloc else { unreachable!() };
                        self.line(format!("mov r10d, [rbp - {ms}]"));
                    } else {
                        let Loc::VReg(mv) = mloc else { unreachable!() };
                        let rm = self.vreg(mv);
                        self.line(format!("vmovmskps r10d, {rm}"));
                    }
                    let lbl_loop = self.new_label("bloadm");
                    let lbl_skip = self.new_label("bloadm_skip");
                    let ext = if elem == ScalarType::I8 { "movsx" } else { "movzx" };
                    let w = self.width();
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl_loop}:"));
                    self.line("test r10d, 1");
                    self.line(format!("jz {lbl_skip}"));
                    self.line(format!("{ext} edx, byte ptr [rax + rcx]"));
                    self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], edx"));
                    self.raw(format!("{lbl_skip}:"));
                    self.line("shr r10d, 1");
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl_loop}"));
                    self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                    return Ok((Loc::VReg(d), Type::Vec(val_ty)));
                }
                if elem.size_bytes() == 2 {
                    if self.is_avx512() {
                        let Loc::Slot(ms) = mloc else { unreachable!() };
                        self.line(format!("mov ecx, [rbp - {ms}]"));
                        self.line("kmovw k1, ecx");
                        self.line("vmovdqu16 ymm0{k1}{z}, [rax]");
                        if is_lit_zero {
                            self.emit_widen_half_x86(d, 0, elem);
                        } else {
                            self.emit_widen_half_x86(1, 0, elem);
                            if val_ty == ScalarType::F32 {
                                self.line(format!("vbroadcastss {rd}, [rbp - {fb}]"));
                            } else {
                                self.line(format!("vpbroadcastd {rd}, [rbp - {fb}]"));
                            }
                            let r1 = self.vreg(1);
                            self.line(format!("vmovups {rd}{{k1}}, {r1}"));
                        }
                    } else {
                        // AVX2 / baseline: fault-safe masked 16-bit lane load into scratch buffer
                        let Loc::VReg(mv) = mloc else { unreachable!() };
                        let rm = self.vreg(mv);
                        let rh = self.half_vreg(0);
                        self.line("vxorps xmm0, xmm0, xmm0");
                        self.line(format!("vmovdqu [rbp - {SLOT_GATHER_VAL}], {rh}"));
                        self.line(format!("vmovmskps r10d, {rm}"));
                        let lbl_loop = self.new_label("hload");
                        let lbl_skip = self.new_label("hload_skip");
                        let w = self.width();
                        self.line("xor ecx, ecx");
                        self.raw(format!("{lbl_loop}:"));
                        self.line("test r10d, 1");
                        self.line(format!("jz {lbl_skip}"));
                        self.line("movzx edx, word ptr [rax + rcx*2]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*2], dx"));
                        self.raw(format!("{lbl_skip}:"));
                        self.line("shr r10d, 1");
                        self.line("inc ecx");
                        self.line(format!("cmp ecx, {w}"));
                        self.line(format!("jl {lbl_loop}"));
                        self.line(format!("vmovdqu {rh}, [rbp - {SLOT_GATHER_VAL}]"));
                        self.emit_widen_half_x86(d, 0, elem);
                        if !is_lit_zero {
                            let r0 = self.vreg(0);
                            if val_ty == ScalarType::F32 {
                                self.line(format!("vbroadcastss {r0}, [rbp - {fb}]"));
                            } else {
                                self.line(format!("vpbroadcastd {r0}, [rbp - {fb}]"));
                            }
                            self.line(format!("vblendvps {rd}, {r0}, {rd}, {rm}"));
                        }
                    }
                    return Ok((Loc::VReg(d), Type::Vec(val_ty)));
                }
                if elem.size_bytes() != 4 {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("x86-64 vload_masked supports f32/u32/i32/f16/bf16/u16/i16, got '{elem}'"),
                    ));
                }
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov ecx, [rbp - {ms}]"));
                    self.line("kmovw k1, ecx");
                    if is_lit_zero {
                        self.line(format!("vmovups {rd}{{k1}}{{z}}, [rax]"));
                    } else {
                        if elem == ScalarType::F32 {
                            self.line(format!("vbroadcastss {rd}, [rbp - {fb}]"));
                        } else {
                            self.line(format!("vpbroadcastd {rd}, [rbp - {fb}]"));
                        }
                        self.line(format!("vmovups {rd}{{k1}}, [rax]"));
                    }
                } else {
                    let Loc::VReg(mv) = mloc else { unreachable!() };
                    let rm = self.vreg(mv);
                    self.line(format!("vmaskmovps {rd}, {rm}, [rax]"));
                    if !is_lit_zero {
                        let r0 = self.vreg(0);
                        if elem == ScalarType::F32 {
                            self.line(format!("vbroadcastss {r0}, [rbp - {fb}]"));
                        } else {
                            self.line(format!("vpbroadcastd {r0}, [rbp - {fb}]"));
                        }
                        self.line(format!("vblendvps {rd}, {r0}, {rd}, {rm}"));
                    }
                }
                Ok((Loc::VReg(d), Type::Vec(val_ty)))
            }
            "vstore" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let (Loc::VReg(vv), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(elem.value_type())))?
                else {
                    unreachable!()
                };
                self.line(format!("mov rax, [rbp - {p}]"));
                if elem.size_bytes() == 1 {
                    let rv = self.vreg(vv);
                    self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
                    let lbl = self.new_label("bstore");
                    let w = self.width();
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl}:"));
                    self.line(format!("mov edx, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                    self.line("mov [rax + rcx], dl");
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl}"));
                } else if elem.size_bytes() == 2 {
                    self.emit_narrow_half_x86(0, vv, elem);
                    let rh = self.half_vreg(0);
                    let mov16 = if self.is_avx512() { "vmovdqu16" } else { "vmovdqu" };
                    self.line(format!("{mov16} [rax], {rh}"));
                } else {
                    let rv = self.vreg(vv);
                    self.line(format!("vmovups [rax], {rv}"));
                }
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "vstore_masked" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let (Loc::VReg(vv), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(elem.value_type())))?
                else {
                    unreachable!()
                };
                let (mloc, _) = self.lower_expr(&args[2], Some(Type::Mask))?;
                if elem.size_bytes() == 1 {
                    let rv = self.vreg(vv);
                    self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
                    self.line(format!("mov rax, [rbp - {p}]"));
                    if self.is_avx512() {
                        let Loc::Slot(ms) = mloc else { unreachable!() };
                        self.line(format!("mov r10d, [rbp - {ms}]"));
                    } else {
                        let Loc::VReg(mv) = mloc else { unreachable!() };
                        let rm = self.vreg(mv);
                        self.line(format!("vmovmskps r10d, {rm}"));
                    }
                    let lbl_loop = self.new_label("bstorem");
                    let lbl_skip = self.new_label("bstorem_skip");
                    let w = self.width();
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl_loop}:"));
                    self.line("test r10d, 1");
                    self.line(format!("jz {lbl_skip}"));
                    self.line(format!("mov edx, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                    self.line("mov [rax + rcx], dl");
                    self.raw(format!("{lbl_skip}:"));
                    self.line("shr r10d, 1");
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl_loop}"));
                    return Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)));
                }
                if elem.size_bytes() == 2 {
                    self.emit_narrow_half_x86(0, vv, elem);
                    self.line(format!("mov rax, [rbp - {p}]"));
                    if self.is_avx512() {
                        let Loc::Slot(ms) = mloc else { unreachable!() };
                        self.line(format!("mov ecx, [rbp - {ms}]"));
                        self.line("kmovw k1, ecx");
                        self.line("vmovdqu16 [rax]{k1}, ymm0");
                    } else {
                        let Loc::VReg(mv) = mloc else { unreachable!() };
                        let rm = self.vreg(mv);
                        let rh = self.half_vreg(0);
                        self.line(format!("vmovdqu [rbp - {SLOT_GATHER_VAL}], {rh}"));
                        self.line(format!("vmovmskps r10d, {rm}"));
                        let lbl_loop = self.new_label("hstore");
                        let lbl_skip = self.new_label("hstore_skip");
                        let w = self.width();
                        self.line("xor ecx, ecx");
                        self.raw(format!("{lbl_loop}:"));
                        self.line("test r10d, 1");
                        self.line(format!("jz {lbl_skip}"));
                        self.line(format!("movzx edx, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*2]"));
                        self.line("mov [rax + rcx*2], dx");
                        self.raw(format!("{lbl_skip}:"));
                        self.line("shr r10d, 1");
                        self.line("inc ecx");
                        self.line(format!("cmp ecx, {w}"));
                        self.line(format!("jl {lbl_loop}"));
                    }
                    return Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)));
                }
                let rv = self.vreg(vv);
                self.line(format!("mov rax, [rbp - {p}]"));
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov ecx, [rbp - {ms}]"));
                    self.line("kmovw k1, ecx");
                    self.line(format!("vmovups [rax]{{k1}}, {rv}"));
                } else {
                    let Loc::VReg(mv) = mloc else { unreachable!() };
                    let rm = self.vreg(mv);
                    self.line(format!("vmaskmovps [rax], {rm}, {rv}"));
                }
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "vgather_masked" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let val_ty = elem.value_type();
                if elem.size_bytes() > 4 {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("x86-64 vgather_masked requires 8/16/32-bit element type, got '{elem}'"),
                    ));
                }
                let (Loc::VReg(ov), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (mloc, _) = self.lower_expr(&args[2], Some(Type::Mask))?;
                let (Loc::Slot(fb), _) = self.lower_expr(&args[3], Some(Type::Scalar(val_ty)))? else {
                    unreachable!()
                };
                let d = self.alloc_temp_v()?;
                let (rd, ro) = (self.vreg(d), self.vreg(ov));
                let mov_int = self.vmov_int();
                if val_ty == ScalarType::F32 {
                    self.line(format!("vbroadcastss {rd}, [rbp - {fb}]"));
                } else {
                    self.line(format!("vpbroadcastd {rd}, [rbp - {fb}]"));
                }
                self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rd}"));
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ro}"));
                self.line(format!("mov r9, [rbp - {p}]"));
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov r10d, [rbp - {ms}]"));
                } else {
                    let Loc::VReg(mv) = mloc else { unreachable!() };
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps r10d, {rm}"));
                }
                let lbl_loop = self.new_label("gather");
                let lbl_skip = self.new_label("gather_skip");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl_loop}:"));
                self.line("test r10d, 1");
                self.line(format!("jz {lbl_skip}"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                match elem {
                    ScalarType::U8 | ScalarType::Bool => {
                        self.line("movzx eax, byte ptr [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::I8 => {
                        self.line("movsx eax, byte ptr [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::F16 => {
                        self.line("movzx eax, word ptr [r9 + rdx]");
                        self.line("vmovd xmm0, eax");
                        self.line("vcvtph2ps xmm0, xmm0");
                        self.line(format!("vmovss [rbp - {SLOT_GATHER_VAL} + rcx*4], xmm0"));
                    }
                    ScalarType::BF16 => {
                        self.line("movzx eax, word ptr [r9 + rdx]");
                        self.line("shl eax, 16");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::U16 => {
                        self.line("movzx eax, word ptr [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::I16 => {
                        self.line("movsx eax, word ptr [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    _ => {
                        self.line("mov eax, [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                }
                self.raw(format!("{lbl_skip}:"));
                self.line("shr r10d, 1");
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl_loop}"));
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                Ok((Loc::VReg(d), Type::Vec(val_ty)))
            }
            "vscatter_masked" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                if elem.size_bytes() > 4 {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("x86-64 vscatter_masked requires 8/16/32-bit element type, got '{elem}'"),
                    ));
                }
                let (Loc::VReg(ov), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (Loc::VReg(vv), _) =
                    self.lower_expr(&args[2], Some(Type::Vec(elem.value_type())))?
                else {
                    unreachable!()
                };
                let (mloc, _) = self.lower_expr(&args[3], Some(Type::Mask))?;
                let (ro, rv) = (self.vreg(ov), self.vreg(vv));
                let mov_int = self.vmov_int();
                if elem.size_bytes() == 2 {
                    self.emit_narrow_half_x86(0, vv, elem);
                    let rh = self.half_vreg(0);
                    let mov16 = if self.is_avx512() { "vmovdqu16" } else { "vmovdqu" };
                    self.line(format!("{mov16} [rbp - {SLOT_GATHER_VAL}], {rh}"));
                } else {
                    self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
                }
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ro}"));
                self.line(format!("mov r9, [rbp - {p}]"));
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov r10d, [rbp - {ms}]"));
                } else {
                    let Loc::VReg(mv) = mloc else { unreachable!() };
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps r10d, {rm}"));
                }
                let lbl_loop = self.new_label("scatter");
                let lbl_skip = self.new_label("scatter_skip");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl_loop}:"));
                self.line("test r10d, 1");
                self.line(format!("jz {lbl_skip}"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                if elem.size_bytes() == 1 {
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                    self.line("mov [r9 + rdx], al");
                } else if elem.size_bytes() == 2 {
                    self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*2]"));
                    self.line("mov [r9 + rdx], ax");
                } else {
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                    self.line("mov [r9 + rdx], eax");
                }
                self.raw(format!("{lbl_skip}:"));
                self.line("shr r10d, 1");
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl_loop}"));
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "vgather_masked_wide" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let val_ty = elem.value_type();
                let (Loc::VReg(lov), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (Loc::VReg(hiv), _) =
                    self.lower_expr(&args[2], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (mloc, _) = self.lower_expr(&args[3], Some(Type::Mask))?;
                let (Loc::Slot(fb), _) =
                    self.lower_expr(&args[4], Some(Type::Scalar(val_ty)))?
                else {
                    unreachable!()
                };
                let d = self.alloc_temp_v()?;
                let (rd, rlo, rhi) = (self.vreg(d), self.vreg(lov), self.vreg(hiv));
                let mov_int = self.vmov_int();
                if val_ty == ScalarType::F32 {
                    self.line(format!("vbroadcastss {rd}, [rbp - {fb}]"));
                } else {
                    self.line(format!("vpbroadcastd {rd}, [rbp - {fb}]"));
                }
                self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rd}"));
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {rlo}"));
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF_HI}], {rhi}"));
                self.line(format!("mov r9, [rbp - {p}]"));
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov r10d, [rbp - {ms}]"));
                } else {
                    let Loc::VReg(mv) = mloc else { unreachable!() };
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps r10d, {rm}"));
                }
                let lbl_loop = self.new_label("wgather");
                let lbl_skip = self.new_label("wgather_skip");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl_loop}:"));
                self.line("test r10d, 1");
                self.line(format!("jz {lbl_skip}"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov r11d, [rbp - {SLOT_GATHER_OFF_HI} + rcx*4]"));
                self.line("shl r11, 32");
                self.line("or rdx, r11");
                match elem {
                    ScalarType::U8 | ScalarType::Bool => {
                        self.line("movzx eax, byte ptr [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::I8 => {
                        self.line("movsx eax, byte ptr [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::F16 => {
                        self.line("movzx eax, word ptr [r9 + rdx]");
                        self.line("vmovd xmm0, eax");
                        self.line("vcvtph2ps xmm0, xmm0");
                        self.line(format!("vmovss [rbp - {SLOT_GATHER_VAL} + rcx*4], xmm0"));
                    }
                    ScalarType::BF16 => {
                        self.line("movzx eax, word ptr [r9 + rdx]");
                        self.line("shl eax, 16");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::U16 => {
                        self.line("movzx eax, word ptr [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::I16 => {
                        self.line("movsx eax, word ptr [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    _ => {
                        self.line("mov eax, [r9 + rdx]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                }
                self.raw(format!("{lbl_skip}:"));
                self.line("shr r10d, 1");
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl_loop}"));
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                Ok((Loc::VReg(d), Type::Vec(val_ty)))
            }
            "vscatter_masked_wide" => {
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else { unreachable!() };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let (Loc::VReg(lov), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (Loc::VReg(hiv), _) =
                    self.lower_expr(&args[2], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let (Loc::VReg(vv), _) =
                    self.lower_expr(&args[3], Some(Type::Vec(elem.value_type())))?
                else {
                    unreachable!()
                };
                let (mloc, _) = self.lower_expr(&args[4], Some(Type::Mask))?;
                let (rlo, rhi, rv) = (self.vreg(lov), self.vreg(hiv), self.vreg(vv));
                let mov_int = self.vmov_int();
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {rlo}"));
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF_HI}], {rhi}"));
                if elem.size_bytes() == 2 {
                    self.emit_narrow_half_x86(0, vv, elem);
                    let rh = self.half_vreg(0);
                    let mov16 = if self.is_avx512() { "vmovdqu16" } else { "vmovdqu" };
                    self.line(format!("{mov16} [rbp - {SLOT_GATHER_VAL}], {rh}"));
                } else {
                    self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
                }
                self.line(format!("mov r9, [rbp - {p}]"));
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov r10d, [rbp - {ms}]"));
                } else {
                    let Loc::VReg(mv) = mloc else { unreachable!() };
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps r10d, {rm}"));
                }
                let lbl_loop = self.new_label("wscatter");
                let lbl_skip = self.new_label("wscatter_skip");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl_loop}:"));
                self.line("test r10d, 1");
                self.line(format!("jz {lbl_skip}"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov r11d, [rbp - {SLOT_GATHER_OFF_HI} + rcx*4]"));
                self.line("shl r11, 32");
                self.line("or rdx, r11");
                if elem.size_bytes() == 1 {
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                    self.line("mov [r9 + rdx], al");
                } else if elem.size_bytes() == 2 {
                    self.line(format!(
                        "movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*2]"
                    ));
                    self.line("mov [r9 + rdx], ax");
                } else {
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                    self.line("mov [r9 + rdx], eax");
                }
                self.raw(format!("{lbl_skip}:"));
                self.line("shr r10d, 1");
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl_loop}"));
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "vstore4" | "vstore4_masked" => {
                let saved_temp_v = self.temp_v;
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let bufs = [SLOT_VEC4_0, SLOT_VEC4_1, SLOT_VEC4_2, SLOT_VEC4_3];
                for (k, &b) in bufs.iter().enumerate() {
                    let (Loc::VReg(vv), _) =
                        self.lower_expr(&args[1 + k], Some(Type::Vec(elem)))?
                    else {
                        unreachable!()
                    };
                    let rv = self.vreg(vv);
                    self.line(format!("vmovups [rbp - {b}], {rv}"));
                    self.temp_v = saved_temp_v;
                }
                let is_masked = name == "vstore4_masked";
                if is_masked {
                    let (mloc, _) = self.lower_expr(&args[5], Some(Type::Mask))?;
                    if self.is_avx512() {
                        let Loc::Slot(ms) = mloc else { unreachable!() };
                        self.line(format!("mov r10d, [rbp - {ms}]"));
                    } else {
                        let Loc::VReg(mv) = mloc else { unreachable!() };
                        let rm = self.vreg(mv);
                        self.line(format!("vmovmskps r10d, {rm}"));
                    }
                    self.temp_v = saved_temp_v;
                }
                self.line(format!("mov r9, [rbp - {p}]"));
                let lbl = self.new_label("vst4");
                let lbl_skip = self.new_label("vst4_skip");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                if is_masked {
                    self.line("test r10d, 1");
                    self.line(format!("jz {lbl_skip}"));
                }
                self.line("mov rdx, rcx");
                self.line("shl rdx, 4");
                for (k, &b) in bufs.iter().enumerate() {
                    self.line(format!("mov eax, [rbp - {b} + rcx*4]"));
                    self.line(format!("mov [r9 + rdx + {}], eax", k * 4));
                }
                if is_masked {
                    self.raw(format!("{lbl_skip}:"));
                    self.line("shr r10d, 1");
                }
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "vscatter4_masked" => {
                let saved_temp_v = self.temp_v;
                let (Loc::Slot(p), pty) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let Type::Ptr(elem) = pty else { unreachable!() };
                let (Loc::VReg(ov), _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?
                else {
                    unreachable!()
                };
                let ro = self.vreg(ov);
                self.line(format!("vmovups [rbp - {SLOT_GATHER_OFF}], {ro}"));
                self.temp_v = saved_temp_v;

                let bufs = [SLOT_VEC4_0, SLOT_VEC4_1, SLOT_VEC4_2, SLOT_VEC4_3];
                for (k, &b) in bufs.iter().enumerate() {
                    let (Loc::VReg(vv), _) =
                        self.lower_expr(&args[2 + k], Some(Type::Vec(elem)))?
                    else {
                        unreachable!()
                    };
                    let rv = self.vreg(vv);
                    self.line(format!("vmovups [rbp - {b}], {rv}"));
                    self.temp_v = saved_temp_v;
                }
                let (mloc, _) = self.lower_expr(&args[6], Some(Type::Mask))?;
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov r10d, [rbp - {ms}]"));
                } else {
                    let Loc::VReg(mv) = mloc else { unreachable!() };
                    let rm = self.vreg(mv);
                    self.line(format!("vmovmskps r10d, {rm}"));
                }
                self.temp_v = saved_temp_v;

                self.line(format!("mov r9, [rbp - {p}]"));
                let lbl = self.new_label("vsc4");
                let lbl_skip = self.new_label("vsc4_skip");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line("test r10d, 1");
                self.line(format!("jz {lbl_skip}"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                for (k, &b) in bufs.iter().enumerate() {
                    self.line(format!("mov eax, [rbp - {b} + rcx*4]"));
                    self.line(format!("mov [r9 + rdx + {}], eax", k * 4));
                }
                self.raw(format!("{lbl_skip}:"));
                self.line("shr r10d, 1");
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                Ok((Loc::Slot(SLOT_GIDX), Type::Scalar(ScalarType::U32)))
            }
            "fma" => {
                let saved_temp_v = self.temp_v;
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                let (bloc, _) = self.lower_expr(&args[1], Some(ty))?;
                let (cloc, _) = self.lower_expr(&args[2], Some(ty))?;
                match ty {
                    Type::Vec(ScalarType::F32) => {
                        let (Loc::VReg(av), Loc::VReg(bv), Loc::VReg(cv)) = (aloc, bloc, cloc) else {
                            unreachable!()
                        };
                        let (r0, ra, rb, rc) =
                            (self.vreg(0), self.vreg(av), self.vreg(bv), self.vreg(cv));
                        self.line(format!("vmovups {r0}, {rc}"));
                        self.line(format!("vfmadd231ps {r0}, {ra}, {rb}"));
                        self.temp_v = saved_temp_v;
                        let d = self.alloc_temp_v()?;
                        let rd = self.vreg(d);
                        self.line(format!("vmovups {rd}, {r0}"));
                        Ok((Loc::VReg(d), ty))
                    }
                    Type::Scalar(ScalarType::F32) => {
                        self.temp_v = saved_temp_v;
                        let (Loc::Slot(a), Loc::Slot(b), Loc::Slot(c)) = (aloc, bloc, cloc) else {
                            unreachable!()
                        };
                        let d = self.alloc_temp_slot();
                        self.line(format!("vmovss xmm0, [rbp - {c}]"));
                        self.line(format!("vmovss xmm1, [rbp - {a}]"));
                        self.line(format!("vmovss xmm2, [rbp - {b}]"));
                        self.line("vfmadd231ss xmm0, xmm1, xmm2");
                        self.line(format!("vmovss [rbp - {d}], xmm0"));
                        Ok((Loc::Slot(d), ty))
                    }
                    _ => unreachable!(),
                }
            }
            "min" | "max" => {
                let saved_temp_v = self.temp_v;
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                let (bloc, _) = self.lower_expr(&args[1], Some(ty))?;
                let is_max = name == "max";
                match ty {
                    Type::Vec(elem) => {
                        let (Loc::VReg(av), Loc::VReg(bv)) = (aloc, bloc) else { unreachable!() };
                        self.temp_v = saved_temp_v;
                        let d = self.alloc_temp_v()?;
                        let (rd, ra, rb) = (self.vreg(d), self.vreg(av), self.vreg(bv));
                        let op = match (is_max, elem) {
                            (true, ScalarType::F32) => "vmaxps",
                            (false, ScalarType::F32) => "vminps",
                            (true, ScalarType::I32) => "vpmaxsd",
                            (false, ScalarType::I32) => "vpminsd",
                            (true, _) => "vpmaxud",
                            (false, _) => "vpminud",
                        };
                        self.line(format!("{op} {rd}, {ra}, {rb}"));
                        Ok((Loc::VReg(d), ty))
                    }
                    Type::Scalar(ScalarType::F32) => {
                        let (Loc::Slot(a), Loc::Slot(b)) = (aloc, bloc) else { unreachable!() };
                        let d = self.alloc_temp_slot();
                        self.line(format!("vmovss xmm0, [rbp - {a}]"));
                        self.line(format!("vmovss xmm1, [rbp - {b}]"));
                        self.line(format!(
                            "{} xmm0, xmm0, xmm1",
                            if is_max { "vmaxss" } else { "vminss" }
                        ));
                        self.line(format!("vmovss [rbp - {d}], xmm0"));
                        Ok((Loc::Slot(d), ty))
                    }
                    Type::Scalar(elem) => {
                        let (Loc::Slot(a), Loc::Slot(b)) = (aloc, bloc) else { unreachable!() };
                        let d = self.alloc_temp_slot();
                        let (ra, rc) = if elem.is_64bit() { ("rax", "rcx") } else { ("eax", "ecx") };
                        self.line(format!("mov {ra}, [rbp - {a}]"));
                        self.line(format!("mov {rc}, [rbp - {b}]"));
                        self.line(format!("cmp {ra}, {rc}"));
                        let cmov = match (is_max, elem.is_signed()) {
                            (true, true) => "cmovl",
                            (false, true) => "cmovg",
                            (true, false) => "cmovb",
                            (false, false) => "cmova",
                        };
                        self.line(format!("{cmov} {ra}, {rc}"));
                        self.line(format!("mov [rbp - {d}], {ra}"));
                        Ok((Loc::Slot(d), ty))
                    }
                    _ => unreachable!(),
                }
            }
            "bitcast_u32" => {
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                let out_ty = match ty {
                    Type::Vec(ScalarType::F32) => Type::Vec(ScalarType::U32),
                    Type::Scalar(ScalarType::F32) => Type::Scalar(ScalarType::U32),
                    _ => unreachable!(),
                };
                Ok((aloc, out_ty))
            }
            "bitcast_f32" => {
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                let out_ty = match ty {
                    Type::Vec(ScalarType::U32) => Type::Vec(ScalarType::F32),
                    Type::Scalar(ScalarType::U32) => Type::Scalar(ScalarType::F32),
                    _ => unreachable!(),
                };
                Ok((aloc, out_ty))
            }
            "sqrt" | "rsqrt" | "rcp" | "abs" | "exp2" | "exp" | "log2" | "tanh" | "sin" | "cos"
            | "floor" | "ceil" | "trunc" => {
                let saved_temp_v = self.temp_v;
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                match ty {
                    Type::Vec(ScalarType::F32) => {
                        let Loc::VReg(av) = aloc else { unreachable!() };
                        self.temp_v = saved_temp_v;
                        let d = self.alloc_temp_v()?;
                        self.emit_unary_f32_vec(name, d, av);
                        Ok((Loc::VReg(d), ty))
                    }
                    Type::Scalar(ScalarType::F32) => {
                        let Loc::Slot(a) = aloc else { unreachable!() };
                        let d = self.alloc_temp_slot();
                        self.temp_v = saved_temp_v;
                        let tmp_v = self.alloc_temp_v()?;
                        let r3 = self.vreg(3);
                        self.line(format!("vbroadcastss {r3}, [rbp - {a}]"));
                        self.emit_unary_f32_vec(name, tmp_v, 3);
                        self.line(format!("vmovss [rbp - {d}], xmm{tmp_v}"));
                        self.temp_v = saved_temp_v;
                        Ok((Loc::Slot(d), ty))
                    }
                    _ => unreachable!(),
                }
            }
            "select" => {
                let saved_temp_v = self.temp_v;
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                let (Loc::VReg(av), ty) = self.lower_expr(&args[1], None)? else { unreachable!() };
                let (Loc::VReg(bv), _) = self.lower_expr(&args[2], Some(ty))? else { unreachable!() };
                let (r0, ra, rb) = (self.vreg(0), self.vreg(av), self.vreg(bv));
                if self.is_avx512() {
                    let Loc::Slot(ms) = mloc else { unreachable!() };
                    self.line(format!("mov ecx, [rbp - {ms}]"));
                    self.line("kmovw k1, ecx");
                    self.line(format!("vmovups {r0}, {rb}"));
                    self.line(format!("vmovups {r0}{{k1}}, {ra}"));
                } else {
                    let Loc::VReg(mv) = mloc else { unreachable!() };
                    let rm = self.vreg(mv);
                    // vblendvps dst, false_val, true_val, mask
                    self.line(format!("vblendvps {r0}, {rb}, {ra}, {rm}"));
                }
                self.temp_v = saved_temp_v;
                let d = self.alloc_temp_v()?;
                let rd = self.vreg(d);
                self.line(format!("vmovups {rd}, {r0}"));
                Ok((Loc::VReg(d), ty))
            }
            "reduce_sum" | "reduce_max" | "reduce_min" => {
                let saved_temp_v = self.temp_v;
                let (Loc::VReg(vv), vty) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let Type::Vec(elem) = vty else { unreachable!() };
                let op = match (name, elem) {
                    ("reduce_sum", ScalarType::F32) => "vaddps",
                    ("reduce_max", ScalarType::F32) => "vmaxps",
                    ("reduce_min", ScalarType::F32) => "vminps",
                    ("reduce_sum", _) => "vpaddd",
                    ("reduce_max", ScalarType::I32) => "vpmaxsd",
                    ("reduce_min", ScalarType::I32) => "vpminsd",
                    ("reduce_max", ScalarType::U32) => "vpmaxud",
                    ("reduce_min", ScalarType::U32) => "vpminud",
                    _ => unreachable!(),
                };
                let d = self.alloc_temp_slot();
                let rv = self.vreg(vv);
                let r0 = self.vreg(0);
                self.line(format!("vmovups {r0}, {rv}"));
                self.temp_v = saved_temp_v;
                if self.is_avx512() {
                    self.line("vextractf32x8 ymm1, zmm0, 1");
                    self.line(format!("{op} ymm0, ymm0, ymm1"));
                }
                if self.is_avx512() || self.is_avx2() {
                    self.line("vextractf128 xmm1, ymm0, 1");
                    self.line(format!("{op} xmm0, xmm0, xmm1"));
                }
                // Works identically for f32 and 32-bit int ops across 4 lanes of xmm0!
                self.line("vshufps xmm1, xmm0, xmm0, 0x4e");
                self.line(format!("{op} xmm0, xmm0, xmm1"));
                self.line("vshufps xmm1, xmm0, xmm0, 0xb1");
                self.line(format!("{op} xmm0, xmm0, xmm1"));
                self.line(format!("vmovss [rbp - {d}], xmm0"));
                Ok((Loc::Slot(d), Type::Scalar(elem)))
            }
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("unsupported builtin '{name}' on x86-64"),
            )),
        }
    }
}
