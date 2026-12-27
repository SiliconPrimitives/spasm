//! Low-level x86-64 machine-code encoder (legacy/REX, VEX, EVEX, ModR/M, SIB, branches).

use super::{BranchKind, Gpr, GprSize, MemOp, VecWidth};

/// Encoded x86-64 instruction (1..=15 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct X86Inst {
    pub bytes: [u8; 15],
    pub len: u8,
}

impl X86Inst {
    pub const fn new() -> Self {
        Self {
            bytes: [0u8; 15],
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, b: u8) -> Result<(), String> {
        let idx = self.len as usize;
        if idx >= 15 {
            return Err("x86-64 instruction exceeds maximum length (15 bytes)".into());
        }
        self.bytes[idx] = b;
        self.len += 1;
        Ok(())
    }

    #[inline]
    pub fn push_slice(&mut self, s: &[u8]) -> Result<(), String> {
        for &b in s {
            self.push(b)?;
        }
        Ok(())
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

/// Either a register number (0..31) or a memory operand for the ModR/M `rm` slot.
#[derive(Debug, Clone, Copy)]
pub enum Rm {
    Reg(u8),
    Mem(MemOp),
}

impl Rm {
    pub fn b_bit(self) -> u8 {
        match self {
            Rm::Reg(r) => (r >> 3) & 1,
            Rm::Mem(m) => m.base.map_or(0, |b| (b.code() >> 3) & 1),
        }
    }

    pub fn x_bit(self, is_evex: bool) -> u8 {
        match self {
            // In EVEX mod=11, bit 4 of rm (zmm16..31) is encoded in the X bit.
            Rm::Reg(r) => {
                if is_evex {
                    (r >> 4) & 1
                } else {
                    0
                }
            }
            Rm::Mem(m) => m.index.map_or(0, |(idx, _)| (idx.code() >> 3) & 1),
        }
    }
}

/// Emit REX prefix when needed (`w | r | x | b != 0 || force_rex`).
pub fn emit_rex(
    out: &mut X86Inst,
    w: bool,
    r: u8,
    x: u8,
    b: u8,
    force_rex: bool,
) -> Result<(), String> {
    let val = 0x40
        | (u8::from(w) << 3)
        | ((r & 1) << 2)
        | ((x & 1) << 1)
        | (b & 1);
    if val != 0x40 || force_rex {
        out.push(val)?;
    }
    Ok(())
}

/// Emit ModR/M (+ optional SIB + optional disp8/disp32).
/// When `is_evex` is true, non-zero displacements always use `disp32` (unscaled in EVEX)
/// to avoid tuple-specific `disp8*N` scaling subtleties.
pub fn emit_modrm_rm(
    out: &mut X86Inst,
    reg_field: u8,
    rm: Rm,
    is_evex: bool,
) -> Result<(), String> {
    let reg = reg_field & 7;
    match rm {
        Rm::Reg(r) => {
            out.push(0xC0 | (reg << 3) | (r & 7))?;
        }
        Rm::Mem(m) => match (m.base, m.index) {
            (None, None) => {
                // Absolute [disp32] via SIB (scale=0, idx=4, base=5, mod=00)
                out.push((reg << 3) | 4)?;
                out.push(0x25)?;
                out.push_slice(&m.disp.to_le_bytes())?;
            }
            (None, Some((idx, scale))) => {
                // [idx*scale + disp32] via SIB (mod=00, base=5)
                let sb = scale_bits(scale)?;
                out.push((reg << 3) | 4)?;
                out.push((sb << 6) | ((idx.code() & 7) << 3) | 5)?;
                out.push_slice(&m.disp.to_le_bytes())?;
            }
            (Some(base), None) => {
                let b = base.code() & 7;
                let (mod_bits, disp_kind) = choose_disp(b, m.disp, is_evex);
                if b == 4 {
                    // rsp/r12 requires SIB byte 0x24
                    out.push((mod_bits << 6) | (reg << 3) | 4)?;
                    out.push(0x24)?;
                } else {
                    out.push((mod_bits << 6) | (reg << 3) | b)?;
                }
                emit_disp(out, disp_kind, m.disp)?;
            }
            (Some(base), Some((idx, scale))) => {
                let b = base.code() & 7;
                let ix = idx.code() & 7;
                if idx == Gpr::Rsp {
                    return Err("rsp cannot be used as an x86-64 SIB index register".into());
                }
                let sb = scale_bits(scale)?;
                let (mod_bits, disp_kind) = choose_disp(b, m.disp, is_evex);
                out.push((mod_bits << 6) | (reg << 3) | 4)?;
                out.push((sb << 6) | (ix << 3) | b)?;
                emit_disp(out, disp_kind, m.disp)?;
            }
        },
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum DispKind {
    None,
    Disp8,
    Disp32,
}

fn choose_disp(base_lo: u8, disp: i32, is_evex: bool) -> (u8, DispKind) {
    if disp == 0 && base_lo != 5 {
        (0b00, DispKind::None)
    } else if disp == 0 && base_lo == 5 {
        // rbp/r13 with 0 disp uses mod=01, disp8=0 (which is 0*N=0 even in EVEX)
        (0b01, DispKind::Disp8)
    } else if !is_evex && (-128..=127).contains(&disp) {
        (0b01, DispKind::Disp8)
    } else {
        (0b10, DispKind::Disp32)
    }
}

fn emit_disp(out: &mut X86Inst, kind: DispKind, disp: i32) -> Result<(), String> {
    match kind {
        DispKind::None => Ok(()),
        DispKind::Disp8 => out.push(disp as i8 as u8),
        DispKind::Disp32 => out.push_slice(&disp.to_le_bytes()),
    }
}

fn scale_bits(scale: u8) -> Result<u8, String> {
    match scale {
        1 => Ok(0),
        2 => Ok(1),
        4 => Ok(2),
        8 => Ok(3),
        _ => Err(format!("invalid SIB scale {scale} (expected 1, 2, 4, or 8)")),
    }
}

/// VEX prefix (2-byte C5 when possible, 3-byte C4 otherwise).
/// - `map`: 1 = 0F, 2 = 0F38, 3 = 0F3A
/// - `pp`:  0 = none, 1 = 66, 2 = F3, 3 = F2
/// - `l`:   0 = 128-bit, 1 = 256-bit
#[allow(clippy::too_many_arguments)]
pub fn emit_vex(
    out: &mut X86Inst,
    map: u8,
    pp: u8,
    l: u8,
    w: u8,
    reg: u8,
    vvvv: u8,
    rm: Rm,
) -> Result<(), String> {
    let r = (reg >> 3) & 1;
    let x = rm.x_bit(false);
    let b = rm.b_bit();
    let v = vvvv & 0xF;
    if map == 1 && w == 0 && x == 0 && b == 0 {
        out.push(0xC5)?;
        out.push(((!r & 1) << 7) | ((!v & 0xF) << 3) | ((l & 1) << 2) | (pp & 3))?;
    } else {
        out.push(0xC4)?;
        out.push(((!r & 1) << 7) | ((!x & 1) << 6) | ((!b & 1) << 5) | (map & 0x1F))?;
        out.push(((w & 1) << 7) | ((!v & 0xF) << 3) | ((l & 1) << 2) | (pp & 3))?;
    }
    Ok(())
}

/// EVEX 4-byte prefix (`62 P0 P1 P2`).
/// - `map`: 1 = 0F, 2 = 0F38, 3 = 0F3A
/// - `pp`:  0 = none, 1 = 66, 2 = F3, 3 = F2
/// - `ll`:  0 = 128-bit, 1 = 256-bit, 2 = 512-bit
#[allow(clippy::too_many_arguments)]
pub fn emit_evex(
    out: &mut X86Inst,
    map: u8,
    pp: u8,
    ll: u8,
    w: u8,
    reg: u8,
    vvvv: u8,
    rm: Rm,
    k_mask: u8,
    zeroing: bool,
    broadcast: bool,
) -> Result<(), String> {
    let r = (reg >> 3) & 1;
    let rp = (reg >> 4) & 1;
    let x = rm.x_bit(true);
    let b = rm.b_bit();
    let v_lo = vvvv & 0xF;
    let vp = (vvvv >> 4) & 1;

    let p0 = ((!r & 1) << 7) | ((!x & 1) << 6) | ((!b & 1) << 5) | ((!rp & 1) << 4) | (map & 0x07);
    let p1 = ((w & 1) << 7) | ((!v_lo & 0xF) << 3) | 0x04 | (pp & 3);
    let p2 = (u8::from(zeroing) << 7)
        | ((ll & 3) << 5)
        | (u8::from(broadcast) << 4)
        | ((!vp & 1) << 3)
        | (k_mask & 7);

    out.push(0x62)?;
    out.push(p0)?;
    out.push(p1)?;
    out.push(p2)?;
    Ok(())
}

/// Emit a VEX or EVEX SIMD instruction automatically choosing VEX when compatible
/// (unless `force_evex`, `width == Zmm`, `reg/vvvv/rm >= 16`, `k_mask != 0`, or `broadcast`).
#[allow(clippy::too_many_arguments)]
pub fn emit_simd(
    out: &mut X86Inst,
    map: u8,
    pp: u8,
    width: VecWidth,
    w_vex: u8,
    w_evex: u8,
    opcode: u8,
    reg: u8,
    vvvv: u8,
    rm: Rm,
    k_mask: u8,
    zeroing: bool,
    broadcast: bool,
    imm8: Option<u8>,
    force_evex: bool,
) -> Result<(), String> {
    let rm_hi = match rm {
        Rm::Reg(r) => r >= 16,
        Rm::Mem(_) => false,
    };
    let use_evex = force_evex
        || width == VecWidth::Zmm
        || reg >= 16
        || vvvv >= 16
        || rm_hi
        || k_mask != 0
        || zeroing
        || broadcast;

    if use_evex {
        let ll = match width {
            VecWidth::Xmm => 0,
            VecWidth::Ymm => 1,
            VecWidth::Zmm => 2,
        };
        emit_evex(out, map, pp, ll, w_evex, reg, vvvv, rm, k_mask, zeroing, broadcast)?;
        out.push(opcode)?;
        emit_modrm_rm(out, reg, rm, true)?;
    } else {
        let l = match width {
            VecWidth::Xmm => 0,
            VecWidth::Ymm => 1,
            VecWidth::Zmm => unreachable!(),
        };
        emit_vex(out, map, pp, l, w_vex, reg, vvvv, rm)?;
        out.push(opcode)?;
        emit_modrm_rm(out, reg, rm, false)?;
    }
    if let Some(imm) = imm8 {
        out.push(imm)?;
    }
    Ok(())
}

/// Helper: check if an 8-bit register requires a REX prefix (`spl`/`bpl`/`sil`/`dil`).
pub fn needs_rex_8bit(g: Gpr, sz: GprSize) -> bool {
    sz == GprSize::B8 && matches!(g, Gpr::Rsp | Gpr::Rbp | Gpr::Rsi | Gpr::Rdi)
}

/// Emit a legacy/REX GPR instruction with optional `0x66` (16-bit) prefix and 1- or 2-byte opcode.
#[allow(clippy::too_many_arguments)]
pub fn emit_gpr_rm(
    out: &mut X86Inst,
    size: GprSize,
    op_prefix: Option<u8>,
    opcode: &[u8],
    reg_field: u8,
    rm: Rm,
    force_rex: bool,
) -> Result<(), String> {
    if size == GprSize::B16 {
        out.push(0x66)?;
    }
    if let Some(p) = op_prefix {
        out.push(p)?;
    }
    emit_rex(
        out,
        size == GprSize::B64,
        (reg_field >> 3) & 1,
        rm.x_bit(false),
        rm.b_bit(),
        force_rex,
    )?;
    out.push_slice(opcode)?;
    emit_modrm_rm(out, reg_field, rm, false)?;
    Ok(())
}

/// Length in bytes of a rel32 branch instruction.
pub fn branch_encoded_len(kind: BranchKind) -> usize {
    match kind {
        BranchKind::Jmp | BranchKind::Call => 5,
        _ => 6,
    }
}

/// Emit a rel32 branch with resolved displacement `rel32`.
pub fn emit_branch_bytes(kind: BranchKind, rel32: i32, out: &mut Vec<u8>) {
    match kind {
        BranchKind::Jmp => {
            out.push(0xE9);
            out.extend_from_slice(&rel32.to_le_bytes());
        }
        BranchKind::Call => {
            out.push(0xE8);
            out.extend_from_slice(&rel32.to_le_bytes());
        }
        _ => {
            let cc = kind.jcc_code().unwrap();
            out.push(0x0F);
            out.push(0x80 | cc);
            out.extend_from_slice(&rel32.to_le_bytes());
        }
    }
}
