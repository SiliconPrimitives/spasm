//! Complete GCN 5 / Vega (GFX9 / `gfx90c`) table-driven disassembler.

pub use crate::decode_rdna::DecodedInst;
use crate::gcn5::encode_full::{
    FLAT_SEG_FLAT, FLAT_SEG_GLOBAL, FLAT_SEG_SCRATCH, GFX9_FLAT_SADDR_OFF, GFX9_SGPR_M0,
    PREF_DS, PREF_EXP, PREF_FLAT, PREF_MIMG, PREF_MTBUF, PREF_MUBUF, PREF_SMEM, PREF_SOP1,
    PREF_SOP2, PREF_SOPC, PREF_SOPK, PREF_SOPP, PREF_VINTRP, PREF_VOP1, PREF_VOP3, PREF_VOP3P,
    PREF_VOPC,
};
use crate::gcn5::isa_gen::{
    lookup_full_by_fmt_op, lookup_full_by_mnemonic, EncFmt, FullInstDesc, OpKind, OpRole, OpSpec,
    FLAG_BRANCH, FLAG_IS_ATOMIC, FLAG_MANDATORY_LIT, FLAG_VOP3P_HI_DEFAULT, FLAG_WAVE_MASK_DST,
};
use crate::rdna4::operand::{format_vgpr_range, Src, SRC_DPP16, SRC_LITERAL};
use crate::IsaError;

fn reg_count(bits: u16) -> u8 {
    if bits <= 32 {
        1
    } else {
        bits.div_ceil(32) as u8
    }
}

fn sign_extend_13(v: u32) -> i32 {
    let raw = (v & 0x1FFF) as i32;
    if (raw & 0x1000) != 0 {
        raw | !0x1FFF
    } else {
        raw
    }
}

fn format_gfx9_scalar_reg(code: u8) -> String {
    match code {
        0..=101 => format!("s{code}"),
        0x66 => "flat_scratch_lo".to_string(),
        0x67 => "flat_scratch_hi".to_string(),
        0x68 => "xnack_mask_lo".to_string(),
        0x69 => "xnack_mask_hi".to_string(),
        0x6A => "vcc_lo".to_string(),
        0x6B => "vcc_hi".to_string(),
        0x6C..=0x7B => format!("ttmp{}", code - 0x6C),
        GFX9_SGPR_M0 => "m0".to_string(),
        0x7E => "exec_lo".to_string(),
        0x7F => "exec_hi".to_string(),
        other => format!("s?({other})"),
    }
}

fn format_gfx9_scalar_range(base: u8, count: u8) -> String {
    if count == 2 {
        if base == 0x6A {
            return "vcc".to_string();
        }
        if base == 0x7E {
            return "exec".to_string();
        }
        if base == 0x66 {
            return "flat_scratch".to_string();
        }
    }
    if count <= 1 || base > 101 {
        format_gfx9_scalar_reg(base)
    } else {
        format!("s[{}:{}]", base, base + count - 1)
    }
}

fn format_gfx9_code(code: u16, lit: Option<u32>, spec: OpSpec) -> String {
    if code >= 256 {
        let v = (code - 256) as u8;
        return format_vgpr_range(v, reg_count(spec.bits));
    }
    if code <= 101 && spec.bits > 32 && spec.kind != OpKind::Imm {
        return format_gfx9_scalar_range(code as u8, reg_count(spec.bits));
    }
    if code == 0x6A && spec.bits == 64 {
        return "vcc".to_string();
    }
    if code == 0x7E && spec.bits == 64 {
        return "exec".to_string();
    }
    if code == GFX9_SGPR_M0 as u16 {
        return "m0".to_string();
    }
    Src::format_code(code, lit)
}

fn format_waitcnt(imm: u16) -> String {
    let vm = ((imm >> 10) & 0x30) | (imm & 0x0F);
    let lgkm = (imm >> 8) & 0x0F;
    let exp = (imm >> 4) & 0x07;
    let mut parts = Vec::new();
    if vm != 0x3F {
        parts.push(format!("vmcnt({vm})"));
    }
    if exp != 0x07 {
        parts.push(format!("expcnt({exp})"));
    }
    if lgkm != 0x0F {
        parts.push(format!("lgkmcnt({lgkm})"));
    }
    if parts.is_empty() {
        format!("s_waitcnt 0x{imm:x}")
    } else {
        format!("s_waitcnt {}", parts.join(" "))
    }
}

fn format_dpp16(dpp_word: u32) -> (u8, String) {
    let vsrc0 = (dpp_word & 0xFF) as u8;
    let ctrl = (dpp_word >> 8) & 0x1FF;
    let bound_ctrl = ((dpp_word >> 19) & 1) != 0;
    let bank_mask = (dpp_word >> 24) & 0xF;
    let row_mask = (dpp_word >> 28) & 0xF;
    let ctrl_s = match ctrl {
        0x000..=0x0FF => format!(
            "quad_perm:[{},{},{},{}]",
            ctrl & 3,
            (ctrl >> 2) & 3,
            (ctrl >> 4) & 3,
            (ctrl >> 6) & 3
        ),
        0x101..=0x10F => format!("row_shl:{}", ctrl - 0x100),
        0x111..=0x11F => format!("row_shr:{}", ctrl - 0x110),
        0x121..=0x12F => format!("row_ror:{}", ctrl - 0x120),
        0x130 => "wave_shl:1".to_string(),
        0x134 => "wave_rol:1".to_string(),
        0x138 => "wave_shr:1".to_string(),
        0x13C => "wave_ror:1".to_string(),
        0x140 => "row_mirror".to_string(),
        0x141 => "row_half_mirror".to_string(),
        0x142 => "row_bcast:15".to_string(),
        0x143 => "row_bcast:31".to_string(),
        _ => format!("dpp_ctrl:0x{ctrl:x}"),
    };
    let mut s = ctrl_s;
    if row_mask != 0xF {
        s.push_str(&format!(" row_mask:0x{row_mask:x}"));
    }
    if bank_mask != 0xF {
        s.push_str(&format!(" bank_mask:0x{bank_mask:x}"));
    }
    if bound_ctrl {
        s.push_str(" bound_ctrl:1");
    }
    (vsrc0, s)
}

fn has_e32_form(mnemonic: &str) -> bool {
    lookup_full_by_mnemonic(mnemonic)
        .iter()
        .any(|d| matches!(d.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc))
}

fn apply_vop3_mod(s: String, abs: bool, neg: bool) -> String {
    let s = if abs { format!("|{s}|") } else { s };
    if neg {
        format!("-{s}")
    } else {
        s
    }
}

pub fn disassemble(words: &[u32]) -> Result<Vec<DecodedInst>, IsaError> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < words.len() {
        let start = i;
        let w0 = words[i];
        i += 1;

        let text = if (w0 & 0xFF80_0000) == PREF_SOPP {
            let op = ((w0 >> 16) & 0x7F) as u16;
            let imm = (w0 & 0xFFFF) as u16;
            match lookup_full_by_fmt_op(EncFmt::Sopp, op) {
                Some(d) if d.mnemonic == "s_waitcnt" => format_waitcnt(imm),
                Some(d) if (d.flags & FLAG_BRANCH) != 0 => {
                    format!("{} {:+}", d.mnemonic, imm as i16)
                }
                Some(d) if d.n_ops == 0 => d.mnemonic.to_string(),
                Some(d) => format!("{} 0x{imm:x}", d.mnemonic),
                None => format!(".long 0x{w0:08x} ; unknown SOPP op={op}"),
            }
        } else if (w0 & 0xFF80_0000) == PREF_SOP1 {
            let op = ((w0 >> 8) & 0xFF) as u16;
            let sdst = ((w0 >> 16) & 0x7F) as u8;
            let ssrc0 = (w0 & 0xFF) as u16;
            let lit = if ssrc0 == SRC_LITERAL {
                let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated SOP1 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Sop1, op) {
                Some(d) => format_scalar_ops(d, sdst, ssrc0, 0, lit),
                None => format!(".long 0x{w0:08x} ; unknown SOP1 op={op}"),
            }
        } else if (w0 & 0xFF80_0000) == PREF_SOPC {
            let op = ((w0 >> 16) & 0x7F) as u16;
            let ssrc0 = (w0 & 0xFF) as u16;
            let ssrc1 = ((w0 >> 8) & 0xFF) as u16;
            let lit = if ssrc0 == SRC_LITERAL || ssrc1 == SRC_LITERAL {
                let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated SOPC literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Sopc, op) {
                Some(d) => format_scalar_ops(d, 0, ssrc0, ssrc1, lit),
                None => format!(".long 0x{w0:08x} ; unknown SOPC op={op}"),
            }
        } else if (w0 & 0xF000_0000) == PREF_SOPK {
            let op = ((w0 >> 23) & 0x1F) as u16;
            let sdst = ((w0 >> 16) & 0x7F) as u8;
            let imm = (w0 & 0xFFFF) as u16;
            match lookup_full_by_fmt_op(EncFmt::Sopk, op) {
                Some(d) => {
                    let lit = if (d.flags & FLAG_MANDATORY_LIT) != 0 {
                        let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated SOPK literal"))?;
                        i += 1;
                        Some(v)
                    } else {
                        None
                    };
                    if (d.flags & FLAG_BRANCH) != 0 {
                        format!("{} {}, {:+}", d.mnemonic, format_gfx9_scalar_reg(sdst), imm as i16)
                    } else if let Some(v) = lit {
                        format!("{} {}, 0x{imm:x}, 0x{v:08x}", d.mnemonic, format_gfx9_scalar_reg(sdst))
                    } else {
                        format!("{} {}, {}", d.mnemonic, format_gfx9_scalar_reg(sdst), imm as i16)
                    }
                }
                None => format!(".long 0x{w0:08x} ; unknown SOPK op={op}"),
            }
        } else if (w0 & 0xC000_0000) == PREF_SOP2 {
            let op = ((w0 >> 23) & 0x7F) as u16;
            let sdst = ((w0 >> 16) & 0x7F) as u8;
            let ssrc1 = ((w0 >> 8) & 0xFF) as u16;
            let ssrc0 = (w0 & 0xFF) as u16;
            let lit = if ssrc0 == SRC_LITERAL || ssrc1 == SRC_LITERAL {
                let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated SOP2 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Sop2, op) {
                Some(d) => format_scalar_ops(d, sdst, ssrc0, ssrc1, lit),
                None => format!(".long 0x{w0:08x} ; unknown SOP2 op={op}"),
            }
        } else if (w0 & 0xFC00_0000) == PREF_SMEM {
            let w1 = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated SMEM"))?;
            i += 1;
            let op = ((w0 >> 18) & 0xFF) as u16;
            let imm = ((w0 >> 17) & 1) != 0;
            let glc = ((w0 >> 16) & 1) != 0;
            let nv = ((w0 >> 15) & 1) != 0;
            let soff_en = ((w0 >> 14) & 1) != 0;
            let sdata = ((w0 >> 6) & 0x7F) as u8;
            let sbase = ((w0 & 0x3F) << 1) as u8;
            let soffset = ((w1 >> 25) & 0x7F) as u8;
            let offset = w1 & 0x001F_FFFF;
            match lookup_full_by_fmt_op(EncFmt::Smem, op) {
                Some(d) if d.n_ops == 0 => d.mnemonic.to_string(),
                Some(d) => {
                    let data_regs = reg_count(d.ops[0].bits);
                    let base_regs = reg_count(d.ops[1].bits);
                    let off_s = if imm && soff_en {
                        format!("{} offset:0x{offset:x}", format_gfx9_scalar_reg(soffset))
                    } else if imm {
                        format!("0x{offset:x}")
                    } else {
                        format_gfx9_scalar_reg((offset & 0x7F) as u8)
                    };
                    let mut s = format!(
                        "{} {}, {}, {}",
                        d.mnemonic,
                        format_gfx9_scalar_range(sdata, data_regs),
                        format_gfx9_scalar_range(sbase, base_regs),
                        off_s
                    );
                    if glc {
                        s.push_str(" glc");
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown SMEM op={op}"),
            }
        } else if (w0 & 0xFE00_0000) == PREF_VOP1 {
            let op = ((w0 >> 9) & 0xFF) as u16;
            let vdst = ((w0 >> 17) & 0xFF) as u8;
            let src0 = (w0 & 0x1FF) as u16;
            let (lit, dpp) = if src0 == SRC_LITERAL {
                let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated VOP1 literal"))?;
                i += 1;
                (Some(v), None)
            } else if src0 == SRC_DPP16 {
                let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated VOP1 DPP"))?;
                i += 1;
                (None, Some(format_dpp16(v)))
            } else {
                (None, None)
            };
            match lookup_full_by_fmt_op(EncFmt::Vop1, op) {
                Some(d) => {
                    let dst_s = if d.ops[0].kind == OpKind::Sgpr {
                        format_gfx9_scalar_range(vdst, reg_count(d.ops[0].bits))
                    } else {
                        format_vgpr_range(vdst, reg_count(d.ops[0].bits))
                    };
                    if let Some((vsrc0, dpp_s)) = dpp {
                        format!("{}_dpp {dst_s}, v{vsrc0} {dpp_s}", d.mnemonic)
                    } else if d.n_ops >= 2 {
                        let s0 = format_gfx9_code(src0, lit, d.ops[1]);
                        format!("{} {dst_s}, {s0}", d.mnemonic)
                    } else {
                        d.mnemonic.to_string()
                    }
                }
                None => format!(".long 0x{w0:08x} ; unknown VOP1 op={op}"),
            }
        } else if (w0 & 0xFE00_0000) == PREF_VOPC {
            let op = ((w0 >> 17) & 0xFF) as u16;
            let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
            let src0 = (w0 & 0x1FF) as u16;
            let lit = if src0 == SRC_LITERAL {
                let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated VOPC literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Vopc, op) {
                Some(d) => {
                    let s0 = format_gfx9_code(src0, lit, d.ops[1]);
                    let s1 = format_vgpr_range(vsrc1, reg_count(d.ops[2].bits));
                    format!("{} vcc, {s0}, {s1}", d.mnemonic)
                }
                None => format!(".long 0x{w0:08x} ; unknown VOPC op={op}"),
            }
        } else if (w0 & 0x8000_0000) == 0 {
            let op = ((w0 >> 25) & 0x3F) as u16;
            let vdst = ((w0 >> 17) & 0xFF) as u8;
            let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
            let src0 = (w0 & 0x1FF) as u16;
            let d_opt = lookup_full_by_fmt_op(EncFmt::Vop2, op);
            let mand_lit = d_opt.is_some_and(|d| (d.flags & FLAG_MANDATORY_LIT) != 0);
            let (lit, dpp) = if src0 == SRC_DPP16 {
                let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated VOP2 DPP"))?;
                i += 1;
                (None, Some(format_dpp16(v)))
            } else if src0 == SRC_LITERAL || mand_lit {
                let v = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated VOP2 literal"))?;
                i += 1;
                (Some(v), None)
            } else {
                (None, None)
            };
            match d_opt {
                Some(d) => {
                    let dst_s = format_vgpr_range(vdst, reg_count(d.ops[0].bits));
                    let mut parts = vec![dst_s];
                    for idx in 1..(d.n_ops as usize) {
                        let sp = d.ops[idx];
                        match sp.role {
                            OpRole::Src0 => {
                                if let Some((vsrc0, _)) = dpp {
                                    parts.push(format!("v{vsrc0}"));
                                } else {
                                    parts.push(format_gfx9_code(src0, lit, sp));
                                }
                            }
                            OpRole::Vsrc1 => parts.push(format_vgpr_range(vsrc1, reg_count(sp.bits))),
                            OpRole::Vcc => parts.push("vcc".to_string()),
                            OpRole::Lit => {
                                if let Some(v) = lit {
                                    parts.push(format!("0x{v:08x}"));
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some((_, dpp_s)) = dpp {
                        format!("{}_dpp {} {dpp_s}", d.mnemonic, parts.join(", "))
                    } else {
                        format!("{} {}", d.mnemonic, parts.join(", "))
                    }
                }
                None => format!(".long 0x{w0:08x} ; unknown VOP2 op={op}"),
            }
        } else if (w0 & 0xFF80_0000) == PREF_VOP3P {
            let w1 = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated VOP3P"))?;
            i += 1;
            let op = ((w0 >> 16) & 0x7F) as u16;
            let vdst = (w0 & 0xFF) as u8;
            let neg_hi = ((w0 >> 8) & 7) as u8;
            let opsel = ((w0 >> 11) & 7) as u8;
            let hi2 = ((w0 >> 14) & 1) as u8;
            let clamp = ((w0 >> 15) & 1) != 0;
            let src0 = (w1 & 0x1FF) as u16;
            let src1 = ((w1 >> 9) & 0x1FF) as u16;
            let src2 = ((w1 >> 18) & 0x1FF) as u16;
            let hi01 = ((w1 >> 27) & 3) as u8;
            let opsel_hi = (hi2 << 2) | hi01;
            let neg_lo = ((w1 >> 29) & 7) as u8;
            match lookup_full_by_fmt_op(EncFmt::Vop3p, op) {
                Some(d) => {
                    let mut parts = vec![format_vgpr_range(vdst, reg_count(d.ops[0].bits))];
                    for idx in 1..(d.n_ops as usize) {
                        let sp = d.ops[idx];
                        let code = match sp.role {
                            OpRole::Src0 => src0,
                            OpRole::Src1 => src1,
                            OpRole::Src2 => src2,
                            _ => continue,
                        };
                        parts.push(format_gfx9_code(code, None, sp));
                    }
                    let mut s = format!("{} {}", d.mnemonic, parts.join(", "));
                    let def_hi = if (d.flags & FLAG_VOP3P_HI_DEFAULT) != 0 {
                        if d.n_ops >= 4 { 7 } else { 3 }
                    } else {
                        0
                    };
                    if opsel != 0 {
                        s.push_str(&format!(" op_sel:[{},{},{}]", opsel & 1, (opsel >> 1) & 1, (opsel >> 2) & 1));
                    }
                    if opsel_hi != def_hi {
                        s.push_str(&format!(" op_sel_hi:[{},{},{}]", opsel_hi & 1, (opsel_hi >> 1) & 1, (opsel_hi >> 2) & 1));
                    }
                    if neg_lo != 0 {
                        s.push_str(&format!(" neg_lo:[{},{},{}]", neg_lo & 1, (neg_lo >> 1) & 1, (neg_lo >> 2) & 1));
                    }
                    if neg_hi != 0 {
                        s.push_str(&format!(" neg_hi:[{},{},{}]", neg_hi & 1, (neg_hi >> 1) & 1, (neg_hi >> 2) & 1));
                    }
                    if clamp {
                        s.push_str(" clamp");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VOP3P op={op}"),
            }
        } else if (w0 & 0xFC00_0000) == PREF_VOP3 {
            let w1 = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated VOP3"))?;
            i += 1;
            let op = ((w0 >> 16) & 0x3FF) as u16;
            let vdst = (w0 & 0xFF) as u8;
            let abs = ((w0 >> 8) & 7) as u8;
            let sdst = ((w0 >> 8) & 0x7F) as u8;
            let opsel = ((w0 >> 11) & 0xF) as u8;
            let clamp = ((w0 >> 15) & 1) != 0;
            let src0 = (w1 & 0x1FF) as u16;
            let src1 = ((w1 >> 9) & 0x1FF) as u16;
            let src2 = ((w1 >> 18) & 0x1FF) as u16;
            let omod = ((w1 >> 27) & 3) as u8;
            let neg = ((w1 >> 29) & 7) as u8;
            if let Some(d) = lookup_full_by_fmt_op(EncFmt::Vop3Sdst, op) {
                let mut parts = Vec::new();
                for idx in 0..(d.n_ops as usize) {
                    let sp = d.ops[idx];
                    match sp.role {
                        OpRole::Vdst => {
                            if sp.kind == OpKind::Sgpr {
                                let n = if (d.flags & FLAG_WAVE_MASK_DST) != 0 {
                                    2
                                } else {
                                    reg_count(sp.bits)
                                };
                                parts.push(format_gfx9_scalar_range(vdst, n));
                            } else {
                                parts.push(format_vgpr_range(vdst, reg_count(sp.bits)));
                            }
                        }
                        OpRole::Sdst => parts.push(format_gfx9_scalar_range(sdst, 2)),
                        OpRole::Src0 => parts.push(apply_vop3_mod(format_gfx9_code(src0, None, sp), false, (neg & 1) != 0)),
                        OpRole::Src1 => parts.push(apply_vop3_mod(format_gfx9_code(src1, None, sp), false, (neg & 2) != 0)),
                        OpRole::Src2 => parts.push(apply_vop3_mod(format_gfx9_code(src2, None, sp), false, (neg & 4) != 0)),
                        _ => {}
                    }
                }
                let mut s = format!("{}_e64 {}", d.mnemonic, parts.join(", "));
                if clamp { s.push_str(" clamp"); }
                s
            } else if let Some(d) = lookup_full_by_fmt_op(EncFmt::Vop3, op) {
                let mut parts = Vec::new();
                for idx in 0..(d.n_ops as usize) {
                    let sp = d.ops[idx];
                    match sp.role {
                        OpRole::Vdst => {
                            if sp.kind == OpKind::Sgpr {
                                let n = if (d.flags & FLAG_WAVE_MASK_DST) != 0 {
                                    2
                                } else {
                                    reg_count(sp.bits)
                                };
                                parts.push(format_gfx9_scalar_range(vdst, n));
                            } else {
                                parts.push(format_vgpr_range(vdst, reg_count(sp.bits)));
                            }
                        }
                        OpRole::Sdst => {
                            let n = if (d.flags & FLAG_WAVE_MASK_DST) != 0 { 2 } else { reg_count(sp.bits) };
                            parts.push(format_gfx9_scalar_range(vdst, n));
                        }
                        OpRole::Src0 => parts.push(apply_vop3_mod(format_gfx9_code(src0, None, sp), (abs & 1) != 0, (neg & 1) != 0)),
                        OpRole::Src1 => parts.push(apply_vop3_mod(format_gfx9_code(src1, None, sp), (abs & 2) != 0, (neg & 2) != 0)),
                        OpRole::Src2 => parts.push(apply_vop3_mod(format_gfx9_code(src2, None, sp), (abs & 4) != 0, (neg & 4) != 0)),
                        _ => {}
                    }
                }
                let mn = if has_e32_form(d.mnemonic) {
                    format!("{}_e64", d.mnemonic)
                } else {
                    d.mnemonic.to_string()
                };
                let mut s = format!("{mn} {}", parts.join(", "));
                if opsel != 0 {
                    s.push_str(&format!(" op_sel:[{},{},{},{}]", opsel & 1, (opsel >> 1) & 1, (opsel >> 2) & 1, (opsel >> 3) & 1));
                }
                if clamp { s.push_str(" clamp"); }
                match omod {
                    1 => s.push_str(" mul:2"),
                    2 => s.push_str(" mul:4"),
                    3 => s.push_str(" div:2"),
                    _ => {}
                }
                s
            } else {
                format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VOP3 op={op}")
            }
        } else if (w0 & 0xFC00_0000) == PREF_DS {
            let w1 = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated DS"))?;
            i += 1;
            let op = ((w0 >> 17) & 0xFF) as u16;
            let gds = ((w0 >> 16) & 1) != 0;
            let off1 = ((w0 >> 8) & 0xFF) as u8;
            let off0 = (w0 & 0xFF) as u8;
            let vdst = ((w1 >> 24) & 0xFF) as u8;
            let data1 = ((w1 >> 16) & 0xFF) as u8;
            let data0 = ((w1 >> 8) & 0xFF) as u8;
            let addr = (w1 & 0xFF) as u8;
            match lookup_full_by_fmt_op(EncFmt::Ds, op) {
                Some(d) => {
                    let mut parts = Vec::new();
                    for idx in 0..(d.n_ops as usize) {
                        let sp = d.ops[idx];
                        let r = match sp.role {
                            OpRole::Vdst => vdst,
                            OpRole::DsAddr => addr,
                            OpRole::DsData0 => data0,
                            OpRole::DsData1 => data1,
                            _ => continue,
                        };
                        parts.push(format_vgpr_range(r, reg_count(sp.bits)));
                    }
                    let mut s = format!("{} {}", d.mnemonic, parts.join(", "));
                    let is_2off = d.mnemonic.contains("2_b") || d.mnemonic.contains("2st64");
                    if is_2off {
                        if off0 != 0 { s.push_str(&format!(" offset0:{off0}")); }
                        if off1 != 0 { s.push_str(&format!(" offset1:{off1}")); }
                    } else {
                        let off = ((off1 as u16) << 8) | (off0 as u16);
                        if off != 0 { s.push_str(&format!(" offset:{off}")); }
                    }
                    if gds { s.push_str(" gds"); }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown DS op={op}"),
            }
        } else if (w0 & 0xFC00_0000) == PREF_FLAT {
            let w1 = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated FLAT"))?;
            i += 1;
            let op = ((w0 >> 18) & 0x7F) as u16;
            let slc = ((w0 >> 17) & 1) != 0;
            let glc = ((w0 >> 16) & 1) != 0;
            let seg = w0 & (3 << 14);
            let lds = ((w0 >> 13) & 1) != 0;
            let off = if seg == FLAT_SEG_FLAT {
                (w0 & 0x0FFF) as i32
            } else {
                sign_extend_13(w0)
            };
            let vdst = ((w1 >> 24) & 0xFF) as u8;
            let nv = ((w1 >> 23) & 1) != 0;
            let saddr = ((w1 >> 16) & 0x7F) as u8;
            let data = ((w1 >> 8) & 0xFF) as u8;
            let addr = (w1 & 0xFF) as u8;
            let fmt = match seg {
                FLAT_SEG_SCRATCH => EncFmt::FlatScratch,
                FLAT_SEG_GLOBAL => EncFmt::FlatGlobal,
                _ => EncFmt::Flat,
            };
            match lookup_full_by_fmt_op(fmt, op) {
                Some(d) => {
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let mut parts = Vec::new();
                    for idx in 0..(d.n_ops as usize) {
                        let sp = d.ops[idx];
                        match sp.role {
                            OpRole::Vdst => {
                                if !is_atomic || glc {
                                    parts.push(format_vgpr_range(vdst, reg_count(sp.bits)));
                                }
                            }
                            OpRole::Vaddr => {
                                let n = if seg == FLAT_SEG_FLAT || (seg == FLAT_SEG_GLOBAL && saddr == GFX9_FLAT_SADDR_OFF) {
                                    2
                                } else {
                                    1
                                };
                                parts.push(format_vgpr_range(addr, n));
                            }
                            OpRole::Vdata => parts.push(format_vgpr_range(data, reg_count(sp.bits))),
                            OpRole::Saddr => {
                                if saddr == GFX9_FLAT_SADDR_OFF {
                                    parts.push("off".to_string());
                                } else if seg == FLAT_SEG_GLOBAL {
                                    parts.push(format_gfx9_scalar_range(saddr, 2));
                                } else {
                                    parts.push(format_gfx9_scalar_reg(saddr));
                                }
                            }
                            _ => {}
                        }
                    }
                    let mut s = format!("{} {}", d.mnemonic, parts.join(", "));
                    if off != 0 { s.push_str(&format!(" offset:{off}")); }
                    if glc { s.push_str(" glc"); }
                    if slc { s.push_str(" slc"); }
                    if lds { s.push_str(" lds"); }
                    if nv { s.push_str(" nv"); }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown FLAT op={op}"),
            }
        } else if (w0 & 0xFC00_0000) == PREF_VINTRP {
            let op = ((w0 >> 16) & 3) as u16;
            let vdst = ((w0 >> 18) & 0xFF) as u8;
            let attr = ((w0 >> 10) & 0x3F) as u8;
            let chan = ((w0 >> 8) & 3) as u8;
            let vsrc = (w0 & 0xFF) as u8;
            let ch = ['x', 'y', 'z', 'w'][chan as usize];
            match lookup_full_by_fmt_op(EncFmt::Vinterp, op) {
                Some(d) => format!("{} v{vdst}, v{vsrc}, attr{attr}.{ch}", d.mnemonic),
                None => format!(".long 0x{w0:08x} ; unknown VINTRP op={op}"),
            }
        } else if (w0 & 0xFC00_0000) == PREF_EXP {
            let w1 = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated EXP"))?;
            i += 1;
            let tgt = ((w0 >> 4) & 0x3F) as u8;
            let done = ((w0 >> 11) & 1) != 0;
            let mut s = format!(
                "exp tgt:{tgt}, v{}, v{}, v{}, v{}",
                w1 & 0xFF, (w1 >> 8) & 0xFF, (w1 >> 16) & 0xFF, (w1 >> 24) & 0xFF
            );
            if done { s.push_str(" done"); }
            s
        } else if matches!(w0 & 0xFC00_0000, PREF_MUBUF | PREF_MTBUF | PREF_MIMG) {
            let w1 = *words.get(i).ok_or(IsaError::InvalidBytecode("truncated MBUF/MIMG"))?;
            i += 1;
            format!(".long 0x{w0:08x}, 0x{w1:08x}")
        } else {
            format!(".long 0x{w0:08x}")
        };

        out.push(DecodedInst {
            byte_offset: start * 4,
            words: words[start..i].to_vec(),
            text,
        });
    }
    Ok(out)
}

fn format_scalar_ops(
    d: &FullInstDesc,
    sdst: u8,
    ssrc0: u16,
    ssrc1: u16,
    lit: Option<u32>,
) -> String {
    let mut parts = Vec::new();
    for idx in 0..(d.n_ops as usize) {
        let sp = d.ops[idx];
        match sp.role {
            OpRole::Sdst => parts.push(format_gfx9_scalar_range(sdst, reg_count(sp.bits))),
            OpRole::Ssrc0 => parts.push(format_gfx9_code(ssrc0, lit, sp)),
            OpRole::Ssrc1 => parts.push(format_gfx9_code(ssrc1, lit, sp)),
            _ => {}
        }
    }
    if parts.is_empty() {
        d.mnemonic.to_string()
    } else {
        format!("{} {}", d.mnemonic, parts.join(", "))
    }
}

pub fn disassemble_to_string(words: &[u32]) -> Result<String, IsaError> {
    let insts = disassemble(words)?;
    let mut out = String::new();
    for inst in insts {
        out.push_str(&format!("{:04x}: {}\n", inst.byte_offset, inst.text));
    }
    Ok(out)
}
