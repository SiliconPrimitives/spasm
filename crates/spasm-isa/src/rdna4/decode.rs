//! Complete table-driven RDNA4 (GFX12) disassembler covering all 24 encoding formats,
//! VOP3/VOP3P modifiers, True16 `.l`/`.h`, DPP8/DPP16, and VOPD dual-issue packets.

use crate::rdna4::isa_gen::{
    lookup_full_by_fmt_op, lookup_full_by_mnemonic, EncFmt, FullInstDesc, OpKind, OpRole, OpSpec,
    FLAG_BRANCH, FLAG_IS_ATOMIC, FLAG_IS_STORE, FLAG_MANDATORY_LIT, FLAG_TRUE16,
    FLAG_VOP3P_HI_DEFAULT, FLAG_WAVE_MASK_DST,
};
use crate::rdna4::operand::{
    format_img_dim, format_scalar_range, format_scalar_reg, format_t16_vgpr, format_th,
    format_vgpr_range, Scope, Src, SGPR_NULL, SRC_DPP16, SRC_DPP8, SRC_DPP8_FI, SRC_LITERAL,
};
use crate::IsaError;

/// A single decoded GFX12 instruction with its byte offset, raw words, and native assembly text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedInst {
    pub byte_offset: usize,
    pub words: Vec<u32>,
    pub text: String,
}

fn sign_extend_24(v: u32) -> i32 {
    let raw = (v & 0x00FF_FFFF) as i32;
    if (raw & 0x0080_0000) != 0 {
        raw | !0x00FF_FFFF
    } else {
        raw
    }
}

fn reg_count(bits: u16) -> u8 {
    if bits <= 32 {
        1
    } else {
        bits.div_ceil(32) as u8
    }
}

fn has_e32_form(mnemonic: &str) -> bool {
    lookup_full_by_mnemonic(mnemonic)
        .iter()
        .any(|d| matches!(d.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc))
}

fn format_vsrc_sized(code: u16, lit: Option<u32>, spec: OpSpec, t16_e32: bool) -> String {
    if code >= 256 {
        let v = (code - 256) as u8;
        if t16_e32 && spec.bits == 16 {
            return format_t16_vgpr(v);
        }
        let n = reg_count(spec.bits);
        return format_vgpr_range(v, n);
    }
    if code <= 105 && spec.bits > 32 && spec.kind != OpKind::Imm {
        let n = reg_count(spec.bits);
        return format_scalar_range(code as u8, n);
    }
    Src::format_code(code, lit)
}

fn format_ssrc_sized(code: u16, lit: Option<u32>, spec: OpSpec) -> String {
    if spec.kind == OpKind::Imm {
        return format!("0x{code:x}");
    }
    if code <= 105 && spec.bits > 32 {
        let n = reg_count(spec.bits);
        return format_scalar_range(code as u8, n);
    }
    Src::format_code(code, lit)
}

fn format_sdst_sized(sdst: u8, spec: OpSpec, wave_mask: bool) -> String {
    if wave_mask {
        return format_scalar_reg(sdst);
    }
    let n = reg_count(spec.bits);
    format_scalar_range(sdst, n)
}

fn apply_vop3_mod(s: String, abs: bool, neg: bool) -> String {
    let s = if abs { format!("|{s}|") } else { s };
    if neg {
        format!("-{s}")
    } else {
        s
    }
}

#[derive(Clone, Copy)]
struct DecodedDpp {
    vsrc0: u8,
    src0_abs: bool,
    src0_neg: bool,
    src1_abs: bool,
    src1_neg: bool,
    suffix: DppSuffix,
}

#[derive(Clone, Copy)]
enum DppSuffix {
    Dpp8 { lanes: [u8; 8], fi: bool },
    Dpp16 {
        ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        fi: bool,
    },
}

fn decode_dpp(src0: u16, ext_word: u32) -> DecodedDpp {
    if src0 == SRC_DPP8 || src0 == SRC_DPP8_FI {
        let vsrc0 = (ext_word & 0xFF) as u8;
        let mut lanes = [0u8; 8];
        for (idx, lane) in lanes.iter_mut().enumerate() {
            *lane = ((ext_word >> (8 + idx * 3)) & 7) as u8;
        }
        DecodedDpp {
            vsrc0,
            src0_abs: false,
            src0_neg: false,
            src1_abs: false,
            src1_neg: false,
            suffix: DppSuffix::Dpp8 {
                lanes,
                fi: src0 == SRC_DPP8_FI,
            },
        }
    } else {
        let vsrc0 = (ext_word & 0xFF) as u8;
        let ctrl = ((ext_word >> 8) & 0x1FF) as u16;
        let fi = ((ext_word >> 18) & 1) != 0;
        let bound_ctrl = ((ext_word >> 19) & 1) != 0;
        let src0_neg = ((ext_word >> 20) & 1) != 0;
        let src0_abs = ((ext_word >> 21) & 1) != 0;
        let src1_neg = ((ext_word >> 22) & 1) != 0;
        let src1_abs = ((ext_word >> 23) & 1) != 0;
        let bank_mask = ((ext_word >> 24) & 0xF) as u8;
        let row_mask = ((ext_word >> 28) & 0xF) as u8;
        DecodedDpp {
            vsrc0,
            src0_abs,
            src0_neg,
            src1_abs,
            src1_neg,
            suffix: DppSuffix::Dpp16 {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            },
        }
    }
}

fn format_dpp_suffix(dpp: DecodedDpp) -> String {
    match dpp.suffix {
        DppSuffix::Dpp8 { lanes, fi } => {
            let mut s = format!(
                " dpp8:[{},{},{},{},{},{},{},{}]",
                lanes[0], lanes[1], lanes[2], lanes[3], lanes[4], lanes[5], lanes[6], lanes[7]
            );
            if fi {
                s.push_str(" fi:1");
            }
            s
        }
        DppSuffix::Dpp16 {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            fi,
        } => {
            let ctrl_str = match ctrl {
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
                0x140 => "row_mirror".to_string(),
                0x141 => "row_half_mirror".to_string(),
                0x150..=0x15F => format!("row_share:{}", ctrl - 0x150),
                0x160..=0x16F => format!("row_xmask:{}", ctrl - 0x160),
                _ => format!("dpp_ctrl:0x{ctrl:x}"),
            };
            let mut s = format!(" {ctrl_str} row_mask:0x{row_mask:x} bank_mask:0x{bank_mask:x}");
            if bound_ctrl {
                s.push_str(" bound_ctrl:1");
            }
            if fi {
                s.push_str(" fi:1");
            }
            s
        }
    }
}

fn is_dpp_src(code: u16) -> bool {
    matches!(code, SRC_DPP8 | SRC_DPP8_FI | SRC_DPP16)
}

fn format_vopd_half(
    d: &FullInstDesc,
    vdst: u8,
    src0: u16,
    vsrc1: u8,
    lit: Option<u32>,
) -> String {
    let mut parts = Vec::with_capacity(d.n_ops as usize);
    for idx in 0..d.n_ops as usize {
        let spec = d.ops[idx];
        let s = match spec.role {
            OpRole::Vdst => format!("v{vdst}"),
            OpRole::Src0 => Src::format_code(src0, lit),
            OpRole::Vsrc1 => format!("v{vsrc1}"),
            OpRole::Lit => match lit {
                Some(v) => format!("0x{v:08x}"),
                None => "0x0".to_string(),
            },
            OpRole::Vcc => "vcc_lo".to_string(),
            _ => continue,
        };
        parts.push(s);
    }
    if parts.is_empty() {
        d.mnemonic.to_string()
    } else {
        format!("{} {}", d.mnemonic, parts.join(", "))
    }
}

fn format_export_tgt(tgt: u8) -> String {
    match tgt {
        0..=7 => format!("mrt{tgt}"),
        8 => "mrtz".to_string(),
        9 => "null".to_string(),
        12..=15 => format!("pos{}", tgt - 12),
        20 => "prim".to_string(),
        21 => "dual_src_blend0".to_string(),
        22 => "dual_src_blend1".to_string(),
        32..=63 => format!("param{}", tgt - 32),
        _ => format!("{tgt}"),
    }
}

/// Disassemble a slice of GFX12 32-bit machine words into native assembly lines.
pub fn disassemble(words: &[u32]) -> Result<Vec<DecodedInst>, IsaError> {
    let mut out = Vec::new();
    let mut i = 0;

    while i < words.len() {
        let start = i;
        let w0 = words[i];
        i += 1;

        let text = if (w0 & 0xFF80_0000) == 0xBF80_0000 {
            // SOPP (32-bit)
            let op = ((w0 >> 16) & 0x7F) as u16;
            let imm = (w0 & 0xFFFF) as u16;
            match lookup_full_by_fmt_op(EncFmt::Sopp, op) {
                Some(d) if (d.flags & FLAG_BRANCH) != 0 => {
                    let rel = imm as i16;
                    let target = ((start as isize + 1) + rel as isize) * 4;
                    format!("{} {:+} ; -> 0x{:x}", d.mnemonic, rel, target.max(0))
                }
                Some(d) if d.n_ops == 0 && imm == 0 => d.mnemonic.to_string(),
                Some(d) => format!("{} 0x{:x}", d.mnemonic, imm),
                None => format!(".long 0x{w0:08x} ; unknown SOPP op 0x{op:02x}"),
            }
        } else if (w0 & 0xFF80_0000) == 0xBF00_0000 {
            // SOPC (32-bit + optional literal)
            let op = ((w0 >> 16) & 0x7F) as u16;
            let ssrc1 = ((w0 >> 8) & 0xFF) as u16;
            let ssrc0 = (w0 & 0xFF) as u16;
            let lit = if ssrc0 == SRC_LITERAL || ssrc1 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated SOPC literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Sopc, op) {
                Some(d) => format!(
                    "{} {}, {}",
                    d.mnemonic,
                    format_ssrc_sized(ssrc0, lit, d.ops[0]),
                    format_ssrc_sized(ssrc1, lit, d.ops[1])
                ),
                None => format!(".long 0x{w0:08x} ; unknown SOPC op 0x{op:02x}"),
            }
        } else if (w0 & 0xFF80_0000) == 0xBE80_0000 {
            // SOP1 (32-bit + optional literal)
            let sdst = ((w0 >> 16) & 0x7F) as u8;
            let op = ((w0 >> 8) & 0xFF) as u16;
            let ssrc0 = (w0 & 0xFF) as u16;
            let lit = if ssrc0 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated SOP1 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Sop1, op) {
                Some(d) => {
                    let mut parts = Vec::with_capacity(d.n_ops as usize);
                    for idx in 0..d.n_ops as usize {
                        let spec = d.ops[idx];
                        match spec.role {
                            OpRole::Sdst => parts.push(format_sdst_sized(sdst, spec, false)),
                            OpRole::Ssrc0 => parts.push(format_ssrc_sized(ssrc0, lit, spec)),
                            _ => {}
                        }
                    }
                    if parts.is_empty() {
                        d.mnemonic.to_string()
                    } else {
                        format!("{} {}", d.mnemonic, parts.join(", "))
                    }
                }
                None => format!(".long 0x{w0:08x} ; unknown SOP1 op 0x{op:02x}"),
            }
        } else if (w0 & 0xF000_0000) == 0xB000_0000 {
            // SOPK (32-bit + optional mandatory literal for s_setreg_imm32_b32)
            let op = ((w0 >> 23) & 0x1F) as u16;
            let sdst = ((w0 >> 16) & 0x7F) as u8;
            let simm16 = (w0 & 0xFFFF) as u16;
            match lookup_full_by_fmt_op(EncFmt::Sopk, op) {
                Some(d) => {
                    let lit = if (d.flags & FLAG_MANDATORY_LIT) != 0 {
                        let v = *words
                            .get(i)
                            .ok_or(IsaError::InvalidBytecode("truncated SOPK literal"))?;
                        i += 1;
                        Some(v)
                    } else {
                        None
                    };
                    if (d.flags & FLAG_BRANCH) != 0 {
                        let rel = simm16 as i16;
                        let target = ((start as isize + 1) + rel as isize) * 4;
                        format!(
                            "{} {}, {:+} ; -> 0x{:x}",
                            d.mnemonic,
                            format_sdst_sized(sdst, d.ops[0], false),
                            rel,
                            target.max(0)
                        )
                    } else {
                        let mut parts = Vec::with_capacity(d.n_ops as usize);
                        for idx in 0..d.n_ops as usize {
                            let spec = d.ops[idx];
                            match spec.role {
                                OpRole::Sdst => parts.push(format_sdst_sized(sdst, spec, false)),
                                OpRole::Simm16 => parts.push(format!("0x{simm16:x}")),
                                OpRole::Lit => {
                                    parts.push(format!("0x{:08x}", lit.unwrap_or(0)));
                                }
                                _ => {}
                            }
                        }
                        if parts.is_empty() {
                            d.mnemonic.to_string()
                        } else {
                            format!("{} {}", d.mnemonic, parts.join(", "))
                        }
                    }
                }
                None => format!(".long 0x{w0:08x} ; unknown SOPK op 0x{op:02x}"),
            }
        } else if (w0 & 0xC000_0000) == 0x8000_0000 {
            // SOP2 (32-bit + optional literal or mandatory literal)
            let op = ((w0 >> 23) & 0x7F) as u16;
            let sdst = ((w0 >> 16) & 0x7F) as u8;
            let ssrc1 = ((w0 >> 8) & 0xFF) as u16;
            let ssrc0 = (w0 & 0xFF) as u16;
            let desc = lookup_full_by_fmt_op(EncFmt::Sop2, op);
            let needs_lit = ssrc0 == SRC_LITERAL
                || ssrc1 == SRC_LITERAL
                || desc.is_some_and(|d| (d.flags & FLAG_MANDATORY_LIT) != 0);
            let lit = if needs_lit {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated SOP2 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match desc {
                Some(d) => {
                    let mut parts = Vec::with_capacity(d.n_ops as usize);
                    for idx in 0..d.n_ops as usize {
                        let spec = d.ops[idx];
                        match spec.role {
                            OpRole::Sdst => parts.push(format_sdst_sized(sdst, spec, false)),
                            OpRole::Ssrc0 => parts.push(format_ssrc_sized(ssrc0, lit, spec)),
                            OpRole::Ssrc1 => parts.push(format_ssrc_sized(ssrc1, lit, spec)),
                            OpRole::Lit => parts.push(format!("0x{:08x}", lit.unwrap_or(0))),
                            _ => {}
                        }
                    }
                    format!("{} {}", d.mnemonic, parts.join(", "))
                }
                None => format!(".long 0x{w0:08x} ; unknown SOP2 op 0x{op:02x}"),
            }
        } else if (w0 & 0xFE00_0000) == (0x3F << 25) {
            // VOP1 (32-bit + optional literal or DPP)
            let vdst = ((w0 >> 17) & 0xFF) as u8;
            let op = ((w0 >> 9) & 0x7F) as u16;
            let src0 = (w0 & 0x1FF) as u16;
            let dpp = if is_dpp_src(src0) {
                let ext = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP1 DPP word"))?;
                i += 1;
                Some(decode_dpp(src0, ext))
            } else {
                None
            };
            let lit = if dpp.is_none() && src0 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP1 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Vop1, op) {
                Some(d) if d.n_ops == 0 => d.mnemonic.to_string(),
                Some(d) => {
                    let t16 = (d.flags & FLAG_TRUE16) != 0;
                    let dst_spec = d.ops[0];
                    let src_spec = d.ops[1];
                    let dst_str = if dst_spec.kind == OpKind::Sgpr {
                        format_scalar_range(vdst, reg_count(dst_spec.bits))
                    } else if t16 && dst_spec.bits == 16 {
                        format_t16_vgpr(vdst)
                    } else {
                        format_vgpr_range(vdst, reg_count(dst_spec.bits))
                    };
                    let src_str = if let Some(dp) = dpp {
                        let base = if t16 && src_spec.bits == 16 {
                            format_t16_vgpr(dp.vsrc0)
                        } else {
                            format_vgpr_range(dp.vsrc0, reg_count(src_spec.bits))
                        };
                        apply_vop3_mod(base, dp.src0_abs, dp.src0_neg)
                    } else {
                        format_vsrc_sized(src0, lit, src_spec, t16)
                    };
                    let mut s = format!("{} {}, {}", d.mnemonic, dst_str, src_str);
                    if let Some(dp) = dpp {
                        s.push_str(&format_dpp_suffix(dp));
                    }
                    s
                }
                None => format!(".long 0x{w0:08x} ; unknown VOP1 op 0x{op:02x}"),
            }
        } else if (w0 & 0xFE00_0000) == (0x3E << 25) {
            // VOPC (32-bit + optional literal or DPP)
            let op = ((w0 >> 17) & 0xFF) as u16;
            let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
            let src0 = (w0 & 0x1FF) as u16;
            let dpp = if is_dpp_src(src0) {
                let ext = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOPC DPP word"))?;
                i += 1;
                Some(decode_dpp(src0, ext))
            } else {
                None
            };
            let lit = if dpp.is_none() && src0 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOPC literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Vopc, op) {
                Some(d) => {
                    let t16 = (d.flags & FLAG_TRUE16) != 0;
                    let s0_spec = d.ops[1];
                    let s1_spec = d.ops[2];
                    let s0_str = if let Some(dp) = dpp {
                        let base = if t16 && s0_spec.bits == 16 {
                            format_t16_vgpr(dp.vsrc0)
                        } else {
                            format_vgpr_range(dp.vsrc0, reg_count(s0_spec.bits))
                        };
                        apply_vop3_mod(base, dp.src0_abs, dp.src0_neg)
                    } else {
                        format_vsrc_sized(src0, lit, s0_spec, t16)
                    };
                    let s1_base = if t16 && s1_spec.bits == 16 {
                        format_t16_vgpr(vsrc1)
                    } else {
                        format_vgpr_range(vsrc1, reg_count(s1_spec.bits))
                    };
                    let s1_str = if let Some(dp) = dpp {
                        apply_vop3_mod(s1_base, dp.src1_abs, dp.src1_neg)
                    } else {
                        s1_base
                    };
                    let mut s = if d.ops[0].kind == OpKind::Exec {
                        format!("{} {}, {}", d.mnemonic, s0_str, s1_str)
                    } else {
                        format!("{} vcc_lo, {}, {}", d.mnemonic, s0_str, s1_str)
                    };
                    if let Some(dp) = dpp {
                        s.push_str(&format_dpp_suffix(dp));
                    }
                    s
                }
                None => format!(".long 0x{w0:08x} ; unknown VOPC op 0x{op:02x}"),
            }
        } else if (w0 & 0x8000_0000) == 0 {
            // VOP2 (32-bit + optional literal, mandatory literal, or DPP)
            let op = ((w0 >> 25) & 0x3F) as u16;
            let vdst = ((w0 >> 17) & 0xFF) as u8;
            let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
            let src0 = (w0 & 0x1FF) as u16;
            let desc = lookup_full_by_fmt_op(EncFmt::Vop2, op);
            let dpp = if is_dpp_src(src0) {
                let ext = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP2 DPP word"))?;
                i += 1;
                Some(decode_dpp(src0, ext))
            } else {
                None
            };
            let needs_lit = dpp.is_none()
                && (src0 == SRC_LITERAL
                    || desc.is_some_and(|d| (d.flags & FLAG_MANDATORY_LIT) != 0));
            let lit = if needs_lit {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP2 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match desc {
                Some(d) => {
                    let t16 = (d.flags & FLAG_TRUE16) != 0;
                    let mut parts = Vec::with_capacity(d.n_ops as usize);
                    for idx in 0..d.n_ops as usize {
                        let spec = d.ops[idx];
                        let tok = match spec.role {
                            OpRole::Vdst => {
                                if t16 && spec.bits == 16 {
                                    format_t16_vgpr(vdst)
                                } else {
                                    format_vgpr_range(vdst, reg_count(spec.bits))
                                }
                            }
                            OpRole::Src0 => {
                                if let Some(dp) = dpp {
                                    let base = if t16 && spec.bits == 16 {
                                        format_t16_vgpr(dp.vsrc0)
                                    } else {
                                        format_vgpr_range(dp.vsrc0, reg_count(spec.bits))
                                    };
                                    apply_vop3_mod(base, dp.src0_abs, dp.src0_neg)
                                } else {
                                    format_vsrc_sized(src0, lit, spec, t16)
                                }
                            }
                            OpRole::Vsrc1 => {
                                let base = if t16 && spec.bits == 16 {
                                    format_t16_vgpr(vsrc1)
                                } else {
                                    format_vgpr_range(vsrc1, reg_count(spec.bits))
                                };
                                if let Some(dp) = dpp {
                                    apply_vop3_mod(base, dp.src1_abs, dp.src1_neg)
                                } else {
                                    base
                                }
                            }
                            OpRole::Lit => format!("0x{:08x}", lit.unwrap_or(0)),
                            OpRole::Vcc => "vcc_lo".to_string(),
                            _ => continue,
                        };
                        parts.push(tok);
                    }
                    let mut s = format!("{} {}", d.mnemonic, parts.join(", "));
                    if let Some(dp) = dpp {
                        s.push_str(&format_dpp_suffix(dp));
                    }
                    s
                }
                None => format!(".long 0x{w0:08x} ; unknown VOP2 op 0x{op:02x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x3D << 26) {
            // SMEM (64-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated SMEM word 1"))?;
            i += 1;
            let th = ((w0 >> 23) & 0x3) as u8;
            let scope = Scope::from_u8(((w0 >> 21) & 0x3) as u8).unwrap_or(Scope::Cu);
            let nv = ((w0 >> 20) & 1) != 0;
            let op = ((w0 >> 13) & 0x3F) as u16;
            let sdata = ((w0 >> 6) & 0x7F) as u8;
            let sbase = ((w0 & 0x3F) << 1) as u8;
            let soffset = ((w1 >> 25) & 0x7F) as u8;
            let offset = sign_extend_24(w1);
            match lookup_full_by_fmt_op(EncFmt::Smem, op) {
                Some(d) if d.n_ops == 0 => d.mnemonic.to_string(),
                Some(d) => {
                    let is_prefetch = d.mnemonic.starts_with("s_prefetch_");
                    let is_atc = d.mnemonic.starts_with("s_atc_probe");
                    let mut s = if is_prefetch {
                        let sbase_spec = d.ops[..d.n_ops as usize]
                            .iter()
                            .find(|o| o.role == OpRole::Sbase);
                        let mut parts = Vec::new();
                        if let Some(sb) = sbase_spec {
                            parts.push(format_scalar_range(sbase, reg_count(sb.bits)));
                        }
                        if soffset == SGPR_NULL {
                            parts.push(if offset >= 0 {
                                format!("0x{offset:x}")
                            } else {
                                format!("{offset}")
                            });
                            parts.push("null".to_string());
                        } else {
                            parts.push(format!("0x{offset:x}"));
                            parts.push(format_scalar_reg(soffset));
                        }
                        parts.push(format!("0x{sdata:x}"));
                        format!("{} {}", d.mnemonic, parts.join(", "))
                    } else if is_atc {
                        let base_regs = reg_count(d.ops[1].bits);
                        let off_part = if soffset == SGPR_NULL {
                            if offset >= 0 {
                                format!("0x{offset:x}")
                            } else {
                                format!("{offset}")
                            }
                        } else {
                            format!("{} offset:0x{offset:x}", format_scalar_reg(soffset))
                        };
                        format!(
                            "{} 0x{:x}, {}, {}",
                            d.mnemonic,
                            sdata,
                            format_scalar_range(sbase, base_regs),
                            off_part
                        )
                    } else {
                        let data_regs = reg_count(d.ops[0].bits);
                        let base_regs = reg_count(d.ops[1].bits);
                        let mut out_s = format!(
                            "{} {}, {}, ",
                            d.mnemonic,
                            format_scalar_range(sdata, data_regs),
                            format_scalar_range(sbase, base_regs)
                        );
                        if soffset == SGPR_NULL {
                            if offset >= 0 {
                                out_s.push_str(&format!("0x{offset:x}"));
                            } else {
                                out_s.push_str(&format!("{offset}"));
                            }
                        } else {
                            out_s.push_str(&format!(
                                "{} offset:{}",
                                format_scalar_reg(soffset),
                                offset
                            ));
                        }
                        out_s
                    };
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, false, false)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown SMEM op 0x{op:02x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x35 << 26) {
            // VOP3 / VOP3_SDST (64-bit + optional literal or DPP)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VOP3 word 1"))?;
            i += 1;
            let op = ((w0 >> 16) & 0x3FF) as u16;
            let clamp = ((w0 >> 15) & 1) != 0;
            let vdst = (w0 & 0xFF) as u8;
            let neg = ((w1 >> 29) & 0x7) as u8;
            let omod = ((w1 >> 27) & 0x3) as u8;
            let src0 = (w1 & 0x1FF) as u16;
            let src1 = ((w1 >> 9) & 0x1FF) as u16;
            let src2 = ((w1 >> 18) & 0x1FF) as u16;
            let dpp = if is_dpp_src(src0) {
                let ext = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP3 DPP word"))?;
                i += 1;
                Some(decode_dpp(src0, ext))
            } else {
                None
            };
            let lit = if dpp.is_none()
                && (src0 == SRC_LITERAL || src1 == SRC_LITERAL || src2 == SRC_LITERAL)
            {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP3 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };

            if let Some(d) = lookup_full_by_fmt_op(EncFmt::Vop3Sdst, op) {
                let sdst = ((w0 >> 8) & 0x7F) as u8;
                let mn = if has_e32_form(d.mnemonic) {
                    format!("{}_e64", d.mnemonic)
                } else {
                    d.mnemonic.to_string()
                };
                let mut parts = Vec::with_capacity(d.n_ops as usize);
                for idx in 0..d.n_ops as usize {
                    let spec = d.ops[idx];
                    match spec.role {
                        OpRole::Vdst => parts.push(format_vgpr_range(vdst, reg_count(spec.bits))),
                        OpRole::Sdst => parts.push(format_sdst_sized(
                            sdst,
                            spec,
                            (d.flags & FLAG_WAVE_MASK_DST) != 0,
                        )),
                        OpRole::Src0 => {
                            let base = if let Some(dp) = dpp {
                                format_vgpr_range(dp.vsrc0, reg_count(spec.bits))
                            } else {
                                format_vsrc_sized(src0, lit, spec, false)
                            };
                            parts.push(apply_vop3_mod(
                                base,
                                dpp.is_some_and(|dp| dp.src0_abs),
                                (neg & 1) != 0 || dpp.is_some_and(|dp| dp.src0_neg),
                            ));
                        }
                        OpRole::Src1 => {
                            let base = format_vsrc_sized(src1, lit, spec, false);
                            parts.push(apply_vop3_mod(
                                base,
                                dpp.is_some_and(|dp| dp.src1_abs),
                                (neg & 2) != 0 || dpp.is_some_and(|dp| dp.src1_neg),
                            ));
                        }
                        OpRole::Src2 => {
                            let base = if spec.kind == OpKind::Sgpr {
                                format_sdst_sized(
                                    src2 as u8,
                                    spec,
                                    (d.flags & FLAG_WAVE_MASK_DST) != 0,
                                )
                            } else {
                                format_vsrc_sized(src2, lit, spec, false)
                            };
                            parts.push(apply_vop3_mod(base, false, (neg & 4) != 0));
                        }
                        _ => {}
                    }
                }
                let mut s = format!("{} {}", mn, parts.join(", "));
                if clamp {
                    s.push_str(" clamp");
                }
                match omod {
                    1 => s.push_str(" mul:2"),
                    2 => s.push_str(" mul:4"),
                    3 => s.push_str(" div:2"),
                    _ => {}
                }
                if let Some(dp) = dpp {
                    s.push_str(&format_dpp_suffix(dp));
                }
                s
            } else if let Some(d) = lookup_full_by_fmt_op(EncFmt::Vop3, op) {
                let opsel = ((w0 >> 11) & 0xF) as u8;
                let abs = ((w0 >> 8) & 0x7) as u8;
                let mn = if has_e32_form(d.mnemonic) {
                    format!("{}_e64", d.mnemonic)
                } else {
                    d.mnemonic.to_string()
                };
                if d.n_ops == 0 {
                    mn
                } else {
                    let mut parts = Vec::with_capacity(d.n_ops as usize);
                    for idx in 0..d.n_ops as usize {
                        let spec = d.ops[idx];
                        match spec.role {
                            OpRole::Vdst => {
                                if spec.kind == OpKind::Exec {
                                    // v_cmpx_*_e64 writes EXEC implicitly
                                } else if spec.kind == OpKind::Sgpr {
                                    parts.push(format_sdst_sized(
                                        vdst,
                                        spec,
                                        (d.flags & FLAG_WAVE_MASK_DST) != 0,
                                    ));
                                } else {
                                    parts.push(format_vgpr_range(vdst, reg_count(spec.bits)));
                                }
                            }
                            OpRole::Src0 => {
                                let base = if let Some(dp) = dpp {
                                    format_vgpr_range(dp.vsrc0, reg_count(spec.bits))
                                } else {
                                    format_vsrc_sized(src0, lit, spec, false)
                                };
                                parts.push(apply_vop3_mod(
                                    base,
                                    (abs & 1) != 0 || dpp.is_some_and(|dp| dp.src0_abs),
                                    (neg & 1) != 0 || dpp.is_some_and(|dp| dp.src0_neg),
                                ));
                            }
                            OpRole::Src1 => {
                                let base = format_vsrc_sized(src1, lit, spec, false);
                                parts.push(apply_vop3_mod(
                                    base,
                                    (abs & 2) != 0 || dpp.is_some_and(|dp| dp.src1_abs),
                                    (neg & 2) != 0 || dpp.is_some_and(|dp| dp.src1_neg),
                                ));
                            }
                            OpRole::Src2 => {
                                let base = if spec.kind == OpKind::Sgpr {
                                    format_sdst_sized(src2 as u8, spec, true)
                                } else {
                                    format_vsrc_sized(src2, lit, spec, false)
                                };
                                parts.push(apply_vop3_mod(base, (abs & 4) != 0, (neg & 4) != 0));
                            }
                            _ => {}
                        }
                    }
                    let mut s = format!("{} {}", mn, parts.join(", "));
                    if opsel != 0 {
                        s.push_str(&format!(
                            " op_sel:[{},{},{},{}]",
                            opsel & 1,
                            (opsel >> 1) & 1,
                            (opsel >> 2) & 1,
                            (opsel >> 3) & 1
                        ));
                    }
                    if clamp {
                        s.push_str(" clamp");
                    }
                    match omod {
                        1 => s.push_str(" mul:2"),
                        2 => s.push_str(" mul:4"),
                        3 => s.push_str(" div:2"),
                        _ => {}
                    }
                    if let Some(dp) = dpp {
                        s.push_str(&format_dpp_suffix(dp));
                    }
                    s
                }
            } else {
                format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VOP3 op 0x{op:03x}")
            }
        } else if (w0 & 0xFF00_0000) == 0xCC00_0000 {
            // VOP3P / WMMA / SWMMAC (64-bit + optional literal or DPP)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VOP3P word 1"))?;
            i += 1;
            let op = ((w0 >> 16) & 0x7F) as u16;
            let clamp = ((w0 >> 15) & 1) != 0;
            let hi2 = ((w0 >> 14) & 1) as u8;
            let opsel = ((w0 >> 11) & 0x7) as u8;
            let neg_hi = ((w0 >> 8) & 0x7) as u8;
            let vdst = (w0 & 0xFF) as u8;
            let neg_lo = ((w1 >> 29) & 0x7) as u8;
            let hi01 = ((w1 >> 27) & 0x3) as u8;
            let opsel_hi = hi01 | (hi2 << 2);
            let src0 = (w1 & 0x1FF) as u16;
            let src1 = ((w1 >> 9) & 0x1FF) as u16;
            let src2 = ((w1 >> 18) & 0x1FF) as u16;
            let dpp = if is_dpp_src(src0) {
                let ext = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP3P DPP word"))?;
                i += 1;
                Some(decode_dpp(src0, ext))
            } else {
                None
            };
            let lit = if dpp.is_none()
                && (src0 == SRC_LITERAL || src1 == SRC_LITERAL || src2 == SRC_LITERAL)
            {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP3P literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Vop3p, op) {
                Some(d) => {
                    let n_srcs = d.n_ops.saturating_sub(1);
                    let mut parts = Vec::with_capacity(d.n_ops as usize);
                    for idx in 0..d.n_ops as usize {
                        let spec = d.ops[idx];
                        match spec.role {
                            OpRole::Vdst => parts.push(format_vgpr_range(vdst, reg_count(spec.bits))),
                            OpRole::Src0 => {
                                if let Some(dp) = dpp {
                                    parts.push(format_vgpr_range(dp.vsrc0, reg_count(spec.bits)));
                                } else {
                                    parts.push(format_vsrc_sized(src0, lit, spec, false));
                                }
                            }
                            OpRole::Src1 => parts.push(format_vsrc_sized(src1, lit, spec, false)),
                            OpRole::Src2 => parts.push(format_vsrc_sized(src2, lit, spec, false)),
                            _ => {}
                        }
                    }
                    let mut s = format!("{} {}", d.mnemonic, parts.join(", "));
                    if opsel != 0 {
                        if n_srcs == 2 {
                            s.push_str(&format!(" op_sel:[{},{}]", opsel & 1, (opsel >> 1) & 1));
                        } else {
                            s.push_str(&format!(
                                " op_sel:[{},{},{}]",
                                opsel & 1,
                                (opsel >> 1) & 1,
                                (opsel >> 2) & 1
                            ));
                        }
                    }
                    let default_hi = if (d.flags & FLAG_VOP3P_HI_DEFAULT) != 0 { 0x7 } else { 0x0 };
                    if opsel_hi != default_hi {
                        if n_srcs == 2 && (opsel_hi & 4) == (default_hi & 4) {
                            s.push_str(&format!(
                                " op_sel_hi:[{},{}]",
                                opsel_hi & 1,
                                (opsel_hi >> 1) & 1
                            ));
                        } else {
                            s.push_str(&format!(
                                " op_sel_hi:[{},{},{}]",
                                opsel_hi & 1,
                                (opsel_hi >> 1) & 1,
                                (opsel_hi >> 2) & 1
                            ));
                        }
                    }
                    if neg_lo != 0 {
                        if n_srcs == 2 && (neg_lo & 4) == 0 {
                            s.push_str(&format!(" neg_lo:[{},{}]", neg_lo & 1, (neg_lo >> 1) & 1));
                        } else {
                            s.push_str(&format!(
                                " neg_lo:[{},{},{}]",
                                neg_lo & 1,
                                (neg_lo >> 1) & 1,
                                (neg_lo >> 2) & 1
                            ));
                        }
                    }
                    if neg_hi != 0 {
                        if n_srcs == 2 && (neg_hi & 4) == 0 {
                            s.push_str(&format!(" neg_hi:[{},{}]", neg_hi & 1, (neg_hi >> 1) & 1));
                        } else {
                            s.push_str(&format!(
                                " neg_hi:[{},{},{}]",
                                neg_hi & 1,
                                (neg_hi >> 1) & 1,
                                (neg_hi >> 2) & 1
                            ));
                        }
                    }
                    if clamp {
                        s.push_str(" clamp");
                    }
                    if let Some(dp) = dpp {
                        s.push_str(&format_dpp_suffix(dp));
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VOP3P op 0x{op:02x}"),
            }
        } else if (w0 & 0xFF00_0000) == 0xCD00_0000 {
            // VINTERP (64-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VINTERP word 1"))?;
            i += 1;
            let op = ((w0 >> 16) & 0x1F) as u16;
            let clamp = ((w0 >> 15) & 1) != 0;
            let opsel = ((w0 >> 11) & 0xF) as u8;
            let wait_exp = ((w0 >> 8) & 0x7) as u8;
            let vdst = (w0 & 0xFF) as u8;
            let neg = ((w1 >> 29) & 0x7) as u8;
            let src0 = (w1 & 0x1FF) as u16;
            let src1 = ((w1 >> 9) & 0x1FF) as u16;
            let src2 = ((w1 >> 18) & 0x1FF) as u16;
            match lookup_full_by_fmt_op(EncFmt::Vinterp, op) {
                Some(d) => {
                    let s0 = apply_vop3_mod(Src::format_code(src0, None), false, (neg & 1) != 0);
                    let s1 = apply_vop3_mod(Src::format_code(src1, None), false, (neg & 2) != 0);
                    let s2 = apply_vop3_mod(Src::format_code(src2, None), false, (neg & 4) != 0);
                    let mut s = format!("{} v{}, {}, {}, {}", d.mnemonic, vdst, s0, s1, s2);
                    if wait_exp != 0 {
                        s.push_str(&format!(" wait_exp:{wait_exp}"));
                    }
                    if opsel != 0 {
                        s.push_str(&format!(
                            " op_sel:[{},{},{},{}]",
                            opsel & 1,
                            (opsel >> 1) & 1,
                            (opsel >> 2) & 1,
                            (opsel >> 3) & 1
                        ));
                    }
                    if clamp {
                        s.push_str(" clamp");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VINTERP op 0x{op:02x}"),
            }
        } else if (w0 & 0xFF00_0000) == 0xCE00_0000 {
            // VDSDIR (32-bit)
            let wait_vm_vsrc = ((w0 >> 23) & 1) != 0;
            let op = ((w0 >> 20) & 3) as u16;
            let wait_va_vdst = ((w0 >> 16) & 0xF) as u8;
            let attr = ((w0 >> 10) & 0x3F) as u8;
            let chan = ((w0 >> 8) & 3) as usize;
            let vdst = (w0 & 0xFF) as u8;
            const CHANS: [&str; 4] = ["x", "y", "z", "w"];
            match lookup_full_by_fmt_op(EncFmt::Vdsdir, op) {
                Some(d) => {
                    let mut s = if d.n_ops >= 2 {
                        format!("{} v{}, attr{}.{}", d.mnemonic, vdst, attr, CHANS[chan])
                    } else {
                        format!("{} v{}", d.mnemonic, vdst)
                    };
                    if wait_va_vdst != 0 {
                        s.push_str(&format!(" wait_va_vdst:{wait_va_vdst}"));
                    }
                    if wait_vm_vsrc {
                        s.push_str(" wait_vm_vsrc:1");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x} ; unknown VDSDIR op 0x{op:x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x32 << 26) {
            // VOPD (64-bit + optional literal)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VOPD word 1"))?;
            i += 1;
            let opx = ((w0 >> 22) & 0xF) as u16;
            let opy = ((w0 >> 17) & 0x1F) as u16;
            let vsrcx1 = ((w0 >> 9) & 0xFF) as u8;
            let srcx0 = (w0 & 0x1FF) as u16;
            let vdstx = ((w1 >> 24) & 0xFF) as u8;
            let vdsty_hi = ((w1 >> 17) & 0x7F) as u8;
            let vdsty = (vdsty_hi << 1) | ((vdstx & 1) ^ 1);
            let vsrcy1 = ((w1 >> 9) & 0xFF) as u8;
            let srcy0 = (w1 & 0x1FF) as u16;
            let dx = lookup_full_by_fmt_op(EncFmt::VopdX, opx);
            let dy = lookup_full_by_fmt_op(EncFmt::VopdY, opy);
            let needs_lit = srcx0 == SRC_LITERAL
                || srcy0 == SRC_LITERAL
                || dx.is_some_and(|d| (d.flags & FLAG_MANDATORY_LIT) != 0)
                || dy.is_some_and(|d| (d.flags & FLAG_MANDATORY_LIT) != 0);
            let lit = if needs_lit {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOPD literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match (dx, dy) {
                (Some(dx), Some(dy)) => {
                    let x_str = format_vopd_half(dx, vdstx, srcx0, vsrcx1, lit);
                    let y_str = format_vopd_half(dy, vdsty, srcy0, vsrcy1, lit);
                    format!("{x_str} :: {y_str}")
                }
                _ => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VOPD opx={opx} opy={opy}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x36 << 26) {
            // VDS / LDS (64-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VDS word 1"))?;
            i += 1;
            let op = ((w0 >> 18) & 0xFF) as u16;
            let offset0 = (w0 & 0xFF) as u8;
            let offset1 = ((w0 >> 8) & 0xFF) as u8;
            let offset = (w0 & 0xFFFF) as u16;
            let vdst = ((w1 >> 24) & 0xFF) as u8;
            let data1 = ((w1 >> 16) & 0xFF) as u8;
            let data0 = ((w1 >> 8) & 0xFF) as u8;
            let addr = (w1 & 0xFF) as u8;
            match lookup_full_by_fmt_op(EncFmt::Vds, op) {
                Some(d) => {
                    let mut parts = Vec::with_capacity(d.n_ops as usize);
                    for idx in 0..d.n_ops as usize {
                        let spec = d.ops[idx];
                        let reg = match spec.role {
                            OpRole::Vdst => vdst,
                            OpRole::DsAddr => addr,
                            OpRole::DsData0 => data0,
                            OpRole::DsData1 => data1,
                            _ => continue,
                        };
                        parts.push(format_vgpr_range(reg, reg_count(spec.bits)));
                    }
                    let mut s = if parts.is_empty() {
                        d.mnemonic.to_string()
                    } else {
                        format!("{} {}", d.mnemonic, parts.join(", "))
                    };
                    if d.mnemonic.contains("2addr") {
                        if offset0 != 0 {
                            s.push_str(&format!(" offset0:{offset0}"));
                        }
                        if offset1 != 0 {
                            s.push_str(&format!(" offset1:{offset1}"));
                        }
                    } else if offset != 0 {
                        s.push_str(&format!(" offset:0x{offset:x}"));
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VDS op 0x{op:02x}"),
            }
        } else if matches!(w0 & 0xFF00_0000, 0xEC00_0000 | 0xED00_0000 | 0xEE00_0000) {
            // VFLAT (0xEC), VSCRATCH (0xED), VGLOBAL (0xEE) — 96-bit
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VFLAT/VGLOBAL/VSCRATCH word 1"))?;
            let w2 = *words
                .get(i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VFLAT/VGLOBAL/VSCRATCH word 2"))?;
            i += 2;
            let fmt = match w0 & 0xFF00_0000 {
                0xEC00_0000 => EncFmt::Vflat,
                0xED00_0000 => EncFmt::Vscratch,
                _ => EncFmt::Vglobal,
            };
            let op = ((w0 >> 14) & 0xFF) as u16;
            let nv = ((w0 >> 7) & 1) != 0;
            let saddr = (w0 & 0x7F) as u8;
            let vsrc = ((w1 >> 23) & 0xFF) as u8;
            let th = ((w1 >> 20) & 0x7) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let sve = ((w1 >> 17) & 1) != 0;
            let vdst = (w1 & 0xFF) as u8;
            let vaddr = (w2 & 0xFF) as u8;
            let offset = sign_extend_24(w2 >> 8);
            match lookup_full_by_fmt_op(fmt, op) {
                Some(d) => {
                    let is_store = (d.flags & FLAG_IS_STORE) != 0;
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let atomic_rtn = is_atomic && ((th & 1) != 0);
                    let mut parts = Vec::with_capacity(d.n_ops as usize);
                    for idx in 0..d.n_ops as usize {
                        let spec = d.ops[idx];
                        match spec.role {
                            OpRole::Vdst => {
                                if !is_atomic || atomic_rtn {
                                    parts.push(format_vgpr_range(vdst, reg_count(spec.bits)));
                                }
                            }
                            OpRole::Vaddr => {
                                if fmt == EncFmt::Vscratch && !sve && vaddr == 0 {
                                    parts.push("off".to_string());
                                } else if fmt == EncFmt::Vflat
                                    || (fmt == EncFmt::Vglobal && saddr == SGPR_NULL)
                                {
                                    parts.push(format_vgpr_range(vaddr, 2));
                                } else {
                                    parts.push(format!("v{vaddr}"));
                                }
                            }
                            OpRole::Vsrc => {
                                parts.push(format_vgpr_range(vsrc, reg_count(spec.bits)));
                            }
                            OpRole::Saddr => {
                                if saddr == SGPR_NULL {
                                    parts.push("off".to_string());
                                } else if fmt == EncFmt::Vscratch {
                                    parts.push(format_scalar_reg(saddr));
                                } else {
                                    parts.push(format_scalar_range(saddr, 2));
                                }
                            }
                            _ => {}
                        }
                    }
                    let mut s = if parts.is_empty() {
                        d.mnemonic.to_string()
                    } else {
                        format!("{} {}", d.mnemonic, parts.join(", "))
                    };
                    if offset != 0 {
                        s.push_str(&format!(" offset:{offset}"));
                    }
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, is_store, is_atomic)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if sve {
                        s.push_str(" sve");
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown {fmt:?} op 0x{op:02x}"
                ),
            }
        } else if (w0 & 0xFC00_0000) == (0x31 << 26) {
            // VBUFFER (MUBUF / MTBUF, 96-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VBUFFER word 1"))?;
            let w2 = *words
                .get(i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VBUFFER word 2"))?;
            i += 2;
            let tfe = ((w0 >> 22) & 1) != 0;
            let op = ((w0 >> 14) & 0xFF) as u16;
            let nv = ((w0 >> 7) & 1) != 0;
            let soffset = (w0 & 0x7F) as u8;
            let idxen = ((w1 >> 31) & 1) != 0;
            let offen = ((w1 >> 30) & 1) != 0;
            let format = ((w1 >> 23) & 0x7F) as u8;
            let th = ((w1 >> 20) & 0x7) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let rsrc = ((w1 >> 9) & 0x1FF) as u8;
            let vdata = (w1 & 0xFF) as u8;
            let vaddr = (w2 & 0xFF) as u8;
            let offset = sign_extend_24(w2 >> 8);
            match lookup_full_by_fmt_op(EncFmt::Vbuffer, op) {
                Some(d) => {
                    let is_store = (d.flags & FLAG_IS_STORE) != 0;
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let is_tbuf = d.mnemonic.starts_with("tbuffer_");
                    let vdata_regs = reg_count(d.ops[0].bits);
                    let vaddr_str = if !idxen && !offen && vaddr == 0 {
                        "off".to_string()
                    } else if idxen && offen {
                        format_vgpr_range(vaddr, 2)
                    } else {
                        format!("v{vaddr}")
                    };
                    let mut s = format!(
                        "{} {}, {}, {}, {}",
                        d.mnemonic,
                        format_vgpr_range(vdata, vdata_regs),
                        vaddr_str,
                        format_scalar_range(rsrc, 4),
                        format_scalar_reg(soffset),
                    );
                    if is_tbuf || format != 1 {
                        s.push_str(&format!(" format:{format}"));
                    }
                    if idxen {
                        s.push_str(" idxen");
                    }
                    if offen {
                        s.push_str(" offen");
                    }
                    if offset != 0 {
                        s.push_str(&format!(" offset:{offset}"));
                    }
                    if tfe {
                        s.push_str(" tfe");
                    }
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, is_store, is_atomic)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown VBUFFER op 0x{op:02x}"
                ),
            }
        } else if (w0 & 0xFC00_0000) == (0x34 << 26) {
            // VIMAGE (96-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VIMAGE word 1"))?;
            let w2 = *words
                .get(i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VIMAGE word 2"))?;
            i += 2;
            let dmask = ((w0 >> 22) & 0xF) as u8;
            let op = ((w0 >> 14) & 0xFF) as u16;
            let nv = ((w0 >> 7) & 1) != 0;
            let a16 = ((w0 >> 6) & 1) != 0;
            let d16 = ((w0 >> 5) & 1) != 0;
            let r128 = ((w0 >> 4) & 1) != 0;
            let dim = (w0 & 7) as u8;
            let vaddr4 = ((w1 >> 24) & 0xFF) as u8;
            let tfe = ((w1 >> 23) & 1) != 0;
            let th = ((w1 >> 20) & 0x7) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let rsrc = ((w1 >> 9) & 0x1FF) as u8;
            let vdata = (w1 & 0xFF) as u8;
            let vaddrs = [
                (w2 & 0xFF) as u8,
                ((w2 >> 8) & 0xFF) as u8,
                ((w2 >> 16) & 0xFF) as u8,
                ((w2 >> 24) & 0xFF) as u8,
                vaddr4,
            ];
            match lookup_full_by_fmt_op(EncFmt::Vimage, op) {
                Some(d) => {
                    let is_store = (d.flags & FLAG_IS_STORE) != 0;
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let data_regs = if dmask != 0 && !is_atomic {
                        dmask.count_ones() as u8
                    } else {
                        reg_count(d.ops[0].bits)
                    };
                    let mut last_nz = 0usize;
                    for (idx, &v) in vaddrs.iter().enumerate() {
                        if v != 0 {
                            last_nz = idx;
                        }
                    }
                    let vaddr_str = if last_nz == 0 {
                        format!("v{}", vaddrs[0])
                    } else {
                        let list: Vec<String> = vaddrs[..=last_nz]
                            .iter()
                            .map(|v| format!("v{v}"))
                            .collect();
                        format!("[{}]", list.join(", "))
                    };
                    let rsrc_regs = if r128 { 4 } else { 8 };
                    let mut s = format!(
                        "{} {}, {}, {} dmask:0x{:x} dim:{}",
                        d.mnemonic,
                        format_vgpr_range(vdata, data_regs),
                        vaddr_str,
                        format_scalar_range(rsrc, rsrc_regs),
                        dmask,
                        format_img_dim(dim),
                    );
                    if r128 {
                        s.push_str(" r128");
                    }
                    if d16 {
                        s.push_str(" d16");
                    }
                    if a16 {
                        s.push_str(" a16");
                    }
                    if tfe {
                        s.push_str(" tfe");
                    }
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, is_store, is_atomic)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown VIMAGE op 0x{op:02x}"
                ),
            }
        } else if (w0 & 0xFC00_0000) == (0x39 << 26) {
            // VSAMPLE (96-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VSAMPLE word 1"))?;
            let w2 = *words
                .get(i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VSAMPLE word 2"))?;
            i += 2;
            let dmask = ((w0 >> 22) & 0xF) as u8;
            let op = ((w0 >> 14) & 0xFF) as u16;
            let unorm = ((w0 >> 13) & 1) != 0;
            let nv = ((w0 >> 7) & 1) != 0;
            let a16 = ((w0 >> 6) & 1) != 0;
            let d16 = ((w0 >> 5) & 1) != 0;
            let r128 = ((w0 >> 4) & 1) != 0;
            let tfe = ((w0 >> 3) & 1) != 0;
            let dim = (w0 & 7) as u8;
            let samp = ((w1 >> 23) & 0x1FF) as u8;
            let th = ((w1 >> 20) & 0x7) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let rsrc = ((w1 >> 9) & 0x1FF) as u8;
            let lwe = ((w1 >> 8) & 1) != 0;
            let vdata = (w1 & 0xFF) as u8;
            let vaddrs = [
                (w2 & 0xFF) as u8,
                ((w2 >> 8) & 0xFF) as u8,
                ((w2 >> 16) & 0xFF) as u8,
                ((w2 >> 24) & 0xFF) as u8,
            ];
            match lookup_full_by_fmt_op(EncFmt::Vsample, op) {
                Some(d) => {
                    let has_samp = d.n_ops >= 4;
                    let data_regs = if d.mnemonic.starts_with("image_gather4") {
                        4
                    } else if dmask != 0 {
                        dmask.count_ones() as u8
                    } else {
                        reg_count(d.ops[0].bits)
                    };
                    let mut last_nz = 0usize;
                    for (idx, &v) in vaddrs.iter().enumerate() {
                        if v != 0 {
                            last_nz = idx;
                        }
                    }
                    let vaddr_str = if last_nz == 0 {
                        format!("v{}", vaddrs[0])
                    } else {
                        let list: Vec<String> = vaddrs[..=last_nz]
                            .iter()
                            .map(|v| format!("v{v}"))
                            .collect();
                        format!("[{}]", list.join(", "))
                    };
                    let rsrc_regs = if r128 { 4 } else { 8 };
                    let mut s = if has_samp {
                        format!(
                            "{} {}, {}, {}, {} dmask:0x{:x} dim:{}",
                            d.mnemonic,
                            format_vgpr_range(vdata, data_regs),
                            vaddr_str,
                            format_scalar_range(rsrc, rsrc_regs),
                            format_scalar_range(samp, 4),
                            dmask,
                            format_img_dim(dim),
                        )
                    } else {
                        format!(
                            "{} {}, {}, {} dmask:0x{:x} dim:{}",
                            d.mnemonic,
                            format_vgpr_range(vdata, data_regs),
                            vaddr_str,
                            format_scalar_range(rsrc, rsrc_regs),
                            dmask,
                            format_img_dim(dim),
                        )
                    };
                    if unorm {
                        s.push_str(" unorm");
                    }
                    if r128 {
                        s.push_str(" r128");
                    }
                    if d16 {
                        s.push_str(" d16");
                    }
                    if a16 {
                        s.push_str(" a16");
                    }
                    if lwe {
                        s.push_str(" lwe");
                    }
                    if tfe {
                        s.push_str(" tfe");
                    }
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, false, false)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown VSAMPLE op 0x{op:02x}"
                ),
            }
        } else if (w0 & 0xFC00_0000) == (0x3E << 26) {
            // VEXPORT (64-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VEXPORT word 1"))?;
            i += 1;
            let row_en = ((w0 >> 13) & 1) != 0;
            let done = ((w0 >> 11) & 1) != 0;
            let tgt = ((w0 >> 4) & 0x3F) as u8;
            let en = (w0 & 0xF) as u8;
            let vsrcs = [
                (w1 & 0xFF) as u8,
                ((w1 >> 8) & 0xFF) as u8,
                ((w1 >> 16) & 0xFF) as u8,
                ((w1 >> 24) & 0xFF) as u8,
            ];
            let mut ch = Vec::with_capacity(4);
            for (bit, &v) in vsrcs.iter().enumerate() {
                if ((en >> bit) & 1) != 0 {
                    ch.push(format!("v{v}"));
                } else {
                    ch.push("off".to_string());
                }
            }
            let mut s = format!("export {}, {}", format_export_tgt(tgt), ch.join(", "));
            if done {
                s.push_str(" done");
            }
            if row_en {
                s.push_str(" row_en");
            }
            s
        } else {
            format!(".long 0x{w0:08x} ; unknown encoding")
        };

        out.push(DecodedInst {
            byte_offset: start * 4,
            words: words[start..i].to_vec(),
            text,
        });
    }

    Ok(out)
}

/// Format disassembled instructions as a multi-line listing (stops before trailing `s_code_end` pad).
pub fn disassemble_to_string(words: &[u32], strip_code_end_pad: bool) -> Result<String, IsaError> {
    let mut insts = disassemble(words)?;
    if strip_code_end_pad {
        while insts.last().is_some_and(|d| d.text == "s_code_end") {
            insts.pop();
        }
    }
    let mut out = String::new();
    for inst in insts {
        out.push_str(&format!("{:04x}:  {}\n", inst.byte_offset, inst.text));
    }
    Ok(out)
}
