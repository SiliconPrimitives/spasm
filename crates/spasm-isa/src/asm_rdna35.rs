//! RDNA 3.5 (GFX11.5) table-driven text assembler pass (called from `crate::asm`).

use crate::asm::{
    parse_attr, parse_bit_list, parse_export_tgt, parse_hwreg_or_simm16, parse_i64, parse_scalar,
    parse_scalar_range, parse_scalar_src, parse_src_full, parse_u32_lit, parse_vgpr,
    parse_vgpr_e32_operand, parse_vgpr_full, parse_vgpr_range, reg_count,
    split_mnemonic_and_rest, split_operands_and_modifiers, strip_src_mods, ParsedDppMods,
};
use crate::rdna35::encode_full::{
    self, encode_waitcnt, DppExt, EncodedInst, Vop3Mods, Vop3pMods, FLAT_SEG_FLAT,
    FLAT_SEG_GLOBAL, FLAT_SEG_SCRATCH,
};
use crate::rdna35::isa_gen::{
    lookup_full_by_mnemonic, lookup_vopd, EncFmt, FullInstDesc, OpKind, OpRole, FLAG_BRANCH,
    FLAG_IS_ATOMIC, FLAG_TRUE16, FLAG_VOP3P_HI_DEFAULT,
};
use crate::rdna4::operand::{parse_img_dim, Src, SGPR_EXEC_LO, SGPR_NULL, SGPR_VCC_LO};
use crate::Builder;
use std::collections::HashMap;

struct ResolvedMnem35<'a> {
    base: &'a str,
    force_e32: bool,
    force_e64: bool,
    want_dpp: bool,
    legacy_neg_lo: u8,
}

fn resolve_mnemonic_rdna35(mnem: &str) -> ResolvedMnem35<'_> {
    let mut s = mnem;
    let mut want_dpp = false;
    if let Some(b) = s.strip_suffix("_dpp8") {
        s = b;
        want_dpp = true;
    } else if let Some(b) = s.strip_suffix("_dpp") {
        s = b;
        want_dpp = true;
    }
    let mut force_e32 = false;
    let mut force_e64 = false;
    if let Some(b) = s.strip_suffix("_e32") {
        s = b;
        force_e32 = true;
    } else if let Some(b) = s.strip_suffix("_e64") {
        s = b;
        force_e64 = true;
    }
    match s {
        "v_dot4_i32_i8" => ResolvedMnem35 {
            base: "v_dot4_i32_iu8",
            force_e32,
            force_e64,
            want_dpp,
            legacy_neg_lo: 0b011,
        },
        "v_wmma_i32_16x16x16_i8" => ResolvedMnem35 {
            base: "v_wmma_i32_16x16x16_iu8",
            force_e32,
            force_e64,
            want_dpp,
            legacy_neg_lo: 0b011,
        },
        "export" => ResolvedMnem35 {
            base: "exp",
            force_e32,
            force_e64,
            want_dpp,
            legacy_neg_lo: 0,
        },
        _ => ResolvedMnem35 {
            base: s,
            force_e32,
            force_e64,
            want_dpp,
            legacy_neg_lo: 0,
        },
    }
}

fn choose_encoding_rdna35<'a>(
    candidates: &'a [FullInstDesc],
    resolved: &ResolvedMnem35<'_>,
    ops: &[&str],
    mods: &[(&str, &str)],
) -> Result<&'a FullInstDesc, String> {
    if candidates.len() == 1 {
        let d = &candidates[0];
        if resolved.force_e32 && !matches!(d.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc) {
            return Err(format!("'{}' has no 32-bit _e32 encoding", d.mnemonic));
        }
        return Ok(d);
    }

    let e32 = candidates
        .iter()
        .find(|d| matches!(d.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc));
    let e64 = candidates
        .iter()
        .find(|d| matches!(d.fmt, EncFmt::Vop3 | EncFmt::Vop3Sdst));

    if resolved.force_e64 {
        return e64.ok_or_else(|| format!("'{}' has no _e64 encoding", resolved.base));
    }
    if resolved.force_e32 {
        return e32.ok_or_else(|| format!("'{}' has no _e32 encoding", resolved.base));
    }

    let (Some(d32), Some(d64)) = (e32, e64) else {
        return Ok(&candidates[0]);
    };

    let has_vop3_mod = mods
        .iter()
        .any(|(k, _)| matches!(*k, "clamp" | "mul" | "div" | "op_sel"));
    if has_vop3_mod {
        return Ok(d64);
    }

    let has_dpp_mod = resolved.want_dpp
        || mods.iter().any(|(k, _)| {
            matches!(
                *k,
                "dpp8"
                    | "quad_perm"
                    | "row_shl"
                    | "row_shr"
                    | "row_ror"
                    | "row_mirror"
                    | "row_half_mirror"
                    | "row_share"
                    | "row_xmask"
                    | "dpp_ctrl"
            )
        });

    if !has_dpp_mod {
        let has_src_mod = ops.iter().any(|tok| {
            let (_, abs, neg) = strip_src_mods(tok);
            abs || neg
        });
        if has_src_mod {
            return Ok(d64);
        }
    }

    if d32.fmt == EncFmt::Vopc && d32.ops[0].kind == OpKind::Vcc && ops.len() == 3 {
        if let Ok((s, _)) = parse_scalar_range(ops[0]) {
            if s != SGPR_VCC_LO {
                return Ok(d64);
            }
        }
    }

    if d32.fmt == EncFmt::Vop2 && d32.n_ops == 4 && d32.ops[3].role == OpRole::Vcc && ops.len() == 4
    {
        if let Ok((s, _)) = parse_scalar_range(ops[3]) {
            if s != SGPR_VCC_LO {
                return Ok(d64);
            }
        }
    }

    if d32.fmt == EncFmt::Vop2 && d32.n_ops == 5 && d32.ops[1].role == OpRole::Vcc && ops.len() == 5
    {
        let s1_vcc = parse_scalar_range(ops[1]).is_ok_and(|(s, _)| s == SGPR_VCC_LO);
        let s4_vcc = parse_scalar_range(ops[4]).is_ok_and(|(s, _)| s == SGPR_VCC_LO);
        if !s1_vcc || !s4_vcc {
            return Ok(d64);
        }
    }

    Ok(d32)
}

fn parse_waitcnt_ops(ops: &[&str]) -> Result<u16, String> {
    if ops.is_empty() {
        return Ok(encode_waitcnt(Some(0), Some(0), Some(0)));
    }
    if ops.len() == 1 {
        if let Ok(v) = parse_i64(ops[0]) {
            if v < i16::MIN as i64 || v > u16::MAX as i64 {
                return Err(format!("s_waitcnt immediate out of u16 range: '{v}'"));
            }
            return Ok(v as u16);
        }
    }
    let mut vm: Option<u8> = None;
    let mut lgkm: Option<u8> = None;
    let mut exp: Option<u8> = None;
    for &tok in ops {
        let t = tok.trim();
        if t.is_empty() || t == "&" {
            continue;
        }
        // Handle `vmcnt(0)&lgkmcnt(0)` joined without spaces.
        for sub in t.split('&') {
            let sub = sub.trim();
            if sub.is_empty() {
                continue;
            }
            if let Some(inner) = sub.strip_prefix("vmcnt(").and_then(|s| s.strip_suffix(')')) {
                let n = parse_i64(inner)?;
                if !(0..=63).contains(&n) {
                    return Err(format!("vmcnt out of range 0..=63: '{sub}'"));
                }
                vm = Some(n as u8);
            } else if let Some(inner) = sub
                .strip_prefix("lgkmcnt(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let n = parse_i64(inner)?;
                if !(0..=63).contains(&n) {
                    return Err(format!("lgkmcnt out of range 0..=63: '{sub}'"));
                }
                lgkm = Some(n as u8);
            } else if let Some(inner) = sub
                .strip_prefix("expcnt(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let n = parse_i64(inner)?;
                if !(0..=7).contains(&n) {
                    return Err(format!("expcnt out of range 0..=7: '{sub}'"));
                }
                exp = Some(n as u8);
            } else {
                return Err(format!(
                    "invalid s_waitcnt operand '{sub}' (expected vmcnt(N), lgkmcnt(N), expcnt(N), or immediate)"
                ));
            }
        }
    }
    Ok(encode_waitcnt(vm, lgkm, exp))
}

fn parse_mimg_vaddr(tok: &str) -> Result<([u8; 5], bool, u16), String> {
    let t = tok.trim();
    let mut out = [0u8; 5];
    let mut max_v = 0u16;
    if let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let mut idx = 0usize;
        for part in inner.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if idx >= 5 {
                return Err(format!("too many MIMG NSA vaddr registers in '{t}'"));
            }
            let (v, cnt) = parse_vgpr_range(p)?;
            out[idx] = v;
            max_v = max_v.max(v as u16 + cnt as u16);
            idx += 1;
        }
        Ok((out, true, max_v))
    } else {
        let (base, cnt) = parse_vgpr_range(t)?;
        out[0] = base;
        Ok((out, false, base as u16 + cnt as u16))
    }
}

/// Assemble a `VOPD` dual-issue line (`lhs :: rhs`) for RDNA 3.5.
pub(crate) fn assemble_vopd_rdna35(lhs: &str, rhs: &str) -> Result<(EncodedInst, u16), String> {
    let (mn_x, rest_x) = split_mnemonic_and_rest(lhs.trim());
    let (mn_y, rest_y) = split_mnemonic_and_rest(rhs.trim());
    let dx = lookup_vopd(mn_x, false)
        .ok_or_else(|| format!("unknown RDNA 3.5 VOPD-X instruction '{mn_x}'"))?;
    let dy = lookup_vopd(mn_y, true)
        .ok_or_else(|| format!("unknown RDNA 3.5 VOPD-Y instruction '{mn_y}'"))?;

    let (ops_x, mods_x) = split_operands_and_modifiers(rest_x);
    let (ops_y, mods_y) = split_operands_and_modifiers(rest_y);
    if !mods_x.is_empty() || !mods_y.is_empty() {
        return Err("VOPD does not support modifiers".to_string());
    }

    fn parse_half(
        d: &FullInstDesc,
        ops: &[&str],
    ) -> Result<(u8, Src, u8, Option<u32>, u16), String> {
        let mut vdst = 0u8;
        let mut src0 = Src::Scalar(0);
        let mut vsrc1 = 0u8;
        let mut lit = None;
        let mut max_v = 0u16;

        let min_ops = if d.n_ops > 0 && d.ops[d.n_ops as usize - 1].role == OpRole::Vcc {
            d.n_ops as usize - 1
        } else {
            d.n_ops as usize
        };
        if ops.len() < min_ops || ops.len() > d.n_ops as usize {
            return Err(format!(
                "{} expects {} operand(s), got {}",
                d.mnemonic,
                d.n_ops,
                ops.len()
            ));
        }
        for (idx, &tok) in ops.iter().enumerate() {
            let spec = d.ops[idx];
            match spec.role {
                OpRole::Vdst => {
                    vdst = parse_vgpr(tok)?;
                    max_v = max_v.max(vdst as u16 + 1);
                }
                OpRole::Src0 => {
                    let (s, _, mv) = parse_src_full(tok, spec.bits, false)?;
                    src0 = s;
                    max_v = max_v.max(mv);
                }
                OpRole::Vsrc1 => {
                    vsrc1 = parse_vgpr(tok)?;
                    max_v = max_v.max(vsrc1 as u16 + 1);
                }
                OpRole::Lit => {
                    lit = Some(parse_u32_lit(tok)?);
                }
                OpRole::Vcc => {
                    let s = parse_scalar(tok)?;
                    if s != SGPR_VCC_LO {
                        return Err(format!("{} expects vcc_lo", d.mnemonic));
                    }
                }
                _ => {}
            }
        }
        Ok((vdst, src0, vsrc1, lit, max_v))
    }

    let (vdstx, srcx0, vsrcx1, litx, mvx) = parse_half(dx, &ops_x)?;
    let (vdsty, srcy0, vsrcy1, lity, mvy) = parse_half(dy, &ops_y)?;
    let mand_lit = match (litx, lity) {
        (Some(a), Some(b)) if a != b => {
            return Err("VOPD supports at most one distinct 32-bit literal".to_string());
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    };
    let enc = encode_full::enc_vopd(
        dx.opcode, dy.opcode, vdstx, srcx0, vsrcx1, vdsty, srcy0, vsrcy1, mand_lit,
    )
    .map_err(|e| e.to_string())?;
    Ok((enc, mvx.max(mvy)))
}

/// Assemble a single non-VOPD RDNA 3.5 instruction line into `builder`.
pub(crate) fn assemble_line_rdna35(
    builder: &mut Builder,
    label_map: &HashMap<&str, u32>,
    raw: &str,
) -> Result<(), String> {
    if let Some((lhs, rhs)) = raw.split_once("::") {
        let (enc, vgprs) = assemble_vopd_rdna35(lhs, rhs)?;
        return builder
            .emit_rdna35_raw(enc.as_slice(), vgprs)
            .map_err(|e| e.to_string());
    }

    let (mnem, rest) = split_mnemonic_and_rest(raw);
    let resolved = resolve_mnemonic_rdna35(mnem);
    let candidates = lookup_full_by_mnemonic(resolved.base);
    if candidates.is_empty() {
        return Err(format!("unknown RDNA 3.5 instruction '{mnem}'"));
    }

    let (ops, mods) = split_operands_and_modifiers(rest);
    let desc = choose_encoding_rdna35(candidates, &resolved, &ops, &mods)?;

    emit_full_inst_rdna35(builder, label_map, desc, &resolved, &ops, &mods)
}

fn emit_full_inst_rdna35(
    builder: &mut Builder,
    label_map: &HashMap<&str, u32>,
    desc: &FullInstDesc,
    resolved: &ResolvedMnem35<'_>,
    ops: &[&str],
    mods: &[(&str, &str)],
) -> Result<(), String> {
    let mut emit_raw = |enc: EncodedInst, vgpr_count: u16| -> Result<(), String> {
        builder
            .emit_rdna35_raw(enc.as_slice(), vgpr_count)
            .map_err(|e| e.to_string())
    };

    match desc.fmt {
        EncFmt::Sopp => {
            if !mods.is_empty() {
                return Err(format!("{} does not support modifiers", desc.mnemonic));
            }
            if (desc.flags & FLAG_BRANCH) != 0 {
                if ops.len() != 1 {
                    return Err(format!("{} expects 1 branch target", desc.mnemonic));
                }
                if let Some(&lbl) = label_map.get(ops[0]) {
                    return builder
                        .emit_rdna35_branch_raw(false, desc.opcode as u8, 0, lbl)
                        .map_err(|e| e.to_string());
                }
                let rel = parse_i64(ops[0])?;
                if rel < i16::MIN as i64 || rel > i16::MAX as i64 {
                    return Err(format!("branch offset out of i16 range: '{rel}'"));
                }
                emit_raw(encode_full::enc_sopp(desc.opcode, rel as i16 as u16), 0)
            } else if desc.mnemonic == "s_waitcnt" {
                let imm = parse_waitcnt_ops(ops)?;
                emit_raw(encode_full::enc_sopp(desc.opcode, imm), 0)
            } else {
                let imm = if ops.is_empty() {
                    0u16
                } else if ops.len() == 1 {
                    let v = parse_i64(ops[0])?;
                    if v < i16::MIN as i64 || v > u16::MAX as i64 {
                        return Err(format!("SOPP immediate out of 16-bit range: '{v}'"));
                    }
                    v as u16
                } else {
                    return Err(format!("{} expects 0 or 1 operand", desc.mnemonic));
                };
                emit_raw(encode_full::enc_sopp(desc.opcode, imm), 0)
            }
        }
        EncFmt::Sop1 => {
            if !mods.is_empty() {
                return Err(format!("{} does not support modifiers", desc.mnemonic));
            }
            if ops.len() != desc.n_ops as usize {
                return Err(format!(
                    "{} expects {} operand(s), got {}",
                    desc.mnemonic,
                    desc.n_ops,
                    ops.len()
                ));
            }
            let mut sdst = 0u8;
            let mut ssrc0 = Src::Scalar(0);
            for (idx, &tok) in ops.iter().enumerate() {
                let spec = desc.ops[idx];
                match spec.role {
                    OpRole::Sdst => {
                        let (s, cnt) = parse_scalar_range(tok)?;
                        let exp = reg_count(spec.bits);
                        if s != SGPR_NULL && s < 106 && cnt != exp && !(exp == 2 && cnt == 1) {
                            return Err(format!(
                                "{} destination expects {} SGPR(s), got {}",
                                desc.mnemonic, exp, cnt
                            ));
                        }
                        sdst = s;
                    }
                    OpRole::Ssrc0 => {
                        if spec.kind == OpKind::Imm {
                            let v = parse_i64(tok)?;
                            if !(0..=255).contains(&v) {
                                return Err(format!("SOP1 immediate out of range 0..255: '{tok}'"));
                            }
                            ssrc0 = Src::Scalar(v as u8);
                        } else {
                            ssrc0 = parse_scalar_src(tok, spec.bits)?;
                        }
                    }
                    _ => {}
                }
            }
            let enc = encode_full::enc_sop1(desc.opcode, sdst, ssrc0).map_err(|e| e.to_string())?;
            emit_raw(enc, 0)
        }
        EncFmt::Sop2 => {
            if !mods.is_empty() {
                return Err(format!("{} does not support modifiers", desc.mnemonic));
            }
            if ops.len() != desc.n_ops as usize {
                return Err(format!(
                    "{} expects {} operand(s), got {}",
                    desc.mnemonic,
                    desc.n_ops,
                    ops.len()
                ));
            }
            let mut sdst = 0u8;
            let mut ssrc0 = Src::Scalar(0);
            let mut ssrc1 = Src::Scalar(0);
            let mut mand_lit = None;
            for (idx, &tok) in ops.iter().enumerate() {
                let spec = desc.ops[idx];
                match spec.role {
                    OpRole::Sdst => {
                        let (s, _) = parse_scalar_range(tok)?;
                        sdst = s;
                    }
                    OpRole::Ssrc0 => ssrc0 = parse_scalar_src(tok, spec.bits)?,
                    OpRole::Ssrc1 => ssrc1 = parse_scalar_src(tok, spec.bits)?,
                    OpRole::Lit => mand_lit = Some(parse_u32_lit(tok)?),
                    _ => {}
                }
            }
            let enc = encode_full::enc_sop2(desc.opcode, sdst, ssrc0, ssrc1, mand_lit)
                .map_err(|e| e.to_string())?;
            emit_raw(enc, 0)
        }
        EncFmt::Sopc => {
            if !mods.is_empty() {
                return Err(format!("{} does not support modifiers", desc.mnemonic));
            }
            if ops.len() != 2 {
                return Err(format!("{} expects 2 operands", desc.mnemonic));
            }
            let s0 = parse_scalar_src(ops[0], desc.ops[0].bits)?;
            let s1 = parse_scalar_src(ops[1], desc.ops[1].bits)?;
            let enc = encode_full::enc_sopc(desc.opcode, s0, s1).map_err(|e| e.to_string())?;
            emit_raw(enc, 0)
        }
        EncFmt::Sopk => {
            if !mods.is_empty() {
                return Err(format!("{} does not support modifiers", desc.mnemonic));
            }
            if ops.len() != desc.n_ops as usize {
                return Err(format!(
                    "{} expects {} operand(s), got {}",
                    desc.mnemonic,
                    desc.n_ops,
                    ops.len()
                ));
            }
            let mut sdst = 0u8;
            let mut simm16 = 0u16;
            let mut mand_lit = None;
            for (idx, &tok) in ops.iter().enumerate() {
                let spec = desc.ops[idx];
                match spec.role {
                    OpRole::Sdst => {
                        let (s, _) = parse_scalar_range(tok)?;
                        sdst = s;
                    }
                    OpRole::Simm16 => {
                        if (desc.flags & FLAG_BRANCH) != 0 {
                            if let Some(&lbl) = label_map.get(tok) {
                                return builder
                                    .emit_rdna35_branch_raw(true, desc.opcode as u8, sdst, lbl)
                                    .map_err(|e| e.to_string());
                            }
                        }
                        simm16 = parse_hwreg_or_simm16(tok)?;
                    }
                    OpRole::Lit => mand_lit = Some(parse_u32_lit(tok)?),
                    _ => {}
                }
            }
            emit_raw(encode_full::enc_sopk(desc.opcode, sdst, simm16, mand_lit), 0)
        }
        EncFmt::Smem => {
            let mut sdata = 0u8;
            let mut sbase = 0u8;
            let mut soffset = SGPR_NULL;
            let mut offset: i32 = 0;
            let mut glc = false;
            let mut dlc = false;

            for (k, v) in mods {
                match *k {
                    "offset" => offset = parse_i64(v)? as i32,
                    "glc" => glc = true,
                    "dlc" => dlc = true,
                    _ => return Err(format!("unknown RDNA 3.5 SMEM modifier '{k}:{v}'")),
                }
            }

            if desc.n_ops == 0 {
                if !ops.is_empty() {
                    return Err(format!("{} expects no operands", desc.mnemonic));
                }
            } else if desc.mnemonic.starts_with("s_atc_probe") {
                if ops.len() < 2 || ops.len() > 3 {
                    return Err(format!("{} expects 2 or 3 operands", desc.mnemonic));
                }
                sdata = parse_i64(ops[0])? as u8;
                let (sb, _) = parse_scalar_range(ops[1])?;
                sbase = sb;
                if ops.len() == 3 {
                    if let Ok((so, _)) = parse_scalar_range(ops[2]) {
                        soffset = so;
                    } else {
                        offset = parse_i64(ops[2])? as i32;
                    }
                }
            } else {
                if ops.len() < 2 || ops.len() > 3 {
                    return Err(format!(
                        "{} expects `sdst, sbase[, offset|soffset]`",
                        desc.mnemonic
                    ));
                }
                let (sd, dcnt) = parse_scalar_range(ops[0])?;
                let exp_d = reg_count(desc.ops[0].bits);
                if sd != SGPR_NULL && dcnt != exp_d {
                    return Err(format!(
                        "{} destination expects {} SGPR(s), got {}",
                        desc.mnemonic, exp_d, dcnt
                    ));
                }
                sdata = sd;
                let (sb, bcnt) = parse_scalar_range(ops[1])?;
                let exp_b = reg_count(desc.ops[1].bits);
                if bcnt != exp_b {
                    return Err(format!(
                        "{} sbase expects {} SGPR(s), got {}",
                        desc.mnemonic, exp_b, bcnt
                    ));
                }
                sbase = sb;
                if ops.len() == 3 {
                    if let Ok((so, _)) = parse_scalar_range(ops[2]) {
                        soffset = so;
                    } else {
                        offset = parse_i64(ops[2])? as i32;
                    }
                }
            }

            let enc = encode_full::enc_smem(desc.opcode, sdata, sbase, soffset, offset, glc, dlc)
                .map_err(|e| e.to_string())?;
            emit_raw(enc, 0)
        }
        EncFmt::Vop1 => {
            let mut dpp_mods = ParsedDppMods::new();
            for (k, v) in mods {
                if !dpp_mods.try_consume(k, v)? {
                    return Err(format!("unknown VOP1 modifier '{k}:{v}'"));
                }
            }
            if desc.n_ops == 0 {
                if !ops.is_empty() {
                    return Err(format!("{} expects no operands", desc.mnemonic));
                }
                let enc = encode_full::enc_vop1(desc.opcode, 0, Src::Scalar(0), DppExt::None)
                    .map_err(|e| e.to_string())?;
                return emit_raw(enc, 0);
            }
            if ops.len() != 2 {
                return Err(format!("{} expects 2 operands", desc.mnemonic));
            }
            let t16 = (desc.flags & FLAG_TRUE16) != 0;
            let dst_spec = desc.ops[0];
            let src_spec = desc.ops[1];
            let mut max_v = 0u16;
            let vdst = if dst_spec.kind == OpKind::Sgpr {
                parse_scalar(ops[0])?
            } else {
                let (v, mv) = parse_vgpr_e32_operand(ops[0], dst_spec.bits, t16)?;
                max_v = max_v.max(mv);
                v
            };
            let (s0_tok, s0_abs, s0_neg) = strip_src_mods(ops[1]);
            let (src0, dpp) = if dpp_mods.has_dpp {
                let (v0, mv) = parse_vgpr_e32_operand(s0_tok, src_spec.bits, t16)?;
                max_v = max_v.max(mv);
                (
                    Src::Vgpr(v0),
                    dpp_mods.build(v0, s0_neg, s0_abs, false, false),
                )
            } else {
                if s0_abs || s0_neg {
                    return Err(format!(
                        "{} _e32 does not support abs/neg modifiers",
                        desc.mnemonic
                    ));
                }
                let (s, _, mv) = parse_src_full(s0_tok, src_spec.bits, t16)?;
                max_v = max_v.max(mv);
                (s, DppExt::None)
            };
            let enc =
                encode_full::enc_vop1(desc.opcode, vdst, src0, dpp).map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Vop2 => {
            let mut dpp_mods = ParsedDppMods::new();
            for (k, v) in mods {
                if !dpp_mods.try_consume(k, v)? {
                    return Err(format!("unknown VOP2 modifier '{k}:{v}'"));
                }
            }
            let t16 = (desc.flags & FLAG_TRUE16) != 0;
            let mut max_v = 0u16;
            let mut vdst = 0u8;
            let mut src0 = Src::Scalar(0);
            let mut vsrc1 = 0u8;
            let mut mand_lit = None;
            let mut s0_abs = false;
            let mut s0_neg = false;
            let mut s1_abs = false;
            let mut s1_neg = false;
            let mut dpp_vsrc0 = 0u8;

            let compact_vcc =
                (desc.n_ops == 4 && desc.ops[3].role == OpRole::Vcc && ops.len() == 3)
                    || (desc.n_ops == 5 && desc.ops[1].role == OpRole::Vcc && ops.len() == 3);

            if compact_vcc {
                let (vd, mv) = parse_vgpr_e32_operand(ops[0], desc.ops[0].bits, t16)?;
                vdst = vd;
                max_v = max_v.max(mv);
                let (t0, a0, n0) = strip_src_mods(ops[1]);
                s0_abs = a0;
                s0_neg = n0;
                if dpp_mods.has_dpp {
                    let (v0, mv0) = parse_vgpr_e32_operand(t0, 32, t16)?;
                    dpp_vsrc0 = v0;
                    max_v = max_v.max(mv0);
                } else {
                    let (s, _, mv0) = parse_src_full(t0, 32, t16)?;
                    src0 = s;
                    max_v = max_v.max(mv0);
                }
                let (t1, a1, n1) = strip_src_mods(ops[2]);
                s1_abs = a1;
                s1_neg = n1;
                let (v1, mv1) = parse_vgpr_e32_operand(t1, 32, t16)?;
                vsrc1 = v1;
                max_v = max_v.max(mv1);
            } else {
                if ops.len() != desc.n_ops as usize {
                    return Err(format!(
                        "{} expects {} operand(s), got {}",
                        desc.mnemonic,
                        desc.n_ops,
                        ops.len()
                    ));
                }
                for (idx, &tok) in ops.iter().enumerate() {
                    let spec = desc.ops[idx];
                    match spec.role {
                        OpRole::Vdst => {
                            let (vd, mv) = parse_vgpr_e32_operand(tok, spec.bits, t16)?;
                            vdst = vd;
                            max_v = max_v.max(mv);
                        }
                        OpRole::Src0 => {
                            let (t0, a0, n0) = strip_src_mods(tok);
                            s0_abs = a0;
                            s0_neg = n0;
                            if dpp_mods.has_dpp {
                                let (v0, mv0) = parse_vgpr_e32_operand(t0, spec.bits, t16)?;
                                dpp_vsrc0 = v0;
                                max_v = max_v.max(mv0);
                            } else {
                                let (s, _, mv0) = parse_src_full(t0, spec.bits, t16)?;
                                src0 = s;
                                max_v = max_v.max(mv0);
                            }
                        }
                        OpRole::Vsrc1 => {
                            let (t1, a1, n1) = strip_src_mods(tok);
                            s1_abs = a1;
                            s1_neg = n1;
                            let (v1, mv1) = parse_vgpr_e32_operand(t1, spec.bits, t16)?;
                            vsrc1 = v1;
                            max_v = max_v.max(mv1);
                        }
                        OpRole::Lit => mand_lit = Some(parse_u32_lit(tok)?),
                        OpRole::Vcc => {
                            let s = parse_scalar(tok)?;
                            if s != SGPR_VCC_LO {
                                return Err(format!(
                                    "{} 32-bit VOP2 requires vcc_lo (use _e64 for arbitrary SGPR)",
                                    desc.mnemonic
                                ));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !dpp_mods.has_dpp && (s0_abs || s0_neg || s1_abs || s1_neg) {
                return Err(format!(
                    "{} _e32 does not support abs/neg modifiers",
                    desc.mnemonic
                ));
            }
            let dpp = dpp_mods.build(dpp_vsrc0, s0_neg, s0_abs, s1_neg, s1_abs);
            let enc = encode_full::enc_vop2(desc.opcode, vdst, src0, vsrc1, mand_lit, dpp)
                .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Vopc => {
            let mut dpp_mods = ParsedDppMods::new();
            for (k, v) in mods {
                if !dpp_mods.try_consume(k, v)? {
                    return Err(format!("unknown VOPC modifier '{k}:{v}'"));
                }
            }
            let t16 = (desc.flags & FLAG_TRUE16) != 0;
            let is_cmpx = desc.ops[0].kind == OpKind::Exec;
            let (s0_tok, v1_tok) = if ops.len() == 3 {
                let dst = parse_scalar(ops[0])?;
                let want = if is_cmpx { SGPR_EXEC_LO } else { SGPR_VCC_LO };
                if dst != want {
                    return Err(format!(
                        "{} 32-bit VOPC destination must be {}",
                        desc.mnemonic,
                        if is_cmpx { "exec_lo" } else { "vcc_lo" }
                    ));
                }
                (ops[1], ops[2])
            } else if ops.len() == 2 {
                (ops[0], ops[1])
            } else {
                return Err(format!("{} expects `[vcc_lo,] src0, vsrc1`", desc.mnemonic));
            };
            let s0_spec = desc.ops[1];
            let s1_spec = desc.ops[2];
            let (t0, a0, n0) = strip_src_mods(s0_tok);
            let (t1, a1, n1) = strip_src_mods(v1_tok);
            let mut max_v = 0u16;
            let (src0, dpp_vsrc0) = if dpp_mods.has_dpp {
                let (v0, mv0) = parse_vgpr_e32_operand(t0, s0_spec.bits, t16)?;
                max_v = max_v.max(mv0);
                (Src::Vgpr(v0), v0)
            } else {
                let (s, _, mv0) = parse_src_full(t0, s0_spec.bits, t16)?;
                max_v = max_v.max(mv0);
                (s, 0)
            };
            let (vsrc1, mv1) = parse_vgpr_e32_operand(t1, s1_spec.bits, t16)?;
            max_v = max_v.max(mv1);
            if !dpp_mods.has_dpp && (a0 || n0 || a1 || n1) {
                return Err(format!(
                    "{} _e32 does not support abs/neg modifiers",
                    desc.mnemonic
                ));
            }
            let dpp = dpp_mods.build(dpp_vsrc0, n0, a0, n1, a1);
            let enc =
                encode_full::enc_vopc(desc.opcode, src0, vsrc1, dpp).map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Vop3 | EncFmt::Vop3Sdst => {
            let mut vmods = Vop3Mods::default();
            let mut dpp_mods = ParsedDppMods::new();
            for (k, v) in mods {
                if dpp_mods.try_consume(k, v)? {
                    continue;
                }
                match *k {
                    "clamp" => vmods.clamp = true,
                    "mul" => match *v {
                        "2" => vmods.omod = 1,
                        "4" => vmods.omod = 2,
                        _ => return Err(format!("invalid mul modifier 'mul:{v}'")),
                    },
                    "div" => match *v {
                        "2" => vmods.omod = 3,
                        _ => return Err(format!("invalid div modifier 'div:{v}'")),
                    },
                    "op_sel" => {
                        let (mask, cnt) = parse_bit_list(v, 4)?;
                        if cnt == 4 {
                            vmods.opsel = mask;
                        } else if cnt >= 2 {
                            let dst_bit = (mask >> (cnt - 1)) & 1;
                            let src_bits = mask & ((1 << (cnt - 1)) - 1);
                            vmods.opsel = src_bits | (dst_bit << 3);
                        } else {
                            vmods.opsel = mask;
                        }
                    }
                    "byte_sel" => {
                        let bs = parse_i64(v)?;
                        if !(0..=3).contains(&bs) {
                            return Err(format!("byte_sel out of range 0..=3: '{v}'"));
                        }
                        let b = bs as u8;
                        vmods.opsel |= ((b & 1) << 1) | ((b >> 1) & 1);
                    }
                    _ => return Err(format!("unknown VOP3 modifier '{k}:{v}'")),
                }
            }

            if desc.n_ops == 0 {
                if !ops.is_empty() {
                    return Err(format!("{} expects no operands", desc.mnemonic));
                }
                let enc = encode_full::enc_vop3(
                    desc.opcode,
                    0,
                    Src::Scalar(0),
                    Src::Scalar(0),
                    None,
                    vmods,
                    DppExt::None,
                )
                .map_err(|e| e.to_string())?;
                return emit_raw(enc, 0);
            }

            let is_cmpx = desc.ops[0].kind == OpKind::Exec;
            let skip_first_spec = is_cmpx && ops.len() == (desc.n_ops as usize - 1);
            let spec_slice = if skip_first_spec {
                &desc.ops[1..desc.n_ops as usize]
            } else {
                &desc.ops[..desc.n_ops as usize]
            };
            if ops.len() != spec_slice.len() {
                return Err(format!(
                    "{} expects {} operand(s), got {}",
                    desc.mnemonic,
                    spec_slice.len(),
                    ops.len()
                ));
            }

            let mut vdst = if is_cmpx { SGPR_EXEC_LO } else { 0 };
            let mut sdst = 0u8;
            let mut src0 = Src::InlineInt(0);
            let mut src1 = Src::InlineInt(0);
            let mut src2: Option<Src> = None;
            let mut max_v = 0u16;
            let mut dpp_vsrc0 = 0u8;

            for (tok, spec) in ops.iter().zip(spec_slice.iter()) {
                match spec.role {
                    OpRole::Vdst => {
                        if spec.kind == OpKind::Exec {
                            let s = parse_scalar(tok)?;
                            vdst = s;
                        } else if spec.kind == OpKind::Sgpr {
                            let (s, _) = parse_scalar_range(tok)?;
                            vdst = s;
                        } else {
                            let (v, cnt, is_hi) = parse_vgpr_full(tok)?;
                            vdst = v;
                            max_v = max_v.max(v as u16 + cnt as u16);
                            if is_hi {
                                vmods.opsel |= 1 << 3;
                            }
                        }
                    }
                    OpRole::Sdst => {
                        let (s, _) = parse_scalar_range(tok)?;
                        sdst = s;
                    }
                    OpRole::Src0 => {
                        let (inner, a, n) = strip_src_mods(tok);
                        if a {
                            vmods.abs |= 1 << 0;
                        }
                        if n {
                            vmods.neg |= 1 << 0;
                        }
                        let (s, is_hi, mv) = parse_src_full(inner, spec.bits, false)?;
                        if is_hi {
                            vmods.opsel |= 1 << 0;
                        }
                        max_v = max_v.max(mv);
                        if dpp_mods.has_dpp {
                            let Src::Vgpr(v0) = s else {
                                return Err(format!("{} DPP src0 must be a VGPR", desc.mnemonic));
                            };
                            dpp_vsrc0 = v0;
                        }
                        src0 = s;
                    }
                    OpRole::Src1 => {
                        let (inner, a, n) = strip_src_mods(tok);
                        if a {
                            vmods.abs |= 1 << 1;
                        }
                        if n {
                            vmods.neg |= 1 << 1;
                        }
                        let (s, is_hi, mv) = parse_src_full(inner, spec.bits, false)?;
                        if is_hi {
                            vmods.opsel |= 1 << 1;
                        }
                        max_v = max_v.max(mv);
                        src1 = s;
                    }
                    OpRole::Src2 => {
                        let (inner, a, n) = strip_src_mods(tok);
                        if a {
                            vmods.abs |= 1 << 2;
                        }
                        if n {
                            vmods.neg |= 1 << 2;
                        }
                        let (s, is_hi, mv) = parse_src_full(inner, spec.bits, false)?;
                        if is_hi {
                            vmods.opsel |= 1 << 2;
                        }
                        max_v = max_v.max(mv);
                        src2 = Some(s);
                    }
                    _ => {}
                }
            }

            let dpp = dpp_mods.build(dpp_vsrc0, false, false, false, false);
            let enc = if desc.fmt == EncFmt::Vop3Sdst {
                encode_full::enc_vop3_sdst(
                    desc.opcode,
                    vdst,
                    sdst,
                    src0,
                    src1,
                    src2,
                    vmods,
                    dpp,
                )
            } else {
                encode_full::enc_vop3(desc.opcode, vdst, src0, src1, src2, vmods, dpp)
            }
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Vop3p => {
            let hi_default = if (desc.flags & FLAG_VOP3P_HI_DEFAULT) != 0 {
                0b111
            } else {
                0b000
            };
            let mut pmods = Vop3pMods {
                neg_lo: resolved.legacy_neg_lo,
                neg_hi: 0,
                opsel: 0,
                opsel_hi: hi_default,
                clamp: false,
            };
            let mut dpp_mods = ParsedDppMods::new();
            for (k, v) in mods {
                if dpp_mods.try_consume(k, v)? {
                    continue;
                }
                match *k {
                    "clamp" => pmods.clamp = true,
                    "op_sel" => {
                        let (mask, _) = parse_bit_list(v, 3)?;
                        pmods.opsel = mask;
                    }
                    "op_sel_hi" => {
                        let (mask, cnt) = parse_bit_list(v, 3)?;
                        pmods.opsel_hi = if cnt == 2 {
                            mask | (hi_default & 0b100)
                        } else {
                            mask
                        };
                    }
                    "neg_lo" => {
                        let (mask, _) = parse_bit_list(v, 3)?;
                        pmods.neg_lo = mask;
                    }
                    "neg_hi" => {
                        let (mask, _) = parse_bit_list(v, 3)?;
                        pmods.neg_hi = mask;
                    }
                    _ => return Err(format!("unknown VOP3P modifier '{k}:{v}'")),
                }
            }

            if ops.len() != desc.n_ops as usize {
                return Err(format!(
                    "{} expects {} operand(s), got {}",
                    desc.mnemonic,
                    desc.n_ops,
                    ops.len()
                ));
            }
            let mut vdst = 0u8;
            let mut src0 = Src::InlineInt(0);
            let mut src1 = Src::InlineInt(0);
            let mut src2: Option<Src> = None;
            let mut max_v = 0u16;
            let mut dpp_vsrc0 = 0u8;

            for (idx, &tok) in ops.iter().enumerate() {
                let spec = desc.ops[idx];
                let exp_regs = reg_count(spec.bits);
                match spec.role {
                    OpRole::Vdst => {
                        let (v, cnt) = parse_vgpr_range(tok)?;
                        if exp_regs > 1 && cnt != exp_regs {
                            return Err(format!(
                                "{} vdst expects {} VGPR(s), got {}",
                                desc.mnemonic, exp_regs, cnt
                            ));
                        }
                        vdst = v;
                        max_v = max_v.max(v as u16 + cnt as u16);
                    }
                    OpRole::Src0 => {
                        let (inner, a, n) = strip_src_mods(tok);
                        if a {
                            pmods.neg_hi |= 1 << 0;
                        }
                        if n {
                            pmods.neg_lo |= 1 << 0;
                        }
                        let (s, _, mv) = parse_src_full(inner, spec.bits, false)?;
                        max_v = max_v.max(mv);
                        if dpp_mods.has_dpp {
                            let Src::Vgpr(v0) = s else {
                                return Err(format!("{} DPP src0 must be a VGPR", desc.mnemonic));
                            };
                            dpp_vsrc0 = v0;
                        }
                        src0 = s;
                    }
                    OpRole::Src1 => {
                        let (inner, a, n) = strip_src_mods(tok);
                        if a {
                            pmods.neg_hi |= 1 << 1;
                        }
                        if n {
                            pmods.neg_lo |= 1 << 1;
                        }
                        let (s, _, mv) = parse_src_full(inner, spec.bits, false)?;
                        max_v = max_v.max(mv);
                        src1 = s;
                    }
                    OpRole::Src2 => {
                        let (inner, a, n) = strip_src_mods(tok);
                        if a {
                            pmods.neg_hi |= 1 << 2;
                        }
                        if n {
                            pmods.neg_lo |= 1 << 2;
                        }
                        let (s, _, mv) = parse_src_full(inner, spec.bits, false)?;
                        max_v = max_v.max(mv);
                        src2 = Some(s);
                    }
                    _ => {}
                }
            }
            let dpp = dpp_mods.build(dpp_vsrc0, false, false, false, false);
            let enc = encode_full::enc_vop3p(desc.opcode, vdst, src0, src1, src2, pmods, dpp)
                .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::VopdX | EncFmt::VopdY => Err(format!(
            "VOPD instruction '{}' must be paired with `::` (e.g. `{} ... :: v_dual_... ...`)",
            desc.mnemonic, desc.mnemonic
        )),
        EncFmt::Vinterp => {
            let mut wait_exp = 0u8;
            let mut opsel = 0u8;
            let mut clamp = false;
            let mut neg = 0u8;
            for (k, v) in mods {
                match *k {
                    "wait_exp" => {
                        let n = parse_i64(v)?;
                        if !(0..=7).contains(&n) {
                            return Err(format!("wait_exp out of range 0..7: '{v}'"));
                        }
                        wait_exp = n as u8;
                    }
                    "op_sel" => {
                        let (mask, _) = parse_bit_list(v, 4)?;
                        opsel = mask;
                    }
                    "clamp" => clamp = true,
                    _ => return Err(format!("unknown VINTERP modifier '{k}:{v}'")),
                }
            }
            if ops.len() != 4 {
                return Err(format!("{} expects 4 operands", desc.mnemonic));
            }
            let vdst = parse_vgpr(ops[0])?;
            let (t0, _, n0) = strip_src_mods(ops[1]);
            let (t1, _, n1) = strip_src_mods(ops[2]);
            let (t2, _, n2) = strip_src_mods(ops[3]);
            if n0 {
                neg |= 1;
            }
            if n1 {
                neg |= 2;
            }
            if n2 {
                neg |= 4;
            }
            let (s0, _, mv0) = parse_src_full(t0, 32, false)?;
            let (s1, _, mv1) = parse_src_full(t1, 32, false)?;
            let (s2, _, mv2) = parse_src_full(t2, 32, false)?;
            let max_v = (vdst as u16 + 1).max(mv0).max(mv1).max(mv2);
            let enc = encode_full::enc_vinterp(
                desc.opcode,
                vdst,
                s0,
                s1,
                s2,
                wait_exp,
                opsel,
                clamp,
                neg,
            )
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Ldsdir => {
            let mut wait_vdst = 0u8;
            for (k, v) in mods {
                match *k {
                    "wait_vdst" | "wait_va_vdst" => {
                        let n = parse_i64(v)?;
                        if !(0..=15).contains(&n) {
                            return Err(format!("wait_vdst out of range 0..15: '{v}'"));
                        }
                        wait_vdst = n as u8;
                    }
                    _ => return Err(format!("unknown LDSDIR modifier '{k}:{v}'")),
                }
            }
            if ops.len() != desc.n_ops as usize {
                return Err(format!(
                    "{} expects {} operand(s)",
                    desc.mnemonic, desc.n_ops
                ));
            }
            let vdst = parse_vgpr(ops[0])?;
            let (attr, chan) = if desc.n_ops >= 2 {
                parse_attr(ops[1])?
            } else {
                (0, 0)
            };
            let enc = encode_full::enc_ldsdir(desc.opcode, vdst, attr, chan, wait_vdst);
            emit_raw(enc, vdst as u16 + 1)
        }
        EncFmt::Ds => {
            let mut offset0 = 0u8;
            let mut offset1 = 0u8;
            let mut gds = false;
            for (k, v) in mods {
                match *k {
                    "offset" => {
                        let ov = parse_i64(v)?;
                        if ov < 0 || ov > u16::MAX as i64 {
                            return Err(format!("DS offset out of u16 range: '{v}'"));
                        }
                        let o = ov as u16;
                        offset0 = (o & 0xFF) as u8;
                        offset1 = (o >> 8) as u8;
                    }
                    "offset0" => {
                        let ov = parse_i64(v)?;
                        if !(0..=255).contains(&ov) {
                            return Err(format!("DS offset0 out of u8 range: '{v}'"));
                        }
                        offset0 = ov as u8;
                    }
                    "offset1" => {
                        let ov = parse_i64(v)?;
                        if !(0..=255).contains(&ov) {
                            return Err(format!("DS offset1 out of u8 range: '{v}'"));
                        }
                        offset1 = ov as u8;
                    }
                    "gds" => gds = true,
                    _ => return Err(format!("unknown DS modifier '{k}:{v}'")),
                }
            }
            if ops.len() != desc.n_ops as usize {
                return Err(format!(
                    "{} expects {} operand(s), got {}",
                    desc.mnemonic,
                    desc.n_ops,
                    ops.len()
                ));
            }
            let mut vdst = 0u8;
            let mut addr = 0u8;
            let mut data0 = 0u8;
            let mut data1 = 0u8;
            let mut max_v = 0u16;
            for (idx, &tok) in ops.iter().enumerate() {
                let spec = desc.ops[idx];
                let (v, cnt) = parse_vgpr_range(tok)?;
                let exp = reg_count(spec.bits);
                if cnt != exp && !(exp > 1 && cnt == 1) {
                    return Err(format!(
                        "{} operand {} expects {} VGPR(s), got {}",
                        desc.mnemonic, idx, exp, cnt
                    ));
                }
                max_v = max_v.max(v as u16 + cnt as u16);
                match spec.role {
                    OpRole::Vdst => vdst = v,
                    OpRole::DsAddr => addr = v,
                    OpRole::DsData0 => data0 = v,
                    OpRole::DsData1 => data1 = v,
                    _ => {}
                }
            }
            let enc = encode_full::enc_ds(
                desc.opcode,
                vdst,
                addr,
                data0,
                data1,
                offset0,
                offset1,
                gds,
            );
            emit_raw(enc, max_v)
        }
        EncFmt::Flat | EncFmt::FlatGlobal | EncFmt::FlatScratch => {
            let mut offset: i32 = 0;
            let mut glc = false;
            let mut slc = false;
            let mut dlc = false;
            let mut sve = false;
            for (k, v) in mods {
                match *k {
                    "offset" => offset = parse_i64(v)? as i32,
                    "glc" => glc = true,
                    "slc" => slc = true,
                    "dlc" => dlc = true,
                    "sve" => sve = true,
                    _ => return Err(format!("unknown {:?} modifier '{k}:{v}'", desc.fmt)),
                }
            }
            let seg = match desc.fmt {
                EncFmt::Flat => FLAT_SEG_FLAT,
                EncFmt::FlatScratch => FLAT_SEG_SCRATCH,
                _ => FLAT_SEG_GLOBAL,
            };
            let is_atomic = (desc.flags & FLAG_IS_ATOMIC) != 0;
            // Non-returning atomics (`!glc`) omit `vdst` in assembly.
            let omit_vdst = is_atomic
                && !glc
                && desc.n_ops > 0
                && desc.ops[0].role == OpRole::Vdst
                && ops.len() == (desc.n_ops as usize - 1);
            let spec_slice = if omit_vdst {
                &desc.ops[1..desc.n_ops as usize]
            } else {
                &desc.ops[..desc.n_ops as usize]
            };
            if ops.len() != spec_slice.len() {
                return Err(format!(
                    "{} expects {} operand(s), got {}",
                    desc.mnemonic,
                    spec_slice.len(),
                    ops.len()
                ));
            }
            let mut vdst = 0u8;
            let mut addr = 0u8;
            let mut data = 0u8;
            let mut saddr = SGPR_NULL;
            let mut max_v = 0u16;
            for (tok, spec) in ops.iter().zip(spec_slice.iter()) {
                match spec.role {
                    OpRole::Vdst => {
                        let (v, cnt) = parse_vgpr_range(tok)?;
                        let exp = reg_count(spec.bits);
                        if cnt != exp {
                            return Err(format!(
                                "{} vdst expects {} VGPR(s), got {}",
                                desc.mnemonic, exp, cnt
                            ));
                        }
                        vdst = v;
                        max_v = max_v.max(v as u16 + cnt as u16);
                    }
                    OpRole::Vaddr => {
                        if *tok == "off" {
                            addr = 0;
                        } else {
                            let (v, cnt) = parse_vgpr_range(tok)?;
                            addr = v;
                            max_v = max_v.max(v as u16 + cnt as u16);
                            if desc.fmt == EncFmt::FlatScratch {
                                sve = true;
                            }
                        }
                    }
                    OpRole::Vdata => {
                        let (v, cnt) = parse_vgpr_range(tok)?;
                        let exp = reg_count(spec.bits);
                        if cnt != exp {
                            return Err(format!(
                                "{} vdata expects {} VGPR(s), got {}",
                                desc.mnemonic, exp, cnt
                            ));
                        }
                        data = v;
                        max_v = max_v.max(v as u16 + cnt as u16);
                    }
                    OpRole::Saddr => {
                        let (s, scnt) = parse_scalar_range(tok)?;
                        if desc.fmt == EncFmt::FlatGlobal && s != SGPR_NULL && scnt != 2 {
                            return Err(format!(
                                "{} saddr must be a 2-SGPR pair or 'off'",
                                desc.mnemonic
                            ));
                        }
                        saddr = s;
                    }
                    _ => {}
                }
            }
            let enc = encode_full::enc_flat_seg(
                seg,
                desc.opcode,
                vdst,
                addr,
                data,
                saddr,
                offset,
                glc,
                slc,
                dlc,
                sve,
            )
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Mubuf => {
            if desc.n_ops == 0 {
                if !ops.is_empty() || !mods.is_empty() {
                    return Err(format!("{} expects no operands or modifiers", desc.mnemonic));
                }
                let enc = encode_full::enc_mubuf(
                    desc.opcode, 0, 0, 0, 0, 0, false, false, false, false, false, false,
                )
                .map_err(|e| e.to_string())?;
                return emit_raw(enc, 0);
            }
            let mut offset: u16 = 0;
            let mut offen = false;
            let mut idxen = false;
            let mut tfe = false;
            let mut glc = false;
            let mut slc = false;
            let mut dlc = false;
            for (k, v) in mods {
                match *k {
                    "offset" => {
                        let ov = parse_i64(v)?;
                        if !(0..=0xFFF).contains(&ov) {
                            return Err(format!("MUBUF offset out of 12-bit range 0..4095: '{v}'"));
                        }
                        offset = ov as u16;
                    }
                    "offen" => offen = true,
                    "idxen" => idxen = true,
                    "tfe" => tfe = true,
                    "glc" => glc = true,
                    "slc" => slc = true,
                    "dlc" => dlc = true,
                    _ => return Err(format!("unknown MUBUF modifier '{k}:{v}'")),
                }
            }
            if ops.len() != 4 {
                return Err(format!(
                    "{} expects `vdata, vaddr, srsrc, soffset`",
                    desc.mnemonic
                ));
            }
            let (vdata, dcnt) = parse_vgpr_range(ops[0])?;
            let mut max_v = vdata as u16 + dcnt as u16;
            let vaddr = if ops[1] == "off" {
                0
            } else {
                let (va, acnt) = parse_vgpr_range(ops[1])?;
                max_v = max_v.max(va as u16 + acnt as u16);
                va
            };
            let (srsrc, _) = parse_scalar_range(ops[2])?;
            let soff_src = parse_scalar_src(ops[3], 32)?;
            let (soffset, lit) = soff_src
                .encode_8bit_scalar()
                .ok_or_else(|| format!("invalid MUBUF soffset '{}'", ops[3]))?;
            if lit.is_some() {
                return Err(format!(
                    "MUBUF soffset '{}' cannot be a 32-bit literal (use SGPR, m0, or inline constant)",
                    ops[3]
                ));
            }
            let enc = encode_full::enc_mubuf(
                desc.opcode,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offset,
                offen,
                idxen,
                tfe,
                glc,
                slc,
                dlc,
            )
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Mtbuf => {
            let mut offset: u16 = 0;
            let mut format: u8 = 0;
            let mut offen = false;
            let mut idxen = false;
            let mut tfe = false;
            let mut glc = false;
            let mut slc = false;
            let mut dlc = false;
            for (k, v) in mods {
                match *k {
                    "offset" => {
                        let ov = parse_i64(v)?;
                        if !(0..=0xFFF).contains(&ov) {
                            return Err(format!("MTBUF offset out of 12-bit range 0..4095: '{v}'"));
                        }
                        offset = ov as u16;
                    }
                    "format" => {
                        let fv = parse_i64(v)?;
                        if !(0..=127).contains(&fv) {
                            return Err(format!("MTBUF format out of range 0..127: '{v}'"));
                        }
                        format = fv as u8;
                    }
                    "offen" => offen = true,
                    "idxen" => idxen = true,
                    "tfe" => tfe = true,
                    "glc" => glc = true,
                    "slc" => slc = true,
                    "dlc" => dlc = true,
                    _ => return Err(format!("unknown MTBUF modifier '{k}:{v}'")),
                }
            }
            if ops.len() != 4 {
                return Err(format!(
                    "{} expects `vdata, vaddr, srsrc, soffset`",
                    desc.mnemonic
                ));
            }
            let (vdata, dcnt) = parse_vgpr_range(ops[0])?;
            let mut max_v = vdata as u16 + dcnt as u16;
            let vaddr = if ops[1] == "off" {
                0
            } else {
                let (va, acnt) = parse_vgpr_range(ops[1])?;
                max_v = max_v.max(va as u16 + acnt as u16);
                va
            };
            let (srsrc, _) = parse_scalar_range(ops[2])?;
            let soff_src = parse_scalar_src(ops[3], 32)?;
            let (soffset, lit) = soff_src
                .encode_8bit_scalar()
                .ok_or_else(|| format!("invalid MTBUF soffset '{}'", ops[3]))?;
            if lit.is_some() {
                return Err(format!(
                    "MTBUF soffset '{}' cannot be a 32-bit literal",
                    ops[3]
                ));
            }
            let enc = encode_full::enc_mtbuf(
                desc.opcode,
                vdata,
                vaddr,
                srsrc,
                soffset,
                offset,
                format,
                offen,
                idxen,
                tfe,
                glc,
                slc,
                dlc,
            )
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Mimg => {
            let is_bvh = desc.mnemonic.starts_with("image_bvh");
            let mut dmask = if is_bvh { 0xFu8 } else { 0u8 };
            let mut dim = 0u8;
            let mut unorm = false;
            let mut r128 = is_bvh;
            let mut d16 = false;
            let mut a16 = false;
            let mut lwe = false;
            let mut tfe = false;
            let mut glc = false;
            let mut slc = false;
            let mut dlc = false;
            for (k, v) in mods {
                match *k {
                    "dmask" => {
                        let dm = parse_i64(v)?;
                        if !(0..=0xF).contains(&dm) {
                            return Err(format!("dmask out of range 0..0xf: '{v}'"));
                        }
                        dmask = dm as u8;
                    }
                    "dim" => dim = parse_img_dim(v)?,
                    "unorm" => unorm = true,
                    "r128" => r128 = true,
                    "d16" => d16 = true,
                    "a16" => a16 = true,
                    "lwe" => lwe = true,
                    "tfe" => tfe = true,
                    "glc" => glc = true,
                    "slc" => slc = true,
                    "dlc" => dlc = true,
                    _ => return Err(format!("unknown MIMG modifier '{k}:{v}'")),
                }
            }
            let has_samp = desc.n_ops >= 4;
            let expected = if has_samp { 4 } else { 3 };
            if ops.len() != expected {
                return Err(format!("{} expects {expected} operands", desc.mnemonic));
            }
            let (vdata, dcnt) = parse_vgpr_range(ops[0])?;
            let (vaddr, nsa, mv_a) = parse_mimg_vaddr(ops[1])?;
            let (srsrc, _) = parse_scalar_range(ops[2])?;
            let ssamp = if has_samp {
                parse_scalar_range(ops[3])?.0
            } else {
                0
            };
            let max_v = (vdata as u16 + dcnt as u16).max(mv_a);
            let enc = encode_full::enc_mimg(
                desc.opcode,
                vdata,
                vaddr,
                nsa,
                srsrc,
                ssamp,
                dmask,
                dim,
                unorm,
                r128,
                d16,
                a16,
                lwe,
                tfe,
                glc,
                slc,
                dlc,
            )
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Exp => {
            let mut done = false;
            let mut row_en = false;
            for (k, _) in mods {
                match *k {
                    "done" => done = true,
                    "row_en" => row_en = true,
                    _ => return Err(format!("unknown EXP modifier '{k}'")),
                }
            }
            if ops.len() != 5 {
                return Err("exp expects `tgt, vsrc0, vsrc1, vsrc2, vsrc3`".to_string());
            }
            let tgt = parse_export_tgt(ops[0])?;
            let mut en = 0u8;
            let mut vsrc = [0u8; 4];
            let mut max_v = 0u16;
            for i in 0..4 {
                if ops[i + 1] != "off" {
                    let v = parse_vgpr(ops[i + 1])?;
                    vsrc[i] = v;
                    en |= 1 << i;
                    max_v = max_v.max(v as u16 + 1);
                }
            }
            let enc = encode_full::enc_exp(tgt, en, vsrc, done, row_en);
            emit_raw(enc, max_v)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::asm::assemble;
    use crate::rdna35;
    use crate::rdna35::isa_gen::{
        lookup_full_by_mnemonic, EncFmt, FullInstDesc, OpKind, OpRole, FLAG_BRANCH,
        FLAG_IS_ATOMIC, FLAG_TRUE16, FLAG_WAVE_MASK_DST, FULL_ISA_TABLE,
    };
    use crate::rdna4::operand::{format_scalar_range, format_vgpr_range};
    use crate::{disassemble_bytecode, lower_to_words, Arch};
    use std::collections::HashSet;

    fn reg_count(bits: u16) -> u8 {
        if bits <= 32 {
            1
        } else {
            bits.div_ceil(32) as u8
        }
    }

    fn synth_vopd_half_35(desc: &FullInstDesc, vdst: u8) -> String {
        let mut ops = Vec::new();
        for i in 0..desc.n_ops as usize {
            match desc.ops[i].role {
                OpRole::Vdst => ops.push(format!("v{vdst}")),
                OpRole::Src0 => ops.push("v6".to_string()),
                OpRole::Vsrc1 => ops.push("v7".to_string()),
                OpRole::Lit => ops.push("0x3f800000".to_string()),
                OpRole::Vcc => ops.push("vcc_lo".to_string()),
                _ => {}
            }
        }
        format!("{} {}", desc.mnemonic, ops.join(", "))
    }

    #[test]
    fn rdna35_assemble_disassemble_reassemble_roundtrip() {
        let src = r#"
            .arch gfx1150
            .lds 4096
            .kernarg 32

            ; Multi-workgroup bounds-checked FP32 vector_add (RDNA 3.5 / GFX11.5)
            s_load_b128        s[4:7], s[0:1], 0x0 glc
            s_load_b128        s[8:11], s[0:1], 0x10 glc
            s_waitcnt          lgkmcnt(0)
            v_mad_u32_u24      v1, ttmp9, 64, v0
            v_mov_b32          v2, s10
            v_cmp_lt_u32       vcc_lo, v1, v2
            s_and_saveexec_b32 s3, vcc_lo
            s_cbranch_execz    done
            v_lshlrev_b32      v2, 2, v1
            global_load_b32    v3, v2, s[4:5] glc
            global_load_b32    v4, v2, s[6:7] glc
            s_waitcnt          vmcnt(0)
            v_add_f32          v5, v3, v4
            ds_store_b32       v2, v5 offset:0x10
            s_waitcnt          lgkmcnt(0)
            s_barrier
            ds_load_b32        v5, v2 offset:0x10
            s_waitcnt          lgkmcnt(0)
            global_store_b32   v2, v5, s[8:9] glc
            s_waitcnt_vscnt    null, 0
        done:
            s_endpgm
        "#;

        let bc1 = assemble(src, None).unwrap();
        let (words1, vgprs1, lds1, kernarg1) = lower_to_words(&bc1).unwrap();
        assert_eq!(vgprs1, 6);
        assert_eq!(lds1, 4096);
        assert_eq!(kernarg1, 32);

        let dis = disassemble_bytecode(&bc1).unwrap();
        assert!(dis.contains("s_waitcnt lgkmcnt(0)"));
        assert!(dis.contains("s_waitcnt vmcnt(0)"));
        assert!(dis.contains("s_barrier"));
        assert!(dis.contains("s_waitcnt_vscnt null, 0x0"));

        let decoded = rdna35::disassemble(&words1).unwrap();
        let re_src: String = decoded
            .iter()
            .map(|d| d.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let bc2 = assemble(&re_src, Some(Arch::Rdna35Gfx1150)).unwrap();
        let (words2, _, _, _) = lower_to_words(&bc2).unwrap();
        assert_eq!(words1, words2, "RDNA 3.5 round-trip mismatch:\n{re_src}");
    }

    #[test]
    fn rdna35_golden_gfx115_encodings() {
        // Golden encodings verified against AMD RDNA 3.5 ISA XML and LLVM GFX11 MC encodings.
        let cases: &[(&str, &[u8])] = &[
            // SOPP: s_nop, s_endpgm, s_code_end, s_barrier, s_waitcnt
            ("s_nop 0x1234", &[0x34, 0x12, 0x80, 0xbf]),
            ("s_code_end", &[0x00, 0x00, 0x9f, 0xbf]),
            ("s_endpgm", &[0x00, 0x00, 0xb0, 0xbf]),
            ("s_barrier", &[0x00, 0x00, 0xbd, 0xbf]),
            // s_waitcnt: VM[15:10], LGKM[9:4], EXP[2:0]
            ("s_waitcnt vmcnt(0)", &[0xf7, 0x03, 0x89, 0xbf]),
            ("s_waitcnt lgkmcnt(0)", &[0x07, 0xfc, 0x89, 0xbf]),
            ("s_waitcnt expcnt(0)", &[0xf0, 0xff, 0x89, 0xbf]),
            ("s_waitcnt vmcnt(0) lgkmcnt(0)", &[0x07, 0x00, 0x89, 0xbf]),
            // SOPK: s_movk_i32, s_waitcnt_vscnt null, 0
            ("s_movk_i32 s0, 0x1234", &[0x34, 0x12, 0x00, 0xb0]),
            ("s_waitcnt_vscnt null, 0", &[0x00, 0x00, 0x7c, 0xbc]),
            // SMEM (GFX11.5): s_load_b64 s[10:11], s[2:3], 0x0
            // W0: (0x3D<<26) | (1<<18) | (10<<6) | (2>>1) = 0xF4040281
            // W1: (0x7C<<25) | 0 = 0xF8000000
            ("s_load_b64 s[10:11], s[2:3], 0x0", &[0x81, 0x02, 0x04, 0xf4, 0x00, 0x00, 0x00, 0xf8]),
            // s_load_b128 s[4:7], s[0:1], 0x10 glc
            // W0: (0x3D<<26) | (2<<18) | (1<<14) | (4<<6) | 0 = 0xF4084100
            // W1: (0x7C<<25) | 0x10 = 0xF8000010
            ("s_load_b128 s[4:7], s[0:1], 0x10 glc", &[0x00, 0x41, 0x08, 0xf4, 0x10, 0x00, 0x00, 0xf8]),
            // FLAT_GLOBAL (64-bit, GFX11.5):
            // global_load_b32 v1, v0, s[0:1] offset:-64
            // W0: (0x37<<26) | (0x14<<18) | (2<<16) | (-64 & 0x1fff = 0x1fc0) = 0xDC521FC0
            // W1: (1<<24) | (0<<16) | (0<<8) | 0 = 0x01000000
            ("global_load_b32 v1, v0, s[0:1] offset:-64", &[0xc0, 0x1f, 0x52, 0xdc, 0x00, 0x00, 0x00, 0x01]),
            // global_store_b32 v3, v1, s[2:3] offset:16 glc
            // W0: (0x37<<26) | (0x1a<<18) | (2<<16) | (1<<14) | 16 = 0xDC6A4010
            // W1: (0<<24) | (2<<16) | (1<<8) | 3 = 0x00020103
            ("global_store_b32 v3, v1, s[2:3] offset:16 glc", &[0x10, 0x40, 0x6a, 0xdc, 0x03, 0x01, 0x02, 0x00]),
            // VOP3P WMMA (RDNA 3.5 Wave32: 8 VGPRs for A, B, C, D)
            (
                "v_wmma_f32_16x16x16_f16 v[16:23], v[0:7], v[8:15], v[16:23]",
                &[0x10, 0x40, 0x40, 0xcc, 0x00, 0x11, 0x42, 0x1c],
            ),
            // VOPD dual-issue
            (
                "v_dual_add_f32 v255, -1, v4 :: v_dual_add_f32 v6, src_scc, v5",
                &[0xc1, 0x08, 0x08, 0xc9, 0xfd, 0x0a, 0x06, 0xff],
            ),
            // DPP16 & DPP8
            (
                "v_mov_b32_dpp v6, v0 quad_perm:[1,0,3,2]",
                &[0xfa, 0x02, 0x0c, 0x7e, 0x00, 0xb1, 0x00, 0xff],
            ),
            (
                "v_mov_b32_dpp v7, v0 dpp8:[7,6,5,4,3,2,1,0]",
                &[0xe9, 0x02, 0x0e, 0x7e, 0x00, 0x77, 0x39, 0x05],
            ),
            // DS
            ("ds_load_b32 v255, v255 offset:4", &[0x04, 0x00, 0xd8, 0xd8, 0xff, 0x00, 0x00, 0xff]),
            // MUBUF (64-bit)
            // buffer_load_b32 (op=0x14) v5, v0, s[8:11], s3 offen offset:16
            // W0: (0x38<<26) | (0x14<<18) | 16 = 0xE0500010
            // W1: (3<<24) | (1<<22) | ((8>>2)<<16) | (5<<8) | 0 = 0x03420500
            ("buffer_load_b32 v5, v0, s[8:11], s3 offen offset:16", &[0x10, 0x00, 0x50, 0xe0, 0x00, 0x05, 0x42, 0x03]),
            // MIMG NSA1 (96-bit)
            // image_load (op=0x00) v[2:5], [v10, v11], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
            // W0: (0x3C<<26) | (0xF<<8) | (1<<2) | 1 = 0xF0000F05
            // W1: ((8>>2)<<16) | (2<<8) | 10 = 0x0002020A
            // W2: 11 = 0x0000000B
            (
                "image_load v[2:5], [v10, v11], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
                &[0x05, 0x0f, 0x00, 0xf0, 0x0a, 0x02, 0x02, 0x00, 0x0b, 0x00, 0x00, 0x00],
            ),
            // LDSDIR (32-bit)
            // lds_param_load (op=0) v10, attr11.x wait_vdst:6
            // W0: (0xCE<<24) | (6<<16) | (11<<10) | (0<<8) | 10 = 0xCE062C0A
            ("lds_param_load v10, attr11.x wait_vdst:6", &[0x0a, 0x2c, 0x06, 0xce]),
        ];

        for &(src, expected) in cases {
            let bc = assemble(src, Some(Arch::Rdna35Gfx1150))
                .unwrap_or_else(|e| panic!("RDNA 3.5 assemble failed for `{src}`: {e}"));
            let (words, _, _, _) = lower_to_words(&bc).unwrap();
            let got: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(got, expected, "RDNA 3.5 golden mismatch for `{src}`");
        }
    }

    #[test]
    fn exhaustive_all_1534_rdna35_isa_rows_roundtrip() {
        let mut tested = 0usize;
        let mut distinct_mnemonics = HashSet::new();

        for desc in FULL_ISA_TABLE {
            distinct_mnemonics.insert(desc.mnemonic);

            let line = match desc.fmt {
                EncFmt::VopdX => {
                    let x = synth_vopd_half_35(desc, 2);
                    format!("{x} :: v_dual_mov_b32 v3, v4")
                }
                EncFmt::VopdY => {
                    let y = synth_vopd_half_35(desc, 3);
                    format!("v_dual_mov_b32 v2, v4 :: {y}")
                }
                EncFmt::Sopp => {
                    if (desc.flags & FLAG_BRANCH) != 0 {
                        format!("{} 4", desc.mnemonic)
                    } else if desc.mnemonic == "s_waitcnt" {
                        "s_waitcnt vmcnt(0) lgkmcnt(0)".to_string()
                    } else if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else {
                        format!("{} 0x1", desc.mnemonic)
                    }
                }
                EncFmt::Sopk => {
                    let mut ops = Vec::new();
                    let mut sreg = 4u8;
                    for i in 0..desc.n_ops as usize {
                        let sp = desc.ops[i];
                        match sp.role {
                            OpRole::Sdst => {
                                if desc.mnemonic.starts_with("s_waitcnt_") {
                                    ops.push("null".to_string());
                                } else {
                                    let n = reg_count(sp.bits);
                                    ops.push(format_scalar_range(sreg, n));
                                    sreg += n.max(2);
                                }
                            }
                            OpRole::Simm16 => {
                                if (desc.flags & FLAG_BRANCH) != 0 {
                                    ops.push("4".to_string());
                                } else {
                                    ops.push("0x1234".to_string());
                                }
                            }
                            OpRole::Lit => ops.push("0x12345678".to_string()),
                            _ => {}
                        }
                    }
                    if ops.is_empty() {
                        desc.mnemonic.to_string()
                    } else {
                        format!("{} {}", desc.mnemonic, ops.join(", "))
                    }
                }
                EncFmt::Smem => {
                    if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else if desc.mnemonic.starts_with("s_atc_probe") {
                        let bcnt = reg_count(desc.ops[1].bits);
                        format!("{} 0x1, {}, 0x10", desc.mnemonic, format_scalar_range(4, bcnt))
                    } else {
                        let dcnt = reg_count(desc.ops[0].bits);
                        let bcnt = reg_count(desc.ops[1].bits);
                        format!(
                            "{} {}, {}, 0x10 glc",
                            desc.mnemonic,
                            format_scalar_range(16, dcnt),
                            format_scalar_range(4, bcnt)
                        )
                    }
                }
                EncFmt::Vop1 => {
                    if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else {
                        let t16 = (desc.flags & FLAG_TRUE16) != 0;
                        let dst_sp = desc.ops[0];
                        let src_sp = desc.ops[1];
                        let dst = if dst_sp.kind == OpKind::Sgpr {
                            format_scalar_range(4, reg_count(dst_sp.bits))
                        } else if t16 && dst_sp.bits == 16 {
                            "v2.l".to_string()
                        } else {
                            format_vgpr_range(2, reg_count(dst_sp.bits))
                        };
                        let src = if t16 && src_sp.bits == 16 {
                            "v4.l".to_string()
                        } else {
                            format_vgpr_range(4, reg_count(src_sp.bits))
                        };
                        format!("{}_e32 {}, {}", desc.mnemonic, dst, src)
                    }
                }
                EncFmt::Vop2 => {
                    let t16 = (desc.flags & FLAG_TRUE16) != 0;
                    let mut ops = Vec::new();
                    let mut vreg = 2u8;
                    for i in 0..desc.n_ops as usize {
                        let sp = desc.ops[i];
                        match sp.role {
                            OpRole::Vdst | OpRole::Src0 | OpRole::Vsrc1 => {
                                if t16 && sp.bits == 16 {
                                    ops.push(format!("v{vreg}.l"));
                                    vreg += 1;
                                } else {
                                    let n = reg_count(sp.bits);
                                    ops.push(format_vgpr_range(vreg, n));
                                    vreg += n;
                                }
                            }
                            OpRole::Lit => ops.push("0x3f800000".to_string()),
                            OpRole::Vcc => ops.push("vcc_lo".to_string()),
                            _ => {}
                        }
                    }
                    format!("{}_e32 {}", desc.mnemonic, ops.join(", "))
                }
                EncFmt::Vopc => {
                    let t16 = (desc.flags & FLAG_TRUE16) != 0;
                    let s0 = if t16 && desc.ops[1].bits == 16 {
                        "v2.l".to_string()
                    } else {
                        format_vgpr_range(2, reg_count(desc.ops[1].bits))
                    };
                    let s1 = if t16 && desc.ops[2].bits == 16 {
                        "v4.l".to_string()
                    } else {
                        format_vgpr_range(4, reg_count(desc.ops[2].bits))
                    };
                    if desc.ops[0].kind == OpKind::Exec {
                        format!("{}_e32 {}, {}", desc.mnemonic, s0, s1)
                    } else {
                        format!("{}_e32 vcc_lo, {}, {}", desc.mnemonic, s0, s1)
                    }
                }
                EncFmt::Vop3 | EncFmt::Vop3Sdst => {
                    let has_e32 = lookup_full_by_mnemonic(desc.mnemonic)
                        .iter()
                        .any(|d| matches!(d.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc));
                    let mn = if has_e32 {
                        format!("{}_e64", desc.mnemonic)
                    } else {
                        desc.mnemonic.to_string()
                    };
                    if desc.n_ops == 0 {
                        mn
                    } else {
                        let mut ops = Vec::new();
                        let mut vreg = 2u8;
                        let mut sreg = 4u8;
                        for i in 0..desc.n_ops as usize {
                            let sp = desc.ops[i];
                            if sp.kind == OpKind::Exec {
                                continue;
                            }
                            if sp.kind == OpKind::Sgpr || sp.kind == OpKind::Ssrc {
                                let n = if (desc.flags & FLAG_WAVE_MASK_DST) != 0
                                    && (sp.role == OpRole::Sdst
                                        || sp.role == OpRole::Vdst
                                        || sp.role == OpRole::Src2)
                                {
                                    1
                                } else {
                                    reg_count(sp.bits)
                                };
                                ops.push(format_scalar_range(sreg, n));
                                sreg += n.max(2);
                            } else {
                                let n = reg_count(sp.bits);
                                ops.push(format_vgpr_range(vreg, n));
                                vreg += n;
                            }
                        }
                        format!("{mn} {}", ops.join(", "))
                    }
                }
                EncFmt::Vop3p => {
                    let mut ops = Vec::new();
                    let mut vreg = 0u8;
                    for i in 0..desc.n_ops as usize {
                        let sp = desc.ops[i];
                        let n = reg_count(sp.bits);
                        ops.push(format_vgpr_range(vreg, n));
                        vreg += n;
                    }
                    format!("{} {}", desc.mnemonic, ops.join(", "))
                }
                EncFmt::Vinterp => format!("{} v2, v3, v4, v5 wait_exp:1", desc.mnemonic),
                EncFmt::Ldsdir => {
                    if desc.n_ops >= 2 {
                        format!("{} v2, attr3.y wait_vdst:4", desc.mnemonic)
                    } else {
                        format!("{} v2 wait_vdst:4", desc.mnemonic)
                    }
                }
                EncFmt::Ds => {
                    if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else {
                        let mut ops = Vec::new();
                        let mut vreg = 2u8;
                        for i in 0..desc.n_ops as usize {
                            let sp = desc.ops[i];
                            let n = reg_count(sp.bits);
                            ops.push(format_vgpr_range(vreg, n));
                            vreg += n;
                        }
                        if desc.mnemonic.contains("2addr") {
                            format!("{} {} offset0:4 offset1:8", desc.mnemonic, ops.join(", "))
                        } else {
                            format!("{} {} offset:0x10", desc.mnemonic, ops.join(", "))
                        }
                    }
                }
                EncFmt::Flat | EncFmt::FlatGlobal | EncFmt::FlatScratch => {
                    if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else {
                        let is_atomic = (desc.flags & FLAG_IS_ATOMIC) != 0;
                        let mut ops = Vec::new();
                        let mut vreg = 2u8;
                        for i in 0..desc.n_ops as usize {
                            let sp = desc.ops[i];
                            match sp.role {
                                OpRole::Vdst | OpRole::Vdata => {
                                    let n = reg_count(sp.bits);
                                    ops.push(format_vgpr_range(vreg, n));
                                    vreg += n;
                                }
                                OpRole::Vaddr => {
                                    let n = if desc.fmt == EncFmt::Flat { 2 } else { 1 };
                                    ops.push(format_vgpr_range(vreg, n));
                                    vreg += n;
                                }
                                OpRole::Saddr => {
                                    if desc.fmt == EncFmt::FlatScratch {
                                        ops.push("s4".to_string());
                                    } else {
                                        ops.push("s[4:5]".to_string());
                                    }
                                }
                                _ => {}
                            }
                        }
                        let mut s = format!("{} {} offset:16", desc.mnemonic, ops.join(", "));
                        if is_atomic {
                            s.push_str(" glc");
                        }
                        if desc.fmt == EncFmt::FlatScratch {
                            s.push_str(" sve");
                        }
                        s
                    }
                }
                EncFmt::Mubuf => {
                    if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else {
                        let n = reg_count(desc.ops[0].bits);
                        format!(
                            "{} {}, v10, s[8:11], s3 offen offset:16",
                            desc.mnemonic,
                            format_vgpr_range(2, n)
                        )
                    }
                }
                EncFmt::Mtbuf => {
                    let n = reg_count(desc.ops[0].bits);
                    format!(
                        "{} {}, v10, s[8:11], s3 format:22 offen offset:16",
                        desc.mnemonic,
                        format_vgpr_range(2, n)
                    )
                }
                EncFmt::Mimg => {
                    let is_atomic = (desc.flags & FLAG_IS_ATOMIC) != 0;
                    let n = if desc.mnemonic.starts_with("image_gather4") {
                        4
                    } else {
                        reg_count(desc.ops[0].bits)
                    };
                    let dmask = if desc.mnemonic.starts_with("image_gather4") || is_atomic {
                        "0x1"
                    } else {
                        match n {
                            1 => "0x1",
                            2 => "0x3",
                            3 => "0x7",
                            _ => "0xf",
                        }
                    };
                    if desc.n_ops >= 4 {
                        format!(
                            "{} {}, [v10, v11], s[8:15], s[16:19] dmask:{dmask} dim:SQ_RSRC_IMG_2D",
                            desc.mnemonic,
                            format_vgpr_range(2, n)
                        )
                    } else {
                        format!(
                            "{} {}, [v10, v11], s[8:15] dmask:{dmask} dim:SQ_RSRC_IMG_2D",
                            desc.mnemonic,
                            format_vgpr_range(2, n)
                        )
                    }
                }
                EncFmt::Exp => "exp mrt0, v2, v3, off, v5 done".to_string(),
                EncFmt::Sop1 | EncFmt::Sop2 | EncFmt::Sopc => {
                    let mut ops = Vec::new();
                    let mut sreg = 4u8;
                    for i in 0..desc.n_ops as usize {
                        let sp = desc.ops[i];
                        if sp.role == OpRole::Lit {
                            ops.push("0x3f800000".to_string());
                        } else if sp.kind == OpKind::Imm {
                            ops.push("0x1".to_string());
                        } else {
                            let n = reg_count(sp.bits);
                            ops.push(format_scalar_range(sreg, n));
                            sreg += n.max(2);
                        }
                    }
                    format!("{} {}", desc.mnemonic, ops.join(", "))
                }
            };

            let bc1 = assemble(&line, Some(Arch::Rdna35Gfx1150)).unwrap_or_else(|e| {
                panic!(
                    "RDNA 3.5 assemble failed for {} ({:?}, op={}): `{line}` -> {e}",
                    desc.mnemonic, desc.fmt, desc.opcode
                )
            });
            let (words1, _, _, _) = lower_to_words(&bc1).unwrap();
            let decoded = rdna35::disassemble(&words1).unwrap_or_else(|e| {
                panic!(
                    "RDNA 3.5 disassemble failed for {} (`{line}`): {e}",
                    desc.mnemonic
                )
            });
            assert_eq!(
                decoded.len(),
                1,
                "expected 1 decoded inst for {} (`{line}`), got {:?}",
                desc.mnemonic,
                decoded
            );
            assert!(
                !decoded[0].text.starts_with(".long"),
                "RDNA 3.5 disassembler fell back to .long for {} ({:?}, op={}): `{}`",
                desc.mnemonic,
                desc.fmt,
                desc.opcode,
                decoded[0].text
            );
            let bc2 = assemble(&decoded[0].text, Some(Arch::Rdna35Gfx1150)).unwrap_or_else(|e| {
                panic!(
                    "RDNA 3.5 re-assemble failed for {} (`{line}` -> `{}`): {e}",
                    desc.mnemonic, decoded[0].text
                )
            });
            let (words2, _, _, _) = lower_to_words(&bc2).unwrap();
            assert_eq!(
                words1, words2,
                "RDNA 3.5 round-trip word mismatch for {} ({:?}, op={}):\n  orig:   `{line}`\n  disasm: `{}`",
                desc.mnemonic, desc.fmt, desc.opcode, decoded[0].text
            );
            tested += 1;
        }

        assert_eq!(tested, FULL_ISA_TABLE.len());
        assert_eq!(tested, 1534);
        assert_eq!(distinct_mnemonics.len(), 1208);
    }
}
