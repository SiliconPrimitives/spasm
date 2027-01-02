//! Complete GCN 5 / Vega (GFX9 / `gfx90c`) table-driven text assembler pass (called from `crate::asm`).

use crate::asm::{
    parse_attr, parse_export_tgt, parse_i64, parse_vgpr, parse_vgpr_range, reg_count,
    split_mnemonic_and_rest, split_operands_and_modifiers,
};
use crate::gcn5::encode_full::{
    self, encode_waitcnt, DppExt, EncodedInst, Vop3Mods, Vop3pMods, FLAT_SEG_FLAT, FLAT_SEG_GLOBAL,
    FLAT_SEG_SCRATCH, GFX9_FLAT_SADDR_OFF, GFX9_SGPR_EXEC_HI, GFX9_SGPR_EXEC_LO, GFX9_SGPR_M0,
    GFX9_SGPR_VCC_HI, GFX9_SGPR_VCC_LO,
};
use crate::gcn5::isa_gen::{
    lookup_full_by_mnemonic, EncFmt, FullInstDesc, OpKind, OpRole, FLAG_BRANCH, FLAG_IS_ATOMIC,
    FLAG_VOP3P_HI_DEFAULT,
};
use crate::rdna4::operand::{Src, SRC_EXECZ, SRC_SCC, SRC_VCCZ};
use crate::Builder;
use std::collections::HashMap;

fn track_sgpr(max_s: &mut u16, base: u8, cnt: u8) {
    if base <= 101 {
        let end = (base as u16) + (cnt.max(1) as u16);
        *max_s = (*max_s).max(end.min(102));
    }
}

fn track_src_regs(max_v: &mut u16, max_s: &mut u16, src: Src, cnt: u8) {
    match src {
        Src::Vgpr(v) => *max_v = (*max_v).max((v as u16) + (cnt.max(1) as u16)),
        Src::Scalar(s) => track_sgpr(max_s, s, cnt),
        _ => {}
    }
}

/// AMD GCN 5 (GFX9) VALU instructions share a single scalar constant bus:
/// at most one unique SGPR/special scalar or 32-bit literal may be read per instruction
/// (including implicit `vcc` reads on VOP2 carry/cndmask ops and mandatory literals).
fn check_gcn5_const_bus(
    mnem: &str,
    srcs: &[Src],
    has_implicit_vcc_read: bool,
    has_mand_lit: bool,
) -> Result<(), String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BusUser {
        Scalar(u8),
        Literal(u32),
    }
    let mut user: Option<BusUser> = if has_implicit_vcc_read {
        Some(BusUser::Scalar(GFX9_SGPR_VCC_LO))
    } else {
        None
    };
    let mut claim = |u: BusUser| -> Result<(), String> {
        if let Some(prev) = user {
            if prev != u {
                return Err(format!(
                    "GFX9 constant bus violation in '{mnem}': VALU can read at most 1 unique SGPR/special/literal"
                ));
            }
        } else {
            user = Some(u);
        }
        Ok(())
    };
    for &s in srcs {
        match s {
            Src::Scalar(r) => claim(BusUser::Scalar(r))?,
            Src::Literal(v) => claim(BusUser::Literal(v))?,
            _ => {}
        }
    }
    if has_mand_lit && matches!(user, Some(BusUser::Scalar(_))) {
        return Err(format!(
            "GFX9 constant bus violation in '{mnem}': cannot combine SGPR with 32-bit literal"
        ));
    }
    Ok(())
}

/// Parse a GFX9 scalar destination or register range (with GFX9 `m0 = 0x7C`, `s0..s101`).
fn parse_gfx9_scalar_range(tok: &str) -> Result<(u8, u8), String> {
    let t = tok.trim().to_ascii_lowercase();
    match t.as_str() {
        "vcc" => return Ok((GFX9_SGPR_VCC_LO, 2)),
        "vcc_lo" => return Ok((GFX9_SGPR_VCC_LO, 1)),
        "vcc_hi" => return Ok((GFX9_SGPR_VCC_HI, 1)),
        "exec" => return Ok((GFX9_SGPR_EXEC_LO, 2)),
        "exec_lo" => return Ok((GFX9_SGPR_EXEC_LO, 1)),
        "exec_hi" => return Ok((GFX9_SGPR_EXEC_HI, 1)),
        "m0" => return Ok((GFX9_SGPR_M0, 1)),
        "flat_scratch" => return Ok((0x66, 2)),
        "flat_scratch_lo" => return Ok((0x66, 1)),
        "flat_scratch_hi" => return Ok((0x67, 1)),
        _ => {}
    }
    if let Some(rest) = t.strip_prefix("s[") {
        let inner = rest
            .strip_suffix(']')
            .ok_or_else(|| format!("unclosed scalar range '{tok}'"))?;
        let (a, b) = inner
            .split_once(':')
            .ok_or_else(|| format!("invalid scalar range '{tok}'"))?;
        let lo: u8 = a.trim().parse().map_err(|_| format!("bad SGPR '{tok}'"))?;
        let hi: u8 = b.trim().parse().map_err(|_| format!("bad SGPR '{tok}'"))?;
        if hi < lo || hi > 101 {
            return Err(format!("GFX9 SGPR range out of bounds (0..=101): '{tok}'"));
        }
        return Ok((lo, hi - lo + 1));
    }
    if let Some(rest) = t.strip_prefix('s') {
        if let Ok(n) = rest.parse::<u8>() {
            if n <= 101 {
                return Ok((n, 1));
            }
            return Err(format!("GFX9 SGPR s{n} exceeds s101"));
        }
    }
    if let Some(rest) = t.strip_prefix("ttmp") {
        if let Ok(n) = rest.parse::<u8>() {
            if n <= 15 {
                return Ok((0x6C + n, 1));
            }
        }
    }
    Err(format!("invalid GFX9 scalar register '{tok}'"))
}

fn parse_gfx9_src(tok: &str) -> Result<(Src, u8), String> {
    let t = tok.trim();
    let low = t.to_ascii_lowercase();
    match low.as_str() {
        "vcc" => return Ok((Src::Scalar(GFX9_SGPR_VCC_LO), 2)),
        "vcc_lo" => return Ok((Src::Scalar(GFX9_SGPR_VCC_LO), 1)),
        "vcc_hi" => return Ok((Src::Scalar(GFX9_SGPR_VCC_HI), 1)),
        "exec" => return Ok((Src::Scalar(GFX9_SGPR_EXEC_LO), 2)),
        "exec_lo" => return Ok((Src::Scalar(GFX9_SGPR_EXEC_LO), 1)),
        "exec_hi" => return Ok((Src::Scalar(GFX9_SGPR_EXEC_HI), 1)),
        "m0" => return Ok((Src::Scalar(GFX9_SGPR_M0), 1)),
        "vccz" => return Ok((Src::Scalar(SRC_VCCZ), 1)),
        "execz" => return Ok((Src::Scalar(SRC_EXECZ), 1)),
        "scc" => return Ok((Src::Scalar(SRC_SCC), 1)),
        _ => {}
    }
    if low.starts_with("v[") || (low.starts_with('v') && low[1..].chars().all(|c| c.is_ascii_digit())) {
        let (v, c) = parse_vgpr_range(t)?;
        return Ok((Src::Vgpr(v), c));
    }
    if low.starts_with("s[") || (low.starts_with('s') && low[1..].chars().all(|c| c.is_ascii_digit())) || low.starts_with("ttmp") || low.starts_with("flat_scratch") {
        let (s, c) = parse_gfx9_scalar_range(t)?;
        return Ok((Src::Scalar(s), c));
    }
    // Float literal
    if t.contains('.') && !low.starts_with("0x") {
        if let Ok(fv) = t.parse::<f32>() {
            return Ok((Src::Literal(fv.to_bits()), 1));
        }
    }
    if let Ok(iv) = parse_i64(t) {
        if (-16..=64).contains(&iv) {
            return Ok((Src::InlineInt(iv as i8), 1));
        }
        return Ok((Src::Literal(iv as i32 as u32), 1));
    }
    Err(format!("invalid GFX9 operand '{tok}'"))
}

fn strip_vop3_src_mods(tok: &str) -> (&str, bool, bool) {
    let mut s = tok.trim();
    let mut neg = false;
    let mut abs = false;
    if let Some(rest) = s.strip_prefix('-') {
        let rest_t = rest.trim_start();
        if rest_t.starts_with('|')
            || rest_t.starts_with("abs(")
            || rest_t.starts_with('v')
            || rest_t.starts_with('s')
            || rest_t.starts_with("exec")
            || rest_t.starts_with("vcc")
            || rest_t.starts_with("m0")
        {
            neg = true;
            s = rest_t;
        }
    }
    if s.starts_with('|') && s.ends_with('|') && s.len() >= 2 {
        abs = true;
        s = &s[1..s.len() - 1];
    } else if let Some(inner) = s.strip_prefix("abs(").and_then(|r| r.strip_suffix(')')) {
        abs = true;
        s = inner;
    }
    (s.trim(), abs, neg)
}

fn parse_bit_list(val: &str) -> Result<u8, String> {
    let inner = val
        .trim()
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| format!("expected [...] bit list, got '{val}'"))?;
    let mut mask = 0u8;
    for (idx, part) in inner.split(',').enumerate() {
        let b: u8 = part.trim().parse().map_err(|_| format!("bad bit in '{val}'"))?;
        if b > 1 || idx >= 4 {
            return Err(format!("invalid bit list '{val}'"));
        }
        mask |= b << idx;
    }
    Ok(mask)
}

fn parse_dpp_mods(mods: &[(&str, &str)], vsrc0: u8) -> Result<DppExt, String> {
    let mut ctrl: Option<u16> = None;
    let mut row_mask: u8 = 0xF;
    let mut bank_mask: u8 = 0xF;
    let mut bound_ctrl = false;
    let mut fi = false;
    for &(k, v) in mods {
        let low = k.to_ascii_lowercase();
        match low.as_str() {
            "quad_perm" => {
                let inner = v
                    .strip_prefix('[')
                    .and_then(|r| r.strip_suffix(']'))
                    .ok_or_else(|| format!("bad quad_perm '{v}'"))?;
                let ps: Vec<u16> = inner
                    .split(',')
                    .map(|x| x.trim().parse::<u16>().map_err(|_| format!("bad quad_perm '{v}'")))
                    .collect::<Result<_, _>>()?;
                if ps.len() != 4 || ps.iter().any(|&p| p > 3) {
                    return Err(format!("quad_perm needs 4 values 0..3: '{v}'"));
                }
                ctrl = Some(ps[0] | (ps[1] << 2) | (ps[2] << 4) | (ps[3] << 6));
            }
            "row_shl" => ctrl = Some(0x100 + parse_i64(v)? as u16),
            "row_shr" => ctrl = Some(0x110 + parse_i64(v)? as u16),
            "row_ror" => ctrl = Some(0x120 + parse_i64(v)? as u16),
            "wave_shl" => ctrl = Some(0x130),
            "wave_rol" => ctrl = Some(0x134),
            "wave_shr" => ctrl = Some(0x138),
            "wave_ror" => ctrl = Some(0x13C),
            "row_mirror" => ctrl = Some(0x140),
            "row_half_mirror" => ctrl = Some(0x141),
            "row_bcast" => {
                ctrl = match parse_i64(v)? {
                    15 => Some(0x142),
                    31 => Some(0x143),
                    other => return Err(format!("invalid row_bcast:{other}")),
                };
            }
            "row_mask" => row_mask = (parse_i64(v)? as u8) & 0xF,
            "bank_mask" => bank_mask = (parse_i64(v)? as u8) & 0xF,
            "bound_ctrl" => bound_ctrl = parse_i64(v)? != 0,
            "fi" => fi = parse_i64(v)? != 0,
            _ => {}
        }
    }
    let Some(c) = ctrl else {
        return Ok(DppExt::None);
    };
    Ok(DppExt::Dpp16 {
        vsrc0,
        dpp_ctrl: c,
        row_mask,
        bank_mask,
        bound_ctrl,
        fi,
        src0_neg: false,
        src0_abs: false,
        src1_neg: false,
        src1_abs: false,
    })
}

fn parse_waitcnt_operand(rest: &str) -> Result<u16, String> {
    let t = rest.trim();
    if let Ok(raw) = parse_i64(t) {
        return Ok(raw as u16);
    }
    let mut vm: Option<u8> = None;
    let mut lgkm: Option<u8> = None;
    let mut exp: Option<u8> = None;
    for part in t.split(|c: char| c.is_ascii_whitespace() || c == '&' || c == ',') {
        let p = part.trim().to_ascii_lowercase();
        if p.is_empty() {
            continue;
        }
        if let Some(inner) = p.strip_prefix("vmcnt(").and_then(|r| r.strip_suffix(')')) {
            vm = Some(parse_i64(inner)? as u8);
        } else if let Some(inner) = p.strip_prefix("lgkmcnt(").and_then(|r| r.strip_suffix(')')) {
            lgkm = Some(parse_i64(inner)? as u8);
        } else if let Some(inner) = p.strip_prefix("expcnt(").and_then(|r| r.strip_suffix(')')) {
            exp = Some(parse_i64(inner)? as u8);
        } else {
            return Err(format!("invalid GFX9 s_waitcnt clause '{part}'"));
        }
    }
    Ok(encode_waitcnt(vm, lgkm, exp))
}

fn lookup_gcn5_mnemonic(raw_mnem: &str) -> (&'static [FullInstDesc], bool, bool, bool) {
    let m = raw_mnem.to_ascii_lowercase();
    let (base, force_e32, force_e64, force_dpp) = if let Some(b) = m.strip_suffix("_e32") {
        (b, true, false, false)
    } else if let Some(b) = m.strip_suffix("_e64") {
        (b, false, true, false)
    } else if let Some(b) = m.strip_suffix("_dpp") {
        (b, false, false, true)
    } else {
        (m.as_str(), false, false, false)
    };
    let descs = lookup_full_by_mnemonic(base);
    (descs, force_e32, force_e64, force_dpp)
}

pub(crate) fn assemble_gcn5_line(
    line: &str,
    builder: &mut Builder,
    labels: &HashMap<&str, u32>,
) -> Result<(), String> {
    let (mnem, rest) = split_mnemonic_and_rest(line);
    let mnem_low = mnem.to_ascii_lowercase();

    // Special handling for `s_waitcnt`
    if mnem_low == "s_waitcnt" {
        let imm = parse_waitcnt_operand(rest)?;
        let enc = encode_full::enc_sopp(0x0C, imm);
        builder
            .emit_gcn5_raw(enc.as_slice(), 0, 0)
            .map_err(|e| e.to_string())?;
        return Ok(());
    }

    let (descs, force_e32, force_e64, force_dpp) = lookup_gcn5_mnemonic(&mnem_low);
    if descs.is_empty() {
        return Err(format!("unknown GCN5 (GFX9) instruction '{mnem}'"));
    }

    let (ops_raw, mods_raw) = split_operands_and_modifiers(rest);

    // Filter candidate encodings by explicit _e32 / _e64 / _dpp suffix
    let has_vop3_mods = mods_raw.iter().any(|&(k, _)| {
        let l = k.to_ascii_lowercase();
        matches!(l.as_str(), "clamp" | "op_sel" | "mul" | "div")
    }) || ops_raw.iter().any(|o| {
        let (_, abs, neg) = strip_vop3_src_mods(o);
        abs || neg
    });

    let mut last_err = String::new();
    for desc in descs {
        if force_e32 && !matches!(desc.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc) {
            continue;
        }
        if force_e64 && !matches!(desc.fmt, EncFmt::Vop3 | EncFmt::Vop3Sdst | EncFmt::Vop3p) {
            continue;
        }
        if force_dpp && !matches!(desc.fmt, EncFmt::Vop1 | EncFmt::Vop2) {
            continue;
        }
        if has_vop3_mods && matches!(desc.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc) {
            continue;
        }

        match try_encode_gcn5(desc, &ops_raw, &mods_raw, labels) {
            Ok(EmitResult::Inst(enc, max_v, max_s)) => {
                builder
                    .emit_gcn5_raw(enc.as_slice(), max_v, max_s)
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
            Ok(EmitResult::Branch { is_sopk, op, sdst, label }) => {
                builder
                    .emit_gcn5_branch_raw(is_sopk, op, sdst, label)
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
            Err(e) => last_err = e,
        }
    }

    Err(format!("failed to assemble GCN5 '{line}': {last_err}"))
}

enum EmitResult {
    Inst(EncodedInst, u16, u16),
    Branch {
        is_sopk: bool,
        op: u8,
        sdst: u8,
        label: u32,
    },
}

fn try_encode_gcn5(
    desc: &FullInstDesc,
    ops: &[&str],
    mods: &[(&str, &str)],
    labels: &HashMap<&str, u32>,
) -> Result<EmitResult, String> {
    let mut max_v: u16 = 0;
    let mut max_s: u16 = 0;

    match desc.fmt {
        EncFmt::Sopp => {
            if (desc.flags & FLAG_BRANCH) != 0 {
                if ops.len() != 1 {
                    return Err("SOPP branch expects 1 label operand".to_string());
                }
                if let Some(&lid) = labels.get(ops[0]) {
                    return Ok(EmitResult::Branch {
                        is_sopk: false,
                        op: desc.opcode as u8,
                        sdst: 0,
                        label: lid,
                    });
                }
                let imm = parse_i64(ops[0])? as i16 as u16;
                return Ok(EmitResult::Inst(encode_full::enc_sopp(desc.opcode, imm), 0, 0));
            }
            let imm = if ops.is_empty() {
                0u16
            } else {
                parse_i64(ops[0])? as u16
            };
            Ok(EmitResult::Inst(encode_full::enc_sopp(desc.opcode, imm), 0, 0))
        }

        EncFmt::Sop1 => {
            if ops.len() != desc.n_ops as usize {
                return Err(format!("SOP1 expects {} operands", desc.n_ops));
            }
            let mut sdst = 0u8;
            let mut ssrc0 = Src::InlineInt(0);
            for (i, &tok) in ops.iter().enumerate() {
                let sp = desc.ops[i];
                let cnt = reg_count(sp.bits);
                match sp.role {
                    OpRole::Sdst => {
                        let (r, _) = parse_gfx9_scalar_range(tok)?;
                        sdst = r;
                        track_sgpr(&mut max_s, r, cnt);
                    }
                    OpRole::Ssrc0 => {
                        let (s, _) = parse_gfx9_src(tok)?;
                        ssrc0 = s;
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    _ => {}
                }
            }
            let enc = encode_full::enc_sop1(desc.opcode, sdst, ssrc0).map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Sop2 => {
            if ops.len() != desc.n_ops as usize {
                return Err(format!("SOP2 expects {} operands", desc.n_ops));
            }
            let mut sdst = 0u8;
            let mut ssrc0 = Src::InlineInt(0);
            let mut ssrc1 = Src::InlineInt(0);
            for (i, &tok) in ops.iter().enumerate() {
                let sp = desc.ops[i];
                let cnt = reg_count(sp.bits);
                match sp.role {
                    OpRole::Sdst => {
                        let (r, _) = parse_gfx9_scalar_range(tok)?;
                        sdst = r;
                        track_sgpr(&mut max_s, r, cnt);
                    }
                    OpRole::Ssrc0 => {
                        let (s, _) = parse_gfx9_src(tok)?;
                        ssrc0 = s;
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    OpRole::Ssrc1 => {
                        let (s, _) = parse_gfx9_src(tok)?;
                        ssrc1 = s;
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    _ => {}
                }
            }
            let enc = encode_full::enc_sop2(desc.opcode, sdst, ssrc0, ssrc1, None)
                .map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Sopc => {
            if ops.len() != 2 {
                return Err("SOPC expects 2 operands".to_string());
            }
            let (s0, _) = parse_gfx9_src(ops[0])?;
            let (s1, _) = parse_gfx9_src(ops[1])?;
            track_src_regs(&mut max_v, &mut max_s, s0, reg_count(desc.ops[0].bits));
            track_src_regs(&mut max_v, &mut max_s, s1, reg_count(desc.ops[1].bits));
            let enc = encode_full::enc_sopc(desc.opcode, s0, s1).map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Sopk => {
            if ops.len() < 2 {
                return Err("SOPK expects >= 2 operands".to_string());
            }
            let (sdst, _) = parse_gfx9_scalar_range(ops[0])?;
            track_sgpr(&mut max_s, sdst, reg_count(desc.ops[0].bits));
            if (desc.flags & FLAG_BRANCH) != 0 {
                if let Some(&lid) = labels.get(ops[1]) {
                    return Ok(EmitResult::Branch {
                        is_sopk: true,
                        op: desc.opcode as u8,
                        sdst,
                        label: lid,
                    });
                }
            }
            let imm = parse_i64(ops[1])? as u16;
            let lit = if ops.len() >= 3 {
                Some(parse_i64(ops[2])? as u32)
            } else {
                None
            };
            Ok(EmitResult::Inst(
                encode_full::enc_sopk(desc.opcode, sdst, imm, lit),
                max_v,
                max_s,
            ))
        }

        EncFmt::Smem => {
            if desc.n_ops == 0 {
                let enc = encode_full::enc_smem(desc.opcode, 0, 0, None, 0, false, false)
                    .map_err(|e| e.to_string())?;
                return Ok(EmitResult::Inst(enc, 0, 0));
            }
            if ops.len() < 3 {
                return Err("SMEM expects 3 operands (sdata, sbase, offset)".to_string());
            }
            let (sdata, _) = parse_gfx9_scalar_range(ops[0])?;
            let (sbase, _) = parse_gfx9_scalar_range(ops[1])?;
            track_sgpr(&mut max_s, sdata, reg_count(desc.ops[0].bits));
            track_sgpr(&mut max_s, sbase, reg_count(desc.ops[1].bits));

            let mut offset: u32 = 0;
            let mut soffset: Option<u8> = None;
            if let Ok(iv) = parse_i64(ops[2]) {
                if iv < 0 {
                    return Err(format!("GFX9 SMEM offset must be non-negative: {iv}"));
                }
                offset = iv as u32;
            } else {
                let (sr, _) = parse_gfx9_scalar_range(ops[2])?;
                track_sgpr(&mut max_s, sr, 1);
                soffset = Some(sr);
            }
            let mut glc = false;
            let mut nv = false;
            for &(k, v) in mods {
                match k.to_ascii_lowercase().as_str() {
                    "glc" => glc = true,
                    "nv" => nv = true,
                    "offset" => offset = parse_i64(v)? as u32,
                    _ => {}
                }
            }
            let enc = encode_full::enc_smem(desc.opcode, sdata, sbase, soffset, offset, glc, nv)
                .map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Vop1 => {
            if ops.len() != desc.n_ops as usize {
                return Err(format!("VOP1 expects {} operands", desc.n_ops));
            }
            if desc.n_ops == 0 {
                let enc = encode_full::enc_vop1(desc.opcode, 0, Src::InlineInt(0), DppExt::None)
                    .map_err(|e| e.to_string())?;
                return Ok(EmitResult::Inst(enc, 0, 0));
            }
            let vdst = if desc.ops[0].kind == OpKind::Sgpr {
                let (r, rc) = parse_gfx9_scalar_range(ops[0])?;
                track_sgpr(&mut max_s, r, reg_count(desc.ops[0].bits).max(rc));
                r
            } else {
                let (v, _) = parse_vgpr_range(ops[0])?;
                max_v = max_v.max(v as u16 + reg_count(desc.ops[0].bits) as u16);
                v
            };
            let (src0, _) = parse_gfx9_src(ops[1])?;
            track_src_regs(&mut max_v, &mut max_s, src0, reg_count(desc.ops[1].bits));
            let dpp = if let Src::Vgpr(v0) = src0 {
                parse_dpp_mods(mods, v0)?
            } else {
                DppExt::None
            };
            let enc = encode_full::enc_vop1(desc.opcode, vdst, src0, dpp).map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Vop2 => {
            // Allow implicit trailing vcc/carry operand omission when matching VOP2
            let mut vdst = 0u8;
            let mut src0 = Src::InlineInt(0);
            let mut vsrc1 = 0u8;
            let mut mand_lit: Option<u32> = None;
            let mut oi = 0usize;
            for si in 0..(desc.n_ops as usize) {
                let sp = desc.ops[si];
                let cnt = reg_count(sp.bits);
                match sp.role {
                    OpRole::Vdst => {
                        let tok = *ops.get(oi).ok_or("missing VOP2 vdst")?;
                        let (v, _) = parse_vgpr_range(tok)?;
                        vdst = v;
                        max_v = max_v.max(v as u16 + cnt as u16);
                        oi += 1;
                    }
                    OpRole::Vcc => {
                        if let Some(&tok) = ops.get(oi) {
                            let l = tok.to_ascii_lowercase();
                            if l == "vcc" || l == "vcc_lo" {
                                oi += 1;
                            } else {
                                return Err(format!("VOP2 expects vcc, got '{tok}'"));
                            }
                        }
                    }
                    OpRole::Src0 => {
                        let tok = *ops.get(oi).ok_or("missing VOP2 src0")?;
                        let (s, _) = parse_gfx9_src(tok)?;
                        src0 = s;
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                        oi += 1;
                    }
                    OpRole::Vsrc1 => {
                        let tok = *ops.get(oi).ok_or("missing VOP2 vsrc1")?;
                        let (v, _) = parse_vgpr_range(tok)?;
                        vsrc1 = v;
                        max_v = max_v.max(v as u16 + cnt as u16);
                        oi += 1;
                    }
                    OpRole::Lit => {
                        let tok = *ops.get(oi).ok_or("missing VOP2 literal")?;
                        let (s, _) = parse_gfx9_src(tok)?;
                        let v = match s {
                            Src::Literal(u) => u,
                            Src::InlineInt(n) => n as i32 as u32,
                            _ => return Err(format!("expected literal in VOP2, got '{tok}'")),
                        };
                        mand_lit = Some(v);
                        oi += 1;
                    }
                    _ => {}
                }
            }
            if oi != ops.len() {
                return Err(format!("VOP2 trailing operands (consumed {oi}/{})", ops.len()));
            }
            let has_vcc_read = (0..(desc.n_ops as usize))
                .any(|si| desc.ops[si].role == OpRole::Vcc && !desc.ops[si].is_out);
            check_gcn5_const_bus(desc.mnemonic, &[src0], has_vcc_read, mand_lit.is_some())?;
            let dpp = if let Src::Vgpr(v0) = src0 {
                parse_dpp_mods(mods, v0)?
            } else {
                DppExt::None
            };
            let enc = encode_full::enc_vop2(desc.opcode, vdst, src0, vsrc1, mand_lit, dpp)
                .map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Vopc => {
            if ops.len() != 3 {
                return Err("VOPC expects 3 operands (vcc, src0, vsrc1)".to_string());
            }
            let dst_low = ops[0].to_ascii_lowercase();
            if dst_low != "vcc" && dst_low != "vcc_lo" {
                return Err("VOPC destination must be vcc (use VOP3 for SGPR dest)".to_string());
            }
            let (s0, _) = parse_gfx9_src(ops[1])?;
            let (v1, _) = parse_vgpr_range(ops[2])?;
            track_src_regs(&mut max_v, &mut max_s, s0, reg_count(desc.ops[1].bits));
            max_v = max_v.max(v1 as u16 + reg_count(desc.ops[2].bits) as u16);
            let enc = encode_full::enc_vopc(desc.opcode, s0, v1, DppExt::None)
                .map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Vop3 | EncFmt::Vop3Sdst => {
            if ops.len() != desc.n_ops as usize {
                return Err(format!("VOP3 expects {} operands, got {}", desc.n_ops, ops.len()));
            }
            let mut vdst = 0u8;
            let mut sdst = 0u8;
            let mut src0 = Src::InlineInt(0);
            let mut src1 = Src::InlineInt(0);
            let mut src2: Option<Src> = None;
            let mut vmods = Vop3Mods::default();
            for (i, &tok) in ops.iter().enumerate() {
                let sp = desc.ops[i];
                let cnt = reg_count(sp.bits);
                match sp.role {
                    OpRole::Vdst => {
                        if sp.kind == OpKind::Sgpr {
                            let (r, rc) = parse_gfx9_scalar_range(tok)?;
                            vdst = r;
                            track_sgpr(&mut max_s, r, cnt.max(rc));
                        } else {
                            let (v, _) = parse_vgpr_range(tok)?;
                            vdst = v;
                            max_v = max_v.max(v as u16 + cnt as u16);
                        }
                    }
                    OpRole::Sdst => {
                        let (r, rc) = parse_gfx9_scalar_range(tok)?;
                        if desc.fmt == EncFmt::Vop3Sdst {
                            sdst = r;
                        } else {
                            vdst = r;
                        }
                        track_sgpr(&mut max_s, r, cnt.max(rc));
                    }
                    OpRole::Src0 => {
                        let (clean, a, n) = strip_vop3_src_mods(tok);
                        if a { vmods.abs |= 1; }
                        if n { vmods.neg |= 1; }
                        let (s, _) = parse_gfx9_src(clean)?;
                        src0 = s;
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    OpRole::Src1 => {
                        let (clean, a, n) = strip_vop3_src_mods(tok);
                        if a { vmods.abs |= 2; }
                        if n { vmods.neg |= 2; }
                        let (s, _) = parse_gfx9_src(clean)?;
                        src1 = s;
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    OpRole::Src2 => {
                        let (clean, a, n) = strip_vop3_src_mods(tok);
                        if a { vmods.abs |= 4; }
                        if n { vmods.neg |= 4; }
                        let (s, _) = parse_gfx9_src(clean)?;
                        src2 = Some(s);
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    _ => {}
                }
            }
            for &(k, v) in mods {
                match k.to_ascii_lowercase().as_str() {
                    "clamp" => vmods.clamp = true,
                    "mul" => vmods.omod = if v == "2" { 1 } else if v == "4" { 2 } else { 0 },
                    "div" => if v == "2" { vmods.omod = 3; },
                    "op_sel" => vmods.opsel = parse_bit_list(v)?,
                    _ => {}
                }
            }
            let srcs = match src2 {
                Some(s2) => [src0, src1, s2],
                None => [src0, src1, Src::InlineInt(0)],
            };
            check_gcn5_const_bus(desc.mnemonic, &srcs, false, false)?;
            let enc = if desc.fmt == EncFmt::Vop3Sdst {
                encode_full::enc_vop3_sdst(desc.opcode, vdst, sdst, src0, src1, src2, vmods, DppExt::None)
            } else {
                encode_full::enc_vop3(desc.opcode, vdst, src0, src1, src2, vmods, DppExt::None)
            }
            .map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Vop3p => {
            if ops.len() != desc.n_ops as usize {
                return Err(format!("VOP3P expects {} operands", desc.n_ops));
            }
            let mut vdst = 0u8;
            let mut src0 = Src::InlineInt(0);
            let mut src1 = Src::InlineInt(0);
            let mut src2: Option<Src> = None;
            for (i, &tok) in ops.iter().enumerate() {
                let sp = desc.ops[i];
                let cnt = reg_count(sp.bits);
                match sp.role {
                    OpRole::Vdst => {
                        if sp.kind == OpKind::Sgpr {
                            let (r, rc) = parse_gfx9_scalar_range(tok)?;
                            vdst = r;
                            track_sgpr(&mut max_s, r, cnt.max(rc));
                        } else {
                            let (v, _) = parse_vgpr_range(tok)?;
                            vdst = v;
                            max_v = max_v.max(v as u16 + cnt as u16);
                        }
                    }
                    OpRole::Src0 => {
                        let (s, _) = parse_gfx9_src(tok)?;
                        src0 = s;
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    OpRole::Src1 => {
                        let (s, _) = parse_gfx9_src(tok)?;
                        src1 = s;
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    OpRole::Src2 => {
                        let (s, _) = parse_gfx9_src(tok)?;
                        src2 = Some(s);
                        track_src_regs(&mut max_v, &mut max_s, s, cnt);
                    }
                    _ => {}
                }
            }
            let def_hi = if (desc.flags & FLAG_VOP3P_HI_DEFAULT) != 0 {
                if desc.n_ops >= 4 { 7 } else { 3 }
            } else {
                0
            };
            let mut pmods = Vop3pMods {
                opsel_hi: def_hi,
                ..Default::default()
            };
            for &(k, v) in mods {
                match k.to_ascii_lowercase().as_str() {
                    "clamp" => pmods.clamp = true,
                    "op_sel" => pmods.opsel = parse_bit_list(v)?,
                    "op_sel_hi" => pmods.opsel_hi = parse_bit_list(v)?,
                    "neg_lo" => pmods.neg_lo = parse_bit_list(v)?,
                    "neg_hi" => pmods.neg_hi = parse_bit_list(v)?,
                    _ => {}
                }
            }
            let srcs = match src2 {
                Some(s2) => [src0, src1, s2],
                None => [src0, src1, Src::InlineInt(0)],
            };
            check_gcn5_const_bus(desc.mnemonic, &srcs, false, false)?;
            let enc = encode_full::enc_vop3p(desc.opcode, vdst, src0, src1, src2, pmods, DppExt::None)
                .map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Ds => {
            if ops.len() != desc.n_ops as usize {
                return Err(format!("DS expects {} operands, got {}", desc.n_ops, ops.len()));
            }
            let mut vdst = 0u8;
            let mut addr = 0u8;
            let mut data0 = 0u8;
            let mut data1 = 0u8;
            for (i, &tok) in ops.iter().enumerate() {
                let sp = desc.ops[i];
                let (v, _) = parse_vgpr_range(tok)?;
                max_v = max_v.max(v as u16 + reg_count(sp.bits) as u16);
                match sp.role {
                    OpRole::Vdst => vdst = v,
                    OpRole::DsAddr => addr = v,
                    OpRole::DsData0 => data0 = v,
                    OpRole::DsData1 => data1 = v,
                    _ => {}
                }
            }
            let mut off0 = 0u8;
            let mut off1 = 0u8;
            let mut gds = false;
            for &(k, v) in mods {
                match k.to_ascii_lowercase().as_str() {
                    "gds" => gds = true,
                    "offset0" => off0 = parse_i64(v)? as u8,
                    "offset1" => off1 = parse_i64(v)? as u8,
                    "offset" => {
                        let val = parse_i64(v)? as u16;
                        off0 = (val & 0xFF) as u8;
                        off1 = (val >> 8) as u8;
                    }
                    _ => {}
                }
            }
            Ok(EmitResult::Inst(
                encode_full::enc_ds(desc.opcode, vdst, addr, data0, data1, off0, off1, gds),
                max_v,
                max_s,
            ))
        }

        EncFmt::Flat | EncFmt::FlatGlobal | EncFmt::FlatScratch => {
            let seg = match desc.fmt {
                EncFmt::Flat => FLAT_SEG_FLAT,
                EncFmt::FlatScratch => FLAT_SEG_SCRATCH,
                EncFmt::FlatGlobal => FLAT_SEG_GLOBAL,
                _ => unreachable!(),
            };
            let is_atomic = (desc.flags & FLAG_IS_ATOMIC) != 0;
            let mut glc = false;
            let mut slc = false;
            let mut lds = false;
            let mut nv = false;
            let mut offset: i32 = 0;
            for &(k, v) in mods {
                match k.to_ascii_lowercase().as_str() {
                    "glc" => glc = true,
                    "slc" => slc = true,
                    "lds" => lds = true,
                    "nv" => nv = true,
                    "offset" => offset = parse_i64(v)? as i32,
                    _ => {}
                }
            }
            let mut vdst = 0u8;
            let mut addr = 0u8;
            let mut data = 0u8;
            let mut saddr = GFX9_FLAT_SADDR_OFF;
            let mut oi = 0usize;
            for si in 0..(desc.n_ops as usize) {
                let sp = desc.ops[si];
                let cnt = reg_count(sp.bits);
                match sp.role {
                    OpRole::Vdst => {
                        if is_atomic && !glc {
                            continue;
                        }
                        let tok = *ops.get(oi).ok_or("missing FLAT/GLOBAL vdst")?;
                        let (v, _) = parse_vgpr_range(tok)?;
                        vdst = v;
                        max_v = max_v.max(v as u16 + cnt as u16);
                        oi += 1;
                    }
                    OpRole::Vaddr => {
                        let tok = *ops.get(oi).ok_or("missing FLAT/GLOBAL vaddr")?;
                        if tok.eq_ignore_ascii_case("off") {
                            addr = 0;
                        } else {
                            let (v, vc) = parse_vgpr_range(tok)?;
                            addr = v;
                            max_v = max_v.max(v as u16 + vc as u16);
                        }
                        oi += 1;
                    }
                    OpRole::Vdata => {
                        let tok = *ops.get(oi).ok_or("missing FLAT/GLOBAL vdata")?;
                        let (v, vc) = parse_vgpr_range(tok)?;
                        data = v;
                        max_v = max_v.max(v as u16 + cnt.max(vc) as u16);
                        oi += 1;
                    }
                    OpRole::Saddr => {
                        let tok = *ops.get(oi).ok_or("missing FLAT/GLOBAL saddr")?;
                        if tok.eq_ignore_ascii_case("off") {
                            saddr = GFX9_FLAT_SADDR_OFF;
                        } else {
                            let (r, rc) = parse_gfx9_scalar_range(tok)?;
                            saddr = r;
                            track_sgpr(&mut max_s, r, rc.max(if seg == FLAT_SEG_GLOBAL { 2 } else { 1 }));
                        }
                        oi += 1;
                    }
                    _ => {}
                }
            }
            if oi != ops.len() {
                return Err(format!("FLAT/GLOBAL operand count mismatch ({oi}/{})", ops.len()));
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
                lds,
                nv,
            )
            .map_err(|e| e.to_string())?;
            Ok(EmitResult::Inst(enc, max_v, max_s))
        }

        EncFmt::Vinterp => {
            if ops.len() != 3 {
                return Err("VINTRP expects 3 operands (vdst, vsrc, attrN.c)".to_string());
            }
            let vdst = parse_vgpr(ops[0])?;
            let vsrc = parse_vgpr(ops[1])?;
            let (attr, chan) = parse_attr(ops[2])?;
            max_v = max_v.max(vdst as u16 + 1).max(vsrc as u16 + 1);
            Ok(EmitResult::Inst(
                encode_full::enc_vinterp(desc.opcode, vdst, vsrc, attr, chan),
                max_v,
                max_s,
            ))
        }

        EncFmt::Exp => {
            if ops.len() != 5 {
                return Err("EXP expects 5 operands (tgt, v0, v1, v2, v3)".to_string());
            }
            let tgt = parse_export_tgt(ops[0])?;
            let mut vsrc = [0u8; 4];
            let mut en = 0u8;
            for k in 0..4 {
                if !ops[k + 1].eq_ignore_ascii_case("off") {
                    let v = parse_vgpr(ops[k + 1])?;
                    vsrc[k] = v;
                    en |= 1 << k;
                    max_v = max_v.max(v as u16 + 1);
                }
            }
            let done = mods.iter().any(|&(k, _)| k.eq_ignore_ascii_case("done"));
            let compr = mods.iter().any(|&(k, _)| k.eq_ignore_ascii_case("compr"));
            let vm = mods.iter().any(|&(k, _)| k.eq_ignore_ascii_case("vm"));
            Ok(EmitResult::Inst(
                encode_full::enc_exp(tgt, en, vsrc, done, compr, vm),
                max_v,
                max_s,
            ))
        }

        EncFmt::Mubuf | EncFmt::Mtbuf | EncFmt::Mimg => {
            Err(format!("GFX9 {:?} text syntax not yet wired", desc.fmt))
        }
    }
}
