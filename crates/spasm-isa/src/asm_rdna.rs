//! Shared RDNA (GFX11.5 / GFX12) table-driven assembler core.
//!
//! Shares mnemonic resolution, encoding selection (`_e32` vs `_e64` promotion), VOPD dual-issue
//! assembly, and emission for all 14 common RDNA encoding formats (`SOP1`, `SOP2`, `SOPC`, `SOPK`,
//! `VOP1`, `VOP2`, `VOPC`, `VOP3`, `VOP3_SDST`, `VOP3P`, `VOPD`, `VINTERP`, `DS/VDS`) across
//! RDNA generations via [`RdnaAsmArch`].

use crate::asm::{
    parse_bit_list, parse_hwreg_or_simm16, parse_i64, parse_scalar, parse_scalar_range, parse_scalar_src, parse_src_full,
    parse_u32_lit, parse_vgpr, parse_vgpr_e32_operand, parse_vgpr_full, parse_vgpr_range,
    reg_count, split_mnemonic_and_rest, split_operands_and_modifiers, strip_src_mods,
    ParsedDppMods,
};
use crate::decode_rdna::{CommonOpKind, CommonOpRole, CommonOpSpec};
use crate::rdna4::encode_full::{self, DppExt, EncodedInst, Vop3Mods, Vop3pMods};
use crate::rdna4::operand::{Src, SGPR_EXEC_LO, SGPR_NULL, SGPR_VCC_LO};
use crate::Builder;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CommonAsmFmt {
    Sop1,
    Sop2,
    Sopc,
    Sopk,
    Vop1,
    Vop2,
    Vopc,
    Vop3,
    Vop3Sdst,
    Vop3p,
    VopdX,
    VopdY,
    Vinterp,
    Ds,
    ArchSpecific,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CommonAsmDesc {
    pub mnemonic: &'static str,
    pub fmt: CommonAsmFmt,
    pub opcode: u16,
    pub n_ops: u8,
    pub ops: [CommonOpSpec; 5],
    pub is_branch: bool,
    pub true16: bool,
    pub vop3p_hi_default: bool,
}

pub(crate) trait RdnaAsmArch {
    const ARCH_LABEL: &'static str;
    const ALLOW_VOP3P_INDEX_KEY: bool;
    const ALLOW_DS_GDS: bool;

    fn lookup_vopd(mnem: &str, is_y: bool) -> Option<CommonAsmDesc>;
    fn emit_raw(builder: &mut Builder, words: &[u32], vgpr_count: u16) -> Result<(), String>;
    fn emit_branch_raw(
        builder: &mut Builder,
        is_sopk: bool,
        op: u8,
        sdst: u8,
        label: u32,
    ) -> Result<(), String>;

    fn enc_vop1(op: u16, vdst: u8, src0: Src, dpp: DppExt) -> Result<EncodedInst, crate::IsaError>;
    fn enc_vop2(
        op: u16,
        vdst: u8,
        src0: Src,
        vsrc1: u8,
        mandatory_lit: Option<u32>,
        dpp: DppExt,
    ) -> Result<EncodedInst, crate::IsaError>;
    fn enc_vop3(
        op: u16,
        vdst: u8,
        src0: Src,
        src1: Src,
        src2: Option<Src>,
        mods: Vop3Mods,
        dpp: DppExt,
    ) -> Result<EncodedInst, crate::IsaError>;
    fn enc_vop3_sdst(
        op: u16,
        vdst: u8,
        sdst: u8,
        src0: Src,
        src1: Src,
        src2: Option<Src>,
        mods: Vop3Mods,
        dpp: DppExt,
    ) -> Result<EncodedInst, crate::IsaError>;
    fn enc_vop3p(
        op: u16,
        vdst: u8,
        src0: Src,
        src1: Src,
        src2: Option<Src>,
        mods: Vop3pMods,
        dpp: DppExt,
    ) -> Result<EncodedInst, crate::IsaError>;
    fn enc_vinterp(
        op: u16,
        vdst: u8,
        src0: Src,
        src1: Src,
        src2: Src,
        wait_exp: u8,
        opsel: u8,
        clamp: bool,
        neg: u8,
    ) -> Result<EncodedInst, crate::IsaError>;
    fn enc_ds(
        op: u16,
        vdst: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        offset0: u8,
        offset1: u8,
        gds: bool,
    ) -> EncodedInst;
}

pub(crate) struct ResolvedMnem<'a> {
    pub base: &'a str,
    pub force_e32: bool,
    pub force_e64: bool,
    pub want_dpp: bool,
    pub legacy_neg_lo: u8,
}

pub(crate) fn resolve_mnemonic_common<'a>(mnem: &'a str, exp_alias_from: &str, exp_alias_to: &'static str) -> ResolvedMnem<'a> {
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
        "v_dot4_i32_i8" => ResolvedMnem {
            base: "v_dot4_i32_iu8",
            force_e32,
            force_e64,
            want_dpp,
            legacy_neg_lo: 0b011,
        },
        "v_wmma_i32_16x16x16_i8" => ResolvedMnem {
            base: "v_wmma_i32_16x16x16_iu8",
            force_e32,
            force_e64,
            want_dpp,
            legacy_neg_lo: 0b011,
        },
        x if x == exp_alias_from => ResolvedMnem {
            base: exp_alias_to,
            force_e32,
            force_e64,
            want_dpp,
            legacy_neg_lo: 0,
        },
        _ => ResolvedMnem {
            base: s,
            force_e32,
            force_e64,
            want_dpp,
            legacy_neg_lo: 0,
        },
    }
}


pub(crate) fn choose_encoding_idx(
    candidates: &[CommonAsmDesc],
    resolved: &ResolvedMnem<'_>,
    ops: &[&str],
    mods: &[(&str, &str)],
) -> Result<usize, String> {
    if candidates.len() == 1 {
        let d = &candidates[0];
        if resolved.force_e32 && !matches!(d.fmt, CommonAsmFmt::Vop1 | CommonAsmFmt::Vop2 | CommonAsmFmt::Vopc) {
            return Err(format!("'{}' has no 32-bit _e32 encoding", d.mnemonic));
        }
        return Ok(0);
    }

    let e32_idx = candidates
        .iter()
        .position(|d| matches!(d.fmt, CommonAsmFmt::Vop1 | CommonAsmFmt::Vop2 | CommonAsmFmt::Vopc));
    let e64_idx = candidates
        .iter()
        .position(|d| matches!(d.fmt, CommonAsmFmt::Vop3 | CommonAsmFmt::Vop3Sdst));
    let e32 = e32_idx.map(|i| &candidates[i]);
    let e64 = e64_idx.map(|i| &candidates[i]);

    if resolved.force_e64 {
        return e64_idx.ok_or_else(|| format!("'{}' has no _e64 encoding", resolved.base));
    }
    if resolved.force_e32 {
        return e32_idx.ok_or_else(|| format!("'{}' has no _e32 encoding", resolved.base));
    }

    let (Some(d32), Some(_d64)) = (e32, e64) else {
        return Ok(0);
    };

    // Check whether modifiers force 64-bit VOP3/VOP3_SDST.
    let has_vop3_mod = mods.iter().any(|(k, _)| {
        matches!(*k, "clamp" | "mul" | "div" | "op_sel")
    });
    if has_vop3_mod {
        return Ok(e64_idx.unwrap());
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

    // If operands use `|abs|` or `-neg` WITHOUT DPP16, promote to VOP3.
    if !has_dpp_mod {
        let has_src_mod = ops.iter().any(|tok| {
            let (_, abs, neg) = strip_src_mods(tok);
            abs || neg
        });
        if has_src_mod {
            return Ok(e64_idx.unwrap());
        }
    }

    // VOPC with explicit non-vcc_lo destination (`v_cmp_lt_u32 s4, v1, v2`) -> VOP3.
    if d32.fmt == CommonAsmFmt::Vopc && d32.ops[0].kind == CommonOpKind::Vcc && ops.len() == 3 {
        if let Ok((s, _)) = parse_scalar_range(ops[0]) {
            if s != SGPR_VCC_LO {
                return Ok(e64_idx.unwrap());
            }
        }
    }

    // VOP2 `v_cndmask_b32` with non-vcc_lo 4th operand -> VOP3.
    if d32.fmt == CommonAsmFmt::Vop2 && d32.n_ops == 4 && d32.ops[3].role == CommonOpRole::Vcc && ops.len() == 4
    {
        if let Ok((s, _)) = parse_scalar_range(ops[3]) {
            if s != SGPR_VCC_LO {
                return Ok(e64_idx.unwrap());
            }
        }
    }

    // VOP2 `v_add_co_ci_u32` etc. with non-vcc_lo carry out/in -> VOP3_SDST.
    if d32.fmt == CommonAsmFmt::Vop2 && d32.n_ops == 5 && d32.ops[1].role == CommonOpRole::Vcc && ops.len() == 5
    {
        let s1_vcc = parse_scalar_range(ops[1]).is_ok_and(|(s, _)| s == SGPR_VCC_LO);
        let s4_vcc = parse_scalar_range(ops[4]).is_ok_and(|(s, _)| s == SGPR_VCC_LO);
        if !s1_vcc || !s4_vcc {
            return Ok(e64_idx.unwrap());
        }
    }

    Ok(e32_idx.unwrap())
}


pub(crate) fn assemble_vopd_common<A: RdnaAsmArch>(lhs: &str, rhs: &str) -> Result<(EncodedInst, u16), String> {
    let (mn_x, rest_x) = split_mnemonic_and_rest(lhs.trim());
    let (mn_y, rest_y) = split_mnemonic_and_rest(rhs.trim());
    let dx = A::lookup_vopd(mn_x, false)
        .ok_or_else(|| format!("unknown {}VOPD-X instruction '{mn_x}'", A::ARCH_LABEL))?;
    let dy = A::lookup_vopd(mn_y, true)
        .ok_or_else(|| format!("unknown {}VOPD-Y instruction '{mn_y}'", A::ARCH_LABEL))?;

    let (ops_x, mods_x) = split_operands_and_modifiers(rest_x);
    let (ops_y, mods_y) = split_operands_and_modifiers(rest_y);
    if !mods_x.is_empty() || !mods_y.is_empty() {
        return Err("VOPD does not support modifiers".to_string());
    }

    fn parse_half(
        d: &CommonAsmDesc,
        ops: &[&str],
    ) -> Result<(u8, Src, u8, Option<u32>, u16), String> {
        let mut vdst = 0u8;
        let mut src0 = Src::Scalar(0);
        let mut vsrc1 = 0u8;
        let mut lit = None;
        let mut max_v = 0u16;

        // Allow omitting trailing implicit `vcc_lo` on `v_dual_cndmask_b32`.
        let min_ops = if d.n_ops > 0 && d.ops[d.n_ops as usize - 1].role == CommonOpRole::Vcc {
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
                CommonOpRole::Vdst => {
                    vdst = parse_vgpr(tok)?;
                    max_v = max_v.max(vdst as u16 + 1);
                }
                CommonOpRole::Src0 => {
                    let (s, _, mv) = parse_src_full(tok, spec.bits, false)?;
                    src0 = s;
                    max_v = max_v.max(mv);
                }
                CommonOpRole::Vsrc1 => {
                    vsrc1 = parse_vgpr(tok)?;
                    max_v = max_v.max(vsrc1 as u16 + 1);
                }
                CommonOpRole::Lit => {
                    lit = Some(parse_u32_lit(tok)?);
                }
                CommonOpRole::Vcc => {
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

    let (vdstx, srcx0, vsrcx1, litx, mvx) = parse_half(&dx, &ops_x)?;
    let (vdsty, srcy0, vsrcy1, lity, mvy) = parse_half(&dy, &ops_y)?;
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


pub(crate) fn emit_common_inst<A: RdnaAsmArch>(
    builder: &mut Builder,
    label_map: &HashMap<&str, u32>,
    desc: &CommonAsmDesc,
    resolved: &ResolvedMnem<'_>,
    ops: &[&str],
    mods: &[(&str, &str)],
) -> Result<bool, String> {
    let mut emit_raw = |enc: EncodedInst, vgpr_count: u16| -> Result<(), String> {
        A::emit_raw(builder, enc.as_slice(), vgpr_count)
    };

    match desc.fmt {
        CommonAsmFmt::Sop1 => {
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
                    CommonOpRole::Sdst => {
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
                    CommonOpRole::Ssrc0 => {
                        if spec.kind == CommonOpKind::Imm {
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
        CommonAsmFmt::Sop2 => {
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
                    CommonOpRole::Sdst => {
                        let (s, _) = parse_scalar_range(tok)?;
                        sdst = s;
                    }
                    CommonOpRole::Ssrc0 => ssrc0 = parse_scalar_src(tok, spec.bits)?,
                    CommonOpRole::Ssrc1 => ssrc1 = parse_scalar_src(tok, spec.bits)?,
                    CommonOpRole::Lit => mand_lit = Some(parse_u32_lit(tok)?),
                    _ => {}
                }
            }
            let enc = encode_full::enc_sop2(desc.opcode, sdst, ssrc0, ssrc1, mand_lit)
                .map_err(|e| e.to_string())?;
            emit_raw(enc, 0)
        }
        CommonAsmFmt::Sopc => {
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
        CommonAsmFmt::Sopk => {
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
                    CommonOpRole::Sdst => {
                        let (s, _) = parse_scalar_range(tok)?;
                        sdst = s;
                    }
                    CommonOpRole::Simm16 => {
                        if desc.is_branch {
                            if let Some(&lbl) = label_map.get(tok) {
                                A::emit_branch_raw(builder, true, desc.opcode as u8, sdst, lbl)?;
                                return Ok(true);
                            }
                        }
                        simm16 = parse_hwreg_or_simm16(tok)?;
                    }
                    CommonOpRole::Lit => mand_lit = Some(parse_u32_lit(tok)?),
                    _ => {}
                }
            }
            emit_raw(encode_full::enc_sopk(desc.opcode, sdst, simm16, mand_lit), 0)
        }
        CommonAsmFmt::Vop1 => {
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
                let enc = A::enc_vop1(desc.opcode, 0, Src::Scalar(0), DppExt::None)
                    .map_err(|e| e.to_string())?;
                emit_raw(enc, 0)?;
                return Ok(true);
            }
            if ops.len() != 2 {
                return Err(format!("{} expects 2 operands", desc.mnemonic));
            }
            let t16 = desc.true16;
            let dst_spec = desc.ops[0];
            let src_spec = desc.ops[1];
            let mut max_v = 0u16;
            let vdst = if dst_spec.kind == CommonOpKind::Sgpr {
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
                    return Err(format!("{} _e32 does not support abs/neg modifiers", desc.mnemonic));
                }
                let (s, _, mv) = parse_src_full(s0_tok, src_spec.bits, t16)?;
                max_v = max_v.max(mv);
                (s, DppExt::None)
            };
            let enc = A::enc_vop1(desc.opcode, vdst, src0, dpp).map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        CommonAsmFmt::Vop2 => {
            let mut dpp_mods = ParsedDppMods::new();
            for (k, v) in mods {
                if !dpp_mods.try_consume(k, v)? {
                    return Err(format!("unknown VOP2 modifier '{k}:{v}'"));
                }
            }
            let t16 = desc.true16;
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

            // Support convenient shorthand omitting implicit `vcc_lo` on `v_cndmask_b32` (3 ops)
            // and `v_add_co_ci_u32` / `v_sub_co_ci_u32` / `v_subrev_co_ci_u32` (3 ops).
            let compact_vcc =
                (desc.n_ops == 4 && desc.ops[3].role == CommonOpRole::Vcc && ops.len() == 3)
                    || (desc.n_ops == 5 && desc.ops[1].role == CommonOpRole::Vcc && ops.len() == 3);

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
                        CommonOpRole::Vdst => {
                            let (vd, mv) = parse_vgpr_e32_operand(tok, spec.bits, t16)?;
                            vdst = vd;
                            max_v = max_v.max(mv);
                        }
                        CommonOpRole::Src0 => {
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
                        CommonOpRole::Vsrc1 => {
                            let (t1, a1, n1) = strip_src_mods(tok);
                            s1_abs = a1;
                            s1_neg = n1;
                            let (v1, mv1) = parse_vgpr_e32_operand(t1, spec.bits, t16)?;
                            vsrc1 = v1;
                            max_v = max_v.max(mv1);
                        }
                        CommonOpRole::Lit => mand_lit = Some(parse_u32_lit(tok)?),
                        CommonOpRole::Vcc => {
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
            let enc = A::enc_vop2(desc.opcode, vdst, src0, vsrc1, mand_lit, dpp)
                .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        CommonAsmFmt::Vopc => {
            let mut dpp_mods = ParsedDppMods::new();
            for (k, v) in mods {
                if !dpp_mods.try_consume(k, v)? {
                    return Err(format!("unknown VOPC modifier '{k}:{v}'"));
                }
            }
            let t16 = desc.true16;
            let is_cmpx = desc.ops[0].kind == CommonOpKind::Exec;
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
                return Err(format!(
                    "{} expects `[vcc_lo,] src0, vsrc1`",
                    desc.mnemonic
                ));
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
            let enc = encode_full::enc_vopc(desc.opcode, src0, vsrc1, dpp)
                .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        CommonAsmFmt::Vop3 | CommonAsmFmt::Vop3Sdst => {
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
                            // LLVM allows arity-matched `op_sel:[s0, ..., dst]` where last bit is dst (bit 3).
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
                let enc = A::enc_vop3(
                    desc.opcode,
                    0,
                    Src::Scalar(0),
                    Src::Scalar(0),
                    None,
                    vmods,
                    DppExt::None,
                )
                .map_err(|e| e.to_string())?;
                emit_raw(enc, 0)?;
                return Ok(true);
            }

            // For `v_cmpx_*_e64` (`ops[0].kind == CommonOpKind::Exec`), accept either 2 operands (`src0, src1`)
            // or 3 operands (`exec_lo, src0, src1`).
            let is_cmpx = desc.ops[0].kind == CommonOpKind::Exec;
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
                    CommonOpRole::Vdst => {
                        if spec.kind == CommonOpKind::Exec {
                            let s = parse_scalar(tok)?;
                            vdst = s;
                        } else if spec.kind == CommonOpKind::Sgpr {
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
                    CommonOpRole::Sdst => {
                        let (s, _) = parse_scalar_range(tok)?;
                        sdst = s;
                    }
                    CommonOpRole::Src0 => {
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
                    CommonOpRole::Src1 => {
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
                    CommonOpRole::Src2 => {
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
            let enc = if desc.fmt == CommonAsmFmt::Vop3Sdst {
                A::enc_vop3_sdst(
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
                A::enc_vop3(desc.opcode, vdst, src0, src1, src2, vmods, dpp)
            }
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        CommonAsmFmt::Vop3p => {
            let hi_default = if desc.vop3p_hi_default {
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
                    "index_key" if A::ALLOW_VOP3P_INDEX_KEY => {
                        let ik = parse_i64(v)?;
                        if !(0..=3).contains(&ik) {
                            return Err(format!("index_key out of range 0..=3: '{v}'"));
                        }
                        pmods.opsel |= ik as u8;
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
                    CommonOpRole::Vdst => {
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
                    CommonOpRole::Src0 => {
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
                    CommonOpRole::Src1 => {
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
                    CommonOpRole::Src2 => {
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
            let enc = A::enc_vop3p(desc.opcode, vdst, src0, src1, src2, pmods, dpp)
                .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        CommonAsmFmt::VopdX | CommonAsmFmt::VopdY => {
            Err(format!(
                "VOPD instruction '{}' must be paired with `::` (e.g. `{} ... :: v_dual_... ...`)",
                desc.mnemonic, desc.mnemonic
            ))
        }
        CommonAsmFmt::Vinterp => {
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
            let enc = A::enc_vinterp(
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
        CommonAsmFmt::Ds => {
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
                    "gds" if A::ALLOW_DS_GDS => gds = true,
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
                    CommonOpRole::Vdst => vdst = v,
                    CommonOpRole::DsAddr => addr = v,
                    CommonOpRole::DsData0 => data0 = v,
                    CommonOpRole::DsData1 => data1 = v,
                    _ => {}
                }
            }
            let enc = A::enc_ds(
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
        CommonAsmFmt::ArchSpecific => return Ok(false),
    }
    .map(|()| true)
}
