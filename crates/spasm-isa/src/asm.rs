//! Table-driven text assembler for `spasm` (native RDNA4 / GFX12 nomenclature -> bytecode).

use crate::rdna4::{
    self, Format, Scope, SmemOp, Sop1Op, Sop2Op, SopcOp, SoppOp, Src, VdsOp, VglobalOp, Vop1Op,
    Vop2Op, Vop3Op, Vop3pOp, VopcOp, WmmaOp, SGPR_EXEC_HI, SGPR_EXEC_LO, SGPR_M0, SGPR_NULL,
    SGPR_TTMP0, SGPR_VCC_HI, SGPR_VCC_LO,
};
use crate::{Arch, Builder, IsaError};
use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone)]
pub struct AsmError {
    pub line: usize,
    pub message: String,
}

impl AsmError {
    fn new(line: usize, msg: impl Into<String>) -> Self {
        Self {
            line,
            message: msg.into(),
        }
    }
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "line {}: {}", self.line, self.message)
        } else {
            write!(f, "{}", self.message)
        }
    }
}

impl std::error::Error for AsmError {}

/// Strip `;` or `//` comments from a line.
fn strip_comment(line: &str) -> &str {
    let mut end = line.len();
    if let Some(idx) = line.find(';') {
        end = end.min(idx);
    }
    if let Some(idx) = line.find("//") {
        end = end.min(idx);
    }
    line[..end].trim()
}

fn parse_arch_name(name: &str) -> Option<Arch> {
    match name.to_ascii_lowercase().as_str() {
        "gfx1200" => Some(Arch::Rdna4Gfx1200),
        "rdna4" | "gfx12" | "gfx1201" => Some(Arch::Rdna4Gfx1201),
        _ => None,
    }
}

fn parse_i64(s: &str) -> Result<i64, String> {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        i64::from_str_radix(rest, 16)
            .map(|v| -v)
            .map_err(|_| format!("invalid hex integer '{s}'"))
    } else if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(rest, 16)
            .map(|v| v as i64)
            .map_err(|_| format!("invalid hex integer '{s}'"))
    } else if let Some(rest) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u64::from_str_radix(rest, 2)
            .map(|v| v as i64)
            .map_err(|_| format!("invalid binary integer '{s}'"))
    } else {
        s.parse::<i64>()
            .map_err(|_| format!("invalid integer '{s}'"))
    }
}

fn parse_u32_lit(s: &str) -> Result<u32, String> {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(rest, 16).map_err(|_| format!("invalid u32 hex '{s}'"))
    } else if let Some(rest) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u32::from_str_radix(rest, 2).map_err(|_| format!("invalid u32 binary '{s}'"))
    } else if s.contains('.') {
        let trimmed = s.strip_suffix('f').unwrap_or(s);
        let f: f32 = trimmed
            .parse()
            .map_err(|_| format!("invalid f32 literal '{s}'"))?;
        Ok(f.to_bits())
    } else {
        let v = parse_i64(s)?;
        if v < i32::MIN as i64 || v > u32::MAX as i64 {
            return Err(format!("literal '{s}' out of 32-bit range"));
        }
        Ok(v as u32)
    }
}

/// Parse a VGPR (`v0`..`v255`) or VGPR range (`v[lo:hi]`), returning `(base, count)`.
fn parse_vgpr_range(tok: &str) -> Result<(u8, u8), String> {
    let t = tok.trim();
    if let Some(inner) = t.strip_prefix("v[").and_then(|s| s.strip_suffix(']')) {
        let (lo_s, hi_s) = inner
            .split_once(':')
            .ok_or_else(|| format!("invalid VGPR range '{t}'"))?;
        let lo: u16 = lo_s
            .parse()
            .map_err(|_| format!("invalid VGPR index in '{t}'"))?;
        let hi: u16 = hi_s
            .parse()
            .map_err(|_| format!("invalid VGPR index in '{t}'"))?;
        if lo > hi || hi > 255 {
            return Err(format!("VGPR range out of bounds: '{t}'"));
        }
        Ok((lo as u8, (hi - lo + 1) as u8))
    } else if let Some(num) = t.strip_prefix('v') {
        let idx: u16 = num
            .parse()
            .map_err(|_| format!("invalid VGPR '{t}'"))?;
        if idx > 255 {
            return Err(format!("VGPR out of bounds: '{t}'"));
        }
        Ok((idx as u8, 1))
    } else {
        Err(format!("expected VGPR, got '{t}'"))
    }
}

fn parse_vgpr(tok: &str) -> Result<u8, String> {
    let (base, count) = parse_vgpr_range(tok)?;
    if count != 1 {
        return Err(format!("expected single VGPR, got range '{tok}'"));
    }
    Ok(base)
}

/// Parse an SGPR / special scalar reg or range (`s[0:1]`, `s4`, `vcc_lo`, `null`, `off`, `ttmp9`, ...).
fn parse_scalar_range(tok: &str) -> Result<(u8, u8), String> {
    let t = tok.trim();
    match t {
        "vcc" | "vcc_lo" => return Ok((SGPR_VCC_LO, 1)),
        "vcc_hi" => return Ok((SGPR_VCC_HI, 1)),
        "null" | "off" => return Ok((SGPR_NULL, 1)),
        "m0" => return Ok((SGPR_M0, 1)),
        "exec" | "exec_lo" => return Ok((SGPR_EXEC_LO, 1)),
        "exec_hi" => return Ok((SGPR_EXEC_HI, 1)),
        _ => {}
    }
    if let Some(num) = t.strip_prefix("ttmp") {
        let idx: u8 = num
            .parse()
            .map_err(|_| format!("invalid ttmp register '{t}'"))?;
        if idx > 15 {
            return Err(format!("ttmp register out of range: '{t}'"));
        }
        return Ok((SGPR_TTMP0 + idx, 1));
    }
    if let Some(inner) = t.strip_prefix("s[").and_then(|s| s.strip_suffix(']')) {
        let (lo_s, hi_s) = inner
            .split_once(':')
            .ok_or_else(|| format!("invalid SGPR range '{t}'"))?;
        let lo: u16 = lo_s
            .parse()
            .map_err(|_| format!("invalid SGPR index in '{t}'"))?;
        let hi: u16 = hi_s
            .parse()
            .map_err(|_| format!("invalid SGPR index in '{t}'"))?;
        if lo > hi || hi > 105 {
            return Err(format!("SGPR range out of bounds: '{t}'"));
        }
        Ok((lo as u8, (hi - lo + 1) as u8))
    } else if let Some(num) = t.strip_prefix('s') {
        let idx: u16 = num
            .parse()
            .map_err(|_| format!("invalid SGPR '{t}'"))?;
        if idx > 105 {
            return Err(format!("SGPR out of bounds: '{t}'"));
        }
        Ok((idx as u8, 1))
    } else {
        Err(format!("expected SGPR or special scalar, got '{t}'"))
    }
}

fn parse_scalar(tok: &str) -> Result<u8, String> {
    let (base, count) = parse_scalar_range(tok)?;
    if count != 1 {
        return Err(format!("expected single SGPR, got range '{tok}'"));
    }
    Ok(base)
}

fn parse_src(tok: &str) -> Result<Src, String> {
    let t = tok.trim();
    if let Ok((v, 1)) = parse_vgpr_range(t) {
        return Ok(Src::Vgpr(v));
    }
    if let Ok((s, 1)) = parse_scalar_range(t) {
        return Ok(Src::Scalar(s));
    }
    let lit = parse_u32_lit(t)?;
    Ok(Src::Literal(lit))
}

fn parse_scalar_src(tok: &str) -> Result<Src, String> {
    let src = parse_src(tok)?;
    if matches!(src, Src::Vgpr(_)) {
        return Err(format!("scalar operand cannot be VGPR '{tok}'"));
    }
    Ok(src)
}

fn parse_scope(val: &str) -> Result<Scope, String> {
    match val.to_ascii_uppercase().as_str() {
        "SCOPE_CU" | "CU" => Ok(Scope::Cu),
        "SCOPE_SE" | "SE" => Ok(Scope::Se),
        "SCOPE_DEV" | "DEV" => Ok(Scope::Dev),
        "SCOPE_SYS" | "SYS" => Ok(Scope::Sys),
        _ => Err(format!("unknown scope '{val}'")),
    }
}

/// Split positional comma-separated operands from trailing `key:value` modifiers.
/// Example: `v3, v2, s[4:5] offset:-16 scope:SCOPE_SYS` ->
///   positionals: `["v3", "v2", "s[4:5]"]`, modifiers: `[("offset", "-16"), ("scope", "SCOPE_SYS")]`.
fn split_operands_and_modifiers(rest: &str) -> (Vec<&str>, Vec<(&str, &str)>) {
    let mut positionals = Vec::new();
    let mut modifiers = Vec::new();
    let rest = rest.trim();
    if rest.is_empty() {
        return (positionals, modifiers);
    }

    // Split by commas first; the last comma-part may contain trailing space-separated modifiers
    // (or the entire operand string may be modifiers only).
    let parts: Vec<&str> = rest.split(',').collect();
    for (idx, part) in parts.iter().enumerate() {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if idx + 1 < parts.len() {
            positionals.push(p);
        } else {
            // Last segment: first token might be a positional operand (unless it is `key:val`
            // without brackets, e.g. `offset:4` or `scope:SCOPE_SYS`).
            let mut ws = p.split_whitespace();
            if let Some(first) = ws.next() {
                if !first.contains('[') {
                    if let Some((k, v)) = first.split_once(':') {
                        modifiers.push((k, v));
                    } else {
                        positionals.push(first);
                    }
                } else {
                    positionals.push(first);
                }
            }
            for tok in ws {
                if let Some((k, v)) = tok.split_once(':') {
                    modifiers.push((k, v));
                } else {
                    positionals.push(tok);
                }
            }
        }
    }
    (positionals, modifiers)
}

fn lookup_desc(mnem: &str) -> Option<&'static rdna4::InstDesc> {
    if let Some(d) = rdna4::lookup_mnemonic(mnem) {
        return Some(d);
    }
    // Allow short vector mnemonics without `_e32` suffix (e.g. `v_add_f32` -> `v_add_f32_e32`).
    let with_e32 = format!("{mnem}_e32");
    rdna4::lookup_mnemonic(&with_e32)
}

fn is_valid_label(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
        && !s.as_bytes()[0].is_ascii_digit()
}

/// Assemble `spasm` text source into flat `spasm` bytecode.
///
/// If `.arch <name>` appears in the source, it selects the target architecture; otherwise
/// `default_arch` is used.
pub fn assemble(source: &str, default_arch: Option<Arch>) -> Result<Vec<u8>, AsmError> {
    // Pass 1: parse directives, collect all label definitions, and normalize instruction lines.
    struct ParsedLine<'a> {
        line_no: usize,
        label: Option<&'a str>,
        inst: Option<(&'a str, &'a str)>,
    }

    let mut arch = default_arch;
    let mut lds_bytes: u32 = 0;
    let mut kernarg_size: u32 = 0;
    let mut wg_dims: u8 = 1;
    let mut tid_dims: u8 = 1;
    let mut parsed_lines: Vec<ParsedLine<'_>> = Vec::new();
    let mut label_names: Vec<&str> = Vec::new();

    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let mut s = strip_comment(raw_line);
        if s.is_empty() {
            continue;
        }

        // Handle optional leading `label:`
        let mut line_label = None;
        if let Some(colon) = s.find(':') {
            let prefix = s[..colon].trim();
            // Distinguish `label:` from `key:val` modifiers (labels have no whitespace).
            if !prefix.contains(char::is_whitespace) && is_valid_label(prefix) {
                line_label = Some(prefix);
                label_names.push(prefix);
                s = s[colon + 1..].trim();
            }
        }

        if s.is_empty() {
            parsed_lines.push(ParsedLine {
                line_no,
                label: line_label,
                inst: None,
            });
            continue;
        }

        // Directives starting with `.`
        if s.starts_with('.') {
            let mut parts = s.split_whitespace();
            let dir = parts.next().unwrap();
            let arg = parts.next().unwrap_or("");
            match dir {
                ".arch" => {
                    let parsed = parse_arch_name(arg).ok_or_else(|| {
                        AsmError::new(line_no, format!("unsupported .arch '{arg}'"))
                    })?;
                    arch = Some(parsed);
                }
                ".lds" => {
                    let v = parse_i64(arg)
                        .map_err(|e| AsmError::new(line_no, e))?;
                    if v < 0 || v > u32::MAX as i64 {
                        return Err(AsmError::new(line_no, ".lds value out of u32 range"));
                    }
                    lds_bytes = v as u32;
                }
                ".kernarg" => {
                    let v = parse_i64(arg)
                        .map_err(|e| AsmError::new(line_no, e))?;
                    if v < 0 || v > u32::MAX as i64 {
                        return Err(AsmError::new(line_no, ".kernarg value out of u32 range"));
                    }
                    kernarg_size = v as u32;
                }
                ".wg_dims" => {
                    let v = parse_i64(arg).map_err(|e| AsmError::new(line_no, e))?;
                    if !(1..=3).contains(&v) {
                        return Err(AsmError::new(line_no, ".wg_dims must be 1, 2, or 3"));
                    }
                    wg_dims = v as u8;
                }
                ".tid_dims" => {
                    let v = parse_i64(arg).map_err(|e| AsmError::new(line_no, e))?;
                    if !(1..=3).contains(&v) {
                        return Err(AsmError::new(line_no, ".tid_dims must be 1, 2, or 3"));
                    }
                    tid_dims = v as u8;
                }
                _ => {
                    return Err(AsmError::new(line_no, format!("unknown directive '{dir}'")));
                }
            }
            if line_label.is_some() {
                parsed_lines.push(ParsedLine {
                    line_no,
                    label: line_label,
                    inst: None,
                });
            }
            continue;
        }

        let (mnem, rest) = match s.find(char::is_whitespace) {
            Some(ws) => (&s[..ws], s[ws..].trim()),
            None => (s, ""),
        };
        parsed_lines.push(ParsedLine {
            line_no,
            label: line_label,
            inst: Some((mnem, rest)),
        });
    }

    let arch = arch.ok_or_else(|| {
        AsmError::new(0, "no target architecture specified (add `.arch gfx1201`)")
    })?;

    let mut builder = Builder::new(arch);
    builder.set_lds_bytes(lds_bytes);
    builder.set_kernarg_size(kernarg_size);
    builder.set_wg_dims(wg_dims);
    builder.set_tid_dims(tid_dims);

    // Pre-create all labels so forward branches resolve cleanly.
    let mut label_map: HashMap<&str, u32> = HashMap::new();
    for name in label_names {
        if label_map.contains_key(name) {
            return Err(AsmError::new(0, format!("duplicate label '{name}'")));
        }
        let id = builder.create_label();
        label_map.insert(name, id);
    }

    // Pass 2: emit instructions via Builder.
    for pl in parsed_lines {
        let line_no = pl.line_no;
        if let Some(lname) = pl.label {
            let id = label_map[lname];
            builder
                .bind_label(id)
                .map_err(|e| AsmError::new(line_no, e.to_string()))?;
        }
        let Some((mnem, rest)) = pl.inst else {
            continue;
        };

        let desc = lookup_desc(mnem)
            .ok_or_else(|| AsmError::new(line_no, format!("unknown instruction '{mnem}'")))?;
        let (ops, mods) = split_operands_and_modifiers(rest);

        let emit_res: Result<(), String> = (|| match desc.format {
            Format::Sopp => {
                let op = sopp_from_u16(desc.opcode)?;
                if desc.is_branch {
                    if ops.len() != 1 {
                        return Err(format!("{} expects 1 branch target", desc.mnemonic));
                    }
                    if let Some(&lbl) = label_map.get(ops[0]) {
                        builder
                            .emit_rdna4_branch(op, lbl)
                            .map_err(|e| e.to_string())
                    } else {
                        let rel = parse_i64(ops[0])?;
                        if rel < i16::MIN as i64 || rel > i16::MAX as i64 {
                            return Err(format!("branch offset out of i16 range: '{rel}'"));
                        }
                        builder
                            .emit_rdna4_sopp(op, rel as i16 as u16)
                            .map_err(|e| e.to_string())
                    }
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
                    builder
                        .emit_rdna4_sopp(op, imm)
                        .map_err(|e| e.to_string())
                }
            }
            Format::Sop1 => {
                let op = sop1_from_u16(desc.opcode)?;
                if desc.dst_regs == 0 {
                    // e.g. `s_barrier_signal -2`
                    if ops.len() != 1 {
                        return Err(format!("{} expects 1 operand", desc.mnemonic));
                    }
                    let s0 = parse_scalar_src(ops[0])?;
                    builder
                        .emit_rdna4_sop1(op, 0, s0)
                        .map_err(|e| e.to_string())
                } else {
                    if ops.len() != 2 {
                        return Err(format!("{} expects 2 operands", desc.mnemonic));
                    }
                    let (sdst, dcnt) = parse_scalar_range(ops[0])?;
                    if dcnt != desc.dst_regs {
                        return Err(format!(
                            "{} destination expects {} SGPR(s), got {}",
                            desc.mnemonic, desc.dst_regs, dcnt
                        ));
                    }
                    let s0 = if desc.src_regs > 1 {
                        let (sb, scnt) = parse_scalar_range(ops[1])?;
                        if scnt != desc.src_regs {
                            return Err(format!(
                                "{} source expects {} SGPR(s), got {}",
                                desc.mnemonic, desc.src_regs, scnt
                            ));
                        }
                        Src::Scalar(sb)
                    } else {
                        parse_scalar_src(ops[1])?
                    };
                    builder
                        .emit_rdna4_sop1(op, sdst, s0)
                        .map_err(|e| e.to_string())
                }
            }
            Format::Sop2 => {
                let op = sop2_from_u16(desc.opcode)?;
                if ops.len() != 3 {
                    return Err(format!("{} expects 3 operands", desc.mnemonic));
                }
                let sdst = parse_scalar(ops[0])?;
                let s0 = parse_scalar_src(ops[1])?;
                let s1 = parse_scalar_src(ops[2])?;
                builder
                    .emit_rdna4_sop2(op, sdst, s0, s1)
                    .map_err(|e| e.to_string())
            }
            Format::Sopc => {
                let op = sopc_from_u16(desc.opcode)?;
                if ops.len() != 2 {
                    return Err(format!("{} expects 2 operands", desc.mnemonic));
                }
                let s0 = parse_scalar_src(ops[0])?;
                let s1 = parse_scalar_src(ops[1])?;
                builder
                    .emit_rdna4_sopc(op, s0, s1)
                    .map_err(|e| e.to_string())
            }
            Format::Smem => {
                let op = smem_from_u16(desc.opcode)?;
                if ops.len() < 2 || ops.len() > 3 {
                    return Err(format!(
                        "{} expects `sdst, sbase[, offset]`",
                        desc.mnemonic
                    ));
                }
                let (sdata, dcnt) = parse_scalar_range(ops[0])?;
                if sdata != SGPR_NULL && dcnt != desc.dst_regs {
                    return Err(format!(
                        "{} destination expects {} SGPR(s), got {}",
                        desc.mnemonic, desc.dst_regs, dcnt
                    ));
                }
                let (sbase, bcnt) = parse_scalar_range(ops[1])?;
                if bcnt != 2 {
                    return Err(format!("{} sbase must be a 2-SGPR pair", desc.mnemonic));
                }
                let mut offset: i32 = if ops.len() == 3 {
                    parse_i64(ops[2])? as i32
                } else {
                    0
                };
                let mut scope = Scope::Cu;
                for (k, v) in &mods {
                    match *k {
                        "offset" => offset = parse_i64(v)? as i32,
                        "scope" => scope = parse_scope(v)?,
                        _ => return Err(format!("unknown SMEM modifier '{k}:{v}'")),
                    }
                }
                builder
                    .emit_rdna4_smem(op, sdata, sbase, offset, scope)
                    .map_err(|e| e.to_string())
            }
            Format::Vop1 => {
                let op = vop1_from_u16(desc.opcode)?;
                if desc.num_srcs == 0 {
                    if !ops.is_empty() {
                        return Err(format!("{} expects no operands", desc.mnemonic));
                    }
                    builder
                        .emit_rdna4_vop1(op, 0, Src::Scalar(0))
                        .map_err(|e| e.to_string())
                } else {
                    if ops.len() != 2 {
                        return Err(format!("{} expects 2 operands", desc.mnemonic));
                    }
                    let dst = if desc.mnemonic == "v_readfirstlane_b32" {
                        parse_scalar(ops[0])?
                    } else {
                        parse_vgpr(ops[0])?
                    };
                    let s0 = parse_src(ops[1])?;
                    builder
                        .emit_rdna4_vop1(op, dst, s0)
                        .map_err(|e| e.to_string())
                }
            }
            Format::Vop2 => {
                let op = vop2_from_u16(desc.opcode)?;
                // Allow optional trailing implicit `vcc_lo` on `v_cndmask_b32` / `v_add_co_ci_u32`.
                if ops.len() < 3 || ops.len() > 4 {
                    return Err(format!("{} expects 3 operands", desc.mnemonic));
                }
                let vdst = parse_vgpr(ops[0])?;
                let s0 = parse_src(ops[1])?;
                let vsrc1 = parse_vgpr(ops[2])?;
                builder
                    .emit_rdna4_vop2(op, vdst, s0, vsrc1)
                    .map_err(|e| e.to_string())
            }
            Format::Vopc => {
                let op = vopc_from_u16(desc.opcode)?;
                // Accept either `v_cmp_lt_u32 vcc_lo, src0, vsrc1` OR `v_cmp_lt_u32 src0, vsrc1`.
                let (s0_tok, v1_tok) = if ops.len() == 3 {
                    let dst = parse_scalar(ops[0])?;
                    if dst != SGPR_VCC_LO {
                        return Err(format!(
                            "{} Wave32 VOPC destination must be vcc_lo",
                            desc.mnemonic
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
                let s0 = parse_src(s0_tok)?;
                let v1 = parse_vgpr(v1_tok)?;
                builder
                    .emit_rdna4_vopc(op, s0, v1)
                    .map_err(|e| e.to_string())
            }
            Format::Vop3 => {
                let op = vop3_from_u16(desc.opcode)?;
                let expected = 1 + desc.num_srcs as usize;
                if ops.len() != expected {
                    return Err(format!(
                        "{} expects {} operands",
                        desc.mnemonic, expected
                    ));
                }
                let vdst = if desc.mnemonic == "v_readlane_b32" {
                    parse_scalar(ops[0])?
                } else {
                    parse_vgpr(ops[0])?
                };
                let s0 = parse_src(ops[1])?;
                let s1 = parse_src(ops[2])?;
                let s2 = if desc.num_srcs == 3 {
                    Some(parse_src(ops[3])?)
                } else {
                    None
                };
                builder
                    .emit_rdna4_vop3(op, vdst, 0, s0, s1, s2)
                    .map_err(|e| e.to_string())
            }
            Format::Vop3p => {
                let op = vop3p_from_u16(desc.opcode)?;
                if ops.len() != 4 {
                    return Err(format!("{} expects `vdst, src0, src1, src2`", desc.mnemonic));
                }
                let vdst = parse_vgpr(ops[0])?;
                let s0 = parse_src(ops[1])?;
                let s1 = parse_src(ops[2])?;
                let s2 = parse_src(ops[3])?;
                builder
                    .emit_rdna4_vop3p(op, vdst, s0, s1, s2)
                    .map_err(|e| e.to_string())
            }
            Format::Vop3b => {
                let op = vop3_from_u16(desc.opcode)?;
                if ops.len() != 4 {
                    return Err(format!(
                        "{} expects `vdst, sdst, src0, src1`",
                        desc.mnemonic
                    ));
                }
                let vdst = parse_vgpr(ops[0])?;
                let sdst = parse_scalar(ops[1])?;
                let s0 = parse_src(ops[2])?;
                let s1 = parse_src(ops[3])?;
                builder
                    .emit_rdna4_vop3(op, vdst, sdst, s0, s1, None)
                    .map_err(|e| e.to_string())
            }
            Format::Wmma => {
                let op = wmma_from_u16(desc.opcode)?;
                if ops.len() != 4 {
                    return Err(format!(
                        "{} expects `vdst, vsrc0, vsrc1, vsrc2`",
                        desc.mnemonic
                    ));
                }
                let (vdst, dc) = parse_vgpr_range(ops[0])?;
                let (v0, c0) = parse_vgpr_range(ops[1])?;
                let (v1, c1) = parse_vgpr_range(ops[2])?;
                let (v2, c2) = parse_vgpr_range(ops[3])?;
                if dc != desc.dst_regs || c2 != desc.dst_regs {
                    return Err(format!(
                        "{} accumulator must be {} VGPRs",
                        desc.mnemonic, desc.dst_regs
                    ));
                }
                if c0 != desc.src_regs || c1 != desc.src_regs {
                    return Err(format!(
                        "{} A/B inputs must be {} VGPRs",
                        desc.mnemonic, desc.src_regs
                    ));
                }
                builder
                    .emit_rdna4_wmma(op, vdst, v0, v1, v2)
                    .map_err(|e| e.to_string())
            }
            Format::Vds => {
                let op = vds_from_u16(desc.opcode)?;
                let mut offset: u16 = 0;
                for (k, v) in &mods {
                    match *k {
                        "offset" => {
                            let ov = parse_i64(v)?;
                            if ov < 0 || ov > u16::MAX as i64 {
                                return Err(format!("DS offset out of u16 range: '{v}'"));
                            }
                            offset = ov as u16;
                        }
                        _ => return Err(format!("unknown DS modifier '{k}:{v}'")),
                    }
                }
                if desc.is_store {
                    if ops.len() != 2 {
                        return Err(format!("{} expects 2 operands", desc.mnemonic));
                    }
                    let vaddr = parse_vgpr(ops[0])?;
                    let (vdata, cnt) = parse_vgpr_range(ops[1])?;
                    if cnt != desc.src_regs {
                        return Err(format!(
                            "{} expects {} data VGPR(s), got {}",
                            desc.mnemonic, desc.src_regs, cnt
                        ));
                    }
                    builder
                        .emit_rdna4_vds(op, 0, vaddr, vdata, offset)
                        .map_err(|e| e.to_string())
                } else if desc.num_srcs == 2 {
                    if ops.len() != 3 {
                        return Err(format!("{} expects `vdst, vaddr, vdata`", desc.mnemonic));
                    }
                    let vdst = parse_vgpr(ops[0])?;
                    let vaddr = parse_vgpr(ops[1])?;
                    let vdata = parse_vgpr(ops[2])?;
                    builder
                        .emit_rdna4_vds(op, vdst, vaddr, vdata, offset)
                        .map_err(|e| e.to_string())
                } else {
                    if ops.len() != 2 {
                        return Err(format!("{} expects 2 operands", desc.mnemonic));
                    }
                    let (vdst, cnt) = parse_vgpr_range(ops[0])?;
                    if cnt != desc.dst_regs {
                        return Err(format!(
                            "{} expects {} dst VGPR(s), got {}",
                            desc.mnemonic, desc.dst_regs, cnt
                        ));
                    }
                    let vaddr = parse_vgpr(ops[1])?;
                    builder
                        .emit_rdna4_vds(op, vdst, vaddr, 0, offset)
                        .map_err(|e| e.to_string())
                }
            }
            Format::Vglobal => {
                let op = vglobal_from_u16(desc.opcode)?;
                if ops.len() != 3 {
                    return Err(format!("{} expects 3 operands", desc.mnemonic));
                }
                let (saddr, scnt) = parse_scalar_range(ops[2])?;
                if saddr != SGPR_NULL && scnt != 2 {
                    return Err(format!(
                        "{} saddr must be a 2-SGPR pair or 'off'",
                        desc.mnemonic
                    ));
                }
                let mut offset: i32 = 0;
                let mut scope = Scope::Cu;
                for (k, v) in &mods {
                    match *k {
                        "offset" => offset = parse_i64(v)? as i32,
                        "scope" => scope = parse_scope(v)?,
                        _ => return Err(format!("unknown VGLOBAL modifier '{k}:{v}'")),
                    }
                }
                let expected_vaddr_regs = if saddr == SGPR_NULL { 2 } else { 1 };
                if desc.is_store {
                    let (vaddr, acnt) = parse_vgpr_range(ops[0])?;
                    if acnt != expected_vaddr_regs {
                        return Err(format!(
                            "{} vaddr expects {} VGPR(s), got {}",
                            desc.mnemonic, expected_vaddr_regs, acnt
                        ));
                    }
                    let (vsrc, dcnt) = parse_vgpr_range(ops[1])?;
                    if dcnt != desc.src_regs {
                        return Err(format!(
                            "{} vsrc expects {} VGPR(s), got {}",
                            desc.mnemonic, desc.src_regs, dcnt
                        ));
                    }
                    builder
                        .emit_rdna4_vglobal(op, 0, vaddr, vsrc, saddr, offset, scope)
                        .map_err(|e| e.to_string())
                } else {
                    let (vdst, dcnt) = parse_vgpr_range(ops[0])?;
                    if dcnt != desc.dst_regs {
                        return Err(format!(
                            "{} vdst expects {} VGPR(s), got {}",
                            desc.mnemonic, desc.dst_regs, dcnt
                        ));
                    }
                    let (vaddr, acnt) = parse_vgpr_range(ops[1])?;
                    if acnt != expected_vaddr_regs {
                        return Err(format!(
                            "{} vaddr expects {} VGPR(s), got {}",
                            desc.mnemonic, expected_vaddr_regs, acnt
                        ));
                    }
                    builder
                        .emit_rdna4_vglobal(op, vdst, vaddr, 0, saddr, offset, scope)
                        .map_err(|e| e.to_string())
                }
            }
        })();

        emit_res.map_err(|msg| AsmError::new(line_no, msg))?;
    }

    let bc = builder.finalize();
    // Validate lowering early (catches undefined labels, invalid literal combos, etc.).
    rdna4::lower_to_words(&bc).map_err(|e: IsaError| AsmError::new(0, e.to_string()))?;
    Ok(bc)
}

fn sopp_from_u16(v: u16) -> Result<SoppOp, String> {
    crate::decode_sopp_op(v).map_err(|e| e.to_string())
}
fn sop1_from_u16(v: u16) -> Result<Sop1Op, String> {
    crate::decode_sop1_op(v).map_err(|e| e.to_string())
}
fn sop2_from_u16(v: u16) -> Result<Sop2Op, String> {
    crate::decode_sop2_op(v).map_err(|e| e.to_string())
}
fn sopc_from_u16(v: u16) -> Result<SopcOp, String> {
    crate::decode_sopc_op(v).map_err(|e| e.to_string())
}
fn smem_from_u16(v: u16) -> Result<SmemOp, String> {
    crate::decode_smem_op(v).map_err(|e| e.to_string())
}
fn vop1_from_u16(v: u16) -> Result<Vop1Op, String> {
    crate::decode_vop1_op(v).map_err(|e| e.to_string())
}
fn vop2_from_u16(v: u16) -> Result<Vop2Op, String> {
    crate::decode_vop2_op(v).map_err(|e| e.to_string())
}
fn vopc_from_u16(v: u16) -> Result<VopcOp, String> {
    crate::decode_vopc_op(v).map_err(|e| e.to_string())
}
fn vop3_from_u16(v: u16) -> Result<Vop3Op, String> {
    crate::decode_vop3_op(v).map_err(|e| e.to_string())
}
fn vop3p_from_u16(v: u16) -> Result<Vop3pOp, String> {
    crate::decode_vop3p_op(v).map_err(|e| e.to_string())
}
fn wmma_from_u16(v: u16) -> Result<WmmaOp, String> {
    crate::decode_wmma_op(v).map_err(|e| e.to_string())
}
fn vds_from_u16(v: u16) -> Result<VdsOp, String> {
    crate::decode_vds_op(v).map_err(|e| e.to_string())
}
fn vglobal_from_u16(v: u16) -> Result<VglobalOp, String> {
    crate::decode_vglobal_op(v).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assemble_disassemble_reassemble_roundtrip() {
        let src = r#"
            .arch gfx1201
            .lds 4096

            ; Multi-workgroup bounds-checked FP32 vector_add
            s_load_b128      s[4:7], s[0:1], 0x0 scope:SCOPE_SYS
            s_load_b128      s[8:11], s[0:1], 0x10 scope:SCOPE_SYS
            s_wait_kmcnt     0
            v_mad_u32_u24    v1, ttmp9, 64, v0
            v_mov_b32        v2, s10
            v_cmp_lt_u32     vcc_lo, v1, v2
            s_and_saveexec_b32 s3, vcc_lo
            s_cbranch_execz  done
            v_lshlrev_b32    v2, 2, v1
            global_load_b32  v3, v2, s[4:5] scope:SCOPE_SYS
            global_load_b32  v4, v2, s[6:7] scope:SCOPE_SYS
            s_wait_loadcnt   0
            v_add_f32        v5, v3, v4
            global_store_b32 v2, v5, s[8:9] scope:SCOPE_SYS
            s_wait_storecnt  0
        done:
            s_endpgm
        "#;

        let bc1 = assemble(src, None).unwrap();
        let (words1, vgprs1, lds1, _) = rdna4::lower_to_words(&bc1).unwrap();
        assert_eq!(vgprs1, 6);
        assert_eq!(lds1, 4096);

        // Disassemble -> strip address prefixes -> re-assemble -> assert bit-for-bit identical!
        let decoded = rdna4::disassemble(&words1).unwrap();
        let re_src: String = decoded
            .iter()
            .map(|d| d.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let bc2 = assemble(&re_src, Some(Arch::Rdna4Gfx1201)).unwrap();
        let (words2, _, _, _) = rdna4::lower_to_words(&bc2).unwrap();
        assert_eq!(words1, words2, "round-trip mismatch:\n{re_src}");
    }

    #[test]
    fn assemble_wmma_and_lds_and_golden_bytes() {
        let src = r#"
            .arch rdna4
            ds_load_b32 v255, v255 offset:4
            ds_store_b64 v1, v[2:3]
            v_wmma_f32_16x16x16_f16 v[8:15], v[0:3], v[4:7], v[8:15]
            v_wmma_f32_16x16x16_bf16 v[8:15], v[0:3], v[4:7], v[8:15]
            v_mov_b32 v255, 0xaf123456
            global_store_b32 v3, v1, s[2:3] offset:16
            s_barrier_signal -2
            s_barrier_wait 0xffff
            s_endpgm
        "#;
        let bc = assemble(src, None).unwrap();
        let (words, vgprs, _, _) = rdna4::lower_to_words(&bc).unwrap();
        assert_eq!(vgprs, 256);

        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let expected: Vec<u8> = vec![
            // ds_load_b32 v255, v255 offset:4
            0x04, 0x00, 0xd8, 0xd8, 0xff, 0x00, 0x00, 0xff,
            // ds_store_b64 v1, v[2:3]
            0x00, 0x00, 0x34, 0xd9, 0x01, 0x02, 0x00, 0x00,
            // v_wmma_f32_16x16x16_f16 v[8:15], v[0:3], v[4:7], v[8:15]
            0x08, 0x40, 0x40, 0xcc, 0x00, 0x09, 0x22, 0x1c,
            // v_wmma_f32_16x16x16_bf16 v[8:15], v[0:3], v[4:7], v[8:15]
            0x08, 0x40, 0x41, 0xcc, 0x00, 0x09, 0x22, 0x1c,
            // v_mov_b32 v255, 0xaf123456
            0xff, 0x02, 0xfe, 0x7f, 0x56, 0x34, 0x12, 0xaf,
            // global_store_b32 v3, v1, s[2:3] offset:16
            0x02, 0x80, 0x06, 0xee, 0x00, 0x00, 0x80, 0x00, 0x03, 0x10, 0x00, 0x00,
            // s_barrier_signal -2
            0xc2, 0x4e, 0x80, 0xbe,
            // s_barrier_wait 0xffff
            0xff, 0xff, 0x94, 0xbf,
            // s_endpgm
            0x00, 0x00, 0xb0, 0xbf,
        ];
        assert_eq!(bytes, expected);

        // Full disassemble -> re-assemble round-trip
        let decoded = rdna4::disassemble(&words).unwrap();
        let re_src: String = decoded
            .iter()
            .map(|d| d.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let bc2 = assemble(&re_src, Some(Arch::Rdna4Gfx1201)).unwrap();
        let (words2, _, _, _) = rdna4::lower_to_words(&bc2).unwrap();
        assert_eq!(words, words2);
    }

    #[test]
    fn reports_line_number_on_syntax_error() {
        let src = ".arch gfx1201\ns_nop 0\nv_add_f32 v0, v1, s2\n";
        let err = assemble(src, None).unwrap_err();
        assert_eq!(err.line, 3);
        assert!(err.message.contains("VGPR"));
    }

    #[test]
    fn assemble_inference_fp16_sub32_and_wave_ops_golden() {
        let src = r#"
            .arch gfx1201
            .wg_dims 2
            .tid_dims 2
            global_load_u8 v1, v0, s[0:1] offset:-64
            global_load_u16 v1, v0, s[0:1] offset:-64
            global_store_b16 v0, v2, s[0:1] offset:-64
            v_cvt_f32_f16 v5, v1
            v_cvt_f16_f32 v5, v1
            v_readfirstlane_b32 s5, v1
            v_readlane_b32 s5, v1, s2
            v_dot2_f32_f16 v5, v1, v2, s3
            v_dot2_f32_bf16 v5, v1, v2, s3
            ds_swizzle_b32 v8, v2 offset:0x401f
            ds_bpermute_b32 v255, v255, v255 offset:4
            s_add_co_i32 s0, s1, s2
            s_sub_co_i32 s0, s1, s2
            s_endpgm
        "#;
        let bc = assemble(src, None).unwrap();
        let lowered = rdna4::lower_detailed(&bc).unwrap();
        // Verify .wg_dims 2 (TGID_Y) and .tid_dims 2 (TIDIG=1) are recorded in flags.
        assert_eq!(
            lowered.kernel_flags,
            rdna4::KERNEL_FLAG_TGID_Y | (1 << rdna4::KERNEL_FLAG_TIDIG_SHIFT)
        );

        let bytes: Vec<u8> = lowered
            .words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let expected: Vec<u8> = vec![
            // global_load_u8 v1, v0, s[0:1] offset:-64
            0x00, 0x00, 0x04, 0xee, 0x01, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xff, 0xff,
            // global_load_u16 v1, v0, s[0:1] offset:-64
            0x00, 0x80, 0x04, 0xee, 0x01, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xff, 0xff,
            // global_store_b16 v0, v2, s[0:1] offset:-64
            0x00, 0x40, 0x06, 0xee, 0x00, 0x00, 0x00, 0x01, 0x00, 0xc0, 0xff, 0xff,
            // v_cvt_f32_f16_e32 v5, v1
            0x01, 0x17, 0x0a, 0x7e,
            // v_cvt_f16_f32_e32 v5, v1
            0x01, 0x15, 0x0a, 0x7e,
            // v_readfirstlane_b32 s5, v1
            0x01, 0x05, 0x0a, 0x7e,
            // v_readlane_b32 s5, v1, s2
            0x05, 0x00, 0x60, 0xd7, 0x01, 0x05, 0x00, 0x02,
            // v_dot2_f32_f16 v5, v1, v2, s3
            0x05, 0x40, 0x13, 0xcc, 0x01, 0x05, 0x0e, 0x18,
            // v_dot2_f32_bf16 v5, v1, v2, s3
            0x05, 0x40, 0x1a, 0xcc, 0x01, 0x05, 0x0e, 0x18,
            // ds_swizzle_b32 v8, v2 offset:0x401f
            0x1f, 0x40, 0xd4, 0xd8, 0x02, 0x00, 0x00, 0x08,
            // ds_bpermute_b32 v255, v255, v255 offset:4
            0x04, 0x00, 0xcc, 0xda, 0xff, 0xff, 0x00, 0xff,
            // s_add_co_i32 s0, s1, s2
            0x01, 0x02, 0x00, 0x81,
            // s_sub_co_i32 s0, s1, s2
            0x01, 0x02, 0x80, 0x81,
            // s_endpgm
            0x00, 0x00, 0xb0, 0xbf,
        ];
        assert_eq!(bytes, expected);

        // Full disassemble -> re-assemble round-trip
        let decoded = rdna4::disassemble(&lowered.words).unwrap();
        let re_src: String = decoded
            .iter()
            .map(|d| d.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let bc2 = assemble(&re_src, Some(Arch::Rdna4Gfx1201)).unwrap();
        let l2 = rdna4::lower_detailed(&bc2).unwrap();
        assert_eq!(lowered.words, l2.words, "round-trip mismatch:\n{re_src}");
    }
}
