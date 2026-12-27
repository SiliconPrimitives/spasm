//! Full table-driven text assembler for `spasm` (complete RDNA4 / GFX12 ISA -> bytecode).
//!
//! Covers all 24 GFX12 encoding formats (~1,264 distinct instructions):
//! `SOPP`, `SOP1`, `SOP2`, `SOPC`, `SOPK`, `SMEM`, `VOP1`, `VOP2`, `VOPC`, `VOP3`, `VOP3_SDST`,
//! `VOP3P` (packed/dot/WMMA/SWMMAC), `VOPD` dual-issue (`::`), `VINTERP`, `VDSDIR`, `VDS`,
//! `VFLAT`, `VGLOBAL`, `VSCRATCH`, `VBUFFER` (MUBUF/MTBUF), `VIMAGE`, `VSAMPLE`, and `VEXPORT`,
//! including True16 `.l`/`.h`, DPP8/DPP16, and VOP3/VOP3P modifiers.

use crate::rdna4::encode_full::{
    self, DppExt, EncodedInst, Vop3Mods, Vop3pMods, PREF_VFLAT, PREF_VGLOBAL, PREF_VSCRATCH,
};
use crate::rdna4::isa_gen::{
    lookup_full_by_mnemonic, lookup_vopd, EncFmt, FullInstDesc, OpKind, OpRole, FLAG_BRANCH,
    FLAG_IS_ATOMIC, FLAG_TRUE16, FLAG_VOP3P_HI_DEFAULT,
};
use crate::rdna4::operand::{
    parse_img_dim, parse_th, Scope, Src, SGPR_EXEC_HI, SGPR_EXEC_LO, SGPR_M0, SGPR_NULL,
    SGPR_TTMP0, SGPR_VCC_HI, SGPR_VCC_LO, SRC_EXECZ, SRC_PRIVATE_BASE, SRC_PRIVATE_LIMIT, SRC_SCC,
    SRC_SHARED_BASE, SRC_SHARED_LIMIT, SRC_VCCZ,
};
use crate::asm_rdna35;
use crate::{Arch, Builder, IsaError};
use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLoc {
    pub file: Option<String>,
    pub line: usize,
    pub context: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AsmError {
    pub line: usize,
    pub file: Option<String>,
    pub message: String,
    pub trace: Vec<SourceLoc>,
}

impl AsmError {
    pub(crate) fn new(line: usize, msg: impl Into<String>) -> Self {
        Self {
            line,
            file: None,
            message: msg.into(),
            trace: Vec::new(),
        }
    }

    pub(crate) fn with_origin(
        file: Option<String>,
        line: usize,
        msg: impl Into<String>,
        trace: Vec<SourceLoc>,
    ) -> Self {
        Self {
            line,
            file,
            message: msg.into(),
            trace,
        }
    }

    /// Format this error substituting `root_file` for any top-level (`file: None`) locations.
    pub fn format_with_root(&self, root_file: &str) -> String {
        let mut out = String::new();
        match (&self.file, self.line) {
            (Some(f), l) if l > 0 => out.push_str(&format!("{f}:{l}: {}", self.message)),
            (Some(f), _) => out.push_str(&format!("{f}: {}", self.message)),
            (None, l) if l > 0 => out.push_str(&format!("{root_file}:{l}: {}", self.message)),
            (None, _) => out.push_str(&format!("{root_file}: {}", self.message)),
        }
        for frame in self.trace.iter().rev() {
            let fname = frame.file.as_deref().unwrap_or(root_file);
            match &frame.context {
                Some(ctx) => out.push_str(&format!("\n  from {fname}:{} ({ctx})", frame.line)),
                None => out.push_str(&format!("\n  from {fname}:{}", frame.line)),
            }
        }
        out
    }
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.file, self.line) {
            (Some(file), l) if l > 0 => write!(f, "{file}:{l}: {}", self.message)?,
            (Some(file), _) => write!(f, "{file}: {}", self.message)?,
            (None, l) if l > 0 => write!(f, "line {l}: {}", self.message)?,
            (None, _) => write!(f, "{}", self.message)?,
        }
        for frame in self.trace.iter().rev() {
            match (&frame.file, &frame.context) {
                (Some(file), Some(ctx)) => {
                    write!(f, "\n  from {file}:{} ({ctx})", frame.line)?
                }
                (Some(file), None) => write!(f, "\n  from {file}:{}", frame.line)?,
                (None, Some(ctx)) => write!(f, "\n  from line {} ({ctx})", frame.line)?,
                (None, None) => write!(f, "\n  from line {}", frame.line)?,
            }
        }
        Ok(())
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
        "rdna35" | "rdna3.5" | "gfx115" | "gfx1150" => Some(Arch::Rdna35Gfx1150),
        "gfx1151" => Some(Arch::Rdna35Gfx1151),
        "gfx1152" => Some(Arch::Rdna35Gfx1152),
        "gfx1153" => Some(Arch::Rdna35Gfx1153),
        "gfx1200" => Some(Arch::Rdna4Gfx1200),
        "rdna4" | "gfx12" | "gfx1201" => Some(Arch::Rdna4Gfx1201),
        _ => None,
    }
}

pub(crate) fn parse_i64(s: &str) -> Result<i64, String> {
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

pub(crate) fn parse_u32_lit(s: &str) -> Result<u32, String> {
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

pub(crate) fn reg_count(bits: u16) -> u8 {
    if bits <= 32 {
        1
    } else {
        bits.div_ceil(32) as u8
    }
}

/// Parse a VGPR (`v0`..`v255`), optional `.l`/`.h` True16 suffix, or VGPR range (`v[lo:hi]`).
/// Returns `(base, count, is_hi)`.
pub(crate) fn parse_vgpr_full(tok: &str) -> Result<(u8, u8, bool), String> {
    let t = tok.trim();
    let (core, is_hi) = if let Some(c) = t.strip_suffix(".h") {
        (c, true)
    } else if let Some(c) = t.strip_suffix(".l") {
        (c, false)
    } else {
        (t, false)
    };
    if let Some(inner) = core.strip_prefix("v[").and_then(|s| s.strip_suffix(']')) {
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
        Ok((lo as u8, (hi - lo + 1) as u8, is_hi))
    } else if let Some(num) = core.strip_prefix('v') {
        let idx: u16 = num
            .parse()
            .map_err(|_| format!("invalid VGPR '{t}'"))?;
        if idx > 255 {
            return Err(format!("VGPR out of bounds: '{t}'"));
        }
        Ok((idx as u8, 1, is_hi))
    } else {
        Err(format!("expected VGPR, got '{t}'"))
    }
}

pub(crate) fn parse_vgpr_range(tok: &str) -> Result<(u8, u8), String> {
    let (base, cnt, _) = parse_vgpr_full(tok)?;
    Ok((base, cnt))
}

pub(crate) fn parse_vgpr(tok: &str) -> Result<u8, String> {
    let (base, count, _) = parse_vgpr_full(tok)?;
    if count != 1 {
        return Err(format!("expected single VGPR, got range '{tok}'"));
    }
    Ok(base)
}

/// Parse a VGPR for a True16 32-bit operand (`v0..v127` with `.l`/`.h` -> bit 7).
/// Returns `(encoded_byte, vgpr_count)`.
pub(crate) fn parse_vgpr_e32_operand(tok: &str, bits: u16, is_t16: bool) -> Result<(u8, u16), String> {
    let (base, cnt, is_hi) = parse_vgpr_full(tok)?;
    let expected = reg_count(bits);
    if cnt != expected && !(expected > 1 && cnt == 1) {
        return Err(format!(
            "expected {expected} VGPR(s), got {cnt} in '{tok}'"
        ));
    }
    if is_t16 && bits == 16 {
        if base > 127 {
            return Err(format!(
                "True16 32-bit VGPR '{tok}' exceeds v127 (use `_e64` for v128..v255)"
            ));
        }
        let enc = base | if is_hi { 0x80 } else { 0 };
        Ok((enc, base as u16 + 1))
    } else {
        Ok((base, base as u16 + cnt as u16))
    }
}

/// Parse an SGPR / special scalar reg or range (`s[0:1]`, `s4`, `vcc_lo`, `null`, `off`, `ttmp9`, `src_scc`, ...).
pub(crate) fn parse_scalar_range(tok: &str) -> Result<(u8, u8), String> {
    let t = tok.trim();
    match t {
        "vcc" | "vcc_lo" => return Ok((SGPR_VCC_LO, 1)),
        "vcc_hi" => return Ok((SGPR_VCC_HI, 1)),
        "null" | "off" => return Ok((SGPR_NULL, 1)),
        "m0" => return Ok((SGPR_M0, 1)),
        "exec" | "exec_lo" => return Ok((SGPR_EXEC_LO, 1)),
        "exec_hi" => return Ok((SGPR_EXEC_HI, 1)),
        "src_shared_base" => return Ok((SRC_SHARED_BASE, 1)),
        "src_shared_limit" => return Ok((SRC_SHARED_LIMIT, 1)),
        "src_private_base" => return Ok((SRC_PRIVATE_BASE, 1)),
        "src_private_limit" => return Ok((SRC_PRIVATE_LIMIT, 1)),
        "src_vccz" => return Ok((SRC_VCCZ, 1)),
        "src_execz" => return Ok((SRC_EXECZ, 1)),
        "src_scc" => return Ok((SRC_SCC, 1)),
        _ => {}
    }
    if let Some(inner) = t.strip_prefix("ttmp[").and_then(|s| s.strip_suffix(']')) {
        let (lo_s, hi_s) = inner
            .split_once(':')
            .ok_or_else(|| format!("invalid ttmp range '{t}'"))?;
        let lo: u8 = lo_s
            .parse()
            .map_err(|_| format!("invalid ttmp index in '{t}'"))?;
        let hi: u8 = hi_s
            .parse()
            .map_err(|_| format!("invalid ttmp index in '{t}'"))?;
        if lo > hi || hi > 15 {
            return Err(format!("ttmp range out of bounds: '{t}'"));
        }
        return Ok((SGPR_TTMP0 + lo, hi - lo + 1));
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

pub(crate) fn parse_scalar(tok: &str) -> Result<u8, String> {
    let (base, count) = parse_scalar_range(tok)?;
    if count != 1 {
        return Err(format!("expected single SGPR, got range '{tok}'"));
    }
    Ok(base)
}

/// Strip optional `-`/`neg(...)` and `|...|`/`abs(...)` wrappers from a source operand token.
pub(crate) fn strip_src_mods(tok: &str) -> (&str, bool, bool) {
    let mut s = tok.trim();
    let mut neg = false;
    let mut abs = false;

    if let Some(inner) = s.strip_prefix("neg(").and_then(|x| x.strip_suffix(')')) {
        neg = true;
        s = inner.trim();
    } else if let Some(rest) = s.strip_prefix('-') {
        // Distinguish negative numeric literals (`-1`, `-0.5`, `-0x10`) from `-v1` / `-|v1|` / `-s2`.
        let first = rest.as_bytes().first().copied().unwrap_or(0);
        if !first.is_ascii_digit() && first != b'.' {
            neg = true;
            s = rest.trim();
        }
    }

    if let Some(inner) = s.strip_prefix("abs(").and_then(|x| x.strip_suffix(')')) {
        abs = true;
        s = inner.trim();
    } else if let Some(inner) = s.strip_prefix('|').and_then(|x| x.strip_suffix('|')) {
        abs = true;
        s = inner.trim();
    }

    (s, abs, neg)
}

/// Parse a 9-bit source operand (VGPR, VGPR range, SGPR, SGPR range, special scalar, or literal).
/// Returns `(Src, is_hi_t16, vgpr_count)`.
pub(crate) fn parse_src_full(tok: &str, bits: u16, is_t16_e32: bool) -> Result<(Src, bool, u16), String> {
    let t = tok.trim();
    if let Ok((v, cnt, is_hi)) = parse_vgpr_full(t) {
        if is_t16_e32 && bits == 16 {
            if v > 127 {
                return Err(format!(
                    "True16 32-bit VGPR '{t}' exceeds v127 (use `_e64` for v128..v255)"
                ));
            }
            let enc = v | if is_hi { 0x80 } else { 0 };
            return Ok((Src::Vgpr(enc), is_hi, v as u16 + 1));
        }
        return Ok((Src::Vgpr(v), is_hi, v as u16 + cnt as u16));
    }
    if let Ok((s, _cnt)) = parse_scalar_range(t) {
        return Ok((Src::Scalar(s), false, 0));
    }
    let lit = parse_u32_lit(t)?;
    Ok((Src::Literal(lit), false, 0))
}

pub(crate) fn parse_scalar_src(tok: &str, bits: u16) -> Result<Src, String> {
    let (src, _, _) = parse_src_full(tok, bits, false)?;
    if matches!(src, Src::Vgpr(_)) {
        return Err(format!("scalar operand cannot be VGPR '{tok}'"));
    }
    Ok(src)
}

fn parse_scope(val: &str) -> Result<Scope, String> {
    match val.to_ascii_uppercase().as_str() {
        "SCOPE_CU" | "CU" | "0" => Ok(Scope::Cu),
        "SCOPE_SE" | "SE" | "1" => Ok(Scope::Se),
        "SCOPE_DEV" | "DEV" | "2" => Ok(Scope::Dev),
        "SCOPE_SYS" | "SYS" | "3" => Ok(Scope::Sys),
        _ => Err(format!("unknown scope '{val}'")),
    }
}

pub(crate) fn parse_bit_list(val: &str, max_len: usize) -> Result<(u8, usize), String> {
    let inner = val
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected bracketed bit list, got '{val}'"))?;
    let mut mask = 0u8;
    let mut count = 0usize;
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let b: u8 = p
            .parse()
            .map_err(|_| format!("invalid bit '{p}' in '{val}'"))?;
        if b > 1 || count >= max_len {
            return Err(format!("invalid bit list '{val}'"));
        }
        mask |= b << count;
        count += 1;
    }
    Ok((mask, count))
}

fn parse_u8_list<const N: usize>(val: &str, max_val: u8) -> Result<[u8; N], String> {
    let inner = val
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected bracketed list, got '{val}'"))?;
    let mut out = [0u8; N];
    let mut count = 0usize;
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if count >= N {
            return Err(format!("expected {N} elements in '{val}'"));
        }
        let v: u8 = p
            .parse()
            .map_err(|_| format!("invalid integer '{p}' in '{val}'"))?;
        if v > max_val {
            return Err(format!("value {v} out of range 0..={max_val} in '{val}'"));
        }
        out[count] = v;
        count += 1;
    }
    if count != N {
        return Err(format!("expected {N} elements in '{val}', got {count}"));
    }
    Ok(out)
}

pub(crate) fn parse_attr(tok: &str) -> Result<(u8, u8), String> {
    let t = tok.trim();
    let rest = t
        .strip_prefix("attr")
        .ok_or_else(|| format!("expected attrN.x/y/z/w, got '{t}'"))?;
    let (num_s, ch_s) = rest
        .split_once('.')
        .ok_or_else(|| format!("expected attrN.x/y/z/w, got '{t}'"))?;
    let attr: u8 = num_s
        .parse()
        .map_err(|_| format!("invalid attr index in '{t}'"))?;
    if attr > 63 {
        return Err(format!("attr index out of range 0..63 in '{t}'"));
    }
    let chan = match ch_s {
        "x" | "0" => 0,
        "y" | "1" => 1,
        "z" | "2" => 2,
        "w" | "3" => 3,
        _ => return Err(format!("invalid attr channel '{ch_s}' in '{t}'")),
    };
    Ok((attr, chan))
}

pub(crate) fn parse_export_tgt(tok: &str) -> Result<u8, String> {
    let t = tok.trim().to_ascii_lowercase();
    if let Ok(v) = parse_i64(&t) {
        if (0..=63).contains(&v) {
            return Ok(v as u8);
        }
    }
    if let Some(n) = t.strip_prefix("mrt") {
        if n == "z" {
            return Ok(8);
        }
        if let Ok(idx) = n.parse::<u8>() {
            if idx <= 7 {
                return Ok(idx);
            }
        }
    }
    if let Some(n) = t.strip_prefix("pos") {
        if let Ok(idx) = n.parse::<u8>() {
            if idx <= 3 {
                return Ok(12 + idx);
            }
        }
    }
    if let Some(n) = t.strip_prefix("param") {
        if let Ok(idx) = n.parse::<u8>() {
            if idx <= 31 {
                return Ok(32 + idx);
            }
        }
    }
    match t.as_str() {
        "null" => Ok(9),
        "prim" => Ok(20),
        "dual_src_blend0" => Ok(21),
        "dual_src_blend1" => Ok(22),
        _ => Err(format!("unknown export target '{tok}'")),
    }
}

pub(crate) fn parse_hwreg_or_simm16(tok: &str) -> Result<u16, String> {
    let t = tok.trim();
    if let Some(inner) = t.strip_prefix("hwreg(").and_then(|s| s.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.is_empty() || parts.len() > 3 {
            return Err(format!("invalid hwreg syntax '{t}'"));
        }
        let id = parse_i64(parts[0])? as u16;
        let offset = if parts.len() >= 2 {
            parse_i64(parts[1])? as u16
        } else {
            0
        };
        let size = if parts.len() >= 3 {
            parse_i64(parts[2])? as u16
        } else {
            32
        };
        if id > 63 || offset > 31 || size == 0 || size > 32 {
            return Err(format!("hwreg field out of range in '{t}'"));
        }
        return Ok((id & 0x3F) | ((offset & 0x1F) << 6) | (((size - 1) & 0x1F) << 11));
    }
    let v = parse_i64(t)?;
    if v < i16::MIN as i64 || v > u16::MAX as i64 {
        return Err(format!("16-bit immediate out of range: '{t}'"));
    }
    Ok(v as u16)
}

fn parse_img_vaddr(tok: &str) -> Result<([u8; 5], u16), String> {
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
                return Err(format!("too many image vaddr registers in '{t}'"));
            }
            let (v, cnt) = parse_vgpr_range(p)?;
            out[idx] = v;
            max_v = max_v.max(v as u16 + cnt as u16);
            idx += 1;
        }
        Ok((out, max_v))
    } else {
        let (base, cnt) = parse_vgpr_range(t)?;
        if cnt > 5 {
            return Err(format!("image vaddr range too wide: '{t}'"));
        }
        for k in 0..cnt as usize {
            out[k] = base + k as u8;
        }
        Ok((out, base as u16 + cnt as u16))
    }
}

fn is_bare_modifier(tok: &str) -> bool {
    matches!(
        tok,
        "clamp"
            | "nv"
            | "sve"
            | "idxen"
            | "offen"
            | "tfe"
            | "unorm"
            | "r128"
            | "d16"
            | "a16"
            | "lwe"
            | "done"
            | "row_en"
            | "row_mirror"
            | "row_half_mirror"
            | "glc"
            | "slc"
            | "dlc"
            | "gds"
    )
}

fn is_kv_modifier(tok: &str) -> Option<(&str, &str)> {
    // A `key:value` modifier has `:` BEFORE any `[` or `(` (distinguishing `op_sel:[0,1]` from `v[0:3]`).
    let colon = tok.find(':')?;
    let key = &tok[..colon];
    if key.is_empty() || key.contains('[') || key.contains('(') || key.contains('|') {
        return None;
    }
    Some((key, &tok[colon + 1..]))
}

/// Split positional comma-separated operands from trailing `key:value` and bare flag modifiers,
/// preserving bracketed lists (`v[0:3]`, `[v4, v5]`, `op_sel:[0,1]`, `quad_perm:[3,2,1,0]`)
/// and parenthesized expressions (`hwreg(1,0,32)`, `abs(v1)`).
pub(crate) fn split_operands_and_modifiers<'a>(rest: &'a str) -> (Vec<&'a str>, Vec<(&'a str, &'a str)>) {
    let mut positionals = Vec::new();
    let mut modifiers = Vec::new();
    let rest = rest.trim();
    if rest.is_empty() {
        return (positionals, modifiers);
    }

    // Step 1: split on top-level commas (bracket/paren depth == 0).
    let mut comma_parts = Vec::new();
    let mut depth_sq = 0usize;
    let mut depth_pa = 0usize;
    let mut seg_start = 0usize;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '[' => depth_sq += 1,
            ']' => depth_sq = depth_sq.saturating_sub(1),
            '(' => depth_pa += 1,
            ')' => depth_pa = depth_pa.saturating_sub(1),
            ',' if depth_sq == 0 && depth_pa == 0 => {
                comma_parts.push(rest[seg_start..idx].trim());
                seg_start = idx + 1;
            }
            _ => {}
        }
    }
    comma_parts.push(rest[seg_start..].trim());

    for (idx, part) in comma_parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx + 1 < comma_parts.len() {
            positionals.push(*part);
        } else {
            // Split last comma segment on top-level whitespace (respecting `[...]` and `(...)`).
            let mut tokens = Vec::new();
            let mut d_sq = 0usize;
            let mut d_pa = 0usize;
            let mut tok_start: Option<usize> = None;
            for (i, ch) in part.char_indices() {
                match ch {
                    '[' => {
                        if tok_start.is_none() {
                            tok_start = Some(i);
                        }
                        d_sq += 1;
                    }
                    ']' => d_sq = d_sq.saturating_sub(1),
                    '(' => {
                        if tok_start.is_none() {
                            tok_start = Some(i);
                        }
                        d_pa += 1;
                    }
                    ')' => d_pa = d_pa.saturating_sub(1),
                    c if c.is_whitespace() && d_sq == 0 && d_pa == 0 => {
                        if let Some(st) = tok_start.take() {
                            tokens.push(&part[st..i]);
                        }
                    }
                    _ => {
                        if tok_start.is_none() {
                            tok_start = Some(i);
                        }
                    }
                }
            }
            if let Some(st) = tok_start {
                tokens.push(&part[st..]);
            }

            for (tok_idx, tok) in tokens.into_iter().enumerate() {
                if let Some((k, v)) = is_kv_modifier(tok) {
                    modifiers.push((k, v));
                } else if tok_idx > 0 && is_bare_modifier(tok) {
                    modifiers.push((tok, ""));
                } else {
                    positionals.push(tok);
                }
            }
        }
    }
    (positionals, modifiers)
}

#[derive(Default)]
pub(crate) struct ParsedDppMods {
    pub(crate) has_dpp: bool,
    pub(crate) is_dpp8: bool,
    pub(crate) lanes: [u8; 8],
    pub(crate) dpp_ctrl: u16,
    pub(crate) row_mask: u8,
    pub(crate) bank_mask: u8,
    pub(crate) bound_ctrl: bool,
    pub(crate) fi: bool,
}

impl ParsedDppMods {
    pub(crate) fn new() -> Self {
        Self {
            row_mask: 0xF,
            bank_mask: 0xF,
            ..Default::default()
        }
    }

    pub(crate) fn try_consume(&mut self, k: &str, v: &str) -> Result<bool, String> {
        match k {
            "dpp8" => {
                self.has_dpp = true;
                self.is_dpp8 = true;
                self.lanes = parse_u8_list::<8>(v, 7)?;
                Ok(true)
            }
            "quad_perm" => {
                self.has_dpp = true;
                let q = parse_u8_list::<4>(v, 3)?;
                self.dpp_ctrl = (q[0] as u16)
                    | ((q[1] as u16) << 2)
                    | ((q[2] as u16) << 4)
                    | ((q[3] as u16) << 6);
                Ok(true)
            }
            "row_shl" => {
                self.has_dpp = true;
                let n = parse_i64(v)?;
                if !(1..=15).contains(&n) {
                    return Err(format!("row_shl must be 1..=15, got '{v}'"));
                }
                self.dpp_ctrl = 0x100 + n as u16;
                Ok(true)
            }
            "row_shr" => {
                self.has_dpp = true;
                let n = parse_i64(v)?;
                if !(1..=15).contains(&n) {
                    return Err(format!("row_shr must be 1..=15, got '{v}'"));
                }
                self.dpp_ctrl = 0x110 + n as u16;
                Ok(true)
            }
            "row_ror" => {
                self.has_dpp = true;
                let n = parse_i64(v)?;
                if !(1..=15).contains(&n) {
                    return Err(format!("row_ror must be 1..=15, got '{v}'"));
                }
                self.dpp_ctrl = 0x120 + n as u16;
                Ok(true)
            }
            "row_mirror" => {
                self.has_dpp = true;
                self.dpp_ctrl = 0x140;
                Ok(true)
            }
            "row_half_mirror" => {
                self.has_dpp = true;
                self.dpp_ctrl = 0x141;
                Ok(true)
            }
            "row_share" => {
                self.has_dpp = true;
                let n = parse_i64(v)?;
                if !(0..=15).contains(&n) {
                    return Err(format!("row_share must be 0..=15, got '{v}'"));
                }
                self.dpp_ctrl = 0x150 + n as u16;
                Ok(true)
            }
            "row_xmask" => {
                self.has_dpp = true;
                let n = parse_i64(v)?;
                if !(0..=15).contains(&n) {
                    return Err(format!("row_xmask must be 0..=15, got '{v}'"));
                }
                self.dpp_ctrl = 0x160 + n as u16;
                Ok(true)
            }
            "dpp_ctrl" => {
                self.has_dpp = true;
                let n = parse_i64(v)?;
                if !(0..=0x1FF).contains(&n) {
                    return Err(format!("dpp_ctrl out of range 0..=0x1ff: '{v}'"));
                }
                self.dpp_ctrl = n as u16;
                Ok(true)
            }
            "row_mask" => {
                let n = parse_i64(v)?;
                if !(0..=0xF).contains(&n) {
                    return Err(format!("row_mask out of range 0..=0xf: '{v}'"));
                }
                self.row_mask = n as u8;
                Ok(true)
            }
            "bank_mask" => {
                let n = parse_i64(v)?;
                if !(0..=0xF).contains(&n) {
                    return Err(format!("bank_mask out of range 0..=0xf: '{v}'"));
                }
                self.bank_mask = n as u8;
                Ok(true)
            }
            "bound_ctrl" => {
                let n = parse_i64(v)?;
                self.bound_ctrl = n != 0;
                Ok(true)
            }
            "fi" => {
                let n = parse_i64(v)?;
                self.fi = n != 0;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(crate) fn build(
        &self,
        vsrc0: u8,
        src0_neg: bool,
        src0_abs: bool,
        src1_neg: bool,
        src1_abs: bool,
    ) -> DppExt {
        if !self.has_dpp {
            DppExt::None
        } else if self.is_dpp8 {
            DppExt::Dpp8 {
                vsrc0,
                lanes: self.lanes,
                fi: self.fi,
            }
        } else {
            DppExt::Dpp16 {
                vsrc0,
                dpp_ctrl: self.dpp_ctrl,
                row_mask: self.row_mask,
                bank_mask: self.bank_mask,
                bound_ctrl: self.bound_ctrl,
                fi: self.fi,
                src0_neg,
                src0_abs,
                src1_neg,
                src1_abs,
            }
        }
    }
}

fn is_valid_label(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
        && !s.as_bytes()[0].is_ascii_digit()
}

pub(crate) fn split_mnemonic_and_rest(s: &str) -> (&str, &str) {
    match s.find(char::is_whitespace) {
        Some(ws) => (&s[..ws], s[ws..].trim()),
        None => (s, ""),
    }
}

/// Assemble a `VOPD` dual-issue line (`lhs :: rhs`).
fn assemble_vopd(lhs: &str, rhs: &str) -> Result<(EncodedInst, u16), String> {
    let (mn_x, rest_x) = split_mnemonic_and_rest(lhs.trim());
    let (mn_y, rest_y) = split_mnemonic_and_rest(rhs.trim());
    let dx = lookup_vopd(mn_x, false)
        .ok_or_else(|| format!("unknown VOPD-X instruction '{mn_x}'"))?;
    let dy = lookup_vopd(mn_y, true)
        .ok_or_else(|| format!("unknown VOPD-Y instruction '{mn_y}'"))?;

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

        // Allow omitting trailing implicit `vcc_lo` on `v_dual_cndmask_b32`.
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

struct ResolvedMnem<'a> {
    base: &'a str,
    force_e32: bool,
    force_e64: bool,
    want_dpp: bool,
    legacy_neg_lo: u8,
}

fn resolve_mnemonic(mnem: &str) -> ResolvedMnem<'_> {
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
        "exp" => ResolvedMnem {
            base: "export",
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

fn choose_encoding<'a>(
    candidates: &'a [FullInstDesc],
    resolved: &ResolvedMnem<'_>,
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

    // Check whether modifiers force 64-bit VOP3/VOP3_SDST.
    let has_vop3_mod = mods.iter().any(|(k, _)| {
        matches!(*k, "clamp" | "mul" | "div" | "op_sel")
    });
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

    // If operands use `|abs|` or `-neg` WITHOUT DPP16, promote to VOP3.
    if !has_dpp_mod {
        let has_src_mod = ops.iter().any(|tok| {
            let (_, abs, neg) = strip_src_mods(tok);
            abs || neg
        });
        if has_src_mod {
            return Ok(d64);
        }
    }

    // VOPC with explicit non-vcc_lo destination (`v_cmp_lt_u32 s4, v1, v2`) -> VOP3.
    if d32.fmt == EncFmt::Vopc && d32.ops[0].kind == OpKind::Vcc && ops.len() == 3 {
        if let Ok((s, _)) = parse_scalar_range(ops[0]) {
            if s != SGPR_VCC_LO {
                return Ok(d64);
            }
        }
    }

    // VOP2 `v_cndmask_b32` with non-vcc_lo 4th operand -> VOP3.
    if d32.fmt == EncFmt::Vop2 && d32.n_ops == 4 && d32.ops[3].role == OpRole::Vcc && ops.len() == 4
    {
        if let Ok((s, _)) = parse_scalar_range(ops[3]) {
            if s != SGPR_VCC_LO {
                return Ok(d64);
            }
        }
    }

    // VOP2 `v_add_co_ci_u32` etc. with non-vcc_lo carry out/in -> VOP3_SDST.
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

/// Assemble `spasm` text source into flat `spasm` bytecode.
///
/// Supports macro-assembler directives (`.equ`, `.set`, `.macro`, `.rept`, `.for`, `.irp`, `.if`,
/// `$(expr)`). Use [`assemble_with_includes`] to resolve `.include "path"` directives.
///
/// If `.arch <name>` appears in the source, it selects the target architecture; otherwise
/// `default_arch` is used.
pub fn assemble(source: &str, default_arch: Option<Arch>) -> Result<Vec<u8>, AsmError> {
    let mut no_inc = |path: &str| -> Result<String, String> {
        Err(format!(
            "cannot resolve .include \"{path}\": no include resolver registered"
        ))
    };
    assemble_with_includes(source, default_arch, &mut no_inc)
}

/// Assemble `spasm` text source with a custom `.include` resolver callback.
pub fn assemble_with_includes<F>(
    source: &str,
    default_arch: Option<Arch>,
    mut resolver: F,
) -> Result<Vec<u8>, AsmError>
where
    F: FnMut(&str) -> Result<String, String>,
{
    assemble_with_options(source, default_arch, &[], &mut resolver)
}

/// Assemble `spasm` text source with external `defines` and a custom `.include` resolver callback.
pub fn assemble_with_options<F>(
    source: &str,
    default_arch: Option<Arch>,
    defines: &[(String, String)],
    mut resolver: F,
) -> Result<Vec<u8>, AsmError>
where
    F: FnMut(&str) -> Result<String, String>,
{
    let pp = crate::preprocess::preprocess_with_map_and_defines(source, defines, &mut resolver)?;
    assemble_expanded(&pp.text, default_arch).map_err(|mut err| {
        if err.line > 0 {
            if let Some(ref map) = pp.line_map {
                if let Some(orig) = map.get(err.line - 1) {
                    err.file = orig.file.clone();
                    err.line = orig.line;
                    err.trace = orig.trace.clone();
                }
            }
        }
        err
    })
}

fn assemble_expanded(source: &str, default_arch: Option<Arch>) -> Result<Vec<u8>, AsmError> {
    struct ParsedLine<'a> {
        line_no: usize,
        label: Option<&'a str>,
        raw_inst: Option<&'a str>,
    }

    let mut arch = default_arch;
    let mut lds_bytes: u32 = 0;
    let mut kernarg_size: u32 = 0;
    let mut wg_dims: u8 = 1;
    let mut tid_dims: u8 = 1;
    let mut wave64 = false;
    let mut wgp_mode = false;
    let mut parsed_lines: Vec<ParsedLine<'_>> = Vec::new();
    let mut label_names: Vec<(usize, &str)> = Vec::new();

    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let mut s = strip_comment(raw_line);
        if s.is_empty() {
            continue;
        }

        // Handle optional leading `label:` (must not confuse `::` VOPD separator or `key:val`).
        let mut line_label = None;
        if let Some(colon) = s.find(':') {
            let after_is_colon = s.as_bytes().get(colon + 1) == Some(&b':');
            let prefix = s[..colon].trim();
            if !after_is_colon && !prefix.contains(char::is_whitespace) && is_valid_label(prefix) {
                line_label = Some(prefix);
                label_names.push((line_no, prefix));
                s = s[colon + 1..].trim();
            }
        }

        if s.is_empty() {
            parsed_lines.push(ParsedLine {
                line_no,
                label: line_label,
                raw_inst: None,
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
                    let v = parse_i64(arg).map_err(|e| AsmError::new(line_no, e))?;
                    if v < 0 || v > u32::MAX as i64 {
                        return Err(AsmError::new(line_no, ".lds value out of u32 range"));
                    }
                    lds_bytes = v as u32;
                }
                ".kernarg" | ".kernarg_size" => {
                    let v = parse_i64(arg).map_err(|e| AsmError::new(line_no, e))?;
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
                ".wave64" => wave64 = true,
                ".wave32" => wave64 = false,
                ".wgp_mode" => wgp_mode = true,
                _ => {
                    return Err(AsmError::new(line_no, format!("unknown directive '{dir}'")));
                }
            }
            if line_label.is_some() {
                parsed_lines.push(ParsedLine {
                    line_no,
                    label: line_label,
                    raw_inst: None,
                });
            }
            continue;
        }

        parsed_lines.push(ParsedLine {
            line_no,
            label: line_label,
            raw_inst: Some(s),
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
    builder.set_wave64(wave64);
    builder.set_wgp_mode(wgp_mode);

    // Pre-create all labels so forward branches resolve cleanly.
    let mut label_map: HashMap<&str, u32> = HashMap::new();
    for (lbl_line, name) in label_names {
        if label_map.contains_key(name) {
            return Err(AsmError::new(lbl_line, format!("duplicate label '{name}'")));
        }
        let id = builder.create_label();
        label_map.insert(name, id);
    }

    // Pass 2: assemble every instruction through `FULL_ISA_TABLE` and `encode_full`.
    for pl in parsed_lines {
        let line_no = pl.line_no;
        if let Some(lname) = pl.label {
            let id = label_map[lname];
            builder
                .bind_label(id)
                .map_err(|e| AsmError::new(line_no, e.to_string()))?;
        }
        let Some(raw) = pl.raw_inst else {
            continue;
        };

        if arch.is_rdna35() {
            asm_rdna35::assemble_line_rdna35(&mut builder, &label_map, raw)
                .map_err(|msg| AsmError::new(line_no, msg))?;
            continue;
        }

        // VOPD dual-issue (`lhs :: rhs`)
        if let Some((lhs, rhs)) = raw.split_once("::") {
            let (enc, vgprs) =
                assemble_vopd(lhs, rhs).map_err(|msg| AsmError::new(line_no, msg))?;
            builder
                .emit_rdna4_raw(enc.as_slice(), vgprs)
                .map_err(|e| AsmError::new(line_no, e.to_string()))?;
            continue;
        }

        let (mnem, rest) = split_mnemonic_and_rest(raw);
        let resolved = resolve_mnemonic(mnem);
        let candidates = lookup_full_by_mnemonic(resolved.base);
        if candidates.is_empty() {
            return Err(AsmError::new(
                line_no,
                format!("unknown instruction '{mnem}'"),
            ));
        }

        let (ops, mods) = split_operands_and_modifiers(rest);
        let desc = choose_encoding(candidates, &resolved, &ops, &mods)
            .map_err(|msg| AsmError::new(line_no, msg))?;

        let emit_res: Result<(), String> = emit_full_inst(
            &mut builder,
            &label_map,
            desc,
            &resolved,
            &ops,
            &mods,
        );
        emit_res.map_err(|msg| AsmError::new(line_no, msg))?;
    }

    let bc = builder.finalize();
    crate::lower_to_words(&bc).map_err(|e: IsaError| AsmError::new(0, e.to_string()))?;
    Ok(bc)
}

fn emit_full_inst(
    builder: &mut Builder,
    label_map: &HashMap<&str, u32>,
    desc: &FullInstDesc,
    resolved: &ResolvedMnem<'_>,
    ops: &[&str],
    mods: &[(&str, &str)],
) -> Result<(), String> {
    let mut emit_raw = |enc: EncodedInst, vgpr_count: u16| -> Result<(), String> {
        builder
            .emit_rdna4_raw(enc.as_slice(), vgpr_count)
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
                        .emit_rdna4_branch_raw(false, desc.opcode as u8, 0, lbl)
                        .map_err(|e| e.to_string());
                }
                let rel = parse_i64(ops[0])?;
                if rel < i16::MIN as i64 || rel > i16::MAX as i64 {
                    return Err(format!("branch offset out of i16 range: '{rel}'"));
                }
                emit_raw(encode_full::enc_sopp(desc.opcode, rel as i16 as u16), 0)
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
                                    .emit_rdna4_branch_raw(true, desc.opcode as u8, sdst, lbl)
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
            let mut ioffset: i32 = 0;
            let mut scope = Scope::Cu;
            let mut th = 0u8;
            let mut nv = false;

            for (k, v) in mods {
                match *k {
                    "offset" => ioffset = parse_i64(v)? as i32,
                    "scope" => scope = parse_scope(v)?,
                    "th" => th = parse_th(v)?,
                    "nv" => nv = true,
                    _ => return Err(format!("unknown SMEM modifier '{k}:{v}'")),
                }
            }

            if desc.n_ops == 0 {
                if !ops.is_empty() {
                    return Err(format!("{} expects no operands", desc.mnemonic));
                }
            } else if desc.mnemonic.starts_with("s_prefetch_") {
                let has_sbase = desc.ops[..desc.n_ops as usize]
                    .iter()
                    .any(|o| o.role == OpRole::Sbase);
                let expected = if has_sbase { 4 } else { 3 };
                if ops.len() != expected {
                    return Err(format!("{} expects {expected} operands", desc.mnemonic));
                }
                let mut p = 0;
                if has_sbase {
                    let (sb, _) = parse_scalar_range(ops[p])?;
                    sbase = sb;
                    p += 1;
                }
                ioffset = parse_i64(ops[p])? as i32;
                p += 1;
                let (so, _) = parse_scalar_range(ops[p])?;
                soffset = so;
                p += 1;
                sdata = parse_i64(ops[p])? as u8;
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
                        ioffset = parse_i64(ops[2])? as i32;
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
                        ioffset = parse_i64(ops[2])? as i32;
                    }
                }
            }

            let enc = encode_full::enc_smem(
                desc.opcode,
                sdata,
                sbase,
                soffset,
                ioffset,
                scope,
                th,
                nv,
            )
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
                    return Err(format!("{} _e32 does not support abs/neg modifiers", desc.mnemonic));
                }
                let (s, _, mv) = parse_src_full(s0_tok, src_spec.bits, t16)?;
                max_v = max_v.max(mv);
                (s, DppExt::None)
            };
            let enc = encode_full::enc_vop1(desc.opcode, vdst, src0, dpp).map_err(|e| e.to_string())?;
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

            // Support convenient shorthand omitting implicit `vcc_lo` on `v_cndmask_b32` (3 ops)
            // and `v_add_co_ci_u32` / `v_sub_co_ci_u32` / `v_subrev_co_ci_u32` (3 ops).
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

            // For `v_cmpx_*_e64` (`ops[0].kind == OpKind::Exec`), accept either 2 operands (`src0, src1`)
            // or 3 operands (`exec_lo, src0, src1`).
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
                    "index_key" => {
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
        EncFmt::VopdX | EncFmt::VopdY => {
            Err(format!(
                "VOPD instruction '{}' must be paired with `::` (e.g. `{} ... :: v_dual_... ...`)",
                desc.mnemonic, desc.mnemonic
            ))
        }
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
        EncFmt::Vdsdir => {
            let mut wait_va_vdst = 0u8;
            let mut wait_vm_vsrc = false;
            for (k, v) in mods {
                match *k {
                    "wait_va_vdst" => {
                        let n = parse_i64(v)?;
                        if !(0..=15).contains(&n) {
                            return Err(format!("wait_va_vdst out of range 0..15: '{v}'"));
                        }
                        wait_va_vdst = n as u8;
                    }
                    "wait_vm_vsrc" => {
                        wait_vm_vsrc = parse_i64(v)? != 0;
                    }
                    _ => return Err(format!("unknown VDSDIR modifier '{k}:{v}'")),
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
            let enc = encode_full::enc_vdsdir(
                desc.opcode,
                vdst,
                attr,
                chan,
                wait_va_vdst,
                wait_vm_vsrc,
            );
            emit_raw(enc, vdst as u16 + 1)
        }
        EncFmt::Vds => {
            let mut offset0 = 0u8;
            let mut offset1 = 0u8;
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
            let enc = encode_full::enc_vds(
                desc.opcode,
                vdst,
                addr,
                data0,
                data1,
                offset0,
                offset1,
            );
            emit_raw(enc, max_v)
        }
        EncFmt::Vflat | EncFmt::Vglobal | EncFmt::Vscratch => {
            let mut offset: i32 = 0;
            let mut scope = Scope::Cu;
            let mut th = 0u8;
            let mut sve = false;
            let mut nv = false;
            for (k, v) in mods {
                match *k {
                    "offset" => offset = parse_i64(v)? as i32,
                    "scope" => scope = parse_scope(v)?,
                    "th" => th = parse_th(v)?,
                    "sve" => sve = true,
                    "nv" => nv = true,
                    _ => return Err(format!("unknown {:?} modifier '{k}:{v}'", desc.fmt)),
                }
            }
            let seg_prefix = match desc.fmt {
                EncFmt::Vflat => PREF_VFLAT,
                EncFmt::Vscratch => PREF_VSCRATCH,
                _ => PREF_VGLOBAL,
            };
            let is_atomic = (desc.flags & FLAG_IS_ATOMIC) != 0;
            // On non-returning atomics (`th & 1 == 0`), `vdst` is omitted in assembly (3 ops for global, 2 for flat).
            let omit_vdst = is_atomic
                && (th & 1) == 0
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
            let mut vaddr = 0u8;
            let mut vsrc = 0u8;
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
                            vaddr = 0;
                        } else {
                            let (v, cnt) = parse_vgpr_range(tok)?;
                            vaddr = v;
                            max_v = max_v.max(v as u16 + cnt as u16);
                            if desc.fmt == EncFmt::Vscratch {
                                sve = true;
                            }
                        }
                    }
                    OpRole::Vsrc => {
                        let (v, cnt) = parse_vgpr_range(tok)?;
                        let exp = reg_count(spec.bits);
                        if cnt != exp {
                            return Err(format!(
                                "{} vsrc expects {} VGPR(s), got {}",
                                desc.mnemonic, exp, cnt
                            ));
                        }
                        vsrc = v;
                        max_v = max_v.max(v as u16 + cnt as u16);
                    }
                    OpRole::Saddr => {
                        let (s, scnt) = parse_scalar_range(tok)?;
                        if desc.fmt == EncFmt::Vglobal && s != SGPR_NULL && scnt != 2 {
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
            let enc = encode_full::enc_vflat_seg(
                seg_prefix,
                desc.opcode,
                vdst,
                vaddr,
                vsrc,
                saddr,
                offset,
                scope,
                th,
                sve,
                nv,
            )
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Vbuffer => {
            let is_tbuf = desc.mnemonic.starts_with("tbuffer_");
            let mut offset: i32 = 0;
            let mut format: u8 = if is_tbuf { 0 } else { 1 };
            let mut offen = false;
            let mut idxen = false;
            let mut tfe = false;
            let mut scope = Scope::Cu;
            let mut th = 0u8;
            let mut nv = false;
            for (k, v) in mods {
                match *k {
                    "offset" => offset = parse_i64(v)? as i32,
                    "format" => {
                        let fv = parse_i64(v)?;
                        if !(0..=127).contains(&fv) {
                            return Err(format!("VBUFFER format out of range 0..127: '{v}'"));
                        }
                        format = fv as u8;
                    }
                    "offen" => offen = true,
                    "idxen" => idxen = true,
                    "tfe" => tfe = true,
                    "scope" => scope = parse_scope(v)?,
                    "th" => th = parse_th(v)?,
                    "nv" => nv = true,
                    _ => return Err(format!("unknown VBUFFER modifier '{k}:{v}'")),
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
            let (rsrc, _) = parse_scalar_range(ops[2])?;
            let soffset = parse_scalar(ops[3])?;
            let enc = encode_full::enc_vbuffer(
                desc.opcode,
                vdata,
                vaddr,
                rsrc,
                soffset,
                offset,
                format,
                offen,
                idxen,
                tfe,
                scope,
                th,
                nv,
            )
            .map_err(|e| e.to_string())?;
            emit_raw(enc, max_v)
        }
        EncFmt::Vimage => {
            let is_bvh = desc.mnemonic.starts_with("image_bvh");
            let mut dmask = if is_bvh { 0xFu8 } else { 0u8 };
            let mut dim = 0u8;
            let mut r128 = is_bvh;
            let mut d16 = false;
            let mut a16 = false;
            let mut tfe = false;
            let mut scope = Scope::Cu;
            let mut th = 0u8;
            let mut nv = false;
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
                    "r128" => r128 = true,
                    "d16" => d16 = true,
                    "a16" => a16 = true,
                    "tfe" => tfe = true,
                    "scope" => scope = parse_scope(v)?,
                    "th" => th = parse_th(v)?,
                    "nv" => nv = true,
                    _ => return Err(format!("unknown VIMAGE modifier '{k}:{v}'")),
                }
            }
            if ops.len() != 3 {
                return Err(format!("{} expects `vdata, vaddr, srsrc`", desc.mnemonic));
            }
            let (vdata, dcnt) = parse_vgpr_range(ops[0])?;
            let (vaddr, mv_a) = parse_img_vaddr(ops[1])?;
            let (rsrc, _) = parse_scalar_range(ops[2])?;
            let max_v = (vdata as u16 + dcnt as u16).max(mv_a);
            let enc = encode_full::enc_vimage(
                desc.opcode,
                vdata,
                vaddr,
                rsrc,
                dmask,
                dim,
                r128,
                d16,
                a16,
                tfe,
                scope,
                th,
                nv,
            );
            emit_raw(enc, max_v)
        }
        EncFmt::Vsample => {
            let mut dmask = 0u8;
            let mut dim = 0u8;
            let mut unorm = false;
            let mut r128 = false;
            let mut d16 = false;
            let mut a16 = false;
            let mut lwe = false;
            let mut tfe = false;
            let mut scope = Scope::Cu;
            let mut th = 0u8;
            let mut nv = false;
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
                    "scope" => scope = parse_scope(v)?,
                    "th" => th = parse_th(v)?,
                    "nv" => nv = true,
                    _ => return Err(format!("unknown VSAMPLE modifier '{k}:{v}'")),
                }
            }
            let has_samp = desc.n_ops >= 4;
            let expected = if has_samp { 4 } else { 3 };
            if ops.len() != expected {
                return Err(format!("{} expects {expected} operands", desc.mnemonic));
            }
            let (vdata, dcnt) = parse_vgpr_range(ops[0])?;
            let (vaddr5, mv_a) = parse_img_vaddr(ops[1])?;
            let vaddr = [vaddr5[0], vaddr5[1], vaddr5[2], vaddr5[3]];
            let (rsrc, _) = parse_scalar_range(ops[2])?;
            let samp = if has_samp {
                parse_scalar_range(ops[3])?.0
            } else {
                0
            };
            let max_v = (vdata as u16 + dcnt as u16).max(mv_a);
            let enc = encode_full::enc_vsample(
                desc.opcode,
                vdata,
                vaddr,
                rsrc,
                samp,
                dmask,
                dim,
                unorm,
                r128,
                d16,
                a16,
                lwe,
                tfe,
                scope,
                th,
                nv,
            );
            emit_raw(enc, max_v)
        }
        EncFmt::Vexport => {
            let mut done = false;
            let mut row_en = false;
            for (k, _) in mods {
                match *k {
                    "done" => done = true,
                    "row_en" => row_en = true,
                    _ => return Err(format!("unknown VEXPORT modifier '{k}'")),
                }
            }
            if ops.len() != 5 {
                return Err("export expects `tgt, vsrc0, vsrc1, vsrc2, vsrc3`".to_string());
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
            let enc = encode_full::enc_vexport(tgt, en, vsrc, done, row_en);
            emit_raw(enc, max_v)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna4;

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

    #[test]
    fn exhaustive_all_1570_rdna4_isa_rows_roundtrip() {
        use crate::rdna4::isa_gen::{
            EncFmt, OpKind, OpRole, FLAG_BRANCH, FLAG_IS_ATOMIC, FLAG_TRUE16, FLAG_WAVE_MASK_DST,
            FULL_ISA_TABLE,
        };
        use crate::rdna4::operand::{format_scalar_range, format_vgpr_range};
        use std::collections::HashSet;

        assert!(
            FULL_ISA_TABLE.len() >= 1500,
            "expected complete RDNA4 ISA table, got {} rows",
            FULL_ISA_TABLE.len()
        );

        let mut distinct_mnemonics = HashSet::new();
        let mut tested = 0usize;

        for desc in FULL_ISA_TABLE {
            distinct_mnemonics.insert(desc.mnemonic);

            let line = match desc.fmt {
                EncFmt::VopdX => {
                    let lhs = synth_vopd_half(desc, 2);
                    format!("{lhs} :: v_dual_add_f32 v3, v4, v5")
                }
                EncFmt::VopdY => {
                    let rhs = synth_vopd_half(desc, 3);
                    format!("v_dual_add_f32 v2, v4, v5 :: {rhs}")
                }
                EncFmt::Sopp => {
                    if (desc.flags & FLAG_BRANCH) != 0 {
                        format!("{} 0", desc.mnemonic)
                    } else if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else {
                        format!("{} 0x12", desc.mnemonic)
                    }
                }
                EncFmt::Sopk => {
                    let mut ops = Vec::new();
                    for i in 0..desc.n_ops as usize {
                        let sp = desc.ops[i];
                        match sp.role {
                            OpRole::Sdst => ops.push(format_scalar_range(4, reg_count(sp.bits))),
                            OpRole::Simm16 => {
                                if (desc.flags & FLAG_BRANCH) != 0 {
                                    ops.push("0".to_string());
                                } else {
                                    ops.push("0x1234".to_string());
                                }
                            }
                            OpRole::Lit => ops.push("0x12345678".to_string()),
                            _ => {}
                        }
                    }
                    format!("{} {}", desc.mnemonic, ops.join(", "))
                }
                EncFmt::Smem => {
                    if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else if desc.mnemonic.starts_with("s_prefetch_") {
                        let has_sbase = desc.ops[..desc.n_ops as usize]
                            .iter()
                            .any(|o| o.role == OpRole::Sbase);
                        if has_sbase {
                            let sb = desc.ops[0];
                            format!(
                                "{} {}, 0x10, null, 0x1",
                                desc.mnemonic,
                                format_scalar_range(4, reg_count(sb.bits))
                            )
                        } else {
                            format!("{} 0x10, null, 0x1", desc.mnemonic)
                        }
                    } else if desc.mnemonic.starts_with("s_atc_probe") {
                        let sb = desc.ops[1];
                        format!(
                            "{} 0x1, {}, 0x10",
                            desc.mnemonic,
                            format_scalar_range(4, reg_count(sb.bits))
                        )
                    } else {
                        let sd = desc.ops[0];
                        let sb = desc.ops[1];
                        format!(
                            "{} {}, {}, 0x10",
                            desc.mnemonic,
                            format_scalar_range(8, reg_count(sd.bits)),
                            format_scalar_range(4, reg_count(sb.bits))
                        )
                    }
                }
                EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc => {
                    let t16 = (desc.flags & FLAG_TRUE16) != 0;
                    if desc.n_ops == 0 {
                        format!("{}_e32", desc.mnemonic)
                    } else {
                        let mut ops = Vec::new();
                        let mut vreg = 2u8;
                        for i in 0..desc.n_ops as usize {
                            let sp = desc.ops[i];
                            match sp.role {
                                OpRole::Vcc => ops.push("vcc_lo".to_string()),
                                OpRole::Exec => {}
                                OpRole::Lit => ops.push("0x3f800000".to_string()),
                                _ => {
                                    if sp.kind == OpKind::Sgpr || sp.kind == OpKind::Ssrc {
                                        ops.push(format_scalar_range(4, reg_count(sp.bits)));
                                    } else if t16 && sp.bits == 16 {
                                        ops.push(format!("v{vreg}.h"));
                                        vreg += 1;
                                    } else {
                                        let n = reg_count(sp.bits);
                                        ops.push(format_vgpr_range(vreg, n));
                                        vreg += n;
                                    }
                                }
                            }
                        }
                        format!("{}_e32 {}", desc.mnemonic, ops.join(", "))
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
                EncFmt::Vinterp => {
                    format!("{} v2, v3, v4, v5 wait_exp:1", desc.mnemonic)
                }
                EncFmt::Vdsdir => {
                    if desc.n_ops >= 2 {
                        format!("{} v2, attr3.y wait_va_vdst:4 wait_vm_vsrc:1", desc.mnemonic)
                    } else {
                        format!("{} v2 wait_va_vdst:4", desc.mnemonic)
                    }
                }
                EncFmt::Vds => {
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
                EncFmt::Vflat | EncFmt::Vglobal | EncFmt::Vscratch => {
                    if desc.n_ops == 0 {
                        desc.mnemonic.to_string()
                    } else {
                        let is_atomic = (desc.flags & FLAG_IS_ATOMIC) != 0;
                        let mut ops = Vec::new();
                        let mut vreg = 2u8;
                        for i in 0..desc.n_ops as usize {
                            let sp = desc.ops[i];
                            match sp.role {
                                OpRole::Vdst => {
                                    let n = reg_count(sp.bits);
                                    ops.push(format_vgpr_range(vreg, n));
                                    vreg += n;
                                }
                                OpRole::Vaddr => {
                                    let n = if desc.fmt == EncFmt::Vflat { 2 } else { 1 };
                                    ops.push(format_vgpr_range(vreg, n));
                                    vreg += n;
                                }
                                OpRole::Vsrc => {
                                    let n = reg_count(sp.bits);
                                    ops.push(format_vgpr_range(vreg, n));
                                    vreg += n;
                                }
                                OpRole::Saddr => {
                                    if desc.fmt == EncFmt::Vscratch {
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
                            s.push_str(" th:TH_ATOMIC_RETURN");
                        }
                        if desc.fmt == EncFmt::Vscratch {
                            s.push_str(" sve");
                        }
                        s
                    }
                }
                EncFmt::Vbuffer => {
                    let n = reg_count(desc.ops[0].bits);
                    let mut s = format!(
                        "{} {}, v10, s[8:11], s3 offen offset:16",
                        desc.mnemonic,
                        format_vgpr_range(2, n)
                    );
                    if desc.mnemonic.starts_with("tbuffer_") {
                        s.push_str(" format:22");
                    }
                    s
                }
                EncFmt::Vimage => {
                    let n = reg_count(desc.ops[0].bits);
                    let dmask = match n {
                        1 => "0x1",
                        2 => "0x3",
                        3 => "0x7",
                        _ => "0xf",
                    };
                    format!(
                        "{} {}, [v10, v11], s[8:15] dmask:{dmask} dim:SQ_RSRC_IMG_2D",
                        desc.mnemonic,
                        format_vgpr_range(2, n)
                    )
                }
                EncFmt::Vsample => {
                    let n = if desc.mnemonic.starts_with("image_gather4") {
                        4
                    } else {
                        reg_count(desc.ops[0].bits)
                    };
                    let dmask = if desc.mnemonic.starts_with("image_gather4") {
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
                EncFmt::Vexport => "export mrt0, v2, v3, off, v5 done".to_string(),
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

            let bc1 = assemble(&line, Some(Arch::Rdna4Gfx1201)).unwrap_or_else(|e| {
                panic!(
                    "assemble failed for {} ({:?}, op={}): `{line}` -> {e}",
                    desc.mnemonic, desc.fmt, desc.opcode
                )
            });
            let (words1, _, _, _) = rdna4::lower_to_words(&bc1).unwrap();
            let decoded = rdna4::disassemble(&words1).unwrap_or_else(|e| {
                panic!("disassemble failed for {} (`{line}`): {e}", desc.mnemonic)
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
                "disassembler fell back to .long for {} ({:?}, op={}): `{}`",
                desc.mnemonic,
                desc.fmt,
                desc.opcode,
                decoded[0].text
            );
            let bc2 = assemble(&decoded[0].text, Some(Arch::Rdna4Gfx1201)).unwrap_or_else(|e| {
                panic!(
                    "re-assemble failed for {} (`{line}` -> `{}`): {e}",
                    desc.mnemonic, decoded[0].text
                )
            });
            let (words2, _, _, _) = rdna4::lower_to_words(&bc2).unwrap();
            assert_eq!(
                words1, words2,
                "round-trip word mismatch for {} ({:?}, op={}):\n  orig:   `{line}`\n  disasm: `{}`",
                desc.mnemonic, desc.fmt, desc.opcode, decoded[0].text
            );
            tested += 1;
        }

        assert_eq!(tested, FULL_ISA_TABLE.len());
        assert!(
            distinct_mnemonics.len() >= 1200,
            "expected >= 1200 distinct instructions, got {}",
            distinct_mnemonics.len()
        );
    }

    fn synth_vopd_half(desc: &FullInstDesc, vdst: u8) -> String {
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
    fn golden_llvm_gfx12_all_new_formats_and_modifiers() {
        // Every expected byte array below is copied verbatim from official LLVM AMDGPU GFX12 MC tests.
        let cases: &[(&str, &[u8])] = &[
            // SOPK
            ("s_movk_i32 s0, 0x1234", &[0x34, 0x12, 0x00, 0xb0]),
            ("s_movk_i32 s105, 0x1234", &[0x34, 0x12, 0x69, 0xb0]),
            ("s_movk_i32 vcc_lo, 0x1234", &[0x34, 0x12, 0x6a, 0xb0]),
            // VOPD dual-issue
            (
                "v_dual_add_f32 v255, -1, v4 :: v_dual_add_f32 v6, src_scc, v5",
                &[0xc1, 0x08, 0x08, 0xc9, 0xfd, 0x0a, 0x06, 0xff],
            ),
            (
                "v_dual_add_f32 v255, -1, v4 :: v_dual_add_nc_u32 v6, src_scc, v5",
                &[0xc1, 0x08, 0x20, 0xc9, 0xfd, 0x0a, 0x06, 0xff],
            ),
            (
                "v_dual_add_f32 v255, -1, v4 :: v_dual_and_b32 v6, src_scc, v5",
                &[0xc1, 0x08, 0x24, 0xc9, 0xfd, 0x0a, 0x06, 0xff],
            ),
            (
                "v_dual_add_f32 v255, -1, v4 :: v_dual_cndmask_b32 v6, src_scc, v5",
                &[0xc1, 0x08, 0x12, 0xc9, 0xfd, 0x0a, 0x06, 0xff],
            ),
            // DPP16
            (
                "v_bfrev_b32_dpp v5, v1 quad_perm:[3,2,1,0]",
                &[0xfa, 0x70, 0x0a, 0x7e, 0x01, 0x1b, 0x00, 0xff],
            ),
            (
                "v_bfrev_b32 v5, v1 row_mirror",
                &[0xfa, 0x70, 0x0a, 0x7e, 0x01, 0x40, 0x01, 0xff],
            ),
            (
                "v_bfrev_b32 v5, v1 row_shl:1",
                &[0xfa, 0x70, 0x0a, 0x7e, 0x01, 0x01, 0x01, 0xff],
            ),
            // DPP8 + True16
            (
                "v_bfrev_b32_dpp v5, v1 dpp8:[7,6,5,4,3,2,1,0]",
                &[0xe9, 0x70, 0x0a, 0x7e, 0x01, 0x77, 0x39, 0x05],
            ),
            (
                "v_bfrev_b32 v5, v1 dpp8:[7,6,5,4,3,2,1,0] fi:1",
                &[0xea, 0x70, 0x0a, 0x7e, 0x01, 0x77, 0x39, 0x05],
            ),
            (
                "v_ceil_f16 v5.l, v1.l dpp8:[7,6,5,4,3,2,1,0] fi:1",
                &[0xea, 0xb8, 0x0a, 0x7e, 0x01, 0x77, 0x39, 0x05],
            ),
            // VOP3 from VOP1 with abs/neg/clamp/omod + True16
            (
                "v_ceil_f16_e64 v5.l, 0.5 mul:2",
                &[0x05, 0x00, 0xdc, 0xd5, 0xf0, 0x00, 0x01, 0x0a],
            ),
            (
                "v_ceil_f16_e64 v255.l, -|0xfe0b| clamp div:2",
                &[0xff, 0x81, 0xdc, 0xd5, 0xff, 0x00, 0x01, 0x3a, 0x0b, 0xfe, 0x00, 0x00],
            ),
            // VOP3P + SWMMAC
            (
                "v_dot2_f32_bf16 v255, 0xfe0b, vcc_hi, 0.5 neg_lo:[0,0,0] neg_hi:[0,0,0] clamp",
                &[0xff, 0xc0, 0x1a, 0xcc, 0xff, 0xd6, 0xc0, 0x1b, 0x0b, 0xfe, 0x00, 0x00],
            ),
            (
                "v_pk_add_f16 v255, 0xfe0b, vcc_hi op_sel:[0,1] op_sel_hi:[1,0] neg_lo:[1,1] neg_hi:[1,1] clamp",
                &[0xff, 0xd3, 0x0f, 0xcc, 0xff, 0xd6, 0x00, 0x6a, 0x0b, 0xfe, 0x00, 0x00],
            ),
            (
                "v_pk_add_f16 v5, -1, exec_hi op_sel:[1,1] op_sel_hi:[0,0] neg_lo:[1,0] neg_hi:[1,0]",
                &[0x05, 0x59, 0x0f, 0xcc, 0xc1, 0xfe, 0x00, 0x22],
            ),
            (
                "v_swmmac_f32_16x16x32_f16 v[12:19], v[0:3], v[4:11], v20",
                &[0x0c, 0x40, 0x50, 0xcc, 0x00, 0x09, 0x52, 0x1c],
            ),
            // VBUFFER (MUBUF)
            (
                "buffer_load_b32 v5, off, s[8:11], s3 offset:8388607",
                &[0x03, 0x00, 0x05, 0xc4, 0x05, 0x10, 0x80, 0x00, 0x00, 0xff, 0xff, 0x7f],
            ),
            (
                "buffer_load_b32 v5, v0, s[8:11], s3 idxen offset:8388607",
                &[0x03, 0x00, 0x05, 0xc4, 0x05, 0x10, 0x80, 0x80, 0x00, 0xff, 0xff, 0x7f],
            ),
            (
                "buffer_load_b32 v5, v0, s[8:11], s3 offen offset:8388607",
                &[0x03, 0x00, 0x05, 0xc4, 0x05, 0x10, 0x80, 0x40, 0x00, 0xff, 0xff, 0x7f],
            ),
            // VIMAGE
            (
                "image_atomic_add_flt v1, [v2, v3], s[4:11] dmask:0x1 dim:SQ_RSRC_IMG_2D",
                &[0x01, 0xc0, 0x60, 0xd0, 0x01, 0x08, 0x00, 0x00, 0x02, 0x03, 0x00, 0x00],
            ),
            (
                "image_atomic_add_flt v[1:2], [v4, v5, v6], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D_ARRAY",
                &[0x05, 0xc0, 0xe0, 0xd0, 0x01, 0x10, 0x00, 0x00, 0x04, 0x05, 0x06, 0x00],
            ),
            // VSAMPLE
            (
                "image_gather4 v[0:3], [v4, v5], s[0:7], s[100:103] dmask:0x8 dim:SQ_RSRC_IMG_2D unorm",
                &[0x01, 0xe0, 0x0b, 0xe6, 0x00, 0x00, 0x00, 0x32, 0x04, 0x05, 0x00, 0x00],
            ),
            (
                "image_gather4 v[18:21], [v22, v23], s[24:31], s[88:91] dmask:0x4 dim:SQ_RSRC_IMG_2D th:TH_LOAD_BYPASS scope:SCOPE_SYS",
                &[0x01, 0xc0, 0x0b, 0xe5, 0x12, 0x30, 0x3c, 0x2c, 0x16, 0x17, 0x00, 0x00],
            ),
            // VDSDIR
            (
                "ds_direct_load v1 wait_va_vdst:15 wait_vm_vsrc:1",
                &[0x01, 0x00, 0x9f, 0xce],
            ),
            (
                "ds_param_load v10, attr11.x wait_va_vdst:6",
                &[0x0a, 0x2c, 0x06, 0xce],
            ),
            // VFLAT & VGLOBAL atomic
            (
                "flat_load_b32 v1, v[0:1] offset:-64",
                &[0x7c, 0x00, 0x05, 0xec, 0x01, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xff, 0xff],
            ),
            (
                "global_atomic_add_u32 v0, v2, s[0:1] offset:-64",
                &[0x00, 0x40, 0x0d, 0xee, 0x00, 0x00, 0x00, 0x01, 0x00, 0xc0, 0xff, 0xff],
            ),
        ];

        for &(src, expected) in cases {
            let bc = assemble(src, Some(Arch::Rdna4Gfx1201))
                .unwrap_or_else(|e| panic!("assemble failed for `{src}`: {e}"));
            let (words, _, _, _) = rdna4::lower_to_words(&bc).unwrap();
            let got: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(got, expected, "LLVM golden mismatch for `{src}`");
        }

        // Verify True16 v128+ rejection on 32-bit _e32 while allowing _e64.
        assert!(assemble("v_cvt_f32_f16 v1, v129", Some(Arch::Rdna4Gfx1201)).is_err());
        assert!(assemble("v_cvt_f32_f16_e64 v1, v129.h", Some(Arch::Rdna4Gfx1201)).is_ok());

        // Verify .wave64 and .wgp_mode kernel descriptor flags.
        let bc_w64 = assemble(".arch gfx1201\n.wave64\n.wgp_mode\ns_endpgm\n", None).unwrap();
        let co = rdna4::lower_to_code_object(&bc_w64).unwrap();
        let rsrc1 = u32::from_le_bytes(co[48..52].try_into().unwrap());
        let props = u16::from_le_bytes(co[56..58].try_into().unwrap());
        assert_ne!(rsrc1 & (1 << 29), 0, "WGP_MODE bit 29 should be set");
        assert_eq!(props & (1 << 10), 0, "ENABLE_WAVEFRONT_SIZE32 bit 10 should be 0 for .wave64");
    }
}
