//! Text assembler for NVIDIA Turing (`sm_75`) SASS with automatic dependency-barrier
//! and stall-count scheduling (plus optional manual `[d=N, wr=B, rd=B, wt=M]` overrides).

use crate::asm::{parse_i64, parse_u32_lit, AsmError};
use crate::nv::sm75::{
    encode_al2p, encode_ald, encode_ast, encode_atomg, encode_atomg_cas, encode_atoms,
    encode_atoms_cas, encode_bar, encode_bar_sync, encode_bclear, encode_bmov_to_bar,
    encode_bmov_to_gpr, encode_bmsk, encode_break, encode_brev, encode_bssy, encode_bsync,
    encode_cctl, encode_cs2r, encode_dadd, encode_dfma, encode_dmul, encode_dsetp, encode_exit,
    encode_f2f, encode_f2i, encode_fadd, encode_ffma, encode_flo, encode_fmnmx, encode_fmul,
    encode_frnd, encode_fset, encode_fsetp, encode_fswzadd, encode_hadd2, encode_hfma2,
    encode_hmma, encode_hmul2, encode_hset2, encode_hsetp2, encode_i2f, encode_iabs,
    encode_iadd3_full, encode_idp4a, encode_imad, encode_imma, encode_imnmx, encode_ipa,
    encode_isberd, encode_isbewr, encode_isetp, encode_kill, encode_ldc_bindless, encode_ldc_ex,
    encode_ldg_u, encode_ldl, encode_lds_u, encode_ldsm, encode_ldtram, encode_lea_full,
    encode_lop3, encode_match, encode_membar, encode_mov, encode_movm, encode_mufu,
    encode_nanosleep, encode_nop, encode_out, encode_pixld, encode_plop3, encode_popc,
    encode_prmt, encode_r2ur, encode_red, encode_s2r, encode_s2ur, encode_sel, encode_sgxt,
    encode_shf, encode_shfl, encode_stg_u, encode_stl, encode_sts_u, encode_suatom, encode_suld,
    encode_sust, encode_tex, encode_tld, encode_tld4, encode_tmml, encode_ttugo, encode_ttuld,
    encode_ttumacrofuse, encode_ttuopen, encode_ttust, encode_txd, encode_txq, encode_ubmsk,
    encode_ubrev, encode_uflo, encode_uiadd3_full, encode_uimad, encode_uisetp, encode_uldc,
    encode_uldc_bindless, encode_uldcg, encode_ulea_full, encode_ulop3, encode_umov, encode_upopc,
    encode_uprmt, encode_usel, encode_usgxt, encode_ushf, encode_uvote, encode_vote,
    encode_warpsync, parse_special_reg, AluSrc, AtomOp, AtomType, BarMode, BarRedOp, CctlOp,
    FloatCmp, Guard, HmmaShape, ImageAccess, ImageDim, ImmaShape, Inst, IntCmp, InterpFreq,
    InterpLoc, IsbeAccess, LdcMode, LdsmLayout, MemEvict, MemOrder, MemScope, MemType, MufuOp,
    OffsetStride, OutType, PixVal, PredCombine, RndMode, Sched, ShflOp, Swizzle, TexDim,
    TexLodMode, TexOffsetMode, TexQuery, TexRef, VoteOp,
};
use crate::{Arch, Builder};
use std::collections::HashMap;

fn strip_comment(line: &str) -> &str {
    let mut end = line.len();
    if let Some(i) = line.find(';') {
        end = end.min(i);
    }
    if let Some(i) = line.find("//") {
        end = end.min(i);
    }
    line[..end].trim()
}

/// Optional manual scheduling suffix: `[d=5, wr=0, rd=1, wt=0x3, yld=1]` at the end of a line.
fn split_sched_override(line: &str) -> Result<(&str, Option<Sched>), String> {
    let trimmed = line.trim();
    if !trimmed.ends_with(']') {
        return Ok((trimmed, None));
    }
    let Some(open) = trimmed.rfind('[') else {
        return Ok((trimmed, None));
    };
    let inner = &trimmed[open + 1..trimmed.len() - 1];
    // Distinguish scheduling annotations (`d=...`, `wr=...`, `wt=...`) from memory/cbuf operands (`[R4.64]`, `c[0][0x10]`).
    if !inner.contains('=') {
        return Ok((trimmed, None));
    }
    let mut sched = Sched::default();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (k, v) = p
            .split_once('=')
            .ok_or_else(|| format!("invalid sched token '{p}'"))?;
        let val = parse_i64(v)? as u64;
        match k.trim().to_ascii_lowercase().as_str() {
            "d" | "delay" => sched.delay = val.min(15) as u8,
            "yld" | "yield" => sched.yld = val != 0,
            "wr" => sched.wr_bar = if val < 6 { Some(val as u8) } else { None },
            "rd" => sched.rd_bar = if val < 6 { Some(val as u8) } else { None },
            "wt" => sched.wt_mask = (val & 0x3F) as u8,
            "reuse" => sched.reuse = (val & 0xF) as u8,
            other => return Err(format!("unknown sched key '{other}'")),
        }
    }
    Ok((trimmed[..open].trim(), Some(sched)))
}

fn parse_gpr(tok: &str) -> Result<u8, String> {
    let t = tok.trim();
    if t.eq_ignore_ascii_case("RZ") {
        return Ok(255);
    }
    let rest = t
        .strip_prefix('R')
        .or_else(|| t.strip_prefix('r'))
        .ok_or_else(|| format!("expected GPR (R0..R254 or RZ), got '{t}'"))?;
    let n: u16 = rest
        .parse()
        .map_err(|_| format!("invalid GPR index in '{t}'"))?;
    if n > 255 {
        return Err(format!("GPR index out of range in '{t}'"));
    }
    Ok(n as u8)
}

fn parse_ugpr(tok: &str) -> Result<u8, String> {
    let t = tok.trim();
    if t.eq_ignore_ascii_case("URZ") {
        return Ok(63);
    }
    let rest = t
        .strip_prefix("UR")
        .or_else(|| t.strip_prefix("ur"))
        .or_else(|| t.strip_prefix("Ur"))
        .or_else(|| t.strip_prefix("uR"))
        .ok_or_else(|| format!("expected UGPR (UR0..UR62 or URZ), got '{t}'"))?;
    let n: u16 = rest
        .parse()
        .map_err(|_| format!("invalid UGPR index in '{t}'"))?;
    if n > 63 {
        return Err(format!("UGPR index out of range in '{t}'"));
    }
    Ok(n as u8)
}

fn parse_pred(tok: &str) -> Result<(u8, bool), String> {
    let t = tok.trim();
    let (inv, core) = if let Some(r) = t.strip_prefix('!') {
        (true, r.trim())
    } else {
        (false, t)
    };
    if core.eq_ignore_ascii_case("PT") {
        return Ok((7, inv));
    }
    let rest = core
        .strip_prefix('P')
        .or_else(|| core.strip_prefix('p'))
        .ok_or_else(|| format!("expected predicate (P0..P6 or PT), got '{t}'"))?;
    let n: u8 = rest
        .parse()
        .map_err(|_| format!("invalid predicate in '{t}'"))?;
    if n > 7 {
        return Err(format!("predicate out of range in '{t}'"));
    }
    Ok((n, inv))
}

fn parse_upred(tok: &str) -> Result<(u8, bool), String> {
    let t = tok.trim();
    let (inv, core) = if let Some(r) = t.strip_prefix('!') {
        (true, r.trim())
    } else {
        (false, t)
    };
    if core.eq_ignore_ascii_case("UPT") || core.eq_ignore_ascii_case("PT") {
        return Ok((7, inv));
    }
    let rest = core
        .strip_prefix("UP")
        .or_else(|| core.strip_prefix("up"))
        .or_else(|| core.strip_prefix("Up"))
        .or_else(|| core.strip_prefix("uP"))
        .ok_or_else(|| format!("expected uniform predicate (UP0..UP6 or UPT), got '{t}'"))?;
    let n: u8 = rest
        .parse()
        .map_err(|_| format!("invalid uniform predicate in '{t}'"))?;
    if n > 7 {
        return Err(format!("uniform predicate out of range in '{t}'"));
    }
    Ok((n, inv))
}

fn parse_cbuf(tok: &str) -> Result<(u8, u16), String> {
    // Format: c[bank][offset]
    let t = tok.trim();
    let rest = t
        .strip_prefix("c[")
        .or_else(|| t.strip_prefix("C["))
        .ok_or_else(|| format!("expected c[bank][offset], got '{t}'"))?;
    let (bank_s, after) = rest
        .split_once("][")
        .ok_or_else(|| format!("invalid cbuf syntax '{t}'"))?;
    let off_s = after
        .strip_suffix(']')
        .ok_or_else(|| format!("missing closing ']' in '{t}'"))?;
    let bank = parse_i64(bank_s)?;
    let off = parse_i64(off_s)?;
    if !(0..32).contains(&bank) || !(0..0x10000).contains(&off) {
        return Err(format!("cbuf bank/offset out of range in '{t}'"));
    }
    Ok((bank as u8, off as u16))
}

fn parse_alu_src(tok: &str) -> Result<AluSrc, String> {
    let mut t = tok.trim();
    // Strip optional FP16x2 lane swizzle suffix (`.H0_H0` / `.H1_H1`)
    let mut swizzle = Swizzle::None;
    let t_up = t.to_ascii_uppercase();
    if t_up.ends_with(".H0_H0") {
        swizzle = Swizzle::H0H0;
        t = &t[..t.len() - 6];
    } else if t_up.ends_with(".H1_H1") {
        swizzle = Swizzle::H1H1;
        t = &t[..t.len() - 6];
    }
    let neg = if let Some(r) = t.strip_prefix('-').or_else(|| t.strip_prefix('~')) {
        // Distinguish negative number literal `-1` from `-R2` / `-UR2` / `-|R2|` / `-c[0][0]`
        let r_trim = r.trim();
        if r_trim.starts_with('R')
            || r_trim.starts_with('r')
            || r_trim.starts_with('U')
            || r_trim.starts_with('u')
            || r_trim.starts_with('|')
            || r_trim.starts_with('c')
            || r_trim.starts_with('C')
        {
            t = r_trim;
            true
        } else {
            false
        }
    } else {
        false
    };
    let abs = if let Some(inner) = t.strip_prefix('|').and_then(|s| s.strip_suffix('|')) {
        t = inner.trim();
        true
    } else {
        false
    };
    if t.starts_with("c[") || t.starts_with("C[") {
        let (bank, offset) = parse_cbuf(t)?;
        return Ok(AluSrc::CBuf {
            bank,
            offset,
            neg,
            abs,
            swizzle,
        });
    }
    if t.eq_ignore_ascii_case("URZ")
        || ((t.starts_with("UR") || t.starts_with("ur") || t.starts_with("Ur") || t.starts_with("uR"))
            && t.len() > 2
            && t[2..].chars().all(|c| c.is_ascii_digit()))
    {
        let reg = parse_ugpr(t)?;
        return Ok(AluSrc::UReg {
            reg,
            neg,
            abs,
            swizzle,
        });
    }
    if t.eq_ignore_ascii_case("RZ")
        || ((t.starts_with('R') || t.starts_with('r'))
            && t[1..].chars().all(|c| c.is_ascii_digit())
            && t.len() > 1)
    {
        let reg = parse_gpr(t)?;
        return Ok(AluSrc::Reg {
            reg,
            neg,
            abs,
            swizzle,
        });
    }
    let imm = parse_u32_lit(t)?;
    Ok(AluSrc::Imm32(imm))
}

/// Parse `[UR4.64]`, `[UR4.64 + 0x10]`, `[UR4 + 16]` for `ULDCG`.
fn parse_umem_operand(tok: &str) -> Result<(u8, i32), String> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected uniform memory operand [URaddr...], got '{t}'"))?
        .trim();
    let (reg_part, offset) = if let Some((l, r)) = inner.split_once('+') {
        (l.trim(), parse_i64(r.trim())? as i32)
    } else if let Some((l, r)) = inner.split_once('-') {
        (l.trim(), -(parse_i64(r.trim())? as i32))
    } else {
        (inner, 0)
    };
    let reg_base = reg_part.strip_suffix(".64").unwrap_or(reg_part);
    let reg = parse_ugpr(reg_base)?;
    Ok((reg, offset))
}

/// Parsed Turing memory operand supporting `[Raddr.64 + off]`, `[URaddr.64 + Roff + off]`,
/// `[URaddr + Roff.X4 + off]`, and `[Raddr.X4 + off]`.
struct ParsedMemOp {
    reg: u8,
    reg_64: bool,
    ureg: u8,
    ureg_64: bool,
    stride: OffsetStride,
    offset: i32,
}

fn parse_mem_operand_ex(tok: &str, default_global: bool) -> Result<ParsedMemOp, String> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected memory operand [...], got '{t}'"))?
        .trim();

    // Split on top-level '+' and '-' into signed terms.
    let mut terms: Vec<(bool, &str)> = Vec::new();
    let mut neg = false;
    let mut start = 0usize;
    for (i, ch) in inner.char_indices() {
        if ch == '+' || ch == '-' {
            let part = inner[start..i].trim();
            if !part.is_empty() {
                terms.push((neg, part));
            }
            neg = ch == '-';
            start = i + 1;
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        terms.push((neg, tail));
    }

    let mut reg = 255u8;
    let mut reg_64 = false;
    let mut ureg = 63u8;
    let mut ureg_64 = false;
    let mut stride = OffsetStride::X1;
    let mut offset: i64 = 0;

    for (is_neg, raw) in terms {
        let up = raw.to_ascii_uppercase();
        if !is_neg && (up.starts_with("UR") || up == "URZ") {
            let (base, is64) = if let Some(b) = raw.strip_suffix(".64") {
                (b, true)
            } else {
                (raw, default_global)
            };
            ureg = parse_ugpr(base)?;
            ureg_64 = is64;
        } else if !is_neg && (up.starts_with('R') || up == "RZ") {
            let mut base = raw;
            let mut is64 = false;
            if let Some(b) = base.strip_suffix(".64") {
                base = b;
                is64 = true;
            } else if let Some(b) = base.strip_suffix(".X4").or_else(|| base.strip_suffix(".x4")) {
                base = b;
                stride = OffsetStride::X4;
            } else if let Some(b) = base.strip_suffix(".X8").or_else(|| base.strip_suffix(".x8")) {
                base = b;
                stride = OffsetStride::X8;
            } else if let Some(b) = base.strip_suffix(".X16").or_else(|| base.strip_suffix(".x16")) {
                base = b;
                stride = OffsetStride::X16;
            }
            reg = parse_gpr(base)?;
            reg_64 = is64;
        } else {
            let v = parse_i64(raw)?;
            offset += if is_neg { -v } else { v };
        }
    }

    if default_global && ureg == 63 {
        // When UGPR is URZ (unused), Mesa NAK sets ureg_64 = true so GPR can be 64-bit.
        ureg_64 = true;
        if reg != 255 {
            reg_64 = true;
        }
    }

    Ok(ParsedMemOp {
        reg,
        reg_64,
        ureg,
        ureg_64,
        stride,
        offset: offset as i32,
    })
}

/// Parse `[R4.64]`, `[R4.64 + 0x10]`, `[R4]`, `[R4 + 16]`.
fn parse_mem_operand(tok: &str) -> Result<(u8, i32), String> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected memory operand [Raddr...], got '{t}'"))?
        .trim();
    let (reg_part, offset) = if let Some((l, r)) = inner.split_once('+') {
        (l.trim(), parse_i64(r.trim())? as i32)
    } else if let Some((l, r)) = inner.split_once('-') {
        (l.trim(), -(parse_i64(r.trim())? as i32))
    } else {
        (inner, 0)
    };
    let reg_base = reg_part.strip_suffix(".64").unwrap_or(reg_part);
    let reg = parse_gpr(reg_base)?;
    Ok((reg, offset))
}

fn split_operands(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

const UREG_SLOT_BASE: u16 = 256;
const UPRED_SLOT_BASE: u8 = 8;

#[inline]
fn gpr_slot(r: u8) -> u16 {
    r as u16
}

#[inline]
fn ugpr_slot(u: u8) -> u16 {
    UREG_SLOT_BASE + (u & 0x3F) as u16
}

#[inline]
fn is_zero_slot(slot: u16) -> bool {
    slot == 255 || slot == UREG_SLOT_BASE + 63
}

/// SM 7.5 execution pipe class for exact RAW/WAW stall calculation (from MIT Mesa NAK).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pipe {
    Alu,
    Fma,
    Fp16,
    Udp,
    Uldc,
    Umov,
    R2ur,
    Decoupled,
}

impl Pipe {
    fn of_op(base_op: &str) -> Self {
        match base_op {
            "FADD" | "FMUL" | "FFMA" | "IMAD" | "IDP4A" | "DP4A" => Pipe::Fma,
            "HADD2" | "HFMA2" | "HMUL2" | "HSET2" | "HSETP2" => Pipe::Fp16,
            "ULDC" | "ULDCG" | "UVOTE" => Pipe::Uldc,
            "UMOV" => Pipe::Umov,
            "S2UR" | "R2UR" => Pipe::R2ur,
            "UIADD3" | "UIMAD" | "ULOP3" | "USHF" | "ULEA" | "UBMSK" | "USGXT" | "UFLO"
            | "UBREV" | "UPOPC" | "UPRMT" | "USEL" | "UISETP" | "UPLOP3" => Pipe::Udp,
            "LDG" | "STG" | "LDS" | "STS" | "LDL" | "STL" | "LDC" | "ATOMS" | "ATOMG" | "RED"
            | "MUFU" | "SHFL" | "F2F" | "F2I" | "I2F" | "FRND" | "POPC" | "FLO" | "BREV"
            | "MATCH" | "S2R" | "BAR" | "MEMBAR" | "WARPSYNC" | "BRA" | "EXIT"
            | "DADD" | "DMUL" | "DFMA" | "DSETP" | "FSWZADD"
            | "BCLEAR" | "BMOV" | "BSSY" | "BSYNC" | "BREAK" | "NANOSLEEP" | "CCTL"
            | "LDSM" | "MOVM" | "HMMA" | "IMMA"
            | "TEX" | "TLD" | "TLD4" | "TMML" | "TXD" | "TXQ"
            | "SULD" | "SUST" | "SUATOM" | "SURED"
            | "AL2P" | "ALD" | "AST" | "IPA" | "LDTRAM" | "ISBERD" | "ISBEWR" | "KILL"
            | "PIXLD" | "OUT"
            | "TTUOPEN" | "TTUST" | "TTULD" | "TTUGO" => Pipe::Decoupled,
            _ => Pipe::Alu,
        }
    }

    fn raw_latency(writer: Pipe, reader: Pipe) -> u8 {
        match writer {
            Pipe::Alu => match reader {
                Pipe::Alu => 4,
                Pipe::Fma => 5,
                Pipe::Fp16 | Pipe::Decoupled | Pipe::R2ur => 6,
                _ => 5,
            },
            Pipe::Fma => match reader {
                Pipe::Fma => 4,
                Pipe::Alu => 5,
                Pipe::Fp16 | Pipe::Decoupled | Pipe::R2ur => 6,
                _ => 5,
            },
            Pipe::Fp16 => match reader {
                Pipe::Fp16 => 6,
                _ => 8,
            },
            Pipe::Udp => match reader {
                Pipe::Udp => 4,
                Pipe::Alu | Pipe::Fma | Pipe::Fp16 => 6,
                Pipe::Umov => 7,
                Pipe::Decoupled | Pipe::R2ur => 9,
                Pipe::Uldc => 12,
            },
            Pipe::Uldc | Pipe::Umov => match reader {
                Pipe::Uldc => 5,
                _ => 2,
            },
            Pipe::R2ur => 2,
            Pipe::Decoupled => 1,
        }
    }

    /// Exact SM 7.5 WAW latency between fixed-latency pipes (from MIT Mesa NAK).
    fn waw_latency(w1: Pipe, w2: Pipe, w2_predicated: bool) -> u8 {
        match (w1, w2) {
            (Pipe::Udp, Pipe::Umov | Pipe::Uldc) => 7,
            (Pipe::Udp, Pipe::R2ur) => if w2_predicated { 10 } else { 6 },
            (Pipe::Uldc | Pipe::Umov, Pipe::R2ur) => 4,
            (Pipe::R2ur, Pipe::Udp | Pipe::Umov | Pipe::Uldc | Pipe::R2ur) => 2,
            (Pipe::Fp16, Pipe::Alu | Pipe::Fma) => 4,
            (_, Pipe::Decoupled) => Pipe::raw_latency(w1, Pipe::Decoupled),
            _ => 1,
        }
    }

    /// Exact SM 7.5 WAR latency between fixed-latency pipes (from MIT Mesa NAK).
    fn war_latency(reader: Pipe, writer: Pipe) -> u8 {
        match (reader, writer) {
            (Pipe::Udp, Pipe::Umov | Pipe::Uldc) => 3,
            (Pipe::Alu | Pipe::Fma, Pipe::Fp16 | Pipe::Decoupled) => 2,
            _ => 1,
        }
    }
}

/// Lightweight dependency tracker for automatic Turing `sm_75` barrier/stall scheduling.
/// Tracks both vector GPRs (`0..254`, `255=RZ`) and uniform GPRs (`256..318`, `319=URZ`),
/// plus vector predicates (`0..6`, `7=PT`) and uniform predicates (`8..14`, `15=UPT`).
struct AutoSched {
    /// Bitmask of pending variable-latency write barriers (`0..6`) per GPR/UGPR slot.
    reg_wr_bar: [u8; 320],
    /// Bitmask of pending decoupled read barriers (`0..6`) per GPR/UGPR slot for WAR tracking.
    reg_rd_bar: [u8; 320],
    /// Outstanding hardware scoreboard counter per barrier (`0..6`, HW limit = 63).
    bar_count: [u8; 6],
    /// Next rotating write scoreboard barrier index (`0..5`; barrier 5 is dedicated to `rd_bar`).
    next_bar: u8,
    /// Active write-barrier burst index and flag so consecutive LDS/LDG loads share one barrier,
    /// preserving distinct barriers across software-pipelined stages (e.g. LDS prefetch vs FFMA).
    cur_wr_bar: u8,
    wr_burst_open: bool,
    /// Pending fixed-latency writes: `(base_slot, count, elapsed_cycles, writer_pipe)`.
    prev_writes: Vec<(u16, u8, u8, Pipe)>,
    /// Pending fixed-latency reads for non-trivial WAR hazards (`Udp -> Umov/Uldc = 3`,
    /// `Alu/Fma -> Fp16/Decoupled = 2`): `(base_slot, count, elapsed_cycles, reader_pipe)`.
    prev_reads: Vec<(u16, u8, u8, Pipe)>,
    /// Pending predicate (`0..7`) and uniform predicate (`8..15`) writes: `(rem_alu, rem_guard)`.
    pred_pending: [(u8, u8); 16],
    /// Bitmask of pending variable-latency write barriers (`0..6`) per predicate slot (e.g. `DSETP`).
    pred_wr_bar: [u8; 16],
}

impl AutoSched {
    fn new() -> Self {
        Self {
            reg_wr_bar: [0; 320],
            reg_rd_bar: [0; 320],
            bar_count: [0; 6],
            next_bar: 0,
            cur_wr_bar: 0,
            wr_burst_open: false,
            prev_writes: Vec::new(),
            prev_reads: Vec::new(),
            pred_pending: [(0, 0); 16],
            pred_wr_bar: [0; 16],
        }
    }

    fn all_pending_bar_mask(&self) -> u8 {
        let mut mask = 0u8;
        for &slot in self
            .reg_wr_bar
            .iter()
            .chain(self.reg_rd_bar.iter())
            .chain(self.pred_wr_bar.iter())
        {
            mask |= slot;
        }
        for i in 0..6u8 {
            if self.bar_count[i as usize] > 0 {
                mask |= 1u8 << i;
            }
        }
        mask
    }

    fn max_pending_fixed_stall(&self) -> u8 {
        let mut s = 0u8;
        for &(_, _, elapsed, wpipe) in &self.prev_writes {
            let worst: u8 = match wpipe {
                Pipe::Alu | Pipe::Fma => 6,
                Pipe::Fp16 => 8,
                Pipe::Udp => 12,
                Pipe::Uldc | Pipe::Umov => 5,
                Pipe::R2ur => 2,
                Pipe::Decoupled => 1,
            };
            s = s.max(worst.saturating_sub(elapsed));
        }
        for &(_, _, elapsed, rpipe) in &self.prev_reads {
            let worst: u8 = match rpipe {
                Pipe::Udp => 3,
                Pipe::Alu | Pipe::Fma => 2,
                _ => 1,
            };
            s = s.max(worst.saturating_sub(elapsed));
        }
        for &(pa, pg) in &self.pred_pending {
            s = s.max(pa).max(pg);
        }
        s
    }

    fn retire_bars(&mut self, mask: u8) {
        if mask == 0 {
            return;
        }
        let keep = !mask;
        for slot in self
            .reg_wr_bar
            .iter_mut()
            .chain(self.reg_rd_bar.iter_mut())
            .chain(self.pred_wr_bar.iter_mut())
        {
            *slot &= keep;
        }
        for i in 0..6u8 {
            if (mask & (1u8 << i)) != 0 {
                self.bar_count[i as usize] = 0;
            }
        }
        if (mask & (1u8 << self.cur_wr_bar)) != 0 {
            self.wr_burst_open = false;
        }
    }

    fn clear_all(&mut self) {
        self.reg_wr_bar = [0; 320];
        self.reg_rd_bar = [0; 320];
        self.bar_count = [0; 6];
        self.wr_burst_open = false;
        self.prev_writes.clear();
        self.prev_reads.clear();
        self.pred_pending = [(0, 0); 16];
        self.pred_wr_bar = [0; 16];
    }

    fn end_wr_burst(&mut self) {
        self.wr_burst_open = false;
    }

    fn alloc_wr_bar(&mut self) -> (u8, u8) {
        // Group consecutive variable-latency writes (e.g., an LDS/LDG burst) onto one barrier
        // so distinct software-pipelined stages get distinct barriers (B0..B4) instead of
        // wrapping around and forcing FFMA stage N to stall on prefetch stage N+1.
        if self.wr_burst_open && self.bar_count[self.cur_wr_bar as usize] < 24 {
            let b = self.cur_wr_bar;
            self.bar_count[b as usize] += 1;
            return (b, 0);
        }
        // Prefer an idle barrier in 0..5 so independent stages don't wait on each other.
        // Barrier 5 is reserved for decoupled rd_bar.
        let mut chosen = self.next_bar;
        for i in 0..5u8 {
            let cand = (self.next_bar + i) % 5;
            if self.bar_count[cand as usize] == 0 {
                chosen = cand;
                break;
            }
        }
        self.next_bar = (chosen + 1) % 5;
        self.cur_wr_bar = chosen;
        self.wr_burst_open = true;
        let bit = 1u8 << chosen;
        let reuse_wt = if self.bar_count[chosen as usize] >= 32 {
            self.retire_bars(bit);
            self.wr_burst_open = true;
            bit
        } else {
            0
        };
        self.bar_count[chosen as usize] += 1;
        (chosen, reuse_wt)
    }

    fn alloc_rd_bar(&mut self) -> (u8, u8) {
        const RD_BAR: u8 = 5;
        let bit = 1u8 << RD_BAR;
        let reuse_wt = if self.bar_count[RD_BAR as usize] >= 32 {
            self.retire_bars(bit);
            bit
        } else {
            0
        };
        self.bar_count[RD_BAR as usize] += 1;
        (RD_BAR, reuse_wt)
    }

    fn collect_wait_mask(
        &mut self,
        guard: Guard,
        read_regs: &[(u16, u8)],
        write_regs: &[(u16, u8)],
        pred_reads: &[u8],
        pred_writes: &[(u8, u8)],
    ) -> u8 {
        let mut mask = 0u8;
        if guard.pred < 7 {
            mask |= self.pred_wr_bar[guard.pred as usize];
        }
        for &p in pred_reads {
            if p < 7 || (p >= UPRED_SLOT_BASE && p < UPRED_SLOT_BASE + 7) {
                mask |= self.pred_wr_bar[p as usize];
            }
        }
        for &(p, _) in pred_writes {
            if p < 7 || (p >= UPRED_SLOT_BASE && p < UPRED_SLOT_BASE + 7) {
                mask |= self.pred_wr_bar[p as usize];
            }
        }
        // RAW on variable-latency write barriers
        for &(base, cnt) in read_regs {
            if is_zero_slot(base) {
                continue;
            }
            let limit = if base < UREG_SLOT_BASE { 255 } else { UREG_SLOT_BASE + 63 };
            for r in base..base.saturating_add(cnt as u16).min(limit) {
                mask |= self.reg_wr_bar[r as usize];
            }
        }
        // WAW on variable-latency write barriers + WAR on decoupled read barriers
        for &(base, cnt) in write_regs {
            if is_zero_slot(base) {
                continue;
            }
            let limit = if base < UREG_SLOT_BASE { 255 } else { UREG_SLOT_BASE + 63 };
            for r in base..base.saturating_add(cnt as u16).min(limit) {
                mask |= self.reg_wr_bar[r as usize];
                mask |= self.reg_rd_bar[r as usize];
            }
        }
        self.retire_bars(mask);
        mask
    }

    fn needed_stall_for_prev(
        &self,
        guard: Guard,
        read_regs: &[(u16, u8)],
        write_regs: &[(u16, u8)],
        pred_reads: &[u8],
        reader_pipe: Pipe,
        is_decoupled: bool,
        pred_needs_disp_lat: bool,
    ) -> u8 {
        let mut stall = 0u8;
        if guard.pred < 7 {
            stall = stall.max(self.pred_pending[guard.pred as usize].1);
        }
        for &p in pred_reads {
            if p < 7 || (p >= UPRED_SLOT_BASE && p < UPRED_SLOT_BASE + 7) {
                let (pa, pg) = self.pred_pending[p as usize];
                let need = if pred_needs_disp_lat { pg } else { pa };
                stall = stall.max(need);
            }
        }
        for &(rbase, rcnt) in read_regs {
            if is_zero_slot(rbase) {
                continue;
            }
            let r_end = rbase.saturating_add(rcnt as u16);
            for &(wbase, wcnt, elapsed, wpipe) in &self.prev_writes {
                let w_end = wbase.saturating_add(wcnt as u16);
                if rbase < w_end && wbase < r_end {
                    let lat = Pipe::raw_latency(wpipe, reader_pipe);
                    stall = stall.max(lat.saturating_sub(elapsed));
                }
            }
        }
        let w2_pred = guard.pred < 7;
        for &(dbase, dcnt) in write_regs {
            if is_zero_slot(dbase) {
                continue;
            }
            let d_end = dbase.saturating_add(dcnt as u16);
            // Fixed-latency WAW hazards (e.g. Udp -> Umov/Uldc = 7, Udp -> R2UR = 6/10,
            // Fp16 -> Alu/Fma = 4, and any fixed write -> Decoupled).
            for &(wbase, wcnt, elapsed, wpipe) in &self.prev_writes {
                let w_end = wbase.saturating_add(wcnt as u16);
                if dbase < w_end && wbase < d_end {
                    let mut lat = Pipe::waw_latency(wpipe, reader_pipe, w2_pred);
                    if is_decoupled {
                        lat = lat.max(Pipe::raw_latency(wpipe, Pipe::Decoupled));
                    }
                    if lat > 1 {
                        stall = stall.max(lat.saturating_sub(elapsed));
                    }
                }
            }
            // Fixed-latency WAR hazards (e.g. Udp read -> Umov/Uldc write = 3,
            // Alu/Fma read -> Fp16/Decoupled write = 2).
            let eff_writer_pipe = if is_decoupled {
                Pipe::Decoupled
            } else {
                reader_pipe
            };
            for &(rbase, rcnt, elapsed, rpipe) in &self.prev_reads {
                let r_end = rbase.saturating_add(rcnt as u16);
                if dbase < r_end && rbase < d_end {
                    let lat = Pipe::war_latency(rpipe, eff_writer_pipe);
                    if lat > 1 {
                        stall = stall.max(lat.saturating_sub(elapsed));
                    }
                }
            }
        }
        stall
    }

    fn advance_cycles(&mut self, cyc: u8) {
        self.prev_writes.retain_mut(|(_, _, elapsed, _)| {
            *elapsed = elapsed.saturating_add(cyc);
            *elapsed < 15
        });
        self.prev_reads.retain_mut(|(_, _, elapsed, _)| {
            *elapsed = elapsed.saturating_add(cyc);
            *elapsed < 4
        });
        for (pa, pg) in &mut self.pred_pending {
            *pa = pa.saturating_sub(cyc);
            *pg = pg.saturating_sub(cyc);
        }
    }

    fn record_fixed_reads(&mut self, read_regs: &[(u16, u8)], pipe: Pipe) {
        if !matches!(pipe, Pipe::Udp | Pipe::Alu | Pipe::Fma) {
            return;
        }
        for &(base, cnt) in read_regs {
            if !is_zero_slot(base) {
                self.prev_reads.push((base, cnt, 0, pipe));
            }
        }
    }

    fn record_fixed_write(&mut self, base: u16, cnt: u8, pipe: Pipe) {
        if is_zero_slot(base) {
            return;
        }
        let limit = if base < UREG_SLOT_BASE { 255 } else { UREG_SLOT_BASE + 63 };
        for r in base..base.saturating_add(cnt as u16).min(limit) {
            self.reg_wr_bar[r as usize] = 0;
        }
        self.prev_writes.push((base, cnt, 0, pipe));
    }

    fn record_var_write(&mut self, base: u16, cnt: u8) -> (u8, u8) {
        let (b, reuse_wt) = self.alloc_wr_bar();
        let bit = 1u8 << b;
        if !is_zero_slot(base) {
            let limit = if base < UREG_SLOT_BASE { 255 } else { UREG_SLOT_BASE + 63 };
            for r in base..base.saturating_add(cnt as u16).min(limit) {
                self.reg_wr_bar[r as usize] |= bit;
            }
        }
        (b, reuse_wt)
    }

    fn record_reads_on_bar(&mut self, read_regs: &[(u16, u8)], b: u8) {
        let bit = 1u8 << b;
        for &(base, cnt) in read_regs {
            if is_zero_slot(base) {
                continue;
            }
            let limit = if base < UREG_SLOT_BASE { 255 } else { UREG_SLOT_BASE + 63 };
            for r in base..base.saturating_add(cnt as u16).min(limit) {
                self.reg_rd_bar[r as usize] |= bit;
            }
        }
    }

    fn record_decoupled_reads(&mut self, read_regs: &[(u16, u8)]) -> (Option<u8>, u8) {
        let has_real = read_regs.iter().any(|&(base, _)| !is_zero_slot(base));
        if !has_real {
            return (None, 0);
        }
        let (b, reuse_wt) = self.alloc_rd_bar();
        self.record_reads_on_bar(read_regs, b);
        (Some(b), reuse_wt)
    }

    fn record_pred_write(&mut self, pred: u8, alu_lat: u8, guard_lat: u8) {
        if pred < 7 || (pred >= UPRED_SLOT_BASE && pred < UPRED_SLOT_BASE + 7) {
            self.pred_wr_bar[pred as usize] = 0;
            self.pred_pending[pred as usize] = (alu_lat, guard_lat);
        }
    }

    fn record_var_pred_write(&mut self, pred_writes: &[(u8, u8)]) -> (u8, u8) {
        let (b, reuse_wt) = self.alloc_wr_bar();
        let bit = 1u8 << b;
        for &(p, _) in pred_writes {
            if p < 7 || (p >= UPRED_SLOT_BASE && p < UPRED_SLOT_BASE + 7) {
                self.pred_wr_bar[p as usize] |= bit;
            }
        }
        (b, reuse_wt)
    }
}

enum Emitted {
    Raw(Inst),
    Branch {
        guard: Guard,
        sched: Sched,
        label_id: u32,
    },
    Bssy {
        guard: Guard,
        bar: u8,
        cond_pred: u8,
        cond_inv: bool,
        sched: Sched,
        label_id: u32,
    },
}

/// Memory ordering class used by the basic-block instruction scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemClass {
    None,
    GlobalLoad,
    GlobalStore,
    SharedLoad,
    SharedStore,
    LocalLoad,
    LocalStore,
    Barrier,
}

impl MemClass {
    fn of_op(base_op: &str) -> Self {
        match base_op {
            "LDG" | "ULDCG" | "TEX" | "TLD" | "TLD4" | "TMML" | "TXD" | "TXQ" | "SULD" => {
                MemClass::GlobalLoad
            }
            "STG" | "ATOMG" | "RED" | "SUST" | "SUATOM" | "SURED" => MemClass::GlobalStore,
            "LDS" | "LDSM" => MemClass::SharedLoad,
            "STS" | "ATOMS" => MemClass::SharedStore,
            "LDL" => MemClass::LocalLoad,
            "STL" => MemClass::LocalStore,
            "CS2R" | "BAR" | "MEMBAR" | "WARPSYNC" | "BRA" | "EXIT" | "NOP" | "BCLEAR"
            | "BMOV" | "BSSY" | "BSYNC" | "BREAK" | "NANOSLEEP" | "CCTL"
            | "AL2P" | "ALD" | "AST" | "IPA" | "LDTRAM" | "ISBERD" | "ISBEWR" | "KILL"
            | "PIXLD" | "OUT" | "TTUOPEN" | "TTUST" | "TTULD" | "TTUGO" | "TTUMACROFUSE" => {
                MemClass::Barrier
            }
            _ => MemClass::None,
        }
    }

    fn conflicts(a: MemClass, b: MemClass) -> bool {
        use MemClass::*;
        match (a, b) {
            (Barrier, _) | (_, Barrier) => true,
            (GlobalStore, GlobalLoad | GlobalStore) | (GlobalLoad, GlobalStore) => true,
            (SharedStore, SharedLoad | SharedStore) | (SharedLoad, SharedStore) => true,
            (LocalStore, LocalLoad | LocalStore) | (LocalLoad, LocalStore) => true,
            _ => false,
        }
    }
}

struct ParsedInst {
    item: Emitted,
    guard: Guard,
    base_op: String,
    pipe: Pipe,
    mem_class: MemClass,
    reads: Vec<(u16, u8)>,
    pred_reads: Vec<u8>,
    fixed_write: Option<(u16, u8, u8)>,
    var_write: Option<(u16, u8)>,
    var_pred_write: bool,
    decoupled_read: bool,
    drain_all: bool,
    pred_writes: Vec<(u8, u8)>,
    manual_sched: Option<Sched>,
}

impl ParsedInst {
    fn is_schedulable(&self) -> bool {
        self.manual_sched.is_none() && !self.drain_all && self.mem_class != MemClass::Barrier
    }

    fn is_decoupled(&self) -> bool {
        self.var_write.is_some() || self.var_pred_write || self.decoupled_read
    }

    fn write_ranges(&self) -> Vec<(u16, u8)> {
        let mut out = Vec::with_capacity(2);
        if let Some((base, cnt, _)) = self.fixed_write {
            if !is_zero_slot(base) {
                out.push((base, cnt));
            }
        }
        if let Some((base, cnt)) = self.var_write {
            if !is_zero_slot(base) && !out.iter().any(|&(b, c)| b == base && c == cnt) {
                out.push((base, cnt));
            }
        }
        out
    }

    fn pred_needs_disp_lat(&self) -> bool {
        // On SM 7.5, VOTE/UVOTE (CoupledDisp), FP16, and Decoupled ops read source predicates
        // with 12-cycle (14 for FP16 writer) latency rather than 4-cycle CoupledAlu latency.
        self.is_decoupled()
            || matches!(self.pipe, Pipe::Fp16 | Pipe::Decoupled | Pipe::Uldc)
            || self.base_op == "VOTE"
    }

    fn all_pred_reads(&self) -> Vec<(u8, bool)> {
        // (pred_slot, needs_guard_latency)
        let mut out = Vec::with_capacity(self.pred_reads.len() + 1);
        if self.guard.pred < 7 {
            out.push((self.guard.pred, true));
        }
        let disp_pred = self.pred_needs_disp_lat();
        for &p in &self.pred_reads {
            if p < 7 || (p >= UPRED_SLOT_BASE && p < UPRED_SLOT_BASE + 7) {
                out.push((p, disp_pred));
            }
        }
        out
    }

    fn sched_raw_latency(&self, reader: &ParsedInst) -> u8 {
        if self.var_write.is_some() {
            match self.base_op.as_str() {
                "LDG" | "LDL" | "ATOMG" => 24,
                "LDS" | "LDC" | "ATOMS" => 16,
                _ => 12,
            }
        } else {
            Pipe::raw_latency(self.pipe, reader.pipe)
        }
    }
}

enum ParsedEntry {
    Label(usize, u32),
    Inst(ParsedInst),
}

fn ranges_overlap(a: (u16, u8), b: (u16, u8)) -> bool {
    if is_zero_slot(a.0) || is_zero_slot(b.0) {
        return false;
    }
    let a_end = a.0.saturating_add(a.1 as u16);
    let b_end = b.0.saturating_add(b.1 as u16);
    a.0 < b_end && b.0 < a_end
}

fn any_range_overlaps(xs: &[(u16, u8)], ys: &[(u16, u8)]) -> bool {
    for &x in xs {
        for &y in ys {
            if ranges_overlap(x, y) {
                return true;
            }
        }
    }
    false
}

/// Basic-block list scheduler for Turing `sm_75`: builds exact RAW/WAR/WAW + predicate +
/// memory-ordering DAG edges and schedules instructions to hoist loads & predicates and
/// fill fixed/variable latency slots with independent ALU/UALU work.
fn list_schedule_slice(block: &mut [ParsedInst]) {
    let n = block.len();
    if n < 2 {
        return;
    }

    let writes: Vec<Vec<(u16, u8)>> = block.iter().map(|i| i.write_ranges()).collect();
    let pred_reads: Vec<Vec<(u8, bool)>> = block.iter().map(|i| i.all_pred_reads()).collect();
    let pred_writes: Vec<Vec<u8>> = block
        .iter()
        .map(|i| {
            i.pred_writes
                .iter()
                .map(|&(p, _)| p)
                .filter(|&p| p < 7 || (p >= UPRED_SLOT_BASE && p < UPRED_SLOT_BASE + 7))
                .collect()
        })
        .collect();

    let mut succs: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    let mut in_deg: Vec<u32> = vec![0; n];

    for i in 0..n {
        let u = &block[i];
        let u_wr = &writes[i];
        let u_rd = &u.reads;
        let u_pr = &pred_reads[i];
        let u_pw = &pred_writes[i];
        let u_decoupled = u.is_decoupled();

        for j in (i + 1)..n {
            let v = &block[j];
            let v_wr = &writes[j];
            let v_rd = &v.reads;
            let v_pr = &pred_reads[j];
            let v_pw = &pred_writes[j];

            let mut edge_lat: Option<u8> = None;

            // 1. Register RAW (u writes -> v reads)
            if any_range_overlaps(u_wr, v_rd) {
                let lat = u.sched_raw_latency(v);
                edge_lat = Some(edge_lat.map_or(lat, |m| m.max(lat)));
            }
            // 2. Register WAW (u writes -> v writes)
            if any_range_overlaps(u_wr, v_wr) {
                let lat = if u.var_write.is_some() {
                    10
                } else {
                    Pipe::waw_latency(u.pipe, v.pipe, v.guard.pred < 7)
                };
                edge_lat = Some(edge_lat.map_or(lat, |m| m.max(lat)));
            }
            // 3. Register WAR (u reads -> v writes)
            if any_range_overlaps(u_rd, v_wr) {
                let lat = if u_decoupled {
                    6
                } else {
                    let v_pipe = if v.is_decoupled() {
                        Pipe::Decoupled
                    } else {
                        v.pipe
                    };
                    Pipe::war_latency(u.pipe, v_pipe)
                };
                edge_lat = Some(edge_lat.map_or(lat, |m| m.max(lat)));
            }
            // 4. Predicate RAW / WAW / WAR
            for &pw in u_pw {
                for &(pr, needs_guard) in v_pr {
                    if pw == pr {
                        let lat = if u.pipe == Pipe::Fp16 {
                            if needs_guard { 14 } else { 8 }
                        } else if needs_guard {
                            12
                        } else {
                            4
                        };
                        edge_lat = Some(edge_lat.map_or(lat, |m| m.max(lat)));
                    }
                }
                if v_pw.contains(&pw) {
                    edge_lat = Some(edge_lat.map_or(1, |m| m.max(1)));
                }
            }
            for &(pr, _) in u_pr {
                if v_pw.contains(&pr) {
                    edge_lat = Some(edge_lat.map_or(0, |m| m.max(0)));
                }
            }
            // 5. Memory ordering within the same address space
            if MemClass::conflicts(u.mem_class, v.mem_class) {
                edge_lat = Some(edge_lat.map_or(1, |m| m.max(1)));
            }

            if let Some(lat) = edge_lat {
                succs[i].push((j, lat));
                in_deg[j] += 1;
            }
        }
    }

    // Compute backward critical-path height (with bonus for global/shared loads so independent
    // memory loads issue as early as possible).
    let mut cp: Vec<u32> = vec![0; n];
    for i in (0..n).rev() {
        let mut h = 0u32;
        for &(j, lat) in &succs[i] {
            h = h.max(lat as u32 + cp[j]);
        }
        let load_bonus = match block[i].mem_class {
            MemClass::GlobalLoad => 64,
            MemClass::SharedLoad => 16,
            _ => {
                if block[i].var_write.is_some()
                    && matches!(
                        block[i].base_op.as_str(),
                        "I2F" | "F2F" | "F2I" | "FRND" | "MUFU"
                    )
                {
                    8
                } else {
                    0
                }
            }
        };
        cp[i] = h + load_bonus;
    }

    let mut ready: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut ready_cycle: Vec<u32> = vec![0; n];
    let mut cur_cycle: u32 = 0;
    let mut order: Vec<usize> = Vec::with_capacity(n);

    while !ready.is_empty() {
        // Pick ready instruction with minimum stall right now, breaking ties by highest critical
        // path height and then earliest original program order.
        let mut best_idx = 0usize;
        let mut best_key = (u32::MAX, 0u32, usize::MAX);
        for (ri, &node) in ready.iter().enumerate() {
            let stall = ready_cycle[node].saturating_sub(cur_cycle);
            let key = (stall, u32::MAX - cp[node], node);
            if key < best_key {
                best_key = key;
                best_idx = ri;
            }
        }
        let u = ready.swap_remove(best_idx);
        let issue_cycle = cur_cycle.max(ready_cycle[u]);
        cur_cycle = issue_cycle + 1;
        order.push(u);

        for &(v, lat) in &succs[u] {
            let avail = issue_cycle + lat as u32;
            if avail > ready_cycle[v] {
                ready_cycle[v] = avail;
            }
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(v);
            }
        }
    }

    debug_assert_eq!(order.len(), n);
    if order.iter().enumerate().all(|(idx, &o)| idx == o) {
        return;
    }

    // Permute `block` in-place according to `order`.
    let mut slots: Vec<Option<ParsedInst>> = block.iter_mut().map(|x| {
        Some(std::mem::replace(
            x,
            ParsedInst {
                item: Emitted::Raw(Inst::default()),
                guard: Guard::default(),
                base_op: String::new(),
                pipe: Pipe::Alu,
                mem_class: MemClass::None,
                reads: Vec::new(),
                pred_reads: Vec::new(),
                fixed_write: None,
                var_write: None,
                var_pred_write: false,
                decoupled_read: false,
                drain_all: false,
                pred_writes: Vec::new(),
                manual_sched: None,
            },
        ))
    }).collect();

    for (dst_idx, &src_idx) in order.iter().enumerate() {
        block[dst_idx] = slots[src_idx].take().unwrap();
    }
}

fn schedule_basic_blocks(entries: &mut [ParsedEntry]) {
    const MAX_WINDOW: usize = 1024;
    let mut i = 0usize;
    let total = entries.len();
    while i < total {
        let is_ok = matches!(&entries[i], ParsedEntry::Inst(pi) if pi.is_schedulable());
        if !is_ok {
            i += 1;
            continue;
        }
        let start = i;
        while i < total
            && (i - start) < MAX_WINDOW
            && matches!(&entries[i], ParsedEntry::Inst(pi) if pi.is_schedulable())
        {
            i += 1;
        }
        let len = i - start;
        if len >= 2 {
            let mut tmp: Vec<ParsedInst> = Vec::with_capacity(len);
            for slot in &mut entries[start..i] {
                if let ParsedEntry::Inst(pi) = std::mem::replace(slot, ParsedEntry::Label(0, 0)) {
                    tmp.push(pi);
                }
            }
            list_schedule_slice(&mut tmp);
            for (dst, pi) in entries[start..i].iter_mut().zip(tmp.into_iter()) {
                *dst = ParsedEntry::Inst(pi);
            }
        }
    }
}

/// Extract Turing hardware GPR operand slots (`[slot0 (24..31), slot1 (32..39), slot2 (64..71)]`)
/// eligible for register-file `.reuse` caching on vector ALU/FMA/FP16 instructions.
fn extract_reuse_slots(base_op: &str, inst: &Inst) -> [Option<u8>; 3] {
    let form = inst.get_bits(9, 11) as u8;
    let s0 = inst.get_bits(24, 31) as u8;
    let s1 = inst.get_bits(32, 39) as u8;
    let s2 = inst.get_bits(64, 71) as u8;
    let reg_opt = |r: u8| if r < 255 { Some(r) } else { None };

    match base_op {
        "FFMA" | "IADD3" | "IMAD" | "IDP4A" | "DP4A" | "LOP3" | "SHF" | "HFMA2" | "PRMT"
        | "LEA" => [
            reg_opt(s0),
            if form == 1 { reg_opt(s1) } else { None },
            reg_opt(s2),
        ],
        "FADD" | "FMUL" | "SEL" | "FMNMX" | "IMNMX" | "HADD2" | "HMUL2" | "HSET2" | "HSETP2"
        | "ISETP" | "FSETP" | "BMSK" | "SGXT" => [
            reg_opt(s0),
            if form == 1 { reg_opt(s1) } else { None },
            None,
        ],
        "MOV" => [None, if form == 1 { reg_opt(s1) } else { None }, None],
        _ => [None, None, None],
    }
}

struct EmittedEntry {
    item: Emitted,
    is_auto: bool,
    guard_uncond: bool,
    reuse_slots: [Option<u8>; 3],
    written_gprs: (u8, u8), // (base_gpr, count); base == 255 if none
}

fn assign_reuse_hints(emitted: &mut [EmittedEntry], label_positions: &[(usize, u32)]) {
    let mut is_label_target = vec![false; emitted.len() + 1];
    for &(pos, _) in label_positions {
        if pos < is_label_target.len() {
            is_label_target[pos] = true;
        }
    }

    // Multi-step lookahead (up to 4 instructions) respecting Turing's 2-entry per-slot
    // operand reuse cache, allowing reuse hints to survive across interleaved non-ALU ops
    // (e.g. LDS/LDG) and outer-product sweeps.
    const MAX_LOOKAHEAD: usize = 4;
    for i in 0..emitted.len().saturating_sub(1) {
        if !emitted[i].is_auto || !emitted[i].guard_uncond {
            continue;
        }
        let cur_slots = emitted[i].reuse_slots;
        if cur_slots == [None, None, None] {
            continue;
        }
        let (wbase, wcnt) = emitted[i].written_gprs;
        let cur_sc = match &emitted[i].item {
            Emitted::Raw(inst) => inst.sched(),
            Emitted::Branch { .. } | Emitted::Bssy { .. } => continue,
        };
        if cur_sc.yld || cur_sc.delay > 6 {
            continue;
        }

        let mut reuse_mask = 0u8;
        let lim = (i + 1 + MAX_LOOKAHEAD).min(emitted.len());
        for k in 0..3usize {
            let Some(r) = cur_slots[k] else { continue };
            if wbase < 255 && r >= wbase && r < wbase.saturating_add(wcnt) {
                continue;
            }
            let mut other_slot_uses = 0u8;
            for j in (i + 1)..lim {
                if is_label_target[j] || !emitted[j].guard_uncond {
                    break;
                }
                let j_sc = match &emitted[j].item {
                    Emitted::Raw(ji) => ji.sched(),
                    Emitted::Branch { .. } | Emitted::Bssy { .. } => break,
                };
                if j_sc.wt_mask != 0 {
                    break;
                }
                if emitted[j].reuse_slots[k] == Some(r) {
                    reuse_mask |= 1u8 << k;
                    break;
                }
                // Stop if `j` overwrites `r`, yields, stalls heavily, or evicts our 2-entry slot cache.
                let (jwb, jwc) = emitted[j].written_gprs;
                if jwb < 255 && r >= jwb && r < jwb.saturating_add(jwc) {
                    break;
                }
                if j_sc.yld || j_sc.delay > 6 {
                    break;
                }
                if emitted[j].reuse_slots[k].is_some() {
                    other_slot_uses += 1;
                    if other_slot_uses >= 2 {
                        break;
                    }
                }
            }
        }
        if reuse_mask != 0 {
            if let Emitted::Raw(ref mut inst) = emitted[i].item {
                let mut sc = inst.sched();
                sc.reuse |= reuse_mask;
                inst.set_sched(sc);
            }
        }
    }
}

fn collect_alu_reads(srcs: &[AluSrc], out: &mut Vec<(u16, u8)>) {
    for s in srcs {
        match *s {
            AluSrc::Reg { reg, .. } if reg != 255 => out.push((gpr_slot(reg), 1)),
            AluSrc::UReg { reg, .. } if reg != 63 => out.push((ugpr_slot(reg), 1)),
            _ => {}
        }
    }
}

/// Assemble Turing `sm_75` SASS source text into `spasm` bytecode.
pub fn assemble_sm75(src: &str, arch: Arch) -> Result<Vec<u8>, AsmError> {
    let mut b = Builder::new(arch);
    let mut labels: HashMap<String, u32> = HashMap::new();
    let mut parsed: Vec<ParsedEntry> = Vec::new();

    // Pre-pass: register all labels so forward branches resolve cleanly.
    for raw_line in src.lines() {
        let line = strip_comment(raw_line);
        if let Some(lbl) = line.strip_suffix(':') {
            let name = lbl.trim();
            if !name.is_empty() && !labels.contains_key(name) {
                let id = b.create_label();
                labels.insert(name.to_owned(), id);
            }
        }
    }

    // Pass 1: Parse instructions & labels into intermediate basic blocks.
    for (line_idx, raw_line) in src.lines().enumerate() {
        let lineno = line_idx + 1;
        let line = strip_comment(raw_line);
        if line.is_empty() {
            continue;
        }
        if let Some(lbl) = line.strip_suffix(':') {
            let name = lbl.trim();
            let id = *labels
                .get(name)
                .ok_or_else(|| AsmError::new(lineno, format!("unknown label '{name}'")))?;
            parsed.push(ParsedEntry::Label(lineno, id));
            continue;
        }
        if line.starts_with('.') {
            let mut parts = line.split_whitespace();
            let dir = parts.next().unwrap();
            match dir {
                ".arch" => {
                    let arg = parts
                        .next()
                        .ok_or_else(|| AsmError::new(lineno, ".arch requires target name"))?;
                    let parsed = Arch::from_name(arg).ok_or_else(|| {
                        AsmError::new(lineno, format!("unknown .arch '{arg}'"))
                    })?;
                    if !parsed.is_nvidia() {
                        return Err(AsmError::new(
                            lineno,
                            format!("expected NVIDIA .arch in sm75 assembler, got '{arg}'"),
                        ));
                    }
                }
                ".lds" | ".smem" => {
                    let arg = parts
                        .next()
                        .ok_or_else(|| AsmError::new(lineno, ".lds requires byte size"))?;
                    let sz = parse_i64(arg).map_err(|e| AsmError::new(lineno, e))?;
                    b.set_lds_bytes(sz as u32);
                }
                ".kernarg" => {
                    let arg = parts
                        .next()
                        .ok_or_else(|| AsmError::new(lineno, ".kernarg requires byte size"))?;
                    let sz = parse_i64(arg).map_err(|e| AsmError::new(lineno, e))?;
                    b.set_kernarg_size(sz as u32);
                }
                _ => {
                    return Err(AsmError::new(
                        lineno,
                        format!("unsupported directive '{dir}'"),
                    ));
                }
            }
            continue;
        }

        let (body, manual_sched) =
            split_sched_override(line).map_err(|e| AsmError::new(lineno, e))?;

        // Parse optional leading predicate guard `@P0` / `@!P0`
        let (guard, rest) = if let Some(after_at) = body.strip_prefix('@') {
            let mut split = after_at.splitn(2, char::is_whitespace);
            let ptok = split.next().unwrap_or("");
            let r = split.next().unwrap_or("").trim();
            let (pred, inv) = parse_pred(ptok).map_err(|e| AsmError::new(lineno, e))?;
            (Guard { pred, inv }, r)
        } else {
            (Guard::default(), body)
        };

        let mut split = rest.splitn(2, char::is_whitespace);
        let mnemonic_raw = split.next().unwrap_or("").trim();
        let ops_str = split.next().unwrap_or("").trim();
        let ops = split_operands(ops_str);
        let mnem_up = mnemonic_raw.to_ascii_uppercase();
        let parts: Vec<&str> = mnem_up.split('.').collect();
        let base_op = parts[0];

        // Collect reads, writes, variable-latency flag, and build the instruction.
        let mut reads: Vec<(u16, u8)> = Vec::new();
        let mut pred_reads: Vec<u8> = Vec::new();
        let mut fixed_write: Option<(u16, u8, u8)> = None;
        let mut var_write: Option<(u16, u8)> = None;
        let mut var_pred_write = false;
        let mut decoupled_read = false;
        let mut drain_all = false;
        let mut pred_writes: Vec<(u8, u8)> = Vec::new();

        // First determine reads & writes so we can patch previous instruction's stall if needed.
        let emit_item = match base_op {
            "NOP" => {
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 1,
                    ..Sched::default()
                });
                Emitted::Raw(encode_nop(guard, sc))
            }
            "EXIT" => {
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_exit(guard, sc))
            }
            "BAR" => {
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                let is_simple_sync = (parts.len() == 1 || parts.get(1) == Some(&"SYNC"))
                    && (ops.is_empty() || (ops.len() == 1 && ops[0].trim() == "0"));
                if is_simple_sync {
                    Emitted::Raw(encode_bar_sync(guard, sc))
                } else {
                    let mode = if parts.contains(&"ARV") {
                        BarMode::Arv
                    } else if parts.contains(&"RED") {
                        BarMode::Red
                    } else if parts.contains(&"SCAN") {
                        BarMode::Scan
                    } else {
                        BarMode::Sync
                    };
                    let red_op = if parts.contains(&"AND") {
                        BarRedOp::And
                    } else if parts.contains(&"OR") {
                        BarRedOp::Or
                    } else {
                        BarRedOp::Popc
                    };
                    if mode == BarMode::Red {
                        if ops.len() != 4 {
                            return Err(AsmError::new(
                                lineno,
                                "BAR.RED expects Rd/Pd, Rbar, Rcnt, Ps",
                            ));
                        }
                        let (dst, pdst) = if red_op == BarRedOp::Popc {
                            let d = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                            var_write = Some((gpr_slot(d), 1));
                            (d, 7u8)
                        } else {
                            let (pd, _) =
                                parse_pred(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                            if pd < 7 {
                                pred_writes.push((pd, 13));
                                var_pred_write = true;
                            }
                            (255u8, pd)
                        };
                        let rbar = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                        let rcnt = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                        let (ps, pinv) =
                            parse_pred(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                        reads.push((gpr_slot(rbar), 1));
                        reads.push((gpr_slot(rcnt), 1));
                        pred_reads.push(ps);
                        decoupled_read = true;
                        Emitted::Raw(encode_bar(
                            guard, mode, red_op, dst, pdst, rbar, rcnt, ps, pinv, sc,
                        ))
                    } else {
                        if ops.len() != 2 {
                            return Err(AsmError::new(
                                lineno,
                                "BAR.SYNC/ARV expects Rbar, Rcnt (or `BAR.SYNC 0`)",
                            ));
                        }
                        let rbar = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                        let rcnt = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                        reads.push((gpr_slot(rbar), 1));
                        reads.push((gpr_slot(rcnt), 1));
                        decoupled_read = true;
                        Emitted::Raw(encode_bar(
                            guard, mode, BarRedOp::Popc, 255, 7, rbar, rcnt, 7, false, sc,
                        ))
                    }
                }
            }
            "BCLEAR" => {
                if ops.len() != 1 {
                    return Err(AsmError::new(lineno, "BCLEAR expects B0..B15"));
                }
                let bar = parse_bar_reg(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_bclear(guard, bar, sc))
            }
            "BMOV" => {
                // BMOV.32[.CLEAR] Rd, B0   or   BMOV.32[.CLEAR] B0, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "BMOV expects `Rd, Bn` or `Bn, Rs`"));
                }
                let clear = parts.contains(&"CLEAR");
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                if let Ok(bar) = parse_bar_reg(ops[0]) {
                    let src = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    reads.push((gpr_slot(src), 1));
                    decoupled_read = true;
                    Emitted::Raw(encode_bmov_to_bar(guard, bar, src, clear, sc))
                } else {
                    let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    let bar = parse_bar_reg(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    var_write = Some((gpr_slot(dst), 1));
                    Emitted::Raw(encode_bmov_to_gpr(guard, dst, bar, clear, sc))
                }
            }
            "BSSY" => {
                // BSSY Bn, label|+offset [, Ps]
                if ops.len() != 2 && ops.len() != 3 {
                    return Err(AsmError::new(lineno, "BSSY expects Bn, target [, Ps]"));
                }
                let bar = parse_bar_reg(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (cp, cinv) = if ops.len() == 3 {
                    let p = parse_pred(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(p.0);
                    p
                } else {
                    (7, false)
                };
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                if let Some(&lbl) = labels.get(ops[1]) {
                    Emitted::Bssy {
                        guard,
                        bar,
                        cond_pred: cp,
                        cond_inv: cinv,
                        sched: sc,
                        label_id: lbl,
                    }
                } else {
                    let rel_tok = ops[1].trim();
                    let rel_tok = rel_tok.strip_prefix('+').unwrap_or(rel_tok);
                    let rel = parse_i64(rel_tok).map_err(|e| AsmError::new(lineno, e))?;
                    Emitted::Raw(
                        encode_bssy(guard, bar, rel, cp, cinv, sc)
                            .map_err(|e| AsmError::new(lineno, e))?,
                    )
                }
            }
            "BSYNC" => {
                // BSYNC Bn [, Ps]
                if ops.len() != 1 && ops.len() != 2 {
                    return Err(AsmError::new(lineno, "BSYNC expects Bn [, Ps]"));
                }
                let bar = parse_bar_reg(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (cp, cinv) = if ops.len() == 2 {
                    let p = parse_pred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(p.0);
                    p
                } else {
                    (7, false)
                };
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_bsync(guard, bar, cp, cinv, sc))
            }
            "BREAK" => {
                // BREAK Bn [, Ps]
                if ops.len() != 1 && ops.len() != 2 {
                    return Err(AsmError::new(lineno, "BREAK expects Bn [, Ps]"));
                }
                let bar = parse_bar_reg(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (cp, cinv) = if ops.len() == 2 {
                    let p = parse_pred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(p.0);
                    p
                } else {
                    (7, false)
                };
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_break(guard, bar, cp, cinv, sc))
            }
            "NANOSLEEP" => {
                if ops.len() != 1 {
                    return Err(AsmError::new(lineno, "NANOSLEEP expects 1 time operand"));
                }
                let time = parse_alu_src(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[time], &mut reads);
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(
                    encode_nanosleep(guard, time, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "CCTL" => {
                // CCTL.<PF1|PF2|WB|IV|IVALL|RS|IVALLP|WBALL|WBALLP> [Raddr.64 + off]
                if ops.len() != 1 {
                    return Err(AsmError::new(lineno, "CCTL expects [Raddr.64 + off]"));
                }
                let (addr, off) =
                    parse_mem_operand(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let cop = parse_cctl_op(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("missing CCTL op in '{mnemonic_raw}'"))
                })?;
                if addr != 255 {
                    reads.push((gpr_slot(addr), 2));
                }
                decoupled_read = true;
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 11,
                    ..Sched::default()
                });
                Emitted::Raw(encode_cctl(guard, cop, addr, off, sc))
            }
            "LDSM" => {
                // LDSM.16.<M88|MT88>.<1|2|4> Rd, [URbase + Roff + imm]
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "LDSM expects Rd, [addr]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let mem =
                    parse_mem_operand_ex(ops[1], false).map_err(|e| AsmError::new(lineno, e))?;
                let raddr = mem.reg;
                let uaddr = if mem.ureg == 63 { None } else { Some(mem.ureg) };
                let off = mem.offset;
                let layout = if parts.contains(&"MT88") {
                    LdsmLayout::Mt88
                } else {
                    LdsmLayout::M88
                };
                let cnt: u8 = if parts.contains(&"4") {
                    4
                } else if parts.contains(&"2") {
                    2
                } else {
                    1
                };
                if let Some(ur) = uaddr {
                    reads.push((ugpr_slot(ur), 1));
                }
                if raddr != 255 {
                    reads.push((gpr_slot(raddr), 1));
                }
                var_write = Some((gpr_slot(dst), cnt));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ldsm(guard, dst, raddr, uaddr, off, cnt, layout, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "MOVM" => {
                // MOVM.16.MT88 Rd, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "MOVM expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                reads.push((gpr_slot(src), 1));
                var_write = Some((gpr_slot(dst), 1));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_movm(guard, dst, src, sc))
            }
            "HMMA" => {
                // HMMA.<1688|16816>.<F32|F16> Rd, Ra, Rb, Rc
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "HMMA expects Rd, Ra, Rb, Rc"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let sa = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let sb = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let sc_r = parse_gpr(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                let shape = if parts.contains(&"16816") {
                    HmmaShape::M16N8K16
                } else {
                    HmmaShape::M16N8K8
                };
                let dst_f32 = !parts.contains(&"F16");
                let a_regs = if shape == HmmaShape::M16N8K16 { 4 } else { 2 };
                let b_regs = if shape == HmmaShape::M16N8K16 { 2 } else { 1 };
                let c_regs = if dst_f32 { 4 } else { 2 };
                reads.push((gpr_slot(sa), a_regs));
                reads.push((gpr_slot(sb), b_regs));
                reads.push((gpr_slot(sc_r), c_regs));
                var_write = Some((gpr_slot(dst), c_regs));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_hmma(guard, dst, sa, sb, sc_r, shape, dst_f32, sc))
            }
            "IMMA" => {
                // IMMA.<8816|8832>.<S8|U8|S4|U4>.<S8|U8|S4|U4>[.SAT] Rd, Ra, Rb, Rc
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "IMMA expects Rd, Ra, Rb, Rc"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let sa = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let sb = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let sc_r = parse_gpr(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                let shape = if parts.contains(&"8832") {
                    ImmaShape::M8N8K32
                } else {
                    ImmaShape::M8N8K16
                };
                let sat = parts.contains(&"SAT");
                let mut itypes = Vec::new();
                for &m in &parts[1..] {
                    match m {
                        "S8" => itypes.push((true, false)),
                        "U8" => itypes.push((false, false)),
                        "S4" => itypes.push((true, true)),
                        "U4" => itypes.push((false, true)),
                        _ => {}
                    }
                }
                let (a_signed, a_4bit) = itypes
                    .first()
                    .copied()
                    .unwrap_or((true, shape == ImmaShape::M8N8K32));
                let (b_signed, b_4bit) = itypes.get(1).copied().unwrap_or((a_signed, a_4bit));
                reads.push((gpr_slot(sa), 1));
                reads.push((gpr_slot(sb), 1));
                reads.push((gpr_slot(sc_r), 2));
                var_write = Some((gpr_slot(dst), 2));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_imma(
                    guard, dst, sa, sb, sc_r, shape, a_signed, b_signed, a_4bit, b_4bit, sat, sc,
                ))
            }
            "BRA" => {
                if ops.len() != 1 {
                    return Err(AsmError::new(lineno, "BRA expects 1 label operand"));
                }
                let lbl = *labels.get(ops[0]).ok_or_else(|| {
                    AsmError::new(lineno, format!("unknown branch target '{}'", ops[0]))
                })?;
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Branch {
                    guard,
                    sched: sc,
                    label_id: lbl,
                }
            }
            "S2R" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "S2R expects Rd, SR_*"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let sr = parse_special_reg(ops[1])
                    .or_else(|| parse_i64(ops[1]).ok().map(|v| v as u8))
                    .ok_or_else(|| {
                        AsmError::new(lineno, format!("unknown special register '{}'", ops[1]))
                    })?;
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 1,
                    ..Sched::default()
                });
                Emitted::Raw(encode_s2r(guard, dst, sr, sc))
            }
            "CS2R" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "CS2R expects Rd, SR_*"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let sr = parse_special_reg(ops[1])
                    .or_else(|| parse_i64(ops[1]).ok().map(|v| v as u8))
                    .ok_or_else(|| {
                        AsmError::new(lineno, format!("unknown special register '{}'", ops[1]))
                    })?;
                let is_64 = parts.contains(&"64") || parts.contains(&"U64");
                fixed_write = Some((gpr_slot(dst), if is_64 { 2 } else { 1 }, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_cs2r(guard, dst, sr, is_64, sc))
            }
            "S2UR" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "S2UR expects URd, SR_*"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let sr = parse_special_reg(ops[1])
                    .or_else(|| parse_i64(ops[1]).ok().map(|v| v as u8))
                    .ok_or_else(|| {
                        AsmError::new(lineno, format!("unknown special register '{}'", ops[1]))
                    })?;
                var_write = Some((ugpr_slot(udst), 1));
                fixed_write = Some((ugpr_slot(udst), 1, 2));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_s2ur(guard, udst, sr, sc))
            }
            "R2UR" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "R2UR expects URd, Rs"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                if src != 255 {
                    reads.push((gpr_slot(src), 1));
                }
                var_write = Some((ugpr_slot(udst), 1));
                fixed_write = Some((ugpr_slot(udst), 1, 2));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_r2ur(guard, udst, src, sc))
            }
            "MOV" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "MOV expects Rd, src"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[src], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_mov(guard, dst, src, sc).map_err(|e| AsmError::new(lineno, e))?)
            }
            "UMOV" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "UMOV expects URd, URs|imm"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[src], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_umov(guard, udst, src, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "LDC" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(
                        lineno,
                        "LDC expects Rd, c[bank][off] or Rd, cx[URh][off]",
                    ));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let sc = manual_sched.unwrap_or(Sched::default());
                let cbuf = parse_cbuf_indexed(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                var_write = Some((gpr_slot(dst), mt.regs()));
                match cbuf {
                    ParsedCbuf::Bound { bank, idx_reg, off } => {
                        if idx_reg != 255 {
                            reads.push((gpr_slot(idx_reg), 1));
                            decoupled_read = true;
                        }
                        let mode = parse_ldc_mode(&parts[1..]);
                        Emitted::Raw(encode_ldc_ex(guard, dst, mt, bank, off, idx_reg, mode, sc))
                    }
                    ParsedCbuf::Bindless { uhandle, idx_reg, off } => {
                        reads.push((ugpr_slot(uhandle), 1));
                        if idx_reg != 255 {
                            reads.push((gpr_slot(idx_reg), 1));
                        }
                        decoupled_read = true;
                        Emitted::Raw(encode_ldc_bindless(guard, dst, mt, uhandle, off, idx_reg, sc))
                    }
                }
            }
            "ULDC" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(
                        lineno,
                        "ULDC expects URd, c[bank][off] or URd, cx[URh][off]",
                    ));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let cbuf = parse_cbuf_indexed(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                // On Turing SM 7.5, ULDC is hardware-stalled on cache miss and fixed-latency
                // (2 cyc to UDP/Vector/UMOV, 5 cyc to ULDCG) — it does NOT use scoreboard barriers.
                fixed_write = Some((ugpr_slot(udst), mt.regs(), 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                match cbuf {
                    ParsedCbuf::Bound { bank, idx_reg, off } => {
                        if idx_reg != 255 {
                            return Err(AsmError::new(
                                lineno,
                                "SM 7.5 ULDC does not support register indexing",
                            ));
                        }
                        Emitted::Raw(encode_uldc(guard, udst, mt, bank, off, sc))
                    }
                    ParsedCbuf::Bindless { uhandle, idx_reg, off } => {
                        if idx_reg != 255 {
                            return Err(AsmError::new(
                                lineno,
                                "SM 7.5 bindless ULDC does not support register indexing",
                            ));
                        }
                        reads.push((ugpr_slot(uhandle), 1));
                        Emitted::Raw(encode_uldc_bindless(guard, udst, mt, uhandle, off, sc))
                    }
                }
            }
            "ULDCG" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "ULDCG expects URd, [URaddr.64 + off]"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (uaddr, off) =
                    parse_umem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                reads.push((ugpr_slot(uaddr), 2));
                // ULDCG (Uldc category) does NOT use scoreboard barriers on SM 7.5; it needs
                // 5 cyc after Uldc/Umov/VoteU and 12 cyc after UDP (handled via extra stall below).
                fixed_write = Some((ugpr_slot(udst), mt.regs(), 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_uldcg(guard, udst, uaddr, off, mt, sc))
            }
            "IADD3" => {
                // Supported forms:
                //   IADD3 Rd, Ra, Rb, Rc
                //   IADD3 Rd, Pd, Ra, Rb, Rc          (with carry-out pred Pd)
                //   IADD3.X Rd, Ra, Rb, Rc, Ps        (with carry-in pred Ps)
                //   IADD3.X Rd, Pd, Ra, Rb, Rc, Ps    (both carry-out & carry-in)
                let is_x = parts.contains(&"X");
                let (dst, ov_pd, s0_tok, s1_tok, s2_tok, cin) = if !is_x && ops.len() == 4 {
                    (ops[0], 7u8, ops[1], ops[2], ops[3], None)
                } else if !is_x && ops.len() == 5 {
                    let (pd, _) = parse_pred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    (ops[0], pd, ops[2], ops[3], ops[4], None)
                } else if is_x && ops.len() == 5 {
                    let (ps, pinv) = parse_pred(ops[4]).map_err(|e| AsmError::new(lineno, e))?;
                    (ops[0], 7u8, ops[1], ops[2], ops[3], Some((ps, pinv)))
                } else if is_x && ops.len() == 6 {
                    let (pd, _) = parse_pred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let (ps, pinv) = parse_pred(ops[5]).map_err(|e| AsmError::new(lineno, e))?;
                    (ops[0], pd, ops[2], ops[3], ops[4], Some((ps, pinv)))
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "IADD3 expects Rd, [Pd,] Ra, Rb, Rc [, Ps]",
                    ));
                };
                let dst_r = parse_gpr(dst).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(s0_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(s1_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(s2_tok).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1, s2], &mut reads);
                if let Some((ps, _)) = cin {
                    pred_reads.push(ps);
                }
                fixed_write = Some((gpr_slot(dst_r), 1, 5));
                if ov_pd < 7 {
                    pred_writes.push((ov_pd, 13));
                }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_iadd3_full(guard, dst_r, s0, s1, s2, ov_pd, cin, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "UIADD3" => {
                let is_x = parts.contains(&"X");
                let (dst, ov_pd, s0_tok, s1_tok, s2_tok, cin) = if !is_x && ops.len() == 4 {
                    (ops[0], 7u8, ops[1], ops[2], ops[3], None)
                } else if !is_x && ops.len() == 5 {
                    let (pd, _) = parse_upred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    (ops[0], pd, ops[2], ops[3], ops[4], None)
                } else if is_x && ops.len() == 5 {
                    let (ps, pinv) = parse_upred(ops[4]).map_err(|e| AsmError::new(lineno, e))?;
                    (ops[0], 7u8, ops[1], ops[2], ops[3], Some((ps, pinv)))
                } else if is_x && ops.len() == 6 {
                    let (pd, _) = parse_upred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let (ps, pinv) = parse_upred(ops[5]).map_err(|e| AsmError::new(lineno, e))?;
                    (ops[0], pd, ops[2], ops[3], ops[4], Some((ps, pinv)))
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "UIADD3 expects URd, [UPd,] URa, URb, URc [, UPs]",
                    ));
                };
                let udst = parse_ugpr(dst).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(s0_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(s1_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(s2_tok).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1, s2], &mut reads);
                if let Some((ps, _)) = cin {
                    pred_reads.push(UPRED_SLOT_BASE + ps);
                }
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                if ov_pd < 7 {
                    pred_writes.push((UPRED_SLOT_BASE + ov_pd, 13));
                }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_uiadd3_full(guard, udst, s0, s1, s2, ov_pd, cin, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "IMAD" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "IMAD expects Rd, Ra, Rb, Rc"));
                }
                let wide = parts.contains(&"WIDE");
                let signed = parts.contains(&"S32") || parts.contains(&"I32");
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1], &mut reads);
                match s2 {
                    AluSrc::Reg { reg, .. } if reg != 255 => {
                        reads.push((gpr_slot(reg), if wide { 2 } else { 1 }));
                    }
                    AluSrc::UReg { reg, .. } if reg != 63 => {
                        reads.push((ugpr_slot(reg), if wide { 2 } else { 1 }));
                    }
                    _ => {}
                }
                fixed_write = Some((gpr_slot(dst), if wide { 2 } else { 1 }, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_imad(guard, dst, s0, s1, s2, wide, signed, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "UIMAD" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "UIMAD expects URd, URa, URb, URc"));
                }
                let wide = parts.contains(&"WIDE");
                let signed = parts.contains(&"S32") || parts.contains(&"I32");
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1], &mut reads);
                if let AluSrc::UReg { reg, .. } = s2 {
                    if reg != 63 {
                        reads.push((ugpr_slot(reg), if wide { 2 } else { 1 }));
                    }
                }
                fixed_write = Some((ugpr_slot(udst), if wide { 2 } else { 1 }, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_uimad(guard, udst, s0, s1, s2, wide, signed, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "IDP4A" | "DP4A" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "IDP4A expects Rd, Ra, Rb, Rc"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                let s0_signed = parts.get(1).is_some_and(|m| *m == "S8" || *m == "I8" || *m == "S32");
                let s1_signed = parts.get(2).is_some_and(|m| *m == "S8" || *m == "I8" || *m == "S32");
                collect_alu_reads(&[s0, s1, s2], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_idp4a(guard, dst, s0, s1, s2, s0_signed, s1_signed, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "LOP3" => {
                if ops.len() != 5 {
                    return Err(AsmError::new(lineno, "LOP3 expects Rd, Ra, Rb, Rc, lut"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                let lut = parse_i64(ops[4]).map_err(|e| AsmError::new(lineno, e))? as u8;
                collect_alu_reads(&[s0, s1, s2], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_lop3(guard, dst, s0, s1, s2, lut, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "ULOP3" => {
                if ops.len() != 5 {
                    return Err(AsmError::new(lineno, "ULOP3 expects URd, URa, URb, URc, lut"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                let lut = parse_i64(ops[4]).map_err(|e| AsmError::new(lineno, e))? as u8;
                collect_alu_reads(&[s0, s1, s2], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ulop3(guard, udst, s0, s1, s2, lut, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "SHF" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "SHF expects Rd, low, shift, high"));
                }
                let right = parts.contains(&"R");
                let signed = parts.contains(&"S32")
                    || parts.contains(&"I32")
                    || parts.contains(&"S64")
                    || parts.contains(&"I64");
                let is_64 = parts.contains(&"U64")
                    || parts.contains(&"S64")
                    || parts.contains(&"I64");
                let wrap = parts.contains(&"W");
                let dst_high = parts.contains(&"HI");
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let low = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let sh = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let high = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[low, sh, high], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_shf(guard, dst, low, sh, high, right, signed, wrap, dst_high, is_64, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "USHF" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "USHF expects URd, low, shift, high"));
                }
                let right = parts.contains(&"R");
                let signed = parts.contains(&"S32")
                    || parts.contains(&"I32")
                    || parts.contains(&"S64")
                    || parts.contains(&"I64");
                let is_64 = parts.contains(&"U64")
                    || parts.contains(&"S64")
                    || parts.contains(&"I64");
                let wrap = parts.contains(&"W");
                let dst_high = parts.contains(&"HI");
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let low = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let sh = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let high = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[low, sh, high], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ushf(
                        guard, udst, low, sh, high, right, signed, wrap, dst_high, is_64, sc,
                    )
                    .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "SHFL" => {
                // SHFL.<IDX|UP|DOWN|BFLY> [PT,] Rd, Rs, lane, c
                let (pdst, rd_tok, rs_tok, lane_tok, c_tok) = if ops.len() == 4 {
                    (7u8, ops[0], ops[1], ops[2], ops[3])
                } else if ops.len() == 5 {
                    let (pd, _) = parse_pred(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    (pd, ops[1], ops[2], ops[3], ops[4])
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "SHFL expects [Pd,] Rd, Rs, lane, c",
                    ));
                };
                let sop = if parts.contains(&"IDX") {
                    ShflOp::Idx
                } else if parts.contains(&"UP") {
                    ShflOp::Up
                } else if parts.contains(&"DOWN") {
                    ShflOp::Down
                } else if parts.contains(&"BFLY") {
                    ShflOp::Bfly
                } else {
                    return Err(AsmError::new(
                        lineno,
                        format!("missing SHFL mode (.IDX/.UP/.DOWN/.BFLY) in '{mnemonic_raw}'"),
                    ));
                };
                let dst = parse_gpr(rd_tok).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_gpr(rs_tok).map_err(|e| AsmError::new(lineno, e))?;
                let lane = parse_alu_src(lane_tok).map_err(|e| AsmError::new(lineno, e))?;
                let c = parse_alu_src(c_tok).map_err(|e| AsmError::new(lineno, e))?;
                reads.push((gpr_slot(src), 1));
                collect_alu_reads(&[lane, c], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
                if pdst < 7 {
                    pred_writes.push((pdst, 13));
                }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_shfl(guard, sop, dst, pdst, src, lane, c, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "VOTE" => {
                // VOTE.<ALL|ANY|EQ> Rd, Pd, Ps
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "VOTE expects Rd, Pd, Ps"));
                }
                let vop = if parts.contains(&"ALL") {
                    VoteOp::All
                } else if parts.contains(&"EQ") {
                    VoteOp::Eq
                } else {
                    VoteOp::Any
                };
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (pd, _) = parse_pred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let (ps, pinv) = parse_pred(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                pred_reads.push(ps);
                if dst != 255 {
                    fixed_write = Some((gpr_slot(dst), 1, 5));
                }
                if pd < 7 {
                    pred_writes.push((pd, 13));
                }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_vote(guard, vop, dst, pd, ps, pinv, sc))
            }
            "UVOTE" => {
                // UVOTE.<ALL|ANY|EQ> URd, Pd, Ps
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "UVOTE expects URd, Pd, Ps"));
                }
                let vop = if parts.contains(&"ALL") {
                    VoteOp::All
                } else if parts.contains(&"EQ") {
                    VoteOp::Eq
                } else {
                    VoteOp::Any
                };
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (pd, _) = parse_pred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let (ps, pinv) = parse_pred(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                pred_reads.push(ps);
                if udst != 63 {
                    // On SM 7.5, UVOTE (VoteU) is fixed-latency (2..5 cycles), not scoreboarded.
                    fixed_write = Some((ugpr_slot(udst), 1, 5));
                }
                if pd < 7 {
                    pred_writes.push((pd, 13));
                }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_uvote(guard, vop, udst, pd, ps, pinv, sc))
            }
            "MATCH" => {
                // MATCH.ANY[.U64] Rd, Rs   |   MATCH.ALL[.U64] Rd, Pd, Rs
                let is_any = !parts.contains(&"ALL");
                let u64m = parts.contains(&"U64") || parts.contains(&"64");
                let (dst, pd, src) = if is_any && ops.len() == 2 {
                    (
                        parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?,
                        7u8,
                        parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?,
                    )
                } else if !is_any && ops.len() == 3 {
                    let (p, _) = parse_pred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    (
                        parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?,
                        p,
                        parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?,
                    )
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "MATCH expects `MATCH.ANY Rd, Rs` or `MATCH.ALL Rd, Pd, Rs`",
                    ));
                };
                if src != 255 {
                    reads.push((gpr_slot(src), if u64m { 2 } else { 1 }));
                }
                var_write = Some((gpr_slot(dst), 1));
                if pd < 7 {
                    pred_writes.push((pd, 13));
                }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_match(guard, dst, pd, src, is_any, u64m, sc))
            }
            "POPC" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "POPC expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[src], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_popc(guard, dst, src, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "UPOPC" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "UPOPC expects URd, URs|imm"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[src], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 9));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_upopc(guard, udst, src, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FLO" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "FLO expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let signed = parts.contains(&"S32") || parts.contains(&"I32");
                let sh = parts.contains(&"SH");
                collect_alu_reads(&[src], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_flo(guard, dst, src, signed, sh, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "UFLO" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "UFLO expects URd, URs|imm"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let signed = parts.contains(&"S32") || parts.contains(&"I32");
                let sh = parts.contains(&"SH");
                collect_alu_reads(&[src], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 9));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_uflo(guard, udst, src, signed, sh, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "BREV" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "BREV expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[src], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_brev(guard, dst, src, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "UBREV" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "UBREV expects URd, URs|imm"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[src], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 9));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ubrev(guard, udst, src, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "IABS" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "IABS expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[src], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_iabs(guard, dst, src, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "BMSK" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "BMSK expects Rd, pos, width"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let pos = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let width = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let wrap = parts.contains(&"W");
                collect_alu_reads(&[pos, width], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_bmsk(guard, dst, pos, width, wrap, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "UBMSK" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "UBMSK expects URd, pos, width"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let pos = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let width = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let wrap = parts.contains(&"W");
                collect_alu_reads(&[pos, width], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ubmsk(guard, udst, pos, width, wrap, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "SGXT" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "SGXT expects Rd, Ra, bits"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let a = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let bits = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let signed = parts.contains(&"S32") || parts.contains(&"I32") || !parts.contains(&"U32");
                collect_alu_reads(&[a, bits], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_sgxt(guard, dst, a, bits, signed, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "USGXT" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "USGXT expects URd, URa, bits"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let a = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let bits = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let signed = parts.contains(&"S32") || parts.contains(&"I32") || !parts.contains(&"U32");
                collect_alu_reads(&[a, bits], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_usgxt(guard, udst, a, bits, signed, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "LEA" => {
                // LEA[.HI][.X] Rd, [Pd,] Ra, Rb, [Rc_hi,] shift [, Ps]
                let hi = parts.contains(&"HI");
                let is_x = parts.contains(&"X");
                let mut i_op = 0usize;
                let dst = parse_gpr(ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "LEA missing Rd"))?)
                    .map_err(|e| AsmError::new(lineno, e))?;
                i_op += 1;
                let ov_pd = if ops.get(i_op).is_some_and(|t| {
                    let u = t.trim().to_ascii_uppercase();
                    u == "PT" || (u.starts_with('P') && u.len() == 2 && u.as_bytes()[1].is_ascii_digit())
                }) {
                    let (p, _) = parse_pred(ops[i_op]).map_err(|e| AsmError::new(lineno, e))?;
                    i_op += 1;
                    p
                } else {
                    7u8
                };
                let a = parse_alu_src(*ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "LEA missing Ra"))?)
                    .map_err(|e| AsmError::new(lineno, e))?;
                i_op += 1;
                let b = parse_alu_src(*ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "LEA missing Rb"))?)
                    .map_err(|e| AsmError::new(lineno, e))?;
                i_op += 1;
                let a_hi = if hi {
                    let v = parse_alu_src(*ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "LEA.HI missing Rc"))?)
                        .map_err(|e| AsmError::new(lineno, e))?;
                    i_op += 1;
                    v
                } else {
                    AluSrc::RZ
                };
                let shift = parse_i64(*ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "LEA missing shift"))?)
                    .map_err(|e| AsmError::new(lineno, e))? as u8;
                i_op += 1;
                let cin = if is_x {
                    let (ps, pinv) = parse_pred(
                        *ops.get(i_op)
                            .ok_or_else(|| AsmError::new(lineno, "LEA.X missing carry predicate"))?,
                    )
                    .map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(ps);
                    Some((ps, pinv))
                } else {
                    None
                };
                collect_alu_reads(&[a, b, a_hi], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                if ov_pd < 7 {
                    pred_writes.push((ov_pd, 13));
                }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_lea_full(guard, dst, ov_pd, a, b, a_hi, shift, hi, cin, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "ULEA" => {
                let hi = parts.contains(&"HI");
                let is_x = parts.contains(&"X");
                let mut i_op = 0usize;
                let udst = parse_ugpr(ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "ULEA missing URd"))?)
                    .map_err(|e| AsmError::new(lineno, e))?;
                i_op += 1;
                let ov_pd = if ops.get(i_op).is_some_and(|t| {
                    let u = t.trim().to_ascii_uppercase();
                    u == "UPT" || (u.starts_with("UP") && u.len() == 3 && u.as_bytes()[2].is_ascii_digit())
                }) {
                    let (p, _) = parse_upred(ops[i_op]).map_err(|e| AsmError::new(lineno, e))?;
                    i_op += 1;
                    p
                } else {
                    7u8
                };
                let a = parse_alu_src(*ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "ULEA missing URa"))?)
                    .map_err(|e| AsmError::new(lineno, e))?;
                i_op += 1;
                let b = parse_alu_src(*ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "ULEA missing URb"))?)
                    .map_err(|e| AsmError::new(lineno, e))?;
                i_op += 1;
                let a_hi = if hi {
                    let v = parse_alu_src(*ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "ULEA.HI missing URc"))?)
                        .map_err(|e| AsmError::new(lineno, e))?;
                    i_op += 1;
                    v
                } else {
                    AluSrc::URZ
                };
                let shift = parse_i64(*ops.get(i_op).ok_or_else(|| AsmError::new(lineno, "ULEA missing shift"))?)
                    .map_err(|e| AsmError::new(lineno, e))? as u8;
                i_op += 1;
                let cin = if is_x {
                    let (ps, pinv) = parse_upred(
                        *ops.get(i_op)
                            .ok_or_else(|| AsmError::new(lineno, "ULEA.X missing carry predicate"))?,
                    )
                    .map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(UPRED_SLOT_BASE + ps);
                    Some((ps, pinv))
                } else {
                    None
                };
                collect_alu_reads(&[a, b, a_hi], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                if ov_pd < 7 {
                    pred_writes.push((UPRED_SLOT_BASE + ov_pd, 13));
                }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ulea_full(guard, udst, ov_pd, a, b, a_hi, shift, hi, cin, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "SEL" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "SEL expects Rd, Ra, Rb, Ps"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let (ps, pinv) = parse_pred(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1], &mut reads);
                pred_reads.push(ps);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_sel(guard, dst, s0, s1, ps, pinv, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "USEL" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "USEL expects URd, URa, URb, UPs"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let (ps, pinv) = parse_upred(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1], &mut reads);
                pred_reads.push(UPRED_SLOT_BASE + ps);
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_usel(guard, udst, s0, s1, ps, pinv, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FMNMX" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "FMNMX expects Rd, Ra, Rb, PT/!PT"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let (ps, pinv) = parse_pred(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1], &mut reads);
                pred_reads.push(ps);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_fmnmx(guard, dst, s0, s1, ps, pinv, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "IMNMX" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "IMNMX expects Rd, Ra, Rb, PT/!PT"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let (ps, pinv) = parse_pred(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                let signed = parts.contains(&"S32") || parts.contains(&"I32");
                collect_alu_reads(&[s0, s1], &mut reads);
                pred_reads.push(ps);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_imnmx(guard, dst, s0, s1, signed, ps, pinv, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "PRMT" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "PRMT expects Rd, Ra, sel, Rb"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let sel = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, sel, s1], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_prmt(guard, dst, s0, sel, s1, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "UPRMT" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "UPRMT expects URd, URa, sel, URb"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let sel = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, sel, s1], &mut reads);
                fixed_write = Some((ugpr_slot(udst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_uprmt(guard, udst, s0, sel, s1, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "PLOP3" | "UPLOP3" => {
                // [U]PLOP3.LUT Pd0, Pd1, Pa, Pb, Pc, lut0, lut1
                if ops.len() != 7 {
                    return Err(AsmError::new(
                        lineno,
                        "PLOP3 expects Pd0, Pd1, Pa, Pb, Pc, lut0, lut1",
                    ));
                }
                let is_u = base_op == "UPLOP3";
                let (pd0, pd1, p0, p1, p2) = if is_u {
                    let (d0, _) = parse_upred(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    let (d1, _) = parse_upred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let s0 = parse_upred(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                    let s1 = parse_upred(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                    let s2 = parse_upred(ops[4]).map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(UPRED_SLOT_BASE + s0.0);
                    pred_reads.push(UPRED_SLOT_BASE + s1.0);
                    pred_reads.push(UPRED_SLOT_BASE + s2.0);
                    if d0 < 7 { pred_writes.push((UPRED_SLOT_BASE + d0, 13)); }
                    if d1 < 7 { pred_writes.push((UPRED_SLOT_BASE + d1, 13)); }
                    (d0, d1, s0, s1, s2)
                } else {
                    let (d0, _) = parse_pred(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    let (d1, _) = parse_pred(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let s0 = parse_pred(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                    let s1 = parse_pred(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                    let s2 = parse_pred(ops[4]).map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(s0.0);
                    pred_reads.push(s1.0);
                    pred_reads.push(s2.0);
                    if d0 < 7 { pred_writes.push((d0, 13)); }
                    if d1 < 7 { pred_writes.push((d1, 13)); }
                    (d0, d1, s0, s1, s2)
                };
                let lut0 = parse_i64(ops[5]).map_err(|e| AsmError::new(lineno, e))? as u8;
                let lut1 = parse_i64(ops[6]).map_err(|e| AsmError::new(lineno, e))? as u8;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_plop3(guard, pd0, pd1, p0, p1, p2, lut0, lut1, is_u, sc))
            }
            "F2I" => {
                // F2I.<U8|S8|U16|S16|U32|S32|U64|S64>.<F16|F32|F64>[.<RN|RM|RP|RZ>] Rd, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "F2I expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let dst_signed = parts.contains(&"S64")
                    || parts.contains(&"I64")
                    || parts.contains(&"S32")
                    || parts.contains(&"I32")
                    || parts.contains(&"S16")
                    || parts.contains(&"S8");
                let dst_bytes = if parts.contains(&"U8") || parts.contains(&"S8") {
                    1
                } else if parts.contains(&"U16") || parts.contains(&"S16") {
                    2
                } else if parts.contains(&"U64") || parts.contains(&"S64") || parts.contains(&"I64")
                {
                    8
                } else {
                    4
                };
                let src_bytes = if parts.contains(&"F16") {
                    2
                } else if parts.contains(&"F64") {
                    8
                } else {
                    4
                };
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rz);
                let src_regs = if src_bytes > 4 { 2 } else { 1 };
                let dst_regs = if dst_bytes > 4 { 2 } else { 1 };
                match src {
                    AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), src_regs)),
                    AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), src_regs)),
                    _ => {}
                }
                var_write = Some((gpr_slot(dst), dst_regs));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_f2i(guard, dst, src, dst_signed, dst_bytes, src_bytes, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "I2F" => {
                // I2F.<F16|F32|F64>.<U8|S8|U16|S16|U32|S32|U64|S64>[.<RN|RM|RP|RZ>] Rd, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "I2F expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let src_signed = parts.contains(&"S64")
                    || parts.contains(&"I64")
                    || parts.contains(&"S32")
                    || parts.contains(&"I32")
                    || parts.contains(&"S16")
                    || parts.contains(&"S8");
                let dst_bytes = if parts.contains(&"F16") {
                    2
                } else if parts.contains(&"F64") {
                    8
                } else {
                    4
                };
                let src_bytes = if parts.contains(&"U8") || parts.contains(&"S8") {
                    1
                } else if parts.contains(&"U16") || parts.contains(&"S16") {
                    2
                } else if parts.contains(&"U64") || parts.contains(&"S64") || parts.contains(&"I64")
                {
                    8
                } else {
                    4
                };
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                let src_regs = if src_bytes > 4 { 2 } else { 1 };
                let dst_regs = if dst_bytes > 4 { 2 } else { 1 };
                match src {
                    AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), src_regs)),
                    AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), src_regs)),
                    _ => {}
                }
                var_write = Some((gpr_slot(dst), dst_regs));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_i2f(guard, dst, src, src_signed, dst_bytes, src_bytes, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "F2F" => {
                // F2F.<F16|F32|F64>.<F16|F32|F64>[.<RN|RM|RP|RZ>] Rd, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "F2F expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mut ftypes = Vec::new();
                for &m in &parts[1..] {
                    if m == "F16" {
                        ftypes.push(2u8);
                    } else if m == "F32" {
                        ftypes.push(4u8);
                    } else if m == "F64" {
                        ftypes.push(8u8);
                    }
                }
                let dst_bytes = ftypes.first().copied().unwrap_or(4);
                let src_bytes = ftypes.get(1).copied().unwrap_or(dst_bytes);
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                let src_regs = if src_bytes > 4 { 2 } else { 1 };
                let dst_regs = if dst_bytes > 4 { 2 } else { 1 };
                match src {
                    AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), src_regs)),
                    AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), src_regs)),
                    _ => {}
                }
                var_write = Some((gpr_slot(dst), dst_regs));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_f2f(guard, dst, src, dst_bytes, src_bytes, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FRND" => {
                // FRND.<F16|F32|F64>.<RN|RM|RP|RZ> Rd, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "FRND expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let bytes = if parts.contains(&"F16") {
                    2
                } else if parts.contains(&"F64") {
                    8
                } else {
                    4
                };
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                let regs = if bytes > 4 { 2 } else { 1 };
                match src {
                    AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), regs)),
                    AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), regs)),
                    _ => {}
                }
                var_write = Some((gpr_slot(dst), regs));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_frnd(guard, dst, src, bytes, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "ATOMS" => {
                let aty = parse_atom_type(&parts[1..]);
                let regs = if matches!(aty, AtomType::U64 | AtomType::I64 | AtomType::F64) { 2 } else { 1 };
                if parts.contains(&"CAS") {
                    if ops.len() != 4 {
                        return Err(AsmError::new(
                            lineno,
                            "ATOMS.CAS expects Rd, [Raddr + off], Rcmpr, Rdata",
                        ));
                    }
                    let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    let (addr, off) = parse_mem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let cmpr = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                    let data = parse_gpr(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                    reads.push((gpr_slot(addr), 1));
                    reads.push((gpr_slot(cmpr), regs));
                    reads.push((gpr_slot(data), regs));
                    if dst != 255 {
                        var_write = Some((gpr_slot(dst), regs));
                    }
                    decoupled_read = true;
                    let sc = manual_sched.unwrap_or(Sched::default());
                    Emitted::Raw(encode_atoms_cas(guard, dst, addr, off, cmpr, data, aty, sc))
                } else {
                    if ops.len() != 3 {
                        return Err(AsmError::new(
                            lineno,
                            "ATOMS expects Rd, [Raddr + off], Rdata",
                        ));
                    }
                    let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    let (addr, off) = parse_mem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let data = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                    let aop = parse_atom_op(&parts[1..]);
                    reads.push((gpr_slot(addr), 1));
                    reads.push((gpr_slot(data), regs));
                    if dst != 255 {
                        var_write = Some((gpr_slot(dst), regs));
                    }
                    decoupled_read = true;
                    let sc = manual_sched.unwrap_or(Sched::default());
                    Emitted::Raw(encode_atoms(guard, dst, addr, off, data, aop, aty, sc))
                }
            }
            "ATOMG" => {
                let aty = parse_atom_type(&parts[1..]);
                let scope = parse_mem_scope(&parts[1..]);
                let regs = if matches!(aty, AtomType::U64 | AtomType::I64 | AtomType::F64) { 2 } else { 1 };
                if parts.contains(&"CAS") {
                    if ops.len() != 4 {
                        return Err(AsmError::new(
                            lineno,
                            "ATOMG.CAS expects Rd, [Raddr.64 + off], Rcmpr, Rdata",
                        ));
                    }
                    let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    let (addr, off) = parse_mem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let cmpr = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                    let data = parse_gpr(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                    reads.push((gpr_slot(addr), 2));
                    reads.push((gpr_slot(cmpr), regs));
                    reads.push((gpr_slot(data), regs));
                    if dst != 255 {
                        var_write = Some((gpr_slot(dst), regs));
                    }
                    decoupled_read = true;
                    let sc = manual_sched.unwrap_or(Sched::default());
                    Emitted::Raw(encode_atomg_cas(guard, dst, addr, off, cmpr, data, aty, scope, sc))
                } else {
                    if ops.len() != 3 {
                        return Err(AsmError::new(
                            lineno,
                            "ATOMG expects Rd, [Raddr.64 + off], Rdata",
                        ));
                    }
                    let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    let (addr, off) = parse_mem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let data = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                    let aop = parse_atom_op(&parts[1..]);
                    reads.push((gpr_slot(addr), 2));
                    reads.push((gpr_slot(data), regs));
                    if dst != 255 {
                        var_write = Some((gpr_slot(dst), regs));
                    }
                    decoupled_read = true;
                    let sc = manual_sched.unwrap_or(Sched::default());
                    Emitted::Raw(encode_atomg(guard, dst, addr, off, data, aop, aty, scope, sc))
                }
            }
            "RED" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "RED expects [Raddr.64 + off], Rdata"));
                }
                let (addr, off) = parse_mem_operand(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let data = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let aop = parse_atom_op(&parts[1..]);
                let aty = parse_atom_type(&parts[1..]);
                let scope = parse_mem_scope(&parts[1..]);
                let regs = if matches!(aty, AtomType::U64 | AtomType::I64 | AtomType::F64) { 2 } else { 1 };
                reads.push((gpr_slot(addr), 2));
                reads.push((gpr_slot(data), regs));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_red(guard, addr, off, data, aop, aty, scope, sc))
            }
            "MEMBAR" => {
                drain_all = true;
                let scope = parse_mem_scope(&parts[1..]);
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_membar(guard, scope, sc))
            }
            "WARPSYNC" => {
                let mask = if ops.is_empty() {
                    AluSrc::Imm32(0xFFFF_FFFF)
                } else if ops.len() == 1 {
                    parse_alu_src(ops[0]).map_err(|e| AsmError::new(lineno, e))?
                } else {
                    return Err(AsmError::new(lineno, "WARPSYNC expects optional mask operand"));
                };
                collect_alu_reads(&[mask], &mut reads);
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(
                    encode_warpsync(guard, mask, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "ISETP" => {
                // ISETP.GE.U32.AND P0, PT, R0, c[0][0x18], PT  (or shorthand: ISETP.GE.U32 P0, R0, R1)
                let (pdst, s0_tok, s1_tok) = if ops.len() == 5 {
                    (ops[0], ops[2], ops[3])
                } else if ops.len() == 3 {
                    (ops[0], ops[1], ops[2])
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "ISETP expects `Pd, PT, Ra, Rb, PT` or `Pd, Ra, Rb`",
                    ));
                };
                let (pd, _) = parse_pred(pdst).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(s0_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(s1_tok).map_err(|e| AsmError::new(lineno, e))?;
                let cmp = parse_int_cmp(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("missing comparison op in '{mnemonic_raw}'"))
                })?;
                let signed = parts.contains(&"S32") || parts.contains(&"I32");
                let combine = parse_pred_combine(&parts[1..]);
                collect_alu_reads(&[s0, s1], &mut reads);
                pred_writes.push((pd, 13));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_isetp(guard, pd, cmp, signed, combine, s0, s1, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "UISETP" => {
                let (pdst, s0_tok, s1_tok) = if ops.len() == 5 {
                    (ops[0], ops[2], ops[3])
                } else if ops.len() == 3 {
                    (ops[0], ops[1], ops[2])
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "UISETP expects `UPd, UPT, URa, URb, UPT` or `UPd, URa, URb`",
                    ));
                };
                let (pd, _) = parse_upred(pdst).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(s0_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(s1_tok).map_err(|e| AsmError::new(lineno, e))?;
                let cmp = parse_int_cmp(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("missing comparison op in '{mnemonic_raw}'"))
                })?;
                let signed = parts.contains(&"S32") || parts.contains(&"I32");
                let combine = parse_pred_combine(&parts[1..]);
                collect_alu_reads(&[s0, s1], &mut reads);
                pred_writes.push((UPRED_SLOT_BASE + pd, 13));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_uisetp(guard, pd, cmp, signed, combine, s0, s1, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FSET" => {
                // FSET.<CMP>[.FTZ] Rd, Ra, Rb [, Ps]
                if ops.len() != 3 && ops.len() != 4 {
                    return Err(AsmError::new(lineno, "FSET expects Rd, Ra, Rb [, Ps]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let (ps, pinv) = if ops.len() == 4 {
                    let p = parse_pred(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(p.0);
                    p
                } else {
                    (7, false)
                };
                let cmp = parse_float_cmp(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("missing float cmp in '{mnemonic_raw}'"))
                })?;
                let ftz = parts.contains(&"FTZ");
                collect_alu_reads(&[s0, s1], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_fset(guard, dst, cmp, ftz, s0, s1, ps, pinv, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FSWZADD" => {
                // FSWZADD[.NDV][.<RN|RM|RP|RZ>][.FTZ] Rd, Ra, Rb, subop
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "FSWZADD expects Rd, Ra, Rb, subop"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let subop = parse_i64(ops[3]).map_err(|e| AsmError::new(lineno, e))? as u8;
                let ndv = parts.contains(&"NDV");
                let ftz = parts.contains(&"FTZ");
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                reads.push((gpr_slot(s0), 1));
                reads.push((gpr_slot(s1), 1));
                var_write = Some((gpr_slot(dst), 1));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_fswzadd(guard, dst, s0, s1, subop, ndv, rnd, ftz, sc))
            }
            "DADD" => {
                // DADD[.<RN|RM|RP|RZ>] Rd, Ra, Rb
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "DADD expects Rd, Ra, Rb"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                for s in [s0, s1] {
                    match s {
                        AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), 2)),
                        AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), 2)),
                        _ => {}
                    }
                }
                var_write = Some((gpr_slot(dst), 2));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_dadd(guard, dst, s0, s1, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "DMUL" => {
                // DMUL[.<RN|RM|RP|RZ>] Rd, Ra, Rb
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "DMUL expects Rd, Ra, Rb"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                for s in [s0, s1] {
                    match s {
                        AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), 2)),
                        AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), 2)),
                        _ => {}
                    }
                }
                var_write = Some((gpr_slot(dst), 2));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_dmul(guard, dst, s0, s1, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "DFMA" => {
                // DFMA[.<RN|RM|RP|RZ>] Rd, Ra, Rb, Rc
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "DFMA expects Rd, Ra, Rb, Rc"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                for s in [s0, s1, s2] {
                    match s {
                        AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), 2)),
                        AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), 2)),
                        _ => {}
                    }
                }
                var_write = Some((gpr_slot(dst), 2));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_dfma(guard, dst, s0, s1, s2, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "DSETP" => {
                // DSETP.<CMP>.<AND|OR|XOR> Pd, PT, Ra, Rb, Pacc  (or shorthand: Pd, Ra, Rb)
                let (pdst, s0_tok, s1_tok, acc_tok) = if ops.len() == 5 {
                    (ops[0], ops[2], ops[3], Some(ops[4]))
                } else if ops.len() == 3 {
                    (ops[0], ops[1], ops[2], None)
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "DSETP expects `Pd, PT, Ra, Rb, Pacc` or `Pd, Ra, Rb`",
                    ));
                };
                let (pd, _) = parse_pred(pdst).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(s0_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(s1_tok).map_err(|e| AsmError::new(lineno, e))?;
                let (acc, acc_inv) = if let Some(at) = acc_tok {
                    let p = parse_pred(at).map_err(|e| AsmError::new(lineno, e))?;
                    pred_reads.push(p.0);
                    p
                } else {
                    (7, false)
                };
                let cmp = parse_float_cmp(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("missing float cmp in '{mnemonic_raw}'"))
                })?;
                let combine = parse_pred_combine(&parts[1..]);
                for s in [s0, s1] {
                    match s {
                        AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), 2)),
                        AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), 2)),
                        _ => {}
                    }
                }
                pred_writes.push((pd, 13));
                var_pred_write = true;
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_dsetp(guard, pd, cmp, combine, s0, s1, acc, acc_inv, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FSETP" => {
                let (pdst, s0_tok, s1_tok) = if ops.len() == 5 {
                    (ops[0], ops[2], ops[3])
                } else if ops.len() == 3 {
                    (ops[0], ops[1], ops[2])
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "FSETP expects `Pd, PT, Ra, Rb, PT` or `Pd, Ra, Rb`",
                    ));
                };
                let (pd, _) = parse_pred(pdst).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(s0_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(s1_tok).map_err(|e| AsmError::new(lineno, e))?;
                let cmp = parse_float_cmp(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("missing float cmp in '{mnemonic_raw}'"))
                })?;
                let combine = parse_pred_combine(&parts[1..]);
                collect_alu_reads(&[s0, s1], &mut reads);
                pred_writes.push((pd, 13));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_fsetp(guard, pd, cmp, combine, s0, s1, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FADD" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "FADD expects Rd, Ra, Rb"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_fadd(guard, dst, s0, s1, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FMUL" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "FMUL expects Rd, Ra, Rb"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_fmul(guard, dst, s0, s1, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FFMA" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "FFMA expects Rd, Ra, Rb, Rc"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1, s2], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ffma(guard, dst, s0, s1, s2, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "HADD2" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "HADD2 expects Rd, Ra, Rb"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let sat = parts.contains(&"SAT");
                let f32m = parts.contains(&"F32");
                let ftz = parts.contains(&"FTZ");
                collect_alu_reads(&[s0, s1], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_hadd2(guard, dst, s0, s1, sat, f32m, ftz, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "HFMA2" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "HFMA2 expects Rd, Ra, Rb, Rc"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                let dnz = parts.contains(&"DNZ");
                let sat = parts.contains(&"SAT");
                let f32m = parts.contains(&"F32");
                let ftz = parts.contains(&"FTZ");
                collect_alu_reads(&[s0, s1, s2], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_hfma2(guard, dst, s0, s1, s2, dnz, sat, f32m, ftz, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "HMUL2" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "HMUL2 expects Rd, Ra, Rb"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let dnz = parts.contains(&"DNZ");
                let sat = parts.contains(&"SAT");
                let ftz = parts.contains(&"FTZ");
                collect_alu_reads(&[s0, s1], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_hmul2(guard, dst, s0, s1, dnz, sat, ftz, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "HSET2" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "HSET2 expects Rd, Ra, Rb"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let cmp = parse_float_cmp(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("missing float cmp in '{mnemonic_raw}'"))
                })?;
                let comb = parse_pred_combine(&parts[1..]);
                let bf = parts.contains(&"BF");
                let ftz = parts.contains(&"FTZ");
                collect_alu_reads(&[s0, s1], &mut reads);
                fixed_write = Some((gpr_slot(dst), 1, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_hset2(guard, dst, cmp, comb, bf, ftz, s0, s1, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "HSETP2" => {
                let (pd0_tok, pd1_tok, s0_tok, s1_tok) = if ops.len() == 5 {
                    (ops[0], ops[1], ops[2], ops[3])
                } else if ops.len() == 4 {
                    (ops[0], ops[1], ops[2], ops[3])
                } else {
                    return Err(AsmError::new(
                        lineno,
                        "HSETP2 expects Pd0, Pd1, Ra, Rb [, PT]",
                    ));
                };
                let (pd0, _) = parse_pred(pd0_tok).map_err(|e| AsmError::new(lineno, e))?;
                let (pd1, _) = parse_pred(pd1_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(s0_tok).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(s1_tok).map_err(|e| AsmError::new(lineno, e))?;
                let cmp = parse_float_cmp(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("missing float cmp in '{mnemonic_raw}'"))
                })?;
                let comb = parse_pred_combine(&parts[1..]);
                let horiz = parts.contains(&"H_AND");
                let ftz = parts.contains(&"FTZ");
                collect_alu_reads(&[s0, s1], &mut reads);
                if pd0 < 7 { pred_writes.push((pd0, 13)); }
                if pd1 < 7 { pred_writes.push((pd1, 13)); }
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_hsetp2(guard, pd0, pd1, cmp, comb, horiz, ftz, s0, s1, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "MUFU" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "MUFU.* expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let op = parse_mufu_op(&parts[1..]).ok_or_else(|| {
                    AsmError::new(lineno, format!("unknown MUFU op in '{mnemonic_raw}'"))
                })?;
                collect_alu_reads(&[src], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_mufu(guard, op, dst, src, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "LDG" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "LDG expects Rd, [addr + off]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let mem = parse_mem_operand_ex(ops[1], true).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let (order, scope) = parse_mem_order_and_scope(&parts[1..], true);
                if mem.reg != 255 {
                    reads.push((gpr_slot(mem.reg), if mem.reg_64 { 2 } else { 1 }));
                }
                if mem.ureg != 63 {
                    reads.push((ugpr_slot(mem.ureg), if mem.ureg_64 { 2 } else { 1 }));
                }
                var_write = Some((gpr_slot(dst), mt.regs()));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_ldg_u(
                    guard,
                    dst,
                    mem.reg,
                    mem.reg_64,
                    mem.ureg,
                    mem.ureg_64,
                    mem.offset,
                    mt,
                    order,
                    scope,
                    sc,
                ))
            }
            "STG" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "STG expects [addr + off], Rs"));
                }
                let mem = parse_mem_operand_ex(ops[0], true).map_err(|e| AsmError::new(lineno, e))?;
                let data = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let (order, scope) = parse_mem_order_and_scope(&parts[1..], false);
                if mem.reg != 255 {
                    reads.push((gpr_slot(mem.reg), if mem.reg_64 { 2 } else { 1 }));
                }
                if mem.ureg != 63 {
                    reads.push((ugpr_slot(mem.ureg), if mem.ureg_64 { 2 } else { 1 }));
                }
                reads.push((gpr_slot(data), mt.regs()));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_stg_u(
                    guard,
                    mem.reg,
                    mem.reg_64,
                    mem.ureg,
                    mem.ureg_64,
                    mem.offset,
                    data,
                    mt,
                    order,
                    scope,
                    sc,
                ))
            }
            "LDS" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "LDS expects Rd, [addr + off]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let mem = parse_mem_operand_ex(ops[1], false).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                if mem.reg != 255 {
                    reads.push((gpr_slot(mem.reg), 1));
                }
                if mem.ureg != 63 {
                    reads.push((ugpr_slot(mem.ureg), 1));
                }
                var_write = Some((gpr_slot(dst), mt.regs()));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_lds_u(
                    guard, dst, mem.reg, mem.ureg, mem.stride, mem.offset, mt, sc,
                ))
            }
            "STS" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "STS expects [addr + off], Rs"));
                }
                let mem = parse_mem_operand_ex(ops[0], false).map_err(|e| AsmError::new(lineno, e))?;
                let data = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                if mem.reg != 255 {
                    reads.push((gpr_slot(mem.reg), 1));
                }
                if mem.ureg != 63 {
                    reads.push((ugpr_slot(mem.ureg), 1));
                }
                reads.push((gpr_slot(data), mt.regs()));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_sts_u(
                    guard, mem.reg, mem.ureg, mem.stride, mem.offset, data, mt, sc,
                ))
            }
            "LDL" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "LDL expects Rd, [Raddr + off]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (addr, off) = parse_mem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                reads.push((gpr_slot(addr), 1));
                var_write = Some((gpr_slot(dst), mt.regs()));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_ldl(guard, dst, addr, off, mt, sc))
            }
            "STL" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "STL expects [Raddr + off], Rs"));
                }
                let (addr, off) = parse_mem_operand(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let data = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                reads.push((gpr_slot(addr), 1));
                reads.push((gpr_slot(data), mt.regs()));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_stl(guard, addr, off, data, mt, sc))
            }
            "TEX" | "TLD" | "TLD4" | "TMML" | "TXD" | "TXQ" => {
                let is_b = parts[1..].contains(&"B");
                let is_txq = base_op == "TXQ";
                let has_fault = matches!(base_op, "TEX" | "TLD" | "TLD4" | "TXD");
                let mut idx = 0usize;
                let fault_pred = if has_fault
                    && !ops.is_empty()
                    && (ops[0].starts_with('P') || ops[0].starts_with('p'))
                {
                    let (p, inv) = parse_pred(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    if inv {
                        return Err(AsmError::new(lineno, "fault predicate cannot be inverted"));
                    }
                    idx += 1;
                    p
                } else {
                    7
                };
                if ops.len() < idx + 3 {
                    return Err(AsmError::new(
                        lineno,
                        format!("{base_op} requires at least Rd, Rsrc, [c[bank][off],] mask"),
                    ));
                }
                let mask = parse_channel_mask(ops[ops.len() - 1])
                    .map_err(|e| AsmError::new(lineno, e))?;
                let mut end = ops.len() - 1;
                let tex_ref = if is_b {
                    TexRef::Bindless
                } else {
                    if end <= idx {
                        return Err(AsmError::new(lineno, "bound texture op requires c[bank][off]"));
                    }
                    let (bank, off) =
                        parse_cbuf(ops[end - 1]).map_err(|e| AsmError::new(lineno, e))?;
                    end -= 1;
                    TexRef::CBuf { bank, offset: off }
                };
                let gprs = &ops[idx..end];
                let (dst0, dst1, src0, src1) = if is_txq {
                    match gprs.len() {
                        2 => (
                            parse_gpr(gprs[0]).map_err(|e| AsmError::new(lineno, e))?,
                            255u8,
                            parse_gpr(gprs[1]).map_err(|e| AsmError::new(lineno, e))?,
                            255u8,
                        ),
                        3 => (
                            parse_gpr(gprs[0]).map_err(|e| AsmError::new(lineno, e))?,
                            parse_gpr(gprs[1]).map_err(|e| AsmError::new(lineno, e))?,
                            parse_gpr(gprs[2]).map_err(|e| AsmError::new(lineno, e))?,
                            255u8,
                        ),
                        _ => {
                            return Err(AsmError::new(
                                lineno,
                                "TXQ expects Rd0[, Rd1], Rsrc0, [c[bank][off],] mask",
                            ))
                        }
                    }
                } else {
                    match gprs.len() {
                        2 => (
                            parse_gpr(gprs[0]).map_err(|e| AsmError::new(lineno, e))?,
                            255u8,
                            parse_gpr(gprs[1]).map_err(|e| AsmError::new(lineno, e))?,
                            255u8,
                        ),
                        3 => (
                            parse_gpr(gprs[0]).map_err(|e| AsmError::new(lineno, e))?,
                            255u8,
                            parse_gpr(gprs[1]).map_err(|e| AsmError::new(lineno, e))?,
                            parse_gpr(gprs[2]).map_err(|e| AsmError::new(lineno, e))?,
                        ),
                        4 => (
                            parse_gpr(gprs[0]).map_err(|e| AsmError::new(lineno, e))?,
                            parse_gpr(gprs[1]).map_err(|e| AsmError::new(lineno, e))?,
                            parse_gpr(gprs[2]).map_err(|e| AsmError::new(lineno, e))?,
                            parse_gpr(gprs[3]).map_err(|e| AsmError::new(lineno, e))?,
                        ),
                        _ => {
                            return Err(AsmError::new(
                                lineno,
                                format!("{base_op} expects 2..=4 GPR operands before [cbuf,] mask"),
                            ))
                        }
                    }
                };
                if src0 != 255 {
                    reads.push((gpr_slot(src0), 4));
                }
                if src1 != 255 {
                    reads.push((gpr_slot(src1), 4));
                }
                let out_cnt = (mask.count_ones() as u8).max(1);
                var_write = Some((gpr_slot(dst0), out_cnt));
                if fault_pred < 7 {
                    pred_writes.push((fault_pred, 0));
                    var_pred_write = true;
                }
                decoupled_read = true;
                let nodep = parts[1..].contains(&"NODEP");
                let scalar = parts[1..].contains(&"S");
                let aoffi = parts[1..].contains(&"AOFFI");
                let ndv = parts[1..].contains(&"NDV");
                let z_cmpr = parts[1..].contains(&"DC");
                let evict = parse_evict(&parts[1..]);
                let sc = manual_sched.unwrap_or(Sched::default());
                let inst = match base_op {
                    "TEX" => {
                        let dim = parse_tex_dim(&parts[1..]);
                        let lod = parse_tex_lod(&parts[1..]);
                        encode_tex(
                            guard, dst0, dst1, fault_pred, src0, src1, tex_ref, dim, mask, lod,
                            aoffi, ndv, z_cmpr, scalar, nodep, evict, sc,
                        )
                    }
                    "TLD" => {
                        let dim = parse_tex_dim(&parts[1..]);
                        let lod = parse_tex_lod(&parts[1..]);
                        let is_ms = parts[1..].contains(&"MS");
                        encode_tld(
                            guard, dst0, dst1, fault_pred, src0, src1, tex_ref, dim, mask, lod,
                            aoffi, is_ms, scalar, nodep, evict, sc,
                        )
                    }
                    "TLD4" => {
                        let dim = parse_tex_dim(&parts[1..]);
                        let comp = parse_tld4_comp(&parts[1..]);
                        let off_mode = if parts[1..].contains(&"PTP") {
                            TexOffsetMode::PerPx
                        } else if aoffi {
                            TexOffsetMode::AddOffI
                        } else {
                            TexOffsetMode::None
                        };
                        encode_tld4(
                            guard, dst0, dst1, fault_pred, src0, src1, tex_ref, dim, mask, comp,
                            off_mode, z_cmpr, scalar, nodep, evict, sc,
                        )
                    }
                    "TMML" => {
                        let dim = parse_tex_dim(&parts[1..]);
                        encode_tmml(
                            guard, dst0, dst1, src0, src1, tex_ref, dim, mask, ndv, nodep, sc,
                        )
                    }
                    "TXD" => {
                        let dim = parse_tex_dim(&parts[1..]);
                        encode_txd(
                            guard, dst0, dst1, fault_pred, src0, src1, tex_ref, dim, mask, aoffi,
                            nodep, evict, sc,
                        )
                    }
                    _ => {
                        let q = parse_tex_query(&parts[1..]);
                        encode_txq(guard, dst0, dst1, src0, tex_ref, q, mask, nodep, sc)
                    }
                }
                .map_err(|e| AsmError::new(lineno, e))?;
                Emitted::Raw(inst)
            }
            "SULD" => {
                let is_fmt = parts[1..].contains(&"P");
                let mut idx = 0usize;
                let fault_pred = if !ops.is_empty()
                    && (ops[0].starts_with('P') || ops[0].starts_with('p'))
                {
                    let (p, inv) = parse_pred(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    if inv {
                        return Err(AsmError::new(lineno, "fault predicate cannot be inverted"));
                    }
                    idx += 1;
                    p
                } else {
                    7
                };
                let need = if is_fmt { idx + 4 } else { idx + 3 };
                if ops.len() != need {
                    return Err(AsmError::new(
                        lineno,
                        "SULD expects [Pfault,] Rd, Rcoord, Rhandle[, mask]",
                    ));
                }
                let dst = parse_gpr(ops[idx]).map_err(|e| AsmError::new(lineno, e))?;
                let coord = parse_gpr(ops[idx + 1]).map_err(|e| AsmError::new(lineno, e))?;
                let handle = parse_gpr(ops[idx + 2]).map_err(|e| AsmError::new(lineno, e))?;
                let (access, wcnt) = if is_fmt {
                    let mask = parse_channel_mask(ops[idx + 3])
                        .map_err(|e| AsmError::new(lineno, e))?;
                    (ImageAccess::Formatted(mask), (mask.count_ones() as u8).max(1))
                } else {
                    let mt = parse_mem_type(&parts[1..]);
                    (ImageAccess::Binary(mt), mt.regs())
                };
                let dim = parse_image_dim(&parts[1..]);
                let (order, scope) = parse_mem_order_and_scope(&parts[1..], true);
                let evict = parse_evict(&parts[1..]);
                reads.push((gpr_slot(coord), 4));
                reads.push((gpr_slot(handle), 1));
                var_write = Some((gpr_slot(dst), wcnt));
                if fault_pred < 7 {
                    pred_writes.push((fault_pred, 0));
                    var_pred_write = true;
                }
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_suld(
                        guard, dst, fault_pred, coord, handle, dim, access, order, scope, evict, sc,
                    )
                    .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "SUST" => {
                let is_fmt = parts[1..].contains(&"P");
                let need = if is_fmt { 4 } else { 3 };
                if ops.len() != need {
                    return Err(AsmError::new(
                        lineno,
                        "SUST expects Rcoord, Rdata, Rhandle[, mask]",
                    ));
                }
                let coord = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let data = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let handle = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let (access, dcnt) = if is_fmt {
                    let mask = parse_channel_mask(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                    (ImageAccess::Formatted(mask), (mask.count_ones() as u8).max(1))
                } else {
                    let mt = parse_mem_type(&parts[1..]);
                    (ImageAccess::Binary(mt), mt.regs())
                };
                let dim = parse_image_dim(&parts[1..]);
                let (order, scope) = parse_mem_order_and_scope(&parts[1..], true);
                let evict = parse_evict(&parts[1..]);
                reads.push((gpr_slot(coord), 4));
                reads.push((gpr_slot(data), dcnt));
                reads.push((gpr_slot(handle), 1));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_sust(guard, coord, data, handle, dim, access, order, scope, evict, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "SUATOM" | "SURED" => {
                let is_red = base_op == "SURED";
                let is_cas = !is_red && parts[1..].contains(&"CAS");
                let mut idx = 0usize;
                let fault_pred = if !ops.is_empty()
                    && (ops[0].starts_with('P') || ops[0].starts_with('p'))
                {
                    let (p, inv) = parse_pred(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    if inv {
                        return Err(AsmError::new(lineno, "fault predicate cannot be inverted"));
                    }
                    idx += 1;
                    p
                } else {
                    7
                };
                let need = if is_red { idx + 3 } else { idx + 4 };
                if ops.len() != need {
                    return Err(AsmError::new(
                        lineno,
                        if is_red {
                            "SURED expects [Pfault,] Rcoord, Rdata, Rhandle"
                        } else {
                            "SUATOM expects [Pfault,] Rd, Rcoord, Rdata, Rhandle"
                        },
                    ));
                }
                let (dst, coord, data, handle) = if is_red {
                    (
                        None,
                        parse_gpr(ops[idx]).map_err(|e| AsmError::new(lineno, e))?,
                        parse_gpr(ops[idx + 1]).map_err(|e| AsmError::new(lineno, e))?,
                        parse_gpr(ops[idx + 2]).map_err(|e| AsmError::new(lineno, e))?,
                    )
                } else {
                    (
                        Some(parse_gpr(ops[idx]).map_err(|e| AsmError::new(lineno, e))?),
                        parse_gpr(ops[idx + 1]).map_err(|e| AsmError::new(lineno, e))?,
                        parse_gpr(ops[idx + 2]).map_err(|e| AsmError::new(lineno, e))?,
                        parse_gpr(ops[idx + 3]).map_err(|e| AsmError::new(lineno, e))?,
                    )
                };
                let dim = parse_image_dim(&parts[1..]);
                let aop = if is_cas {
                    None
                } else {
                    Some(parse_atom_op(&parts[1..]))
                };
                let aty = parse_atom_type(&parts[1..]);
                let (order, scope) = parse_mem_order_and_scope(&parts[1..], true);
                let evict = parse_evict(&parts[1..]);
                let regs = match aty {
                    AtomType::U64 | AtomType::I64 | AtomType::F64 => 2,
                    _ => 1,
                };
                reads.push((gpr_slot(coord), 4));
                reads.push((gpr_slot(data), if is_cas { regs * 2 } else { regs }));
                reads.push((gpr_slot(handle), 1));
                if let Some(d) = dst {
                    var_write = Some((gpr_slot(d), regs));
                }
                if fault_pred < 7 {
                    pred_writes.push((fault_pred, 0));
                    var_pred_write = true;
                }
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_suatom(
                        guard, dst, fault_pred, coord, data, handle, dim, aop, aty, order, scope,
                        evict, sc,
                    )
                    .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "AL2P" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "AL2P expects Rd, [Roff + addr]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (off_reg, addr) =
                    parse_attr_mem(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let output = parts[1..].contains(&"O");
                if off_reg != 255 {
                    reads.push((gpr_slot(off_reg), 1));
                }
                var_write = Some((gpr_slot(dst), 1));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_al2p(guard, dst, off_reg, addr, output, sc))
            }
            "ALD" => {
                if ops.len() != 2 && ops.len() != 3 {
                    return Err(AsmError::new(lineno, "ALD expects Rd, [Roff + addr][, Rvtx]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (off_reg, addr) =
                    parse_attr_mem(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let vtx = if ops.len() == 3 {
                    parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?
                } else {
                    255
                };
                let comps = parse_attr_comps(&parts[1..]);
                let patch = parts[1..].contains(&"P");
                let phys = parts[1..].contains(&"PHYS");
                let output = parts[1..].contains(&"O");
                if off_reg != 255 {
                    reads.push((gpr_slot(off_reg), 1));
                }
                if vtx != 255 {
                    reads.push((gpr_slot(vtx), 1));
                }
                var_write = Some((gpr_slot(dst), comps));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ald(guard, dst, off_reg, vtx, addr, comps, patch, phys, output, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "AST" => {
                if ops.len() != 2 && ops.len() != 3 {
                    return Err(AsmError::new(
                        lineno,
                        "AST expects [Roff + addr], Rdata[, Rvtx]",
                    ));
                }
                let (off_reg, addr) =
                    parse_attr_mem(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let data = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let vtx = if ops.len() == 3 {
                    parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?
                } else {
                    255
                };
                let comps = parse_attr_comps(&parts[1..]);
                let patch = parts[1..].contains(&"P");
                let phys = parts[1..].contains(&"PHYS");
                if off_reg != 255 {
                    reads.push((gpr_slot(off_reg), 1));
                }
                reads.push((gpr_slot(data), comps));
                if vtx != 255 {
                    reads.push((gpr_slot(vtx), 1));
                }
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ast(guard, off_reg, data, vtx, addr, comps, patch, phys, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "IPA" => {
                if ops.len() != 2 && ops.len() != 3 {
                    return Err(AsmError::new(lineno, "IPA expects Rd, [addr][, Roff]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let addr = parse_bracket_u16(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let off_reg = if ops.len() == 3 {
                    parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?
                } else {
                    255
                };
                let loc = if parts[1..].contains(&"CENTROID") {
                    InterpLoc::Centroid
                } else if parts[1..].contains(&"OFFSET") {
                    InterpLoc::Offset
                } else {
                    InterpLoc::Default
                };
                let freq = if parts[1..].contains(&"CONSTANT") {
                    InterpFreq::Constant
                } else if parts[1..].contains(&"STATE") {
                    InterpFreq::State
                } else {
                    InterpFreq::Pass
                };
                if off_reg != 255 {
                    reads.push((gpr_slot(off_reg), 1));
                }
                var_write = Some((gpr_slot(dst), 1));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ipa(guard, dst, off_reg, addr, loc, freq, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "LDTRAM" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "LDTRAM expects Rd, [addr]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let addr = parse_bracket_u16(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let use_c = parts[1..].contains(&"C");
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ldtram(guard, dst, addr, use_c, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "ISBERD" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "ISBERD expects Rd, Roff"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let off_reg = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let acc = parse_isbe_access(&parts[1..]);
                let skew = parts[1..].contains(&"SKEW");
                let output = parts[1..].contains(&"O");
                reads.push((gpr_slot(off_reg), 1));
                var_write = Some((gpr_slot(dst), 1));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_isberd(guard, dst, off_reg, mt, acc, skew, output, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "ISBEWR" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "ISBEWR expects Roff, Rdata"));
                }
                let off_reg = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let data_reg = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let acc = parse_isbe_access(&parts[1..]);
                let skew = parts[1..].contains(&"SKEW");
                let output = parts[1..].contains(&"O");
                reads.push((gpr_slot(off_reg), 1));
                reads.push((gpr_slot(data_reg), 1));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_isbewr(guard, off_reg, data_reg, mt, acc, skew, output, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "KILL" => {
                if !ops.is_empty() {
                    return Err(AsmError::new(lineno, "KILL takes no operands"));
                }
                drain_all = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_kill(guard, sc))
            }
            "PIXLD" => {
                if ops.len() != 1 {
                    return Err(AsmError::new(lineno, "PIXLD expects Rd"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let pv = parse_pix_val(&parts[1..])
                    .ok_or_else(|| AsmError::new(lineno, "PIXLD requires a valid mode"))?;
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_pixld(guard, dst, pv, sc))
            }
            "OUT" => {
                let is_final = parts[1..].contains(&"FINAL");
                let has_emit = parts[1..].contains(&"EMIT");
                let has_cut = parts[1..].contains(&"CUT");
                if is_final {
                    if ops.len() != 1 {
                        return Err(AsmError::new(lineno, "OUT.FINAL expects Rhandle"));
                    }
                    let handle = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    reads.push((gpr_slot(handle), 1));
                    decoupled_read = true;
                    let sc = manual_sched.unwrap_or(Sched::default());
                    Emitted::Raw(
                        encode_out(guard, 255, handle, AluSrc::RZ, OutType::Final, sc)
                            .map_err(|e| AsmError::new(lineno, e))?,
                    )
                } else {
                    if ops.len() != 3 {
                        return Err(AsmError::new(lineno, "OUT expects Rd, Rhandle, stream"));
                    }
                    let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                    let handle = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                    let stream = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                    let otype = match (has_emit, has_cut) {
                        (true, true) => OutType::EmitThenCut,
                        (true, false) => OutType::Emit,
                        (false, true) => OutType::Cut,
                        (false, false) => {
                            return Err(AsmError::new(
                                lineno,
                                "OUT requires .EMIT, .CUT, .EMIT.CUT, or .FINAL",
                            ))
                        }
                    };
                    reads.push((gpr_slot(handle), 1));
                    match stream {
                        AluSrc::Reg { reg, .. } if reg != 255 => reads.push((gpr_slot(reg), 1)),
                        AluSrc::UReg { reg, .. } if reg != 63 => reads.push((ugpr_slot(reg), 1)),
                        _ => {}
                    }
                    var_write = Some((gpr_slot(dst), 1));
                    decoupled_read = true;
                    let sc = manual_sched.unwrap_or(Sched::default());
                    Emitted::Raw(
                        encode_out(guard, dst, handle, stream, otype, sc)
                            .map_err(|e| AsmError::new(lineno, e))?,
                    )
                }
            }
            "TTUOPEN" => {
                if !ops.is_empty() {
                    return Err(AsmError::new(lineno, "TTUOPEN takes no operands"));
                }
                let dual = parts[1..].contains(&"DUAL");
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 6,
                    ..Sched::default()
                });
                Emitted::Raw(encode_ttuopen(guard, dual, sc))
            }
            "TTUST" => {
                if ops.len() != 3 {
                    return Err(AsmError::new(lineno, "TTUST expects [offset], Rs0, Rs1"));
                }
                let off = parse_bracket_u16(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src0 = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let src1 = parse_gpr(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                reads.push((gpr_slot(src0), 4));
                reads.push((gpr_slot(src1), 4));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 1,
                    ..Sched::default()
                });
                Emitted::Raw(encode_ttust(guard, off, src0, src1, sc))
            }
            "TTULD" => {
                if ops.len() != 2 && ops.len() != 3 {
                    return Err(AsmError::new(lineno, "TTULD expects Rd0[, Rd1], [offset]"));
                }
                let (dst0, dst1, off_tok) = if ops.len() == 3 {
                    (
                        parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?,
                        parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?,
                        ops[2],
                    )
                } else {
                    (
                        parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?,
                        255u8,
                        ops[1],
                    )
                };
                let off = parse_bracket_u16(off_tok).map_err(|e| AsmError::new(lineno, e))?;
                let close = parts[1..].contains(&"CLOSE");
                var_write = Some((gpr_slot(dst0), 4));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_ttuld(guard, dst0, dst1, off, close, sc))
            }
            "TTUGO" => {
                if !ops.is_empty() {
                    return Err(AsmError::new(lineno, "TTUGO takes no operands"));
                }
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 1,
                    ..Sched::default()
                });
                Emitted::Raw(encode_ttugo(guard, sc))
            }
            "TTUMACROFUSE" => {
                if ops.len() != 1 {
                    return Err(AsmError::new(lineno, "TTUMACROFUSE expects imm"));
                }
                let imm = parse_i64(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                if !(0..=31).contains(&imm) {
                    return Err(AsmError::new(
                        lineno,
                        format!("TTUMACROFUSE immediate must be 0..=31, got {imm}"),
                    ));
                }
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 4,
                    ..Sched::default()
                });
                Emitted::Raw(encode_ttumacrofuse(guard, imm as u8, sc))
            }
            _ => {
                return Err(AsmError::new(
                    lineno,
                    format!("unsupported SM75 SASS mnemonic '{mnemonic_raw}'"),
                ));
            }
        };

        parsed.push(ParsedEntry::Inst(ParsedInst {
            item: emit_item,
            guard,
            base_op: base_op.to_owned(),
            pipe: Pipe::of_op(base_op),
            mem_class: MemClass::of_op(base_op),
            reads,
            pred_reads,
            fixed_write,
            var_write,
            var_pred_write,
            decoupled_read,
            drain_all,
            pred_writes,
            manual_sched,
        }));
    }

    // Pass 2: Basic-block list scheduling (hoist loads & predicates, hide fixed/variable latency).
    schedule_basic_blocks(&mut parsed);

    // Pre-pass for Pass 3: exact sound elision of decoupled `rd_bar` (barrier 5) on ops
    // that already allocate a `wr_bar` (LDG/LDS/I2F/F2F/etc.). If no subsequent instruction
    // in the same basic block overwrites any of `pi.reads` before `pi`'s `wr_bar` is awaited
    // (or drained by BAR/EXIT/BRA), `pi` is guaranteed to finish reading its inputs before
    // they can ever be clobbered, so tagging `rd=5` is redundant and would only pollute
    // barrier 5 for unrelated WAR waits.
    let mut elide_rd_bar = vec![false; parsed.len()];
    for idx in 0..parsed.len() {
        let ParsedEntry::Inst(pi) = &parsed[idx] else {
            continue;
        };
        if pi.manual_sched.is_some()
            || !pi.decoupled_read
            || (pi.var_write.is_none() && !pi.var_pred_write)
            || pi.reads.is_empty()
        {
            continue;
        }
        let mut safe = false;
        for entry_j in &parsed[(idx + 1)..] {
            let ParsedEntry::Inst(pj) = entry_j else {
                break; // CFG join label: conservatively keep rd_bar
            };
            let pj_wr = pj.write_ranges();
            if any_range_overlaps(&pj_wr, &pi.reads) {
                break; // Real WAR hazard before wr_bar wait: keep rd_bar!
            }
            if pj.drain_all {
                safe = true;
                break;
            }
            if let Some(vw) = pi.var_write {
                if !is_zero_slot(vw.0)
                    && (any_range_overlaps(&[vw], &pj.reads)
                        || any_range_overlaps(&[vw], &pj_wr))
                {
                    safe = true;
                    break;
                }
            }
            if pi.var_pred_write {
                let pj_pr = pj.all_pred_reads();
                let pred_used = pi.pred_writes.iter().any(|&(pw, _)| {
                    pj_pr.iter().any(|&(pr, _)| pr == pw)
                        || pj.pred_writes.iter().any(|&(pw2, _)| pw2 == pw)
                });
                if pred_used {
                    safe = true;
                    break;
                }
            }
        }
        elide_rd_bar[idx] = safe;
    }

    // Pass 3: Exact SM 7.5 stall-count & dependency-barrier assignment.
    let mut emitted: Vec<EmittedEntry> = Vec::with_capacity(parsed.len());
    let mut label_positions: Vec<(usize, u32)> = Vec::new();
    let mut sched_state = AutoSched::new();

    for (entry_idx, entry) in parsed.into_iter().enumerate() {
        match entry {
            ParsedEntry::Label(_lineno, id) => {
                // Drain all pending barriers and fixed-latency writes before any CFG join label so
                // no async scoreboard barrier or pipeline hazard ever crosses a basic block edge.
                let pending_mask = sched_state.all_pending_bar_mask();
                let raw_stall = sched_state.max_pending_fixed_stall();
                let pending_stall = if raw_stall > 0 {
                    raw_stall.saturating_add(1)
                } else {
                    0
                };
                if pending_stall > 0 {
                    if let Some(prev_entry) = emitted.last_mut() {
                        match &mut prev_entry.item {
                            Emitted::Raw(prev) => {
                                let mut sc = prev.sched();
                                if sc.delay < pending_stall {
                                    sc.delay = pending_stall.min(15);
                                    prev.set_sched(sc);
                                }
                            }
                            Emitted::Branch { sched, .. } | Emitted::Bssy { sched, .. } => {
                                if sched.delay < pending_stall {
                                    sched.delay = pending_stall.min(15);
                                }
                            }
                        }
                    }
                }
                if pending_mask != 0 {
                    emitted.push(EmittedEntry {
                        item: Emitted::Raw(encode_nop(
                            Guard::default(),
                            Sched {
                                delay: 1,
                                wt_mask: pending_mask,
                                ..Sched::default()
                            },
                        )),
                        is_auto: false,
                        guard_uncond: true,
                        reuse_slots: [None, None, None],
                        written_gprs: (255, 0),
                    });
                }
                sched_state.clear_all();
                label_positions.push((emitted.len(), id));
            }
            ParsedEntry::Inst(pi) => {
                let pred_needs_disp = pi.pred_needs_disp_lat();
                let mut item = pi.item;
                let reuse_slots = match &item {
                    Emitted::Raw(inst) => extract_reuse_slots(&pi.base_op, inst),
                    Emitted::Branch { .. } | Emitted::Bssy { .. } => [None, None, None],
                };
                let written_gprs = match (pi.fixed_write, pi.var_write) {
                    (Some((base, cnt, _)), _) if base < 255 => (base as u8, cnt),
                    (_, Some((base, cnt))) if base < 255 => (base as u8, cnt),
                    _ => (255, 0),
                };
                let is_auto = pi.manual_sched.is_none();

                if is_auto {
                    let mut writes: Vec<(u16, u8)> = Vec::new();
                    if let Some((base, cnt, _)) = pi.fixed_write {
                        writes.push((base, cnt));
                    }
                    if let Some((base, cnt)) = pi.var_write {
                        writes.push((base, cnt));
                    }
                    let is_decoupled = pi.var_write.is_some() || pi.var_pred_write || pi.decoupled_read;
                    let inst_pipe = pi.pipe;

                    // 1. If the current instruction depends on a recent fixed-latency or predicate
                    //    write (or drains at a CFG boundary), increase the PREVIOUS instruction's
                    //    stall count.
                    let mut needed = sched_state.needed_stall_for_prev(
                        pi.guard,
                        &pi.reads,
                        &writes,
                        &pi.pred_reads,
                        inst_pipe,
                        is_decoupled,
                        pred_needs_disp,
                    );
                    if pi.drain_all {
                        needed = needed.max(sched_state.max_pending_fixed_stall().saturating_add(1));
                    }
                    if needed > 0 {
                        if let Some(prev_entry) = emitted.last_mut() {
                            match &mut prev_entry.item {
                                Emitted::Raw(prev_i) => {
                                    let mut psc = prev_i.sched();
                                    if psc.delay < needed {
                                        psc.delay = needed.min(15);
                                        prev_i.set_sched(psc);
                                    }
                                    sched_state.advance_cycles(psc.delay);
                                }
                                Emitted::Branch { sched, .. } | Emitted::Bssy { sched, .. } => {
                                    if sched.delay < needed {
                                        sched.delay = needed.min(15);
                                    }
                                    sched_state.advance_cycles(sched.delay);
                                }
                            }
                        }
                    } else if !emitted.is_empty() {
                        sched_state.advance_cycles(1);
                    }

                    // 2. Collect wait-barrier mask for RAW/WAW/WAR (or all pending bars on CFG/BAR/EXIT).
                    let wt_mask = if pi.drain_all {
                        let m = sched_state.all_pending_bar_mask();
                        sched_state.retire_bars(m);
                        m
                    } else {
                        sched_state.collect_wait_mask(
                            pi.guard,
                            &pi.reads,
                            &writes,
                            &pi.pred_reads,
                            &pi.pred_writes,
                        )
                    };

                    // 3. Allocate write/read barrier if this instruction is variable-latency/decoupled.
                    //    Record fixed_write BEFORE var_write so ops with both (S2UR/R2UR) retain wr_bar.
                    sched_state.record_fixed_reads(&pi.reads, inst_pipe);
                    if let Some((base, cnt, _)) = pi.fixed_write {
                        sched_state.record_fixed_write(base, cnt, inst_pipe);
                    }
                    let mut extra_wt = 0u8;
                    if pi.var_write.is_none() && !pi.var_pred_write {
                        sched_state.end_wr_burst();
                    }
                    let wr_bar = if let Some((base, cnt)) = pi.var_write {
                        let (b, rwt) = sched_state.record_var_write(base, cnt);
                        extra_wt |= rwt;
                        Some(b)
                    } else if pi.var_pred_write {
                        let (b, rwt) = sched_state.record_var_pred_write(&pi.pred_writes);
                        extra_wt |= rwt;
                        Some(b)
                    } else {
                        None
                    };
                    let rd_bar = if pi.decoupled_read && !(elide_rd_bar[entry_idx] && wr_bar.is_some()) {
                        let (b, rwt) = sched_state.record_decoupled_reads(&pi.reads);
                        extra_wt |= rwt;
                        b
                    } else {
                        if let Some(wb) = wr_bar {
                            sched_state.record_reads_on_bar(&pi.reads, wb);
                        }
                        None
                    };
                    let wt_mask = wt_mask | extra_wt;
                    let (pred_alu_lat, pred_guard_lat) = match inst_pipe {
                        Pipe::Fp16 => (8u8, 14u8),
                        _ => (4u8, 12u8),
                    };
                    if !pi.var_pred_write {
                        for (p, _) in pi.pred_writes {
                            sched_state.record_pred_write(p, pred_alu_lat, pred_guard_lat);
                        }
                    }

                    match &mut item {
                        Emitted::Raw(inst) => {
                            let mut sc = inst.sched();
                            sc.wt_mask |= wt_mask;
                            if let Some(b_id) = wr_bar {
                                sc.wr_bar = Some(b_id);
                            }
                            if let Some(b_id) = rd_bar {
                                sc.rd_bar = Some(b_id);
                            }
                            inst.set_sched(sc);
                        }
                        Emitted::Branch { sched, .. } | Emitted::Bssy { sched, .. } => {
                            sched.wt_mask |= wt_mask;
                        }
                    }
                }

                emitted.push(EmittedEntry {
                    item,
                    is_auto,
                    guard_uncond: pi.guard.pred >= 7,
                    reuse_slots,
                    written_gprs,
                });
            }
        }
    }

    // Pass 4: Assign Turing operand `.reuse` cache hints for consecutive vector ALU instructions.
    assign_reuse_hints(&mut emitted, &label_positions);

    // Build label_id -> instruction index map for PC-relative instructions like BSSY.
    let mut label_idx_map: HashMap<u32, usize> = HashMap::with_capacity(label_positions.len());
    for &(pos, lid) in &label_positions {
        label_idx_map.insert(lid, pos);
    }

    // Emit instructions and bind labels in order.
    let mut lp_idx = 0usize;
    for (idx, entry) in emitted.into_iter().enumerate() {
        while lp_idx < label_positions.len() && label_positions[lp_idx].0 == idx {
            b.bind_label(label_positions[lp_idx].1)
                .map_err(|e| AsmError::new(0, e.to_string()))?;
            lp_idx += 1;
        }
        match entry.item {
            Emitted::Raw(inst) => {
                b.emit_nv_raw(inst.0)
                    .map_err(|e| AsmError::new(0, e.to_string()))?;
            }
            Emitted::Branch {
                guard,
                sched,
                label_id,
            } => {
                b.emit_nv_branch(guard.pred, guard.inv, sched.delay, sched.wt_mask, label_id)
                    .map_err(|e| AsmError::new(0, e.to_string()))?;
            }
            Emitted::Bssy {
                guard,
                bar,
                cond_pred,
                cond_inv,
                sched,
                label_id,
            } => {
                let target_idx = *label_idx_map.get(&label_id).ok_or_else(|| {
                    AsmError::new(0, "unbound label in BSSY")
                })?;
                let rel_bytes = ((target_idx as i64) - (idx as i64) - 1) * 16;
                let inst = encode_bssy(guard, bar, rel_bytes, cond_pred, cond_inv, sched)
                    .map_err(|e| AsmError::new(0, e))?;
                b.emit_nv_raw(inst.0)
                    .map_err(|e| AsmError::new(0, e.to_string()))?;
            }
        }
    }
    while lp_idx < label_positions.len() {
        b.bind_label(label_positions[lp_idx].1)
            .map_err(|e| AsmError::new(0, e.to_string()))?;
        lp_idx += 1;
    }

    Ok(b.finalize())
}

fn parse_bar_reg(tok: &str) -> Result<u8, String> {
    let t = tok.trim();
    let rest = t
        .strip_prefix('B')
        .or_else(|| t.strip_prefix('b'))
        .ok_or_else(|| format!("expected convergence barrier B0..B15, got '{t}'"))?;
    let n: u8 = rest
        .parse()
        .map_err(|_| format!("invalid barrier index in '{t}'"))?;
    if n > 15 {
        return Err(format!("barrier register out of range in '{t}' (max B15)"));
    }
    Ok(n)
}

fn parse_cctl_op(mods: &[&str]) -> Option<CctlOp> {
    for &m in mods {
        match m {
            "PF1" => return Some(CctlOp::Pf1),
            "PF2" => return Some(CctlOp::Pf2),
            "WB" => return Some(CctlOp::Wb),
            "IV" => return Some(CctlOp::Iv),
            "IVALL" => return Some(CctlOp::IvAll),
            "RS" => return Some(CctlOp::Rs),
            "IVALLP" => return Some(CctlOp::IvAllP),
            "WBALL" => return Some(CctlOp::WbAll),
            "WBALLP" => return Some(CctlOp::WbAllP),
            _ => {}
        }
    }
    None
}

fn parse_mem_type(mods: &[&str]) -> MemType {
    for &m in mods {
        match m {
            "U8" => return MemType::U8,
            "S8" | "I8" => return MemType::I8,
            "U16" => return MemType::U16,
            "S16" | "I16" => return MemType::I16,
            "32" | "B32" | "U32" | "S32" => return MemType::B32,
            "64" | "B64" | "U64" | "S64" => return MemType::B64,
            "128" | "B128" => return MemType::B128,
            _ => {}
        }
    }
    MemType::B32
}

fn parse_mem_scope(mods: &[&str]) -> MemScope {
    for &m in mods {
        match m {
            "CTA" => return MemScope::Cta,
            "GPU" => return MemScope::Gpu,
            "SYS" => return MemScope::Sys,
            _ => {}
        }
    }
    MemScope::Sys
}

fn parse_mem_order_and_scope(mods: &[&str], allow_const: bool) -> (MemOrder, MemScope) {
    for &m in mods {
        match m {
            "CTA" => return (MemOrder::Strong, MemScope::Cta),
            "GPU" => return (MemOrder::Strong, MemScope::Gpu),
            "SYS" => return (MemOrder::Strong, MemScope::Sys),
            "CONSTANT" | "CONST" if allow_const => return (MemOrder::Constant, MemScope::Sys),
            "WEAK" => return (MemOrder::Weak, MemScope::Cta),
            _ => {}
        }
    }
    (MemOrder::Weak, MemScope::Cta)
}

fn parse_int_cmp(mods: &[&str]) -> Option<IntCmp> {
    for &m in mods {
        match m {
            "LT" => return Some(IntCmp::Lt),
            "EQ" => return Some(IntCmp::Eq),
            "LE" => return Some(IntCmp::Le),
            "GT" => return Some(IntCmp::Gt),
            "NE" => return Some(IntCmp::Ne),
            "GE" => return Some(IntCmp::Ge),
            _ => {}
        }
    }
    None
}

fn parse_float_cmp(mods: &[&str]) -> Option<FloatCmp> {
    for &m in mods {
        match m {
            "LT" => return Some(FloatCmp::Lt),
            "EQ" => return Some(FloatCmp::Eq),
            "LE" => return Some(FloatCmp::Le),
            "GT" => return Some(FloatCmp::Gt),
            "NE" => return Some(FloatCmp::Ne),
            "GE" => return Some(FloatCmp::Ge),
            "NUM" => return Some(FloatCmp::Num),
            "NAN" => return Some(FloatCmp::Nan),
            "LTU" => return Some(FloatCmp::Ltu),
            "EQU" => return Some(FloatCmp::Equ),
            "LEU" => return Some(FloatCmp::Leu),
            "GTU" => return Some(FloatCmp::Gtu),
            "NEU" => return Some(FloatCmp::Neu),
            "GEU" => return Some(FloatCmp::Geu),
            _ => {}
        }
    }
    None
}

fn parse_pred_combine(mods: &[&str]) -> PredCombine {
    for &m in mods {
        match m {
            "AND" => return PredCombine::And,
            "OR" => return PredCombine::Or,
            "XOR" => return PredCombine::Xor,
            _ => {}
        }
    }
    PredCombine::And
}

fn parse_mufu_op(mods: &[&str]) -> Option<MufuOp> {
    for &m in mods {
        match m {
            "COS" => return Some(MufuOp::Cos),
            "SIN" => return Some(MufuOp::Sin),
            "EX2" => return Some(MufuOp::Ex2),
            "LG2" => return Some(MufuOp::Lg2),
            "RCP" => return Some(MufuOp::Rcp),
            "RSQ" => return Some(MufuOp::Rsq),
            "SQRT" => return Some(MufuOp::Sqrt),
            "TANH" => return Some(MufuOp::Tanh),
            _ => {}
        }
    }
    None
}

fn parse_atom_op(mods: &[&str]) -> AtomOp {
    for &m in mods {
        match m {
            "ADD" => return AtomOp::Add,
            "MIN" => return AtomOp::Min,
            "MAX" => return AtomOp::Max,
            "INC" => return AtomOp::Inc,
            "DEC" => return AtomOp::Dec,
            "AND" => return AtomOp::And,
            "OR" => return AtomOp::Or,
            "XOR" => return AtomOp::Xor,
            "EXCH" => return AtomOp::Exch,
            _ => {}
        }
    }
    AtomOp::Add
}

fn parse_atom_type(mods: &[&str]) -> AtomType {
    for &m in mods {
        match m {
            "U32" | "32" => return AtomType::U32,
            "S32" | "I32" => return AtomType::I32,
            "U64" | "64" => return AtomType::U64,
            "F32" => return AtomType::F32,
            "F16X2" | "F16V2" => return AtomType::F16v2,
            "S64" | "I64" => return AtomType::I64,
            "F64" => return AtomType::F64,
            _ => {}
        }
    }
    AtomType::U32
}

fn parse_rnd_mode(mods: &[&str], default: RndMode) -> RndMode {
    for &m in mods {
        match m {
            "RN" => return RndMode::Rn,
            "RM" | "FLOOR" => return RndMode::Rm,
            "RP" | "CEIL" => return RndMode::Rp,
            "RZ" | "TRUNC" => return RndMode::Rz,
            _ => {}
        }
    }
    default
}

enum ParsedCbuf {
    Bound { bank: u8, idx_reg: u8, off: u16 },
    Bindless { uhandle: u8, idx_reg: u8, off: u16 },
}

fn parse_cbuf_indexed(tok: &str) -> Result<ParsedCbuf, String> {
    let t = tok.trim();
    let (bindless, rest) = if let Some(r) = t
        .strip_prefix("cx[")
        .or_else(|| t.strip_prefix("CX["))
        .or_else(|| t.strip_prefix("Cx["))
    {
        (true, r)
    } else if let Some(r) = t.strip_prefix("c[").or_else(|| t.strip_prefix("C[")) {
        (false, r)
    } else {
        return Err(format!("expected c[bank][off] or cx[URh][off], got '{t}'"));
    };
    let (first_s, after) = rest
        .split_once("][")
        .ok_or_else(|| format!("invalid cbuf syntax '{t}'"))?;
    let off_inner = after
        .strip_suffix(']')
        .ok_or_else(|| format!("missing closing ']' in '{t}'"))?
        .trim();
    let (idx_reg, off_val) = if let Some((l, r)) = off_inner.split_once('+') {
        let lt = l.trim();
        let rt = r.trim();
        if lt.starts_with('R') || lt.starts_with('r') {
            (parse_gpr(lt)?, parse_i64(rt)?)
        } else {
            (parse_gpr(rt)?, parse_i64(lt)?)
        }
    } else if off_inner.starts_with('R') || off_inner.starts_with('r') {
        (parse_gpr(off_inner)?, 0i64)
    } else {
        (255u8, parse_i64(off_inner)?)
    };
    if !(0..0x10000).contains(&off_val) {
        return Err(format!("cbuf offset out of range in '{t}'"));
    }
    if bindless {
        let uhandle = parse_ugpr(first_s)?;
        Ok(ParsedCbuf::Bindless {
            uhandle,
            idx_reg,
            off: off_val as u16,
        })
    } else {
        let bank = parse_i64(first_s)?;
        if !(0..32).contains(&bank) {
            return Err(format!("cbuf bank out of range in '{t}'"));
        }
        Ok(ParsedCbuf::Bound {
            bank: bank as u8,
            idx_reg,
            off: off_val as u16,
        })
    }
}

fn parse_ldc_mode(mods: &[&str]) -> LdcMode {
    for &m in mods {
        match m {
            "IL" => return LdcMode::IndexedLinear,
            "IS" => return LdcMode::IndexedSegmented,
            "ISL" => return LdcMode::IndexedSegmentedLinear,
            _ => {}
        }
    }
    LdcMode::Indexed
}

fn parse_evict(mods: &[&str]) -> MemEvict {
    for &m in mods {
        match m {
            "EF" => return MemEvict::First,
            "EN" => return MemEvict::Normal,
            "EL" => return MemEvict::Last,
            "LU" => return MemEvict::LastUse,
            "EU" => return MemEvict::Unchanged,
            "NA" => return MemEvict::NoAllocate,
            _ => {}
        }
    }
    MemEvict::Normal
}

fn parse_channel_mask(tok: &str) -> Result<u8, String> {
    let t = tok.trim();
    if let Ok(v) = parse_i64(t) {
        if (0..=15).contains(&v) {
            return Ok(v as u8);
        }
        return Err(format!("channel mask {v} out of range 0..=15"));
    }
    let mut mask = 0u8;
    for ch in t.chars() {
        match ch.to_ascii_uppercase() {
            'R' | 'X' => mask |= 1,
            'G' | 'Y' => mask |= 2,
            'B' | 'Z' => mask |= 4,
            'A' | 'W' => mask |= 8,
            _ => return Err(format!("invalid channel mask '{tok}'")),
        }
    }
    Ok(mask)
}

fn parse_tex_dim(mods: &[&str]) -> TexDim {
    for &m in mods {
        match m {
            "1D" => return TexDim::D1,
            "2D" => return TexDim::D2,
            "3D" => return TexDim::D3,
            "CUBE" => return TexDim::Cube,
            "ARRAY_1D" | "1D_ARRAY" => return TexDim::Array1D,
            "ARRAY_2D" | "2D_ARRAY" => return TexDim::Array2D,
            "ARRAY_CUBE" | "CUBE_ARRAY" => return TexDim::ArrayCube,
            _ => {}
        }
    }
    TexDim::D2
}

fn parse_tex_lod(mods: &[&str]) -> TexLodMode {
    for &m in mods {
        match m {
            "LZ" => return TexLodMode::Zero,
            "LB" => return TexLodMode::Bias,
            "LL" => return TexLodMode::Lod,
            "LC" => return TexLodMode::Clamp,
            "LBC" => return TexLodMode::BiasClamp,
            _ => {}
        }
    }
    TexLodMode::Auto
}

fn parse_tld4_comp(mods: &[&str]) -> u8 {
    for &m in mods {
        match m {
            "CR" | "C0" | "R" => return 0,
            "CG" | "C1" | "G" => return 1,
            "CB" | "C2" => return 2,
            "CA" | "C3" | "A" => return 3,
            _ => {}
        }
    }
    0
}

fn parse_tex_query(mods: &[&str]) -> TexQuery {
    for &m in mods {
        match m {
            "DIMENSION" => return TexQuery::Dimension,
            "TEXTURE_TYPE" => return TexQuery::TextureType,
            "SAMPLER_POS" => return TexQuery::SamplerPos,
            _ => {}
        }
    }
    TexQuery::Dimension
}

fn parse_image_dim(mods: &[&str]) -> ImageDim {
    for &m in mods {
        match m {
            "1D" => return ImageDim::D1,
            "1D_BUFFER" => return ImageDim::D1Buffer,
            "1D_ARRAY" | "ARRAY_1D" => return ImageDim::D1Array,
            "2D" => return ImageDim::D2,
            "2D_ARRAY" | "ARRAY_2D" => return ImageDim::D2Array,
            "3D" => return ImageDim::D3,
            _ => {}
        }
    }
    ImageDim::D2
}

fn parse_attr_mem(tok: &str) -> Result<(u8, u16), String> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected [Roff + addr] or [addr], got '{t}'"))?
        .trim();
    let (reg, off) = if let Some((l, r)) = inner.split_once('+') {
        (parse_gpr(l.trim())?, parse_i64(r.trim())?)
    } else if inner.starts_with('R') || inner.starts_with('r') {
        (parse_gpr(inner)?, 0i64)
    } else {
        (255u8, parse_i64(inner)?)
    };
    if !(0..0x400).contains(&off) {
        return Err(format!("attribute address {off} out of range 0..=1023"));
    }
    Ok((reg, off as u16))
}

fn parse_attr_comps(mods: &[&str]) -> u8 {
    for &m in mods {
        match m {
            "64" | "B64" => return 2,
            "96" | "B96" => return 3,
            "128" | "B128" => return 4,
            _ => {}
        }
    }
    1
}

fn parse_bracket_u16(tok: &str) -> Result<u16, String> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t)
        .trim();
    let v = parse_i64(inner)?;
    if !(0..0x10000).contains(&v) {
        return Err(format!("address/offset {v} out of range 0..=65535"));
    }
    Ok(v as u16)
}

fn parse_isbe_access(mods: &[&str]) -> IsbeAccess {
    for &m in mods {
        match m {
            "MAP" => return IsbeAccess::Map,
            "PATCH" => return IsbeAccess::Patch,
            "PRIMITIVE" => return IsbeAccess::Primitive,
            "ATTRIBUTE" => return IsbeAccess::Attribute,
            _ => {}
        }
    }
    IsbeAccess::Attribute
}

fn parse_pix_val(mods: &[&str]) -> Option<PixVal> {
    for &m in mods {
        match m {
            "MSCOUNT" => return Some(PixVal::MsCount),
            "COVMASK" => return Some(PixVal::CovMask),
            "CENTROID_OFFSET" | "COVMASK_IDX" => return Some(PixVal::CentroidOffset),
            "MY_INDEX" => return Some(PixVal::MyIndex),
            "INNER_COVERAGE" => return Some(PixVal::InnerCoverage),
            _ => {}
        }
    }
    None
}
