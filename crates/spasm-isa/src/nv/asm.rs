//! Text assembler for NVIDIA Turing (`sm_75`) SASS with automatic dependency-barrier
//! and stall-count scheduling (plus optional manual `[d=N, wr=B, rd=B, wt=M]` overrides).

use crate::asm::{parse_i64, parse_u32_lit, AsmError};
use crate::nv::sm75::{
    encode_bar_sync, encode_exit, encode_fadd, encode_ffma, encode_fmul, encode_fsetp,
    encode_iadd3, encode_idp4a, encode_imad, encode_isetp, encode_ldc, encode_ldg, encode_lds,
    encode_lop3, encode_mov, encode_mufu, encode_nop, encode_s2r, encode_shf, encode_stg,
    encode_sts, parse_special_reg, AluSrc, FloatCmp, Guard, Inst, IntCmp, MemScope, MemType,
    MufuOp, PredCombine, Sched,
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
    let neg = if let Some(r) = t.strip_prefix('-') {
        // Distinguish negative number literal `-1` from `-R2` / `-|R2|` / `-c[0][0]`
        let r_trim = r.trim();
        if r_trim.starts_with('R')
            || r_trim.starts_with('r')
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
        });
    }
    if t.eq_ignore_ascii_case("RZ")
        || ((t.starts_with('R') || t.starts_with('r'))
            && t[1..].chars().all(|c| c.is_ascii_digit())
            && t.len() > 1)
    {
        let reg = parse_gpr(t)?;
        return Ok(AluSrc::Reg { reg, neg, abs });
    }
    let imm = parse_u32_lit(t)?;
    Ok(AluSrc::Imm32(imm))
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

/// Lightweight dependency tracker for automatic Turing `sm_75` barrier/stall scheduling.
struct AutoSched {
    /// For each GPR 0..255: optional pending variable-latency write barrier `0..6`.
    gpr_bar: [Option<u8>; 256],
    /// Next rotating scoreboard barrier index (`0..6`).
    next_bar: u8,
    /// Last instruction's fixed-latency destination GPRs `(base, count)` and latency.
    prev_writes: Vec<(u8, u8, u8)>, // (base_reg, count, cycles_needed)
    /// Pending predicate write needing stall before predicated exec.
    pred_pending: [u8; 8],
}

impl AutoSched {
    fn new() -> Self {
        Self {
            gpr_bar: [None; 256],
            next_bar: 0,
            prev_writes: Vec::new(),
            pred_pending: [0; 8],
        }
    }

    fn clear_on_label(&mut self) {
        // Conservative: flush fixed-latency tracker on control-flow join; barriers remain explicit.
        self.prev_writes.clear();
        self.pred_pending = [0; 8];
    }

    fn alloc_bar(&mut self) -> u8 {
        let b = self.next_bar;
        self.next_bar = (self.next_bar + 1) % 6;
        b
    }

    fn collect_wait_mask(&mut self, read_regs: &[(u8, u8)]) -> u8 {
        let mut mask = 0u8;
        for &(base, cnt) in read_regs {
            if base == 255 {
                continue;
            }
            for r in base..base.saturating_add(cnt) {
                if let Some(b) = self.gpr_bar[r as usize] {
                    mask |= 1u8 << b;
                }
            }
        }
        // Any barrier we wait on is now retired for all registers sharing that barrier.
        if mask != 0 {
            for slot in &mut self.gpr_bar {
                if let Some(b) = *slot {
                    if (mask & (1u8 << b)) != 0 {
                        *slot = None;
                    }
                }
            }
        }
        mask
    }

    fn needed_stall_for_prev(&self, guard: Guard, read_regs: &[(u8, u8)]) -> u8 {
        let mut stall = 0u8;
        if guard.pred < 7 {
            stall = stall.max(self.pred_pending[guard.pred as usize]);
        }
        for &(rbase, rcnt) in read_regs {
            if rbase == 255 {
                continue;
            }
            let r_end = rbase.saturating_add(rcnt);
            for &(wbase, wcnt, cyc) in &self.prev_writes {
                let w_end = wbase.saturating_add(wcnt);
                if rbase < w_end && wbase < r_end {
                    stall = stall.max(cyc);
                }
            }
        }
        stall
    }

    fn advance_cycles(&mut self, cyc: u8) {
        self.prev_writes.retain_mut(|(_, _, rem)| {
            *rem = rem.saturating_sub(cyc);
            *rem > 0
        });
        for p in &mut self.pred_pending {
            *p = p.saturating_sub(cyc);
        }
    }

    fn record_fixed_write(&mut self, base: u8, cnt: u8, latency: u8) {
        if base == 255 {
            return;
        }
        for r in base..base.saturating_add(cnt) {
            self.gpr_bar[r as usize] = None;
        }
        self.prev_writes.push((base, cnt, latency));
    }

    fn record_var_write(&mut self, base: u8, cnt: u8) -> u8 {
        let b = self.alloc_bar();
        if base != 255 {
            for r in base..base.saturating_add(cnt) {
                self.gpr_bar[r as usize] = Some(b);
            }
        }
        b
    }

    fn record_pred_write(&mut self, pred: u8, latency: u8) {
        if pred < 7 {
            self.pred_pending[pred as usize] = latency;
        }
    }
}

enum Emitted {
    Raw(Inst),
    Branch {
        guard: Guard,
        sched: Sched,
        label_id: u32,
    },
}

fn collect_alu_reads(srcs: &[AluSrc], out: &mut Vec<(u8, u8)>) {
    for s in srcs {
        if let AluSrc::Reg { reg, .. } = *s {
            if reg != 255 {
                out.push((reg, 1));
            }
        }
    }
}

/// Assemble Turing `sm_75` SASS source text into `spasm` bytecode.
pub fn assemble_sm75(src: &str, arch: Arch) -> Result<Vec<u8>, AsmError> {
    let mut b = Builder::new(arch);
    let mut labels: HashMap<String, u32> = HashMap::new();
    let mut emitted: Vec<(usize, Emitted)> = Vec::new();
    let mut sched_state = AutoSched::new();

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

    let mut label_positions: Vec<(usize, u32)> = Vec::new();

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
            // Wait any prior fixed-latency before join
            if let Some((_, Emitted::Raw(prev))) = emitted.last_mut() {
                let mut sc = prev.sched();
                if sc.delay < 5 {
                    sc.delay = 5;
                    prev.set_sched(sc);
                }
            }
            sched_state.clear_on_label();
            label_positions.push((emitted.len(), id));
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
        let mut reads: Vec<(u8, u8)> = Vec::new();
        let mut fixed_write: Option<(u8, u8, u8)> = None;
        let mut var_write: Option<(u8, u8)> = None;
        let mut pred_write: Option<(u8, u8)> = None;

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
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_exit(guard, sc))
            }
            "BAR" => {
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_bar_sync(guard, sc))
            }
            "BRA" => {
                if ops.len() != 1 {
                    return Err(AsmError::new(lineno, "BRA expects 1 label operand"));
                }
                let lbl = *labels.get(ops[0]).ok_or_else(|| {
                    AsmError::new(lineno, format!("unknown branch target '{}'", ops[0]))
                })?;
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
                var_write = Some((dst, 1));
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 1,
                    ..Sched::default()
                });
                Emitted::Raw(encode_s2r(guard, dst, sr, sc))
            }
            "MOV" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "MOV expects Rd, src"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[src], &mut reads);
                fixed_write = Some((dst, 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_mov(guard, dst, src, sc).map_err(|e| AsmError::new(lineno, e))?)
            }
            "LDC" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "LDC expects Rd, c[bank][off]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (bank, off) = parse_cbuf(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                var_write = Some((dst, mt.regs()));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_ldc(guard, dst, mt, bank, off, 255, sc))
            }
            "IADD3" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "IADD3 expects Rd, Ra, Rb, Rc"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let s0 = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let s1 = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let s2 = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[s0, s1, s2], &mut reads);
                fixed_write = Some((dst, 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_iadd3(guard, dst, s0, s1, s2, sc)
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
                if let AluSrc::Reg { reg, .. } = s2 {
                    if reg != 255 {
                        reads.push((reg, if wide { 2 } else { 1 }));
                    }
                }
                fixed_write = Some((dst, if wide { 2 } else { 1 }, 6));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_imad(guard, dst, s0, s1, s2, wide, signed, sc)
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
                fixed_write = Some((dst, 1, 5));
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
                fixed_write = Some((dst, 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_lop3(guard, dst, s0, s1, s2, lut, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "SHF" => {
                if ops.len() != 4 {
                    return Err(AsmError::new(lineno, "SHF expects Rd, low, shift, high"));
                }
                let right = parts.contains(&"R");
                let signed = parts.contains(&"S32") || parts.contains(&"I32");
                let wrap = parts.contains(&"W");
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let low = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let sh = parse_alu_src(ops[2]).map_err(|e| AsmError::new(lineno, e))?;
                let high = parse_alu_src(ops[3]).map_err(|e| AsmError::new(lineno, e))?;
                collect_alu_reads(&[low, sh, high], &mut reads);
                fixed_write = Some((dst, 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_shf(guard, dst, low, sh, high, right, signed, wrap, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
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
                pred_write = Some((pd, 13));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_isetp(guard, pd, cmp, signed, combine, s0, s1, sc)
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
                pred_write = Some((pd, 13));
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
                fixed_write = Some((dst, 1, 5));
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
                fixed_write = Some((dst, 1, 5));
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
                fixed_write = Some((dst, 1, 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_ffma(guard, dst, s0, s1, s2, sc)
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
                var_write = Some((dst, 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_mufu(guard, op, dst, src, sc).map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "LDG" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "LDG expects Rd, [Raddr.64 + off]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (addr, off) = parse_mem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let scope = parse_mem_scope(&parts[1..]);
                reads.push((addr, 2));
                var_write = Some((dst, mt.regs()));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_ldg(guard, dst, addr, off, mt, scope, sc))
            }
            "STG" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "STG expects [Raddr.64 + off], Rs"));
                }
                let (addr, off) = parse_mem_operand(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let data = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let scope = parse_mem_scope(&parts[1..]);
                reads.push((addr, 2));
                reads.push((data, mt.regs()));
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_stg(guard, addr, off, data, mt, scope, sc))
            }
            "LDS" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "LDS expects Rd, [Raddr + off]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (addr, off) = parse_mem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                reads.push((addr, 1));
                var_write = Some((dst, mt.regs()));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_lds(guard, dst, addr, off, mt, sc))
            }
            "STS" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "STS expects [Raddr + off], Rs"));
                }
                let (addr, off) = parse_mem_operand(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let data = parse_gpr(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                reads.push((addr, 1));
                reads.push((data, mt.regs()));
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_sts(guard, addr, off, data, mt, sc))
            }
            _ => {
                return Err(AsmError::new(
                    lineno,
                    format!("unsupported SM75 SASS mnemonic '{mnemonic_raw}'"),
                ));
            }
        };

        // Apply automatic barrier/stall scheduling unless the user supplied an explicit `[...]`.
        let mut item = emit_item;
        if manual_sched.is_none() {
            // 1. If the current instruction depends on a recent fixed-latency write,
            //    increase the PREVIOUS instruction's stall count so the value is ready.
            let needed = sched_state.needed_stall_for_prev(guard, &reads);
            if needed > 0 {
                if let Some((_, prev_em)) = emitted.last_mut() {
                    match prev_em {
                        Emitted::Raw(pi) => {
                            let mut psc = pi.sched();
                            if psc.delay < needed {
                                psc.delay = needed.min(15);
                                pi.set_sched(psc);
                            }
                            sched_state.advance_cycles(psc.delay);
                        }
                        Emitted::Branch { sched, .. } => {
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

            // 2. Collect wait-barrier mask for any variable-latency inputs.
            let wt_mask = sched_state.collect_wait_mask(&reads);

            // 3. Allocate write barrier if this instruction is variable-latency.
            let wr_bar = var_write.map(|(base, cnt)| sched_state.record_var_write(base, cnt));
            if let Some((base, cnt, lat)) = fixed_write {
                sched_state.record_fixed_write(base, cnt, lat);
            }
            if let Some((p, lat)) = pred_write {
                sched_state.record_pred_write(p, lat);
            }

            match &mut item {
                Emitted::Raw(inst) => {
                    let mut sc = inst.sched();
                    sc.wt_mask |= wt_mask;
                    if let Some(b_id) = wr_bar {
                        sc.wr_bar = Some(b_id);
                    }
                    inst.set_sched(sc);
                }
                Emitted::Branch { sched, .. } => {
                    sched.wt_mask |= wt_mask;
                }
            }
        }

        emitted.push((lineno, item));
    }

    // Emit instructions and bind labels in order.
    let mut lp_idx = 0usize;
    for (idx, (_, item)) in emitted.into_iter().enumerate() {
        while lp_idx < label_positions.len() && label_positions[lp_idx].0 == idx {
            b.bind_label(label_positions[lp_idx].1)
                .map_err(|e| AsmError::new(0, e.to_string()))?;
            lp_idx += 1;
        }
        match item {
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
        }
    }
    while lp_idx < label_positions.len() {
        b.bind_label(label_positions[lp_idx].1)
            .map_err(|e| AsmError::new(0, e.to_string()))?;
        lp_idx += 1;
    }

    Ok(b.finalize())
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
