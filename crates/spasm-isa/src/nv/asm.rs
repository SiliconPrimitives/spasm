//! Text assembler for NVIDIA Turing (`sm_75`) SASS with automatic dependency-barrier
//! and stall-count scheduling (plus optional manual `[d=N, wr=B, rd=B, wt=M]` overrides).

use crate::asm::{parse_i64, parse_u32_lit, AsmError};
use crate::nv::sm75::{
    encode_atomg, encode_atomg_cas, encode_atoms, encode_atoms_cas, encode_bar_sync, encode_bmsk,
    encode_brev, encode_cs2r, encode_exit, encode_f2f, encode_f2i, encode_fadd, encode_ffma,
    encode_flo, encode_fmnmx, encode_fmul, encode_frnd, encode_fsetp, encode_hadd2, encode_hfma2,
    encode_hmul2, encode_hset2, encode_hsetp2, encode_i2f, encode_iabs, encode_iadd3_full,
    encode_idp4a, encode_imad, encode_imnmx, encode_isetp, encode_ldc, encode_ldg, encode_ldl,
    encode_lds, encode_lea_full, encode_lop3, encode_match, encode_membar, encode_mov,
    encode_mufu, encode_nop, encode_plop3, encode_popc, encode_prmt, encode_r2ur, encode_red,
    encode_s2r, encode_s2ur, encode_sel, encode_sgxt, encode_shf, encode_shfl, encode_stg,
    encode_stl, encode_sts, encode_ubmsk, encode_ubrev, encode_uflo, encode_uiadd3_full,
    encode_uimad, encode_uisetp, encode_uldc, encode_uldcg, encode_ulea_full, encode_ulop3,
    encode_umov, encode_upopc, encode_uprmt, encode_usel, encode_usgxt, encode_ushf, encode_uvote,
    encode_vote, encode_warpsync, parse_special_reg, AluSrc, AtomOp, AtomType, FloatCmp, Guard,
    Inst, IntCmp, MemScope, MemType, MufuOp, PredCombine, RndMode, Sched, ShflOp, Swizzle, VoteOp,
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

/// Lightweight dependency tracker for automatic Turing `sm_75` barrier/stall scheduling.
/// Tracks both vector GPRs (`0..254`, `255=RZ`) and uniform GPRs (`256..318`, `319=URZ`),
/// plus vector predicates (`0..6`, `7=PT`) and uniform predicates (`8..14`, `15=UPT`).
struct AutoSched {
    /// Bitmask of pending variable-latency write barriers (`0..6`) per GPR/UGPR slot.
    reg_wr_bar: [u8; 320],
    /// Bitmask of pending decoupled read barriers (`0..6`) per GPR/UGPR slot for WAR tracking.
    reg_rd_bar: [u8; 320],
    /// Next rotating scoreboard barrier index (`0..6`).
    next_bar: u8,
    /// Last instructions' fixed-latency destination slots `(base_slot, count, cycles_needed)`.
    prev_writes: Vec<(u16, u8, u8)>,
    /// Pending predicate (`0..7`) and uniform predicate (`8..15`) writes needing stalls.
    pred_pending: [u8; 16],
}

impl AutoSched {
    fn new() -> Self {
        Self {
            reg_wr_bar: [0; 320],
            reg_rd_bar: [0; 320],
            next_bar: 0,
            prev_writes: Vec::new(),
            pred_pending: [0; 16],
        }
    }

    fn all_pending_bar_mask(&self) -> u8 {
        let mut mask = 0u8;
        for &slot in self.reg_wr_bar.iter().chain(self.reg_rd_bar.iter()) {
            mask |= slot;
        }
        mask
    }

    fn max_pending_fixed_stall(&self) -> u8 {
        let mut s = 0u8;
        for &(_, _, cyc) in &self.prev_writes {
            s = s.max(cyc);
        }
        for &p in &self.pred_pending {
            s = s.max(p);
        }
        s
    }

    fn retire_bars(&mut self, mask: u8) {
        if mask == 0 {
            return;
        }
        let keep = !mask;
        for slot in self.reg_wr_bar.iter_mut().chain(self.reg_rd_bar.iter_mut()) {
            *slot &= keep;
        }
    }

    fn clear_all(&mut self) {
        self.reg_wr_bar = [0; 320];
        self.reg_rd_bar = [0; 320];
        self.prev_writes.clear();
        self.pred_pending = [0; 16];
    }

    fn alloc_bar(&mut self) -> (u8, u8) {
        let b = self.next_bar;
        self.next_bar = (self.next_bar + 1) % 6;
        let bit = 1u8 << b;
        if (self.all_pending_bar_mask() & bit) != 0 {
            self.retire_bars(bit);
            (b, bit)
        } else {
            (b, 0)
        }
    }

    fn collect_wait_mask(&mut self, read_regs: &[(u16, u8)], write_regs: &[(u16, u8)]) -> u8 {
        let mut mask = 0u8;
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
        is_decoupled: bool,
    ) -> u8 {
        let mut stall = 0u8;
        if guard.pred < 7 {
            stall = stall.max(self.pred_pending[guard.pred as usize]);
        }
        for &p in pred_reads {
            if p < 7 || (p >= UPRED_SLOT_BASE && p < UPRED_SLOT_BASE + 7) {
                stall = stall.max(self.pred_pending[p as usize]);
            }
        }
        // On Turing SM 7.5, Coupled -> Decoupled RAW and WAW both require 6 cycles
        // (whereas Coupled -> Coupled RAW requires 4..5 cycles).
        let extra = if is_decoupled { 1u8 } else { 0u8 };
        for &(rbase, rcnt) in read_regs {
            if is_zero_slot(rbase) {
                continue;
            }
            let r_end = rbase.saturating_add(rcnt as u16);
            for &(wbase, wcnt, cyc) in &self.prev_writes {
                let w_end = wbase.saturating_add(wcnt as u16);
                if rbase < w_end && wbase < r_end {
                    stall = stall.max(cyc.saturating_add(extra));
                }
            }
        }
        if is_decoupled {
            for &(dbase, dcnt) in write_regs {
                if is_zero_slot(dbase) {
                    continue;
                }
                let d_end = dbase.saturating_add(dcnt as u16);
                for &(wbase, wcnt, cyc) in &self.prev_writes {
                    let w_end = wbase.saturating_add(wcnt as u16);
                    if dbase < w_end && wbase < d_end {
                        stall = stall.max(cyc.saturating_add(1));
                    }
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

    fn record_fixed_write(&mut self, base: u16, cnt: u8, latency: u8) {
        if is_zero_slot(base) {
            return;
        }
        let limit = if base < UREG_SLOT_BASE { 255 } else { UREG_SLOT_BASE + 63 };
        for r in base..base.saturating_add(cnt as u16).min(limit) {
            self.reg_wr_bar[r as usize] = 0;
        }
        self.prev_writes.push((base, cnt, latency));
    }

    fn record_var_write(&mut self, base: u16, cnt: u8) -> (u8, u8) {
        let (b, reuse_wt) = self.alloc_bar();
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
        let (b, reuse_wt) = self.alloc_bar();
        self.record_reads_on_bar(read_regs, b);
        (Some(b), reuse_wt)
    }

    fn record_pred_write(&mut self, pred: u8, latency: u8) {
        if pred < 7 || (pred >= UPRED_SLOT_BASE && pred < UPRED_SLOT_BASE + 7) {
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
            // Drain all pending barriers and fixed-latency writes before any CFG join label so
            // no async scoreboard barrier or pipeline hazard ever crosses a basic block edge.
            let pending_mask = sched_state.all_pending_bar_mask();
            let raw_stall = sched_state.max_pending_fixed_stall();
            let pending_stall = if raw_stall > 0 { raw_stall.saturating_add(1) } else { 0 };
            if pending_stall > 0 {
                if let Some((_, prev_em)) = emitted.last_mut() {
                    match prev_em {
                        Emitted::Raw(prev) => {
                            let mut sc = prev.sched();
                            if sc.delay < pending_stall {
                                sc.delay = pending_stall.min(15);
                                prev.set_sched(sc);
                            }
                        }
                        Emitted::Branch { sched, .. } => {
                            if sched.delay < pending_stall {
                                sched.delay = pending_stall.min(15);
                            }
                        }
                    }
                }
            }
            if pending_mask != 0 {
                emitted.push((
                    lineno,
                    Emitted::Raw(encode_nop(
                        Guard::default(),
                        Sched {
                            delay: 1,
                            wt_mask: pending_mask,
                            ..Sched::default()
                        },
                    )),
                ));
            }
            sched_state.clear_all();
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
        let mut reads: Vec<(u16, u8)> = Vec::new();
        let mut pred_reads: Vec<u8> = Vec::new();
        let mut fixed_write: Option<(u16, u8, u8)> = None;
        let mut var_write: Option<(u16, u8)> = None;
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
                Emitted::Raw(encode_bar_sync(guard, sc))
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
                    return Err(AsmError::new(lineno, "LDC expects Rd, c[bank][off]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (bank, off) = parse_cbuf(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                var_write = Some((gpr_slot(dst), mt.regs()));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_ldc(guard, dst, mt, bank, off, 255, sc))
            }
            "ULDC" => {
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "ULDC expects URd, c[bank][off]"));
                }
                let udst = parse_ugpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (bank, off) = parse_cbuf(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                // On Turing SM 7.5, ULDC is hardware-stalled on cache miss and fixed-latency
                // (2 cyc to UDP/Vector/UMOV, 5 cyc to ULDCG) — it does NOT use scoreboard barriers.
                fixed_write = Some((ugpr_slot(udst), mt.regs(), 5));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(encode_uldc(guard, udst, mt, bank, off, sc))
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
                // F2I.<U32|S32>.<F32|F16>[.<RN|RM|RP|RZ>] Rd, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "F2I expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let dst_signed = parts.contains(&"S32") || parts.contains(&"I32")
                    || parts.contains(&"S16") || parts.contains(&"S8");
                let dst_bytes = if parts.contains(&"U8") || parts.contains(&"S8") {
                    1
                } else if parts.contains(&"U16") || parts.contains(&"S16") {
                    2
                } else {
                    4
                };
                let src_bytes = if parts.contains(&"F16") { 2 } else { 4 };
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rz);
                collect_alu_reads(&[src], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_f2i(guard, dst, src, dst_signed, dst_bytes, src_bytes, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "I2F" => {
                // I2F.<F32|F16>.<U32|S32>[.<RN|RM|RP|RZ>] Rd, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "I2F expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let src_signed = parts.contains(&"S32") || parts.contains(&"I32")
                    || parts.contains(&"S16") || parts.contains(&"S8");
                let dst_bytes = if parts.contains(&"F16") { 2 } else { 4 };
                let src_bytes = if parts.contains(&"U8") || parts.contains(&"S8") {
                    1
                } else if parts.contains(&"U16") || parts.contains(&"S16") {
                    2
                } else {
                    4
                };
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                collect_alu_reads(&[src], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_i2f(guard, dst, src, src_signed, dst_bytes, src_bytes, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "F2F" => {
                // F2F.<F32|F16>.<F32|F16>[.<RN|RM|RP|RZ>] Rd, Rs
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
                    }
                }
                let dst_bytes = ftypes.first().copied().unwrap_or(4);
                let src_bytes = ftypes.get(1).copied().unwrap_or(dst_bytes);
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                collect_alu_reads(&[src], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
                let sc = manual_sched.unwrap_or(Sched::default());
                Emitted::Raw(
                    encode_f2f(guard, dst, src, dst_bytes, src_bytes, rnd, sc)
                        .map_err(|e| AsmError::new(lineno, e))?,
                )
            }
            "FRND" => {
                // FRND.<F32>.<RN|RM|RP|RZ> Rd, Rs
                if ops.len() != 2 {
                    return Err(AsmError::new(lineno, "FRND expects Rd, Rs"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let src = parse_alu_src(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let bytes = if parts.contains(&"F16") { 2 } else { 4 };
                let rnd = parse_rnd_mode(&parts[1..], RndMode::Rn);
                collect_alu_reads(&[src], &mut reads);
                var_write = Some((gpr_slot(dst), 1));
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
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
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
                    return Err(AsmError::new(lineno, "LDG expects Rd, [Raddr.64 + off]"));
                }
                let dst = parse_gpr(ops[0]).map_err(|e| AsmError::new(lineno, e))?;
                let (addr, off) = parse_mem_operand(ops[1]).map_err(|e| AsmError::new(lineno, e))?;
                let mt = parse_mem_type(&parts[1..]);
                let scope = parse_mem_scope(&parts[1..]);
                reads.push((gpr_slot(addr), 2));
                var_write = Some((gpr_slot(dst), mt.regs()));
                decoupled_read = true;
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
                reads.push((gpr_slot(addr), 2));
                reads.push((gpr_slot(data), mt.regs()));
                decoupled_read = true;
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
                reads.push((gpr_slot(addr), 1));
                var_write = Some((gpr_slot(dst), mt.regs()));
                decoupled_read = true;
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
                reads.push((gpr_slot(addr), 1));
                reads.push((gpr_slot(data), mt.regs()));
                decoupled_read = true;
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_sts(guard, addr, off, data, mt, sc))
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
                let sc = manual_sched.unwrap_or(Sched {
                    delay: 5,
                    ..Sched::default()
                });
                Emitted::Raw(encode_stl(guard, addr, off, data, mt, sc))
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
            let mut writes: Vec<(u16, u8)> = Vec::new();
            if let Some((base, cnt, _)) = fixed_write {
                writes.push((base, cnt));
            }
            if let Some((base, cnt)) = var_write {
                writes.push((base, cnt));
            }
            let is_decoupled = var_write.is_some() || decoupled_read;

            // 1. If the current instruction depends on a recent fixed-latency or predicate write
            //    (or drains at a CFG boundary), increase the PREVIOUS instruction's stall count.
            let mut needed = sched_state.needed_stall_for_prev(
                guard,
                &reads,
                &writes,
                &pred_reads,
                is_decoupled,
            );
            // On SM 7.5, UDP -> ULDCG RAW latency is 12 cycles (vs 6..9 for other readers).
            if base_op == "ULDCG" && needed > 0 {
                needed = needed.saturating_add(6).min(15);
            }
            if drain_all {
                needed = needed.max(sched_state.max_pending_fixed_stall().saturating_add(1));
            }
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

            // 2. Collect wait-barrier mask for RAW/WAW/WAR (or all pending bars on CFG/BAR/EXIT).
            let wt_mask = if drain_all {
                let m = sched_state.all_pending_bar_mask();
                sched_state.retire_bars(m);
                m
            } else {
                sched_state.collect_wait_mask(&reads, &writes)
            };

            // 3. Allocate write/read barrier if this instruction is variable-latency/decoupled.
            //    Record fixed_write BEFORE var_write so ops with both (S2UR/R2UR) retain wr_bar.
            if let Some((base, cnt, lat)) = fixed_write {
                sched_state.record_fixed_write(base, cnt, lat);
            }
            let mut extra_wt = 0u8;
            let wr_bar = var_write.map(|(base, cnt)| {
                let (b, rwt) = sched_state.record_var_write(base, cnt);
                extra_wt |= rwt;
                b
            });
            let rd_bar = if decoupled_read {
                let (b, rwt) = sched_state.record_decoupled_reads(&reads);
                extra_wt |= rwt;
                b
            } else {
                // Non-LSU variable-latency ops (MUFU, SHFL, F2F/F2I/I2F/FRND, POPC) also read
                // operands asynchronously; track WAR on their write barrier (which always completes
                // after source reads) without allocating a separate rd_bar.
                if let Some(wb) = wr_bar {
                    sched_state.record_reads_on_bar(&reads, wb);
                }
                None
            };
            let wt_mask = wt_mask | extra_wt;
            for (p, lat) in pred_writes {
                sched_state.record_pred_write(p, lat);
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
