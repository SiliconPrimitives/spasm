//! Intel-syntax x86-64 text assembler (scalar + AVX2 + FMA + F16C + AVX-512F/VNNI/BF16).

use super::encode::{
    emit_gpr_rm, emit_rex, emit_simd, emit_vex, needs_rex_8bit, Rm, X86Inst,
};
use super::{BranchKind, EvexDec, Gpr, GprSize, KReg, MemOp, Operand, VecReg, VecWidth};
use crate::asm::parse_i64;
use crate::Builder;
use std::collections::HashMap;

/// Parse a GPR token (`rax`..`r15`, `eax`..`r15d`, `ax`..`r15w`, `al`..`r15b`).
pub fn parse_gpr(tok: &str) -> Option<(Gpr, GprSize)> {
    let s = tok.trim().to_ascii_lowercase();
    match s.as_str() {
        "rax" => Some((Gpr::Rax, GprSize::B64)),
        "rcx" => Some((Gpr::Rcx, GprSize::B64)),
        "rdx" => Some((Gpr::Rdx, GprSize::B64)),
        "rbx" => Some((Gpr::Rbx, GprSize::B64)),
        "rsp" => Some((Gpr::Rsp, GprSize::B64)),
        "rbp" => Some((Gpr::Rbp, GprSize::B64)),
        "rsi" => Some((Gpr::Rsi, GprSize::B64)),
        "rdi" => Some((Gpr::Rdi, GprSize::B64)),
        "r8" => Some((Gpr::R8, GprSize::B64)),
        "r9" => Some((Gpr::R9, GprSize::B64)),
        "r10" => Some((Gpr::R10, GprSize::B64)),
        "r11" => Some((Gpr::R11, GprSize::B64)),
        "r12" => Some((Gpr::R12, GprSize::B64)),
        "r13" => Some((Gpr::R13, GprSize::B64)),
        "r14" => Some((Gpr::R14, GprSize::B64)),
        "r15" => Some((Gpr::R15, GprSize::B64)),

        "eax" => Some((Gpr::Rax, GprSize::B32)),
        "ecx" => Some((Gpr::Rcx, GprSize::B32)),
        "edx" => Some((Gpr::Rdx, GprSize::B32)),
        "ebx" => Some((Gpr::Rbx, GprSize::B32)),
        "esp" => Some((Gpr::Rsp, GprSize::B32)),
        "ebp" => Some((Gpr::Rbp, GprSize::B32)),
        "esi" => Some((Gpr::Rsi, GprSize::B32)),
        "edi" => Some((Gpr::Rdi, GprSize::B32)),
        "r8d" => Some((Gpr::R8, GprSize::B32)),
        "r9d" => Some((Gpr::R9, GprSize::B32)),
        "r10d" => Some((Gpr::R10, GprSize::B32)),
        "r11d" => Some((Gpr::R11, GprSize::B32)),
        "r12d" => Some((Gpr::R12, GprSize::B32)),
        "r13d" => Some((Gpr::R13, GprSize::B32)),
        "r14d" => Some((Gpr::R14, GprSize::B32)),
        "r15d" => Some((Gpr::R15, GprSize::B32)),

        "ax" => Some((Gpr::Rax, GprSize::B16)),
        "cx" => Some((Gpr::Rcx, GprSize::B16)),
        "dx" => Some((Gpr::Rdx, GprSize::B16)),
        "bx" => Some((Gpr::Rbx, GprSize::B16)),
        "sp" => Some((Gpr::Rsp, GprSize::B16)),
        "bp" => Some((Gpr::Rbp, GprSize::B16)),
        "si" => Some((Gpr::Rsi, GprSize::B16)),
        "di" => Some((Gpr::Rdi, GprSize::B16)),
        "r8w" => Some((Gpr::R8, GprSize::B16)),
        "r9w" => Some((Gpr::R9, GprSize::B16)),
        "r10w" => Some((Gpr::R10, GprSize::B16)),
        "r11w" => Some((Gpr::R11, GprSize::B16)),
        "r12w" => Some((Gpr::R12, GprSize::B16)),
        "r13w" => Some((Gpr::R13, GprSize::B16)),
        "r14w" => Some((Gpr::R14, GprSize::B16)),
        "r15w" => Some((Gpr::R15, GprSize::B16)),

        "al" => Some((Gpr::Rax, GprSize::B8)),
        "cl" => Some((Gpr::Rcx, GprSize::B8)),
        "dl" => Some((Gpr::Rdx, GprSize::B8)),
        "bl" => Some((Gpr::Rbx, GprSize::B8)),
        "spl" => Some((Gpr::Rsp, GprSize::B8)),
        "bpl" => Some((Gpr::Rbp, GprSize::B8)),
        "sil" => Some((Gpr::Rsi, GprSize::B8)),
        "dil" => Some((Gpr::Rdi, GprSize::B8)),
        "r8b" => Some((Gpr::R8, GprSize::B8)),
        "r9b" => Some((Gpr::R9, GprSize::B8)),
        "r10b" => Some((Gpr::R10, GprSize::B8)),
        "r11b" => Some((Gpr::R11, GprSize::B8)),
        "r12b" => Some((Gpr::R12, GprSize::B8)),
        "r13b" => Some((Gpr::R13, GprSize::B8)),
        "r14b" => Some((Gpr::R14, GprSize::B8)),
        "r15b" => Some((Gpr::R15, GprSize::B8)),
        _ => None,
    }
}

/// Parse a SIMD register (`xmm0..31`, `ymm0..31`, `zmm0..31`).
pub fn parse_vec_reg(tok: &str) -> Option<VecReg> {
    let s = tok.trim().to_ascii_lowercase();
    let (width, rest) = if let Some(r) = s.strip_prefix("xmm") {
        (VecWidth::Xmm, r)
    } else if let Some(r) = s.strip_prefix("ymm") {
        (VecWidth::Ymm, r)
    } else if let Some(r) = s.strip_prefix("zmm") {
        (VecWidth::Zmm, r)
    } else {
        return None;
    };
    let idx: u8 = rest.parse().ok()?;
    if idx < 32 {
        Some(VecReg { idx, width })
    } else {
        None
    }
}

/// Parse an AVX-512 opmask register (`k0..k7`).
pub fn parse_kreg(tok: &str) -> Option<KReg> {
    let s = tok.trim().to_ascii_lowercase();
    let rest = s.strip_prefix('k')?;
    let idx: u8 = rest.parse().ok()?;
    if idx < 8 {
        Some(KReg(idx))
    } else {
        None
    }
}

/// Strip trailing EVEX decorators (`{k1}`, `{z}`, `{1to16}`, `{1to8}`, `{1to4}`, `{1to2}`).
fn strip_decorators(raw: &str) -> Result<(&str, EvexDec), String> {
    let mut s = raw.trim();
    let mut dec = EvexDec::default();
    while let Some(end) = s.strip_suffix('}') {
        let Some(open) = end.rfind('{') else {
            return Err(format!("unmatched '}}' in operand '{raw}'"));
        };
        let tag = end[open + 1..].trim().to_ascii_lowercase();
        match tag.as_str() {
            "z" => dec.zeroing = true,
            "1to2" | "1to4" | "1to8" | "1to16" => dec.broadcast = true,
            t if t.starts_with('k') && t.len() == 2 => {
                let k = t.as_bytes()[1].wrapping_sub(b'0');
                if k >= 8 {
                    return Err(format!("invalid opmask decorator '{{{tag}}}'"));
                }
                dec.k_mask = k;
            }
            _ => return Err(format!("unsupported EVEX decorator '{{{tag}}}'")),
        }
        s = end[..open].trim();
    }
    Ok((s, dec))
}

/// Parse a memory operand `[base + index*scale + disp]` with optional size prefix (`dword ptr`, etc.).
fn parse_mem(raw: &str) -> Result<Option<MemOp>, String> {
    let mut s = raw.trim();
    let lower = s.to_ascii_lowercase();
    let mut size_hint: Option<u8> = None;
    for (pref, bytes) in [
        ("zmmword ptr", 64u8),
        ("ymmword ptr", 32u8),
        ("xmmword ptr", 16u8),
        ("qword ptr", 8u8),
        ("dword ptr", 4u8),
        ("word ptr", 2u8),
        ("byte ptr", 1u8),
    ] {
        if lower.starts_with(pref) {
            s = s[pref.len()..].trim();
            size_hint = Some(bytes);
            break;
        }
    }
    let Some(inner) = s.strip_prefix('[').and_then(|t| t.strip_suffix(']')) else {
        if size_hint.is_some() {
            return Err(format!("expected '[...]' after size prefix in '{raw}'"));
        }
        return Ok(None);
    };

    // Tokenize '+' and '-' terms inside `[...]`.
    let mut terms: Vec<(i64, String)> = Vec::new();
    let mut sign: i64 = 1;
    let mut cur = String::new();
    for ch in inner.chars() {
        match ch {
            '+' => {
                let t = cur.trim();
                if !t.is_empty() {
                    terms.push((sign, t.to_owned()));
                }
                cur.clear();
                sign = 1;
            }
            '-' => {
                let t = cur.trim();
                if !t.is_empty() {
                    terms.push((sign, t.to_owned()));
                }
                cur.clear();
                sign = -1;
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        terms.push((sign, t.to_owned()));
    }

    let mut base: Option<Gpr> = None;
    let mut index: Option<(Gpr, u8)> = None;
    let mut disp: i64 = 0;

    for (sgn, term) in terms {
        if let Some((lhs, rhs)) = term.split_once('*') {
            if sgn < 0 {
                return Err(format!("scaled index cannot be negated in '{raw}'"));
            }
            let (reg_s, sc_s) = if parse_gpr(lhs.trim()).is_some() {
                (lhs.trim(), rhs.trim())
            } else {
                (rhs.trim(), lhs.trim())
            };
            let (g, sz) = parse_gpr(reg_s)
                .ok_or_else(|| format!("invalid index register '{reg_s}' in '{raw}'"))?;
            if sz != GprSize::B64 {
                return Err(format!("memory index must be 64-bit GPR in '{raw}'"));
            }
            let sc = parse_i64(sc_s)? as u8;
            if !matches!(sc, 1 | 2 | 4 | 8) {
                return Err(format!("invalid scale '{sc_s}' in '{raw}'"));
            }
            if index.is_some() {
                return Err(format!("multiple index registers in '{raw}'"));
            }
            index = Some((g, sc));
        } else if let Some((g, sz)) = parse_gpr(&term) {
            if sgn < 0 {
                return Err(format!("memory register cannot be negated in '{raw}'"));
            }
            if sz != GprSize::B64 {
                return Err(format!("memory base/index must be 64-bit GPR in '{raw}'"));
            }
            if base.is_none() {
                base = Some(g);
            } else if index.is_none() {
                index = Some((g, 1));
            } else {
                return Err(format!("too many registers in memory operand '{raw}'"));
            }
        } else {
            let v = parse_i64(&term)?;
            disp += sgn * v;
        }
    }

    if disp < i32::MIN as i64 || disp > i32::MAX as i64 {
        return Err(format!("memory displacement {disp} out of i32 range in '{raw}'"));
    }

    Ok(Some(MemOp {
        base,
        index,
        disp: disp as i32,
        size_hint,
    }))
}

fn parse_operand(raw: &str, labels: &HashMap<&str, u32>) -> Result<(Operand, EvexDec), String> {
    let (core, dec) = strip_decorators(raw)?;
    if let Some((g, sz)) = parse_gpr(core) {
        return Ok((Operand::Gpr(g, sz), dec));
    }
    if let Some(v) = parse_vec_reg(core) {
        return Ok((Operand::Vec(v), dec));
    }
    if let Some(k) = parse_kreg(core) {
        return Ok((Operand::K(k), dec));
    }
    if let Some(m) = parse_mem(core)? {
        return Ok((Operand::Mem(m), dec));
    }
    if let Some(&lbl) = labels.get(core) {
        return Ok((Operand::Label(lbl), dec));
    }
    let imm = parse_i64(core).map_err(|_| format!("unrecognized x86-64 operand '{raw}'"))?;
    Ok((Operand::Imm(imm), dec))
}

fn split_operands(rest: &str) -> Vec<&str> {
    let s = rest.trim();
    if s.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0;
    let mut depth = 0i32;
    for (i, ch) in s.char_indices() {
        match ch {
            '[' | '{' => depth += 1,
            ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(s[start..].trim());
    out
}

fn merge_dec(a: EvexDec, b: EvexDec) -> Result<EvexDec, String> {
    if a.k_mask != 0 && b.k_mask != 0 && a.k_mask != b.k_mask {
        return Err("conflicting opmask decorators".into());
    }
    Ok(EvexDec {
        k_mask: if a.k_mask != 0 { a.k_mask } else { b.k_mask },
        zeroing: a.zeroing || b.zeroing,
        broadcast: a.broadcast || b.broadcast,
    })
}

/// Assemble a single x86-64 instruction line into `builder`.
pub fn assemble_line_x86_64(
    builder: &mut Builder,
    labels: &HashMap<&str, u32>,
    raw: &str,
) -> Result<(), String> {
    let raw = raw.trim();
    let (mnem_raw, rest) = match raw.find(|c: char| c.is_whitespace()) {
        Some(idx) => (&raw[..idx], raw[idx..].trim()),
        None => (raw, ""),
    };
    let mnem = mnem_raw.to_ascii_lowercase();
    let op_strs = split_operands(rest);

    // 1) Branch / call to symbolic label
    if let Some(bk) = BranchKind::from_mnemonic(&mnem) {
        if op_strs.len() != 1 {
            return Err(format!("'{mnem}' expects 1 target operand"));
        }
        let (op, _) = parse_operand(op_strs[0], labels)?;
        match op {
            Operand::Label(id) => {
                builder
                    .emit_x86_64_branch(bk as u8, id)
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
            Operand::Gpr(g, GprSize::B64) if matches!(bk, BranchKind::Call | BranchKind::Jmp) => {
                let mut enc = X86Inst::new();
                let ext = if bk == BranchKind::Call { 2 } else { 4 };
                emit_rex(&mut enc, false, 0, 0, (g.code() >> 3) & 1, false)?;
                enc.push(0xFF)?;
                enc.push(0xC0 | (ext << 3) | (g.code() & 7))?;
                builder
                    .emit_x86_64_raw(enc.as_slice())
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
            _ => return Err(format!("'{mnem}' expects a label (or r64 for call/jmp)")),
        }
    }

    let mut ops = Vec::with_capacity(op_strs.len());
    let mut decs = Vec::with_capacity(op_strs.len());
    for s in &op_strs {
        let (o, d) = parse_operand(s, labels)?;
        ops.push(o);
        decs.push(d);
    }

    let mut enc = X86Inst::new();
    encode_instruction(&mnem, &ops, &decs, &mut enc)?;
    builder
        .emit_x86_64_raw(enc.as_slice())
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn encode_instruction(
    mnem: &str,
    ops: &[Operand],
    decs: &[EvexDec],
    enc: &mut X86Inst,
) -> Result<(), String> {
    // 0-operand instructions
    match mnem {
        "nop" => {
            expect_arity(mnem, ops, 0)?;
            return enc.push(0x90);
        }
        "ret" => {
            expect_arity(mnem, ops, 0)?;
            return enc.push(0xC3);
        }
        "vzeroupper" => {
            expect_arity(mnem, ops, 0)?;
            return enc.push_slice(&[0xC5, 0xF8, 0x77]);
        }
        "cdq" => {
            expect_arity(mnem, ops, 0)?;
            return enc.push(0x99);
        }
        "cqo" => {
            expect_arity(mnem, ops, 0)?;
            return enc.push_slice(&[0x48, 0x99]);
        }
        "push" => {
            expect_arity(mnem, ops, 1)?;
            let Operand::Gpr(g, GprSize::B64) = ops[0] else {
                return Err("'push' expects a 64-bit GPR".into());
            };
            emit_rex(enc, false, 0, 0, (g.code() >> 3) & 1, false)?;
            return enc.push(0x50 | (g.code() & 7));
        }
        "pop" => {
            expect_arity(mnem, ops, 1)?;
            let Operand::Gpr(g, GprSize::B64) = ops[0] else {
                return Err("'pop' expects a 64-bit GPR".into());
            };
            emit_rex(enc, false, 0, 0, (g.code() >> 3) & 1, false)?;
            return enc.push(0x58 | (g.code() & 7));
        }
        "prefetcht0" | "prefetcht1" | "prefetcht2" | "prefetchnta" => {
            expect_arity(mnem, ops, 1)?;
            let Operand::Mem(m) = ops[0] else {
                return Err(format!("'{mnem}' expects a memory operand"));
            };
            let ext = match mnem {
                "prefetchnta" => 0,
                "prefetcht0" => 1,
                "prefetcht1" => 2,
                _ => 3,
            };
            return emit_gpr_rm(enc, GprSize::B32, None, &[0x0F, 0x18], ext, Rm::Mem(m), false);
        }
        _ => {}
    }

    // Scalar data movement & addressing
    match mnem {
        "mov" => return encode_mov(ops, enc),
        "lea" => {
            expect_arity(mnem, ops, 2)?;
            let (Operand::Gpr(dst, sz), Operand::Mem(m)) = (ops[0], ops[1]) else {
                return Err("'lea' expects (gpr32/64, mem)".into());
            };
            if !matches!(sz, GprSize::B32 | GprSize::B64) {
                return Err("'lea' destination must be 32- or 64-bit GPR".into());
            }
            return emit_gpr_rm(enc, sz, None, &[0x8D], dst.code(), Rm::Mem(m), false);
        }
        "movzx" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Gpr(dst, dsz) = ops[0] else {
                return Err("'movzx' destination must be a GPR".into());
            };
            match ops[1] {
                Operand::Gpr(src, ssz) => {
                    let op2 = match ssz {
                        GprSize::B8 => 0xB6,
                        GprSize::B16 => 0xB7,
                        _ => return Err("'movzx' source must be 8- or 16-bit".into()),
                    };
                    return emit_gpr_rm(
                        enc,
                        dsz,
                        None,
                        &[0x0F, op2],
                        dst.code(),
                        Rm::Reg(src.code()),
                        needs_rex_8bit(src, ssz),
                    );
                }
                Operand::Mem(m) => {
                    let op2 = match m.size_hint {
                        Some(1) => 0xB6,
                        Some(2) => 0xB7,
                        _ => return Err("'movzx' memory operand requires 'byte ptr' or 'word ptr'".into()),
                    };
                    return emit_gpr_rm(enc, dsz, None, &[0x0F, op2], dst.code(), Rm::Mem(m), false);
                }
                _ => return Err("invalid operands for 'movzx'".into()),
            }
        }
        "movsx" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Gpr(dst, dsz) = ops[0] else {
                return Err("'movsx' destination must be a GPR".into());
            };
            match ops[1] {
                Operand::Gpr(src, ssz) => {
                    let op2 = match ssz {
                        GprSize::B8 => 0xBE,
                        GprSize::B16 => 0xBF,
                        _ => return Err("'movsx' source must be 8- or 16-bit".into()),
                    };
                    return emit_gpr_rm(
                        enc,
                        dsz,
                        None,
                        &[0x0F, op2],
                        dst.code(),
                        Rm::Reg(src.code()),
                        needs_rex_8bit(src, ssz),
                    );
                }
                Operand::Mem(m) => {
                    let op2 = match m.size_hint {
                        Some(1) => 0xBE,
                        Some(2) => 0xBF,
                        _ => return Err("'movsx' memory operand requires 'byte ptr' or 'word ptr'".into()),
                    };
                    return emit_gpr_rm(enc, dsz, None, &[0x0F, op2], dst.code(), Rm::Mem(m), false);
                }
                _ => return Err("invalid operands for 'movsx'".into()),
            }
        }
        "movsxd" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Gpr(dst, GprSize::B64) = ops[0] else {
                return Err("'movsxd' destination must be 64-bit GPR".into());
            };
            let rm = match ops[1] {
                Operand::Gpr(src, GprSize::B32) => Rm::Reg(src.code()),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err("'movsxd' source must be 32-bit GPR or mem".into()),
            };
            return emit_gpr_rm(enc, GprSize::B64, None, &[0x63], dst.code(), rm, false);
        }
        _ => {}
    }

    // Standard binary scalar ALU (add, or, and, sub, xor, cmp)
    if let Some(alu_idx) = match mnem {
        "add" => Some(0u8),
        "or" => Some(1u8),
        "and" => Some(4u8),
        "sub" => Some(5u8),
        "xor" => Some(6u8),
        "cmp" => Some(7u8),
        _ => None,
    } {
        return encode_alu_bin(mnem, alu_idx, ops, enc);
    }

    // Scalar test, imul, unary, shifts, bit ops, cmovcc
    match mnem {
        "test" => return encode_test(ops, enc),
        "imul" => return encode_imul(ops, enc),
        "neg" | "not" | "inc" | "dec" | "div" | "idiv" => {
            expect_arity(mnem, ops, 1)?;
            let Operand::Gpr(dst, sz) = ops[0] else {
                return Err(format!("'{mnem}' expects a GPR"));
            };
            let (base_op, ext) = match mnem {
                "not" => (0xF6u8, 2u8),
                "neg" => (0xF6u8, 3u8),
                "div" => (0xF6u8, 6u8),
                "idiv" => (0xF6u8, 7u8),
                "inc" => (0xFEu8, 0u8),
                _ => (0xFEu8, 1u8),
            };
            let op = if sz == GprSize::B8 { base_op } else { base_op + 1 };
            return emit_gpr_rm(
                enc,
                sz,
                None,
                &[op],
                ext,
                Rm::Reg(dst.code()),
                needs_rex_8bit(dst, sz),
            );
        }
        "shl" | "sal" | "shr" | "sar" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Gpr(dst, sz) = ops[0] else {
                return Err(format!("'{mnem}' destination must be GPR"));
            };
            let ext = match mnem {
                "shl" | "sal" => 4u8,
                "shr" => 5u8,
                _ => 7u8,
            };
            match ops[1] {
                Operand::Imm(imm) => {
                    if !(0..=63).contains(&imm) {
                        return Err(format!("shift count {imm} out of range"));
                    }
                    let op = if sz == GprSize::B8 { 0xC0 } else { 0xC1 };
                    emit_gpr_rm(enc, sz, None, &[op], ext, Rm::Reg(dst.code()), needs_rex_8bit(dst, sz))?;
                    return enc.push(imm as u8);
                }
                Operand::Gpr(Gpr::Rcx, GprSize::B8) => {
                    let op = if sz == GprSize::B8 { 0xD2 } else { 0xD3 };
                    return emit_gpr_rm(enc, sz, None, &[op], ext, Rm::Reg(dst.code()), needs_rex_8bit(dst, sz));
                }
                _ => return Err(format!("'{mnem}' shift amount must be imm8 or cl")),
            }
        }
        "popcnt" | "lzcnt" | "tzcnt" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Gpr(dst, sz) = ops[0] else {
                return Err(format!("'{mnem}' expects GPR destination"));
            };
            let rm = match ops[1] {
                Operand::Gpr(src, ssz) if ssz == sz => Rm::Reg(src.code()),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err(format!("invalid source operand for '{mnem}'")),
            };
            let op2 = match mnem {
                "popcnt" => 0xB8,
                "lzcnt" => 0xBD,
                _ => 0xBC,
            };
            return emit_gpr_rm(enc, sz, Some(0xF3), &[0x0F, op2], dst.code(), rm, false);
        }
        _ => {}
    }

    // cmovcc
    if let Some(cc_name) = mnem.strip_prefix("cmov") {
        if let Some(cc) = parse_cc(cc_name) {
            expect_arity(mnem, ops, 2)?;
            let Operand::Gpr(dst, sz) = ops[0] else {
                return Err(format!("'{mnem}' destination must be GPR"));
            };
            let rm = match ops[1] {
                Operand::Gpr(src, ssz) if ssz == sz => Rm::Reg(src.code()),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err(format!("invalid source operand for '{mnem}'")),
            };
            return emit_gpr_rm(enc, sz, None, &[0x0F, 0x40 | cc], dst.code(), rm, false);
        }
    }

    // setcc (sets r/m8 to 1 if condition met, else 0)
    if let Some(cc_name) = mnem.strip_prefix("set") {
        if let Some(cc) = parse_cc(cc_name) {
            expect_arity(mnem, ops, 1)?;
            let Operand::Gpr(dst, GprSize::B8) = ops[0] else {
                return Err(format!("'{mnem}' expects an 8-bit GPR (e.g. al)"));
            };
            return emit_gpr_rm(
                enc,
                GprSize::B8,
                None,
                &[0x0F, 0x90 | cc],
                0,
                Rm::Reg(dst.code()),
                needs_rex_8bit(dst, GprSize::B8),
            );
        }
    }

    // AVX-512 opmask instructions (`kmovw/d/q`, `kandw`, `korw`, `kxorw`, `knotw`, `kshiftlw`, `kshiftrw`)
    if mnem.starts_with('k') {
        return encode_k_inst(mnem, ops, enc);
    }

    // SIMD / Scalar FP (VEX & EVEX)
    if mnem.starts_with('v') {
        return encode_vec_inst(mnem, ops, decs, enc);
    }

    Err(format!("unknown x86-64 instruction '{mnem}'"))
}

fn expect_arity(mnem: &str, ops: &[Operand], n: usize) -> Result<(), String> {
    if ops.len() != n {
        return Err(format!("'{mnem}' expects {n} operands, got {}", ops.len()));
    }
    Ok(())
}

fn parse_cc(s: &str) -> Option<u8> {
    match s {
        "o" => Some(0x0),
        "no" => Some(0x1),
        "b" | "c" | "nae" => Some(0x2),
        "ae" | "nb" | "nc" => Some(0x3),
        "e" | "z" => Some(0x4),
        "ne" | "nz" => Some(0x5),
        "be" | "na" => Some(0x6),
        "a" | "nbe" => Some(0x7),
        "s" => Some(0x8),
        "ns" => Some(0x9),
        "l" | "nge" => Some(0xC),
        "ge" | "nl" => Some(0xD),
        "le" | "ng" => Some(0xE),
        "g" | "nle" => Some(0xF),
        _ => None,
    }
}

fn encode_mov(ops: &[Operand], enc: &mut X86Inst) -> Result<(), String> {
    expect_arity("mov", ops, 2)?;
    match (ops[0], ops[1]) {
        (Operand::Gpr(dst, sz), Operand::Gpr(src, ssz)) => {
            if sz != ssz {
                return Err("'mov' GPR sizes must match".into());
            }
            let op = if sz == GprSize::B8 { 0x88 } else { 0x89 };
            emit_gpr_rm(
                enc,
                sz,
                None,
                &[op],
                src.code(),
                Rm::Reg(dst.code()),
                needs_rex_8bit(dst, sz) || needs_rex_8bit(src, sz),
            )
        }
        (Operand::Gpr(dst, sz), Operand::Mem(m)) => {
            let op = if sz == GprSize::B8 { 0x8A } else { 0x8B };
            emit_gpr_rm(enc, sz, None, &[op], dst.code(), Rm::Mem(m), needs_rex_8bit(dst, sz))
        }
        (Operand::Mem(m), Operand::Gpr(src, sz)) => {
            let op = if sz == GprSize::B8 { 0x88 } else { 0x89 };
            emit_gpr_rm(enc, sz, None, &[op], src.code(), Rm::Mem(m), needs_rex_8bit(src, sz))
        }
        (Operand::Gpr(dst, sz), Operand::Imm(imm)) => match sz {
            GprSize::B8 => {
                emit_rex(enc, false, 0, 0, (dst.code() >> 3) & 1, needs_rex_8bit(dst, sz))?;
                enc.push(0xB0 | (dst.code() & 7))?;
                enc.push(imm as u8)
            }
            GprSize::B16 => {
                enc.push(0x66)?;
                emit_rex(enc, false, 0, 0, (dst.code() >> 3) & 1, false)?;
                enc.push(0xB8 | (dst.code() & 7))?;
                enc.push_slice(&(imm as u16).to_le_bytes())
            }
            GprSize::B32 => {
                emit_rex(enc, false, 0, 0, (dst.code() >> 3) & 1, false)?;
                enc.push(0xB8 | (dst.code() & 7))?;
                enc.push_slice(&(imm as u32).to_le_bytes())
            }
            GprSize::B64 => {
                if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
                    // mov r/m64, imm32 (sign-extended, 7 bytes)
                    emit_gpr_rm(enc, GprSize::B64, None, &[0xC7], 0, Rm::Reg(dst.code()), false)?;
                    enc.push_slice(&(imm as i32).to_le_bytes())
                } else {
                    // movabs r64, imm64 (10 bytes)
                    emit_rex(enc, true, 0, 0, (dst.code() >> 3) & 1, false)?;
                    enc.push(0xB8 | (dst.code() & 7))?;
                    enc.push_slice(&imm.to_le_bytes())
                }
            }
        },
        (Operand::Mem(m), Operand::Imm(imm)) => {
            let sz = match m.size_hint {
                Some(1) => GprSize::B8,
                Some(2) => GprSize::B16,
                Some(4) => GprSize::B32,
                Some(8) => GprSize::B64,
                _ => return Err("'mov mem, imm' requires size prefix (byte/word/dword/qword ptr)".into()),
            };
            let op = if sz == GprSize::B8 { 0xC6 } else { 0xC7 };
            emit_gpr_rm(enc, sz, None, &[op], 0, Rm::Mem(m), false)?;
            match sz {
                GprSize::B8 => enc.push(imm as u8),
                GprSize::B16 => enc.push_slice(&(imm as u16).to_le_bytes()),
                GprSize::B32 | GprSize::B64 => enc.push_slice(&(imm as i32).to_le_bytes()),
            }
        }
        _ => Err("unsupported operand combination for 'mov'".into()),
    }
}

fn encode_alu_bin(mnem: &str, alu_idx: u8, ops: &[Operand], enc: &mut X86Inst) -> Result<(), String> {
    expect_arity(mnem, ops, 2)?;
    let base = alu_idx << 3;
    match (ops[0], ops[1]) {
        (Operand::Gpr(dst, sz), Operand::Gpr(src, ssz)) => {
            if sz != ssz {
                return Err(format!("'{mnem}' GPR sizes must match"));
            }
            let op = if sz == GprSize::B8 { base } else { base + 1 };
            emit_gpr_rm(
                enc,
                sz,
                None,
                &[op],
                src.code(),
                Rm::Reg(dst.code()),
                needs_rex_8bit(dst, sz) || needs_rex_8bit(src, sz),
            )
        }
        (Operand::Gpr(dst, sz), Operand::Mem(m)) => {
            let op = if sz == GprSize::B8 { base + 2 } else { base + 3 };
            emit_gpr_rm(enc, sz, None, &[op], dst.code(), Rm::Mem(m), needs_rex_8bit(dst, sz))
        }
        (Operand::Mem(m), Operand::Gpr(src, sz)) => {
            let op = if sz == GprSize::B8 { base } else { base + 1 };
            emit_gpr_rm(enc, sz, None, &[op], src.code(), Rm::Mem(m), needs_rex_8bit(src, sz))
        }
        (Operand::Gpr(dst, sz), Operand::Imm(imm)) => {
            emit_alu_imm(sz, alu_idx, Rm::Reg(dst.code()), imm, needs_rex_8bit(dst, sz), enc)
        }
        (Operand::Mem(m), Operand::Imm(imm)) => {
            let sz = match m.size_hint {
                Some(1) => GprSize::B8,
                Some(2) => GprSize::B16,
                Some(4) => GprSize::B32,
                Some(8) => GprSize::B64,
                _ => return Err(format!("'{mnem} mem, imm' requires size prefix")),
            };
            emit_alu_imm(sz, alu_idx, Rm::Mem(m), imm, false, enc)
        }
        _ => Err(format!("unsupported operands for '{mnem}'")),
    }
}

fn emit_alu_imm(
    sz: GprSize,
    alu_idx: u8,
    rm: Rm,
    imm: i64,
    force_rex: bool,
    enc: &mut X86Inst,
) -> Result<(), String> {
    if sz == GprSize::B8 {
        emit_gpr_rm(enc, sz, None, &[0x80], alu_idx, rm, force_rex)?;
        return enc.push(imm as u8);
    }
    if (-128..=127).contains(&imm) {
        emit_gpr_rm(enc, sz, None, &[0x83], alu_idx, rm, force_rex)?;
        enc.push(imm as i8 as u8)
    } else if sz == GprSize::B16 {
        emit_gpr_rm(enc, sz, None, &[0x81], alu_idx, rm, force_rex)?;
        enc.push_slice(&(imm as u16).to_le_bytes())
    } else if imm >= i32::MIN as i64 && imm <= u32::MAX as i64 {
        emit_gpr_rm(enc, sz, None, &[0x81], alu_idx, rm, force_rex)?;
        enc.push_slice(&(imm as u32).to_le_bytes())
    } else {
        Err(format!("immediate {imm} does not fit in 32-bit ALU immediate"))
    }
}

fn encode_test(ops: &[Operand], enc: &mut X86Inst) -> Result<(), String> {
    expect_arity("test", ops, 2)?;
    match (ops[0], ops[1]) {
        (Operand::Gpr(dst, sz), Operand::Gpr(src, ssz)) if sz == ssz => {
            let op = if sz == GprSize::B8 { 0x84 } else { 0x85 };
            emit_gpr_rm(
                enc,
                sz,
                None,
                &[op],
                src.code(),
                Rm::Reg(dst.code()),
                needs_rex_8bit(dst, sz) || needs_rex_8bit(src, sz),
            )
        }
        (Operand::Gpr(dst, sz), Operand::Imm(imm)) => {
            let op = if sz == GprSize::B8 { 0xF6 } else { 0xF7 };
            emit_gpr_rm(enc, sz, None, &[op], 0, Rm::Reg(dst.code()), needs_rex_8bit(dst, sz))?;
            match sz {
                GprSize::B8 => enc.push(imm as u8),
                GprSize::B16 => enc.push_slice(&(imm as u16).to_le_bytes()),
                GprSize::B32 | GprSize::B64 => enc.push_slice(&(imm as u32).to_le_bytes()),
            }
        }
        _ => Err("unsupported operands for 'test'".into()),
    }
}

fn encode_imul(ops: &[Operand], enc: &mut X86Inst) -> Result<(), String> {
    match ops.len() {
        2 => {
            let Operand::Gpr(dst, sz) = ops[0] else {
                return Err("'imul' destination must be GPR".into());
            };
            let rm = match ops[1] {
                Operand::Gpr(src, ssz) if ssz == sz => Rm::Reg(src.code()),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err("invalid operands for 2-op 'imul'".into()),
            };
            emit_gpr_rm(enc, sz, None, &[0x0F, 0xAF], dst.code(), rm, false)
        }
        3 => {
            let (Operand::Gpr(dst, sz), Operand::Imm(imm)) = (ops[0], ops[2]) else {
                return Err("3-op 'imul' expects (gpr, gpr/mem, imm)".into());
            };
            let rm = match ops[1] {
                Operand::Gpr(src, ssz) if ssz == sz => Rm::Reg(src.code()),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err("invalid source for 3-op 'imul'".into()),
            };
            if (-128..=127).contains(&imm) {
                emit_gpr_rm(enc, sz, None, &[0x6B], dst.code(), rm, false)?;
                enc.push(imm as i8 as u8)
            } else {
                emit_gpr_rm(enc, sz, None, &[0x69], dst.code(), rm, false)?;
                enc.push_slice(&(imm as i32).to_le_bytes())
            }
        }
        _ => Err("'imul' expects 2 or 3 operands".into()),
    }
}

fn encode_k_inst(mnem: &str, ops: &[Operand], enc: &mut X86Inst) -> Result<(), String> {
    match mnem {
        "kmovw" | "kmovd" | "kmovq" => {
            expect_arity(mnem, ops, 2)?;
            let (pp_r, w_r, pp_k, w_k, map) = match mnem {
                "kmovw" => (0u8, 0u8, 0u8, 0u8, 1u8),     // VEX.L0.0F.W0 90/91/92/93
                "kmovd" => (3u8, 0u8, 1u8, 1u8, 1u8),     // VEX.L0.F2.0F.W0 92/93, VEX.L0.66.0F.W1 90/91
                _ => (3u8, 1u8, 0u8, 1u8, 1u8),           // VEX.L0.F2.0F.W1 92/93, VEX.L0.0F.W1 90/91
            };
            match (ops[0], ops[1]) {
                (Operand::K(kd), Operand::Gpr(gs, _)) => {
                    emit_vex(enc, map, pp_r, 0, w_r, kd.0, 0, Rm::Reg(gs.code()))?;
                    enc.push(0x92)?;
                    super::encode::emit_modrm_rm(enc, kd.0, Rm::Reg(gs.code()), false)
                }
                (Operand::Gpr(gd, _), Operand::K(ks)) => {
                    emit_vex(enc, map, pp_r, 0, w_r, gd.code(), 0, Rm::Reg(ks.0))?;
                    enc.push(0x93)?;
                    super::encode::emit_modrm_rm(enc, gd.code(), Rm::Reg(ks.0), false)
                }
                (Operand::K(kd), Operand::K(ks)) => {
                    emit_vex(enc, map, pp_k, 0, w_k, kd.0, 0, Rm::Reg(ks.0))?;
                    enc.push(0x90)?;
                    super::encode::emit_modrm_rm(enc, kd.0, Rm::Reg(ks.0), false)
                }
                (Operand::K(kd), Operand::Mem(m)) => {
                    emit_vex(enc, map, pp_k, 0, w_k, kd.0, 0, Rm::Mem(m))?;
                    enc.push(0x90)?;
                    super::encode::emit_modrm_rm(enc, kd.0, Rm::Mem(m), false)
                }
                (Operand::Mem(m), Operand::K(ks)) => {
                    emit_vex(enc, map, pp_k, 0, w_k, ks.0, 0, Rm::Mem(m))?;
                    enc.push(0x91)?;
                    super::encode::emit_modrm_rm(enc, ks.0, Rm::Mem(m), false)
                }
                _ => Err(format!("invalid operands for '{mnem}'")),
            }
        }
        "kandw" | "korw" | "kxorw" => {
            expect_arity(mnem, ops, 3)?;
            let (Operand::K(d), Operand::K(s1), Operand::K(s2)) = (ops[0], ops[1], ops[2]) else {
                return Err(format!("'{mnem}' expects 3 opmask registers"));
            };
            let op = match mnem {
                "kandw" => 0x41,
                "korw" => 0x45,
                _ => 0x47,
            };
            emit_vex(enc, 1, 0, 1, 0, d.0, s1.0, Rm::Reg(s2.0))?;
            enc.push(op)?;
            super::encode::emit_modrm_rm(enc, d.0, Rm::Reg(s2.0), false)
        }
        "knotw" => {
            expect_arity(mnem, ops, 2)?;
            let (Operand::K(d), Operand::K(s)) = (ops[0], ops[1]) else {
                return Err("'knotw' expects 2 opmask registers".into());
            };
            emit_vex(enc, 1, 0, 0, 0, d.0, 0, Rm::Reg(s.0))?;
            enc.push(0x44)?;
            super::encode::emit_modrm_rm(enc, d.0, Rm::Reg(s.0), false)
        }
        "kshiftlw" | "kshiftrw" => {
            expect_arity(mnem, ops, 3)?;
            let (Operand::K(d), Operand::K(s), Operand::Imm(imm)) = (ops[0], ops[1], ops[2]) else {
                return Err(format!("'{mnem}' expects (k, k, imm8)"));
            };
            let op = if mnem == "kshiftlw" { 0x32 } else { 0x30 };
            emit_vex(enc, 3, 1, 0, 1, d.0, 0, Rm::Reg(s.0))?;
            enc.push(op)?;
            super::encode::emit_modrm_rm(enc, d.0, Rm::Reg(s.0), false)?;
            enc.push(imm as u8)
        }
        _ => Err(format!("unknown opmask instruction '{mnem}'")),
    }
}

fn encode_vec_inst(
    mnem: &str,
    ops: &[Operand],
    decs: &[EvexDec],
    enc: &mut X86Inst,
) -> Result<(), String> {
    // 1) Packed & scalar load/store moves
    match mnem {
        "vmovups" | "vmovaps" | "vmovdqu" | "vmovdqu8" | "vmovdqu16" | "vmovdqu32" | "vmovdqu64" => {
            expect_arity(mnem, ops, 2)?;
            let (pp, w_e, op_ld, op_st, force_evex) = match mnem {
                "vmovups" => (0u8, 0u8, 0x10u8, 0x11u8, false),
                "vmovaps" => (0u8, 0u8, 0x28u8, 0x29u8, false),
                "vmovdqu" => (2u8, 0u8, 0x6Fu8, 0x7Fu8, false),
                "vmovdqu8" => (3u8, 0u8, 0x6Fu8, 0x7Fu8, true),
                "vmovdqu16" => (3u8, 1u8, 0x6Fu8, 0x7Fu8, true),
                "vmovdqu32" => (2u8, 0u8, 0x6Fu8, 0x7Fu8, true),
                _ => (2u8, 1u8, 0x6Fu8, 0x7Fu8, true), // vmovdqu64
            };
            let dec = merge_dec(decs[0], decs[1])?;
            return match (ops[0], ops[1]) {
                (Operand::Vec(d), Operand::Vec(s)) if d.width == s.width => emit_simd(
                    enc, 1, pp, d.width, 0, w_e, op_ld, d.idx, 0, Rm::Reg(s.idx),
                    dec.k_mask, dec.zeroing, false, None, force_evex,
                ),
                (Operand::Vec(d), Operand::Mem(m)) => emit_simd(
                    enc, 1, pp, d.width, 0, w_e, op_ld, d.idx, 0, Rm::Mem(m),
                    dec.k_mask, dec.zeroing, false, None, force_evex,
                ),
                (Operand::Mem(m), Operand::Vec(s)) => emit_simd(
                    enc, 1, pp, s.width, 0, w_e, op_st, s.idx, 0, Rm::Mem(m),
                    dec.k_mask, false, false, None, force_evex,
                ),
                _ => Err(format!("invalid operands for '{mnem}'")),
            };
        }
        "vmovss" | "vmovsd" => {
            let pp = if mnem == "vmovss" { 2u8 } else { 3u8 };
            let w_e = if mnem == "vmovss" { 0u8 } else { 1u8 };
            match ops.len() {
                2 => {
                    let dec = merge_dec(decs[0], decs[1])?;
                    return match (ops[0], ops[1]) {
                        (Operand::Vec(d), Operand::Mem(m)) if d.width == VecWidth::Xmm => emit_simd(
                            enc, 1, pp, VecWidth::Xmm, 0, w_e, 0x10, d.idx, 0, Rm::Mem(m),
                            dec.k_mask, dec.zeroing, false, None, false,
                        ),
                        (Operand::Mem(m), Operand::Vec(s)) if s.width == VecWidth::Xmm => emit_simd(
                            enc, 1, pp, VecWidth::Xmm, 0, w_e, 0x11, s.idx, 0, Rm::Mem(m),
                            dec.k_mask, false, false, None, false,
                        ),
                        _ => Err(format!("2-op '{mnem}' expects (xmm, mem) or (mem, xmm)")),
                    };
                }
                3 => {
                    let (Operand::Vec(d), Operand::Vec(s1), Operand::Vec(s2)) = (ops[0], ops[1], ops[2]) else {
                        return Err(format!("3-op '{mnem}' expects (xmm, xmm, xmm)"));
                    };
                    return emit_simd(
                        enc, 1, pp, VecWidth::Xmm, 0, w_e, 0x10, d.idx, s1.idx, Rm::Reg(s2.idx),
                        decs[0].k_mask, decs[0].zeroing, false, None, false,
                    );
                }
                _ => return Err(format!("'{mnem}' expects 2 or 3 operands")),
            }
        }
        "vmovd" | "vmovq" => {
            expect_arity(mnem, ops, 2)?;
            let w = u8::from(mnem == "vmovq");
            return match (ops[0], ops[1]) {
                (Operand::Vec(d), Operand::Gpr(s, _)) if d.width == VecWidth::Xmm => emit_simd(
                    enc, 1, 1, VecWidth::Xmm, w, w, 0x6E, d.idx, 0, Rm::Reg(s.code()),
                    0, false, false, None, false,
                ),
                (Operand::Gpr(d, _), Operand::Vec(s)) if s.width == VecWidth::Xmm => emit_simd(
                    enc, 1, 1, VecWidth::Xmm, w, w, 0x7E, s.idx, 0, Rm::Reg(d.code()),
                    0, false, false, None, false,
                ),
                (Operand::Vec(d), Operand::Mem(m)) if d.width == VecWidth::Xmm => emit_simd(
                    enc, 1, 1, VecWidth::Xmm, w, w, 0x6E, d.idx, 0, Rm::Mem(m),
                    0, false, false, None, false,
                ),
                (Operand::Mem(m), Operand::Vec(s)) if s.width == VecWidth::Xmm => emit_simd(
                    enc, 1, 1, VecWidth::Xmm, w, w, 0x7E, s.idx, 0, Rm::Mem(m),
                    0, false, false, None, false,
                ),
                _ => Err(format!("invalid operands for '{mnem}'")),
            };
        }
        "vbroadcastss" | "vpbroadcastd" | "vpbroadcastw" | "vpbroadcastb" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Vec(d) = ops[0] else {
                return Err(format!("'{mnem}' destination must be vector reg"));
            };
            let op = match mnem {
                "vbroadcastss" => 0x18u8,
                "vpbroadcastd" => 0x58u8,
                "vpbroadcastw" => 0x79u8,
                _ => 0x78u8,
            };
            let rm = match ops[1] {
                Operand::Vec(s) if s.width == VecWidth::Xmm => Rm::Reg(s.idx),
                Operand::Mem(m) => Rm::Mem(m),
                Operand::Gpr(g, _) if mnem != "vbroadcastss" => {
                    // EVEX GPR broadcast (`7C` for d/w/b — only `vpbroadcastd zmm, r32` via EVEX.66.0F38.W0 7C)
                    if mnem == "vpbroadcastd" {
                        return emit_simd(
                            enc, 2, 1, d.width, 0, 0, 0x7C, d.idx, 0, Rm::Reg(g.code()),
                            decs[0].k_mask, decs[0].zeroing, false, None, true,
                        );
                    }
                    return Err(format!("'{mnem}' GPR source only supported for vpbroadcastd"));
                }
                _ => return Err(format!("invalid source for '{mnem}'")),
            };
            return emit_simd(
                enc, 2, 1, d.width, 0, 0, op, d.idx, 0, rm,
                decs[0].k_mask, decs[0].zeroing, false, None, false,
            );
        }
        _ => {}
    }

    // 2) Scalar FP unary/binary/FMA/compare/convert
    match mnem {
        "vaddss" | "vsubss" | "vmulss" | "vdivss" | "vminss" | "vmaxss" => {
            let op = match mnem {
                "vaddss" => 0x58,
                "vsubss" => 0x5C,
                "vmulss" => 0x59,
                "vdivss" => 0x5E,
                "vminss" => 0x5D,
                _ => 0x5F,
            };
            return encode_vec_3op(mnem, ops, decs, 1, 2, 0, 0, op, false, enc);
        }
        "vsqrtss" | "vrcpss" | "vrsqrtss" => {
            let op = match mnem {
                "vsqrtss" => 0x51,
                "vrcpss" => 0x53,
                _ => 0x52,
            };
            return encode_vec_3op(mnem, ops, decs, 1, 2, 0, 0, op, false, enc);
        }
        "vfmadd132ss" | "vfmadd213ss" | "vfmadd231ss" | "vfmsub231ss" | "vfnmadd231ss" => {
            let op = match mnem {
                "vfmadd132ss" => 0x99,
                "vfmadd213ss" => 0xA9,
                "vfmadd231ss" => 0xB9,
                "vfmsub231ss" => 0xBB,
                _ => 0xBD,
            };
            return encode_vec_3op(mnem, ops, decs, 2, 1, 0, 0, op, false, enc);
        }
        "vucomiss" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Vec(s1) = ops[0] else {
                return Err("'vucomiss' expects (xmm, xmm/mem)".into());
            };
            let rm = vec_or_mem(ops[1], VecWidth::Xmm)?;
            return emit_simd(enc, 1, 0, VecWidth::Xmm, 0, 0, 0x2E, s1.idx, 0, rm, 0, false, false, None, false);
        }
        "vcvtsi2ss" => {
            expect_arity(mnem, ops, 3)?;
            let (Operand::Vec(d), Operand::Vec(s1)) = (ops[0], ops[1]) else {
                return Err("'vcvtsi2ss' expects (xmm, xmm, gpr32/64/mem)".into());
            };
            let (rm, w) = match ops[2] {
                Operand::Gpr(g, GprSize::B32) => (Rm::Reg(g.code()), 0u8),
                Operand::Gpr(g, GprSize::B64) => (Rm::Reg(g.code()), 1u8),
                Operand::Mem(m) => (Rm::Mem(m), u8::from(m.size_hint == Some(8))),
                _ => return Err("invalid 3rd operand for 'vcvtsi2ss'".into()),
            };
            return emit_simd(enc, 1, 2, VecWidth::Xmm, w, w, 0x2A, d.idx, s1.idx, rm, 0, false, false, None, false);
        }
        "vcvtss2si" | "vcvttss2si" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Gpr(d, sz) = ops[0] else {
                return Err(format!("'{mnem}' destination must be gpr32/64"));
            };
            let w = u8::from(sz == GprSize::B64);
            let rm = vec_or_mem(ops[1], VecWidth::Xmm)?;
            let op = if mnem == "vcvtss2si" { 0x2D } else { 0x2C };
            return emit_simd(enc, 1, 2, VecWidth::Xmm, w, w, op, d.code(), 0, rm, 0, false, false, None, false);
        }
        _ => {}
    }

    // 3) Packed 2-operand unary SIMD (sqrt, rcp, rsqrt, conversions)
    match mnem {
        "vsqrtps" => return encode_vec_2op(mnem, ops, decs, 1, 0, 0, 0, 0x51, false, enc),
        "vrcpps" => return encode_vec_2op(mnem, ops, decs, 1, 0, 0, 0, 0x53, false, enc),
        "vrsqrtps" => return encode_vec_2op(mnem, ops, decs, 1, 0, 0, 0, 0x52, false, enc),
        "vrcp14ps" => return encode_vec_2op(mnem, ops, decs, 2, 1, 0, 0, 0x4C, true, enc),
        "vrsqrt14ps" => return encode_vec_2op(mnem, ops, decs, 2, 1, 0, 0, 0x4E, true, enc),
        "vcvtdq2ps" => return encode_vec_2op(mnem, ops, decs, 1, 0, 0, 0, 0x5B, false, enc),
        "vcvtps2dq" => return encode_vec_2op(mnem, ops, decs, 1, 1, 0, 0, 0x5B, false, enc),
        "vcvttps2dq" => return encode_vec_2op(mnem, ops, decs, 1, 2, 0, 0, 0x5B, false, enc),
        "vcvtph2ps" => {
            // Note: source is half-width (xmm for ymm, ymm for zmm) or mem
            expect_arity(mnem, ops, 2)?;
            let Operand::Vec(d) = ops[0] else {
                return Err("'vcvtph2ps' destination must be vector reg".into());
            };
            let rm = match ops[1] {
                Operand::Vec(s) => Rm::Reg(s.idx),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err("invalid source for 'vcvtph2ps'".into()),
            };
            return emit_simd(
                enc, 2, 1, d.width, 0, 0, 0x13, d.idx, 0, rm,
                decs[0].k_mask, decs[0].zeroing, false, None, false,
            );
        }
        "vroundps" | "vrndscaleps" => {
            // VEX.66.0F3A.WIG 08 /r ib (vroundps) / EVEX.66.0F3A.W0 08 /r ib (vrndscaleps)
            expect_arity(mnem, ops, 3)?;
            let (Operand::Vec(d), Operand::Imm(imm)) = (ops[0], ops[2]) else {
                return Err(format!("'{mnem}' expects (vec, vec/mem, imm8)"));
            };
            let rm = match ops[1] {
                Operand::Vec(s) => Rm::Reg(s.idx),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err(format!("invalid source for '{mnem}'")),
            };
            return emit_simd(
                enc, 3, 1, d.width, 0, 0, 0x08, d.idx, 0, rm,
                decs[0].k_mask, decs[0].zeroing, false, Some(imm as u8),
                mnem == "vrndscaleps",
            );
        }
        "vcvtps2ph" => {
            expect_arity(mnem, ops, 3)?;
            let (Operand::Vec(s), Operand::Imm(imm)) = (ops[1], ops[2]) else {
                return Err("'vcvtps2ph' expects (vec/mem, vec, imm8)".into());
            };
            let rm = match ops[0] {
                Operand::Vec(d) => Rm::Reg(d.idx),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err("invalid destination for 'vcvtps2ph'".into()),
            };
            return emit_simd(
                enc, 3, 1, s.width, 0, 0, 0x1D, s.idx, 0, rm,
                decs[0].k_mask, decs[0].zeroing, false, Some(imm as u8), false,
            );
        }
        "vpmovsxbd" | "vpmovzxbd" | "vpmovsxwd" | "vpmovzxwd" => {
            expect_arity(mnem, ops, 2)?;
            let Operand::Vec(d) = ops[0] else {
                return Err(format!("'{mnem}' destination must be vector reg"));
            };
            let rm = match ops[1] {
                Operand::Vec(s) => Rm::Reg(s.idx),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err(format!("invalid source for '{mnem}'")),
            };
            let op = match mnem {
                "vpmovsxbd" => 0x21,
                "vpmovzxbd" => 0x31,
                "vpmovsxwd" => 0x23,
                _ => 0x33,
            };
            return emit_simd(
                enc, 2, 1, d.width, 0, 0, op, d.idx, 0, rm,
                decs[0].k_mask, decs[0].zeroing, false, None, false,
            );
        }
        "vpmovdw" | "vpmovdb" => {
            // EVEX.512/256/128.F3.0F38.W0 33/31 /r: downcast u32 lanes -> u16 / u8 lanes
            expect_arity(mnem, ops, 2)?;
            let Operand::Vec(s) = ops[1] else {
                return Err(format!("'{mnem}' source must be vector reg"));
            };
            let rm = match ops[0] {
                Operand::Vec(d) => Rm::Reg(d.idx),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err(format!("invalid destination for '{mnem}'")),
            };
            let op = if mnem == "vpmovdw" { 0x33 } else { 0x31 };
            return emit_simd(
                enc, 2, 2, s.width, 0, 0, op, s.idx, 0, rm,
                decs[0].k_mask, decs[0].zeroing, false, None, true,
            );
        }
        _ => {}
    }

    // 4) Packed 3-operand ALU / FMA / Int / Dot SIMD
    let table3: Option<(u8, u8, u8, u8, u8, bool)> = match mnem {
        // (map, pp, w_vex, w_evex, opcode, force_evex)
        "vaddps" => Some((1, 0, 0, 0, 0x58, false)),
        "vsubps" => Some((1, 0, 0, 0, 0x5C, false)),
        "vmulps" => Some((1, 0, 0, 0, 0x59, false)),
        "vdivps" => Some((1, 0, 0, 0, 0x5E, false)),
        "vminps" => Some((1, 0, 0, 0, 0x5D, false)),
        "vmaxps" => Some((1, 0, 0, 0, 0x5F, false)),
        "vhaddps" => Some((1, 3, 0, 0, 0x7C, false)),
        "vandps" => Some((1, 0, 0, 0, 0x54, false)),
        "vorps" => Some((1, 0, 0, 0, 0x56, false)),
        "vxorps" => Some((1, 0, 0, 0, 0x57, false)),

        "vfmadd132ps" => Some((2, 1, 0, 0, 0x98, false)),
        "vfmadd213ps" => Some((2, 1, 0, 0, 0xA8, false)),
        "vfmadd231ps" => Some((2, 1, 0, 0, 0xB8, false)),
        "vfmsub231ps" => Some((2, 1, 0, 0, 0xBA, false)),
        "vfnmadd231ps" => Some((2, 1, 0, 0, 0xBC, false)),

        "vpermps" => Some((2, 1, 0, 0, 0x16, false)),
        "vpermd" => Some((2, 1, 0, 0, 0x36, false)),

        "vpaddd" => Some((1, 1, 0, 0, 0xFE, false)),
        "vpsubd" => Some((1, 1, 0, 0, 0xFA, false)),
        "vpmulld" => Some((2, 1, 0, 0, 0x40, false)),
        "vpminsd" => Some((2, 1, 0, 0, 0x39, false)),
        "vpmaxsd" => Some((2, 1, 0, 0, 0x3D, false)),
        "vpminud" => Some((2, 1, 0, 0, 0x3B, false)),
        "vpmaxud" => Some((2, 1, 0, 0, 0x3F, false)),
        "vpsllvd" => Some((2, 1, 0, 0, 0x47, false)),
        "vpsrlvd" => Some((2, 1, 0, 0, 0x45, false)),
        "vpsravd" => Some((2, 1, 0, 0, 0x46, false)),
        "vpcmpeqd" => Some((1, 1, 0, 0, 0x76, false)),
        "vpcmpgtd" => Some((1, 1, 0, 0, 0x66, false)),
        "vpand" => Some((1, 1, 0, 0, 0xDB, false)),
        "vpandd" => Some((1, 1, 0, 0, 0xDB, true)),
        "vpor" => Some((1, 1, 0, 0, 0xEB, false)),
        "vpord" => Some((1, 1, 0, 0, 0xEB, true)),
        "vpxor" => Some((1, 1, 0, 0, 0xEF, false)),
        "vpxord" => Some((1, 1, 0, 0, 0xEF, true)),
        "vpshufb" => Some((2, 1, 0, 0, 0x00, false)),
        "vpmaddubsw" => Some((2, 1, 0, 0, 0x04, false)),
        "vpmaddwd" => Some((1, 1, 0, 0, 0xF5, false)),
        "vpdpbusd" => Some((2, 1, 0, 0, 0x50, false)),
        "vdpbf16ps" => Some((2, 2, 0, 0, 0x52, true)),
        _ => None,
    };
    if let Some((map, pp, wv, we, op, force_evex)) = table3 {
        return encode_vec_3op(mnem, ops, decs, map, pp, wv, we, op, force_evex, enc);
    }

    // 5) Shifts by immediate (`vpslld`, `vpsrld`, `vpsrad`)
    if let Some(ext) = match mnem {
        "vpslld" => Some(6u8),
        "vpsrld" => Some(2u8),
        "vpsrad" => Some(4u8),
        _ => None,
    } {
        expect_arity(mnem, ops, 3)?;
        let (Operand::Vec(d), Operand::Vec(s), Operand::Imm(imm)) = (ops[0], ops[1], ops[2]) else {
            return Err(format!("'{mnem}' expects (vec, vec, imm8)"));
        };
        if d.width != s.width {
            return Err(format!("'{mnem}' vector widths must match"));
        }
        return emit_simd(
            enc, 1, 1, d.width, 0, 0, 0x72, ext, d.idx, Rm::Reg(s.idx),
            decs[0].k_mask, decs[0].zeroing, false, Some(imm as u8), false,
        );
    }

    // 6) Comparisons, shuffles, extracts, inserts, blends
    match mnem {
        "vcmpps" => {
            expect_arity(mnem, ops, 4)?;
            let Operand::Imm(imm) = ops[3] else {
                return Err("'vcmpps' expects imm8 predicate as 4th operand".into());
            };
            match (ops[0], ops[1]) {
                (Operand::K(kd), Operand::Vec(s1)) => {
                    let rm = vec_or_mem(ops[2], s1.width)?;
                    let dec = merge_dec(decs[0], decs[2])?;
                    return emit_simd(
                        enc, 1, 0, s1.width, 0, 0, 0xC2, kd.0, s1.idx, rm,
                        dec.k_mask, false, dec.broadcast, Some(imm as u8), true,
                    );
                }
                (Operand::Vec(d), Operand::Vec(s1)) if d.width == s1.width => {
                    let rm = vec_or_mem(ops[2], d.width)?;
                    return emit_simd(
                        enc, 1, 0, d.width, 0, 0, 0xC2, d.idx, s1.idx, rm,
                        0, false, false, Some(imm as u8), false,
                    );
                }
                _ => return Err("invalid operands for 'vcmpps'".into()),
            }
        }
        "vpcmpd" | "vpcmpud" => {
            expect_arity(mnem, ops, 4)?;
            let (Operand::K(kd), Operand::Vec(s1), Operand::Imm(imm)) = (ops[0], ops[1], ops[3]) else {
                return Err(format!("'{mnem}' expects (k, vec, vec/mem, imm8)"));
            };
            let rm = vec_or_mem(ops[2], s1.width)?;
            let dec = merge_dec(decs[0], decs[2])?;
            let op = if mnem == "vpcmpd" { 0x1F } else { 0x1E };
            return emit_simd(
                enc, 3, 1, s1.width, 0, 0, op, kd.0, s1.idx, rm,
                dec.k_mask, false, dec.broadcast, Some(imm as u8), true,
            );
        }
        "vmaskmovps" => {
            expect_arity(mnem, ops, 3)?;
            return match (ops[0], ops[1], ops[2]) {
                (Operand::Vec(d), Operand::Vec(m), Operand::Mem(mem))
                    if d.width == m.width && d.width != VecWidth::Zmm =>
                {
                    emit_simd(enc, 2, 1, d.width, 0, 0, 0x2C, d.idx, m.idx, Rm::Mem(mem), 0, false, false, None, false)
                }
                (Operand::Mem(mem), Operand::Vec(m), Operand::Vec(s))
                    if s.width == m.width && s.width != VecWidth::Zmm =>
                {
                    emit_simd(enc, 2, 1, s.width, 0, 0, 0x2E, s.idx, m.idx, Rm::Mem(mem), 0, false, false, None, false)
                }
                _ => Err("'vmaskmovps' expects (xmm/ymm, mask, mem) or (mem, mask, xmm/ymm)".into()),
            };
        }
        "vmovmskps" => {
            expect_arity(mnem, ops, 2)?;
            let (Operand::Gpr(d, _), Operand::Vec(s)) = (ops[0], ops[1]) else {
                return Err("'vmovmskps' expects (gpr32, xmm/ymm)".into());
            };
            if s.width == VecWidth::Zmm {
                return Err("'vmovmskps' does not support zmm".into());
            }
            return emit_simd(enc, 1, 0, s.width, 0, 0, 0x50, d.code(), 0, Rm::Reg(s.idx), 0, false, false, None, false);
        }
        "vshufps" | "vshuff32x4" | "vperm2f128" => {
            expect_arity(mnem, ops, 4)?;
            let (Operand::Vec(d), Operand::Vec(s1), Operand::Imm(imm)) = (ops[0], ops[1], ops[3]) else {
                return Err(format!("'{mnem}' expects (vec, vec, vec/mem, imm8)"));
            };
            if d.width != s1.width {
                return Err(format!("'{mnem}' vector widths must match"));
            }
            let rm = vec_or_mem(ops[2], d.width)?;
            let dec = merge_dec(decs[0], decs[2])?;
            let (map, pp, op, fe) = match mnem {
                "vshufps" => (1u8, 0u8, 0xC6u8, false),
                "vperm2f128" => (3u8, 1u8, 0x06u8, false),
                _ => (3u8, 1u8, 0x23u8, true),
            };
            return emit_simd(
                enc, map, pp, d.width, 0, 0, op, d.idx, s1.idx, rm,
                dec.k_mask, dec.zeroing, dec.broadcast, Some(imm as u8), fe,
            );
        }
        "vblendvps" => {
            expect_arity(mnem, ops, 4)?;
            let (Operand::Vec(d), Operand::Vec(s1), Operand::Vec(mask)) = (ops[0], ops[1], ops[3]) else {
                return Err("'vblendvps' expects (vec, vec, vec/mem, vec_mask)".into());
            };
            if d.width != s1.width || d.width != mask.width || d.width == VecWidth::Zmm {
                return Err("'vblendvps' requires matching xmm/ymm registers".into());
            }
            let rm = vec_or_mem(ops[2], d.width)?;
            return emit_simd(
                enc, 3, 1, d.width, 0, 0, 0x4A, d.idx, s1.idx, rm,
                0, false, false, Some(mask.idx << 4), false,
            );
        }
        "vextractf128" | "vextractf32x4" | "vextractf32x8" => {
            expect_arity(mnem, ops, 3)?;
            let (Operand::Vec(s), Operand::Imm(imm)) = (ops[1], ops[2]) else {
                return Err(format!("'{mnem}' expects (vec/mem, vec, imm8)"));
            };
            let rm = match ops[0] {
                Operand::Vec(d) => Rm::Reg(d.idx),
                Operand::Mem(m) => Rm::Mem(m),
                _ => return Err(format!("invalid destination for '{mnem}'")),
            };
            let (op, fe) = match mnem {
                "vextractf128" => (0x19u8, false),
                "vextractf32x4" => (0x19u8, true),
                _ => (0x1Bu8, true), // vextractf32x8
            };
            return emit_simd(
                enc, 3, 1, s.width, 0, 0, op, s.idx, 0, rm,
                decs[0].k_mask, decs[0].zeroing, false, Some(imm as u8), fe,
            );
        }
        "vinsertf128" | "vinsertf32x4" => {
            expect_arity(mnem, ops, 4)?;
            let (Operand::Vec(d), Operand::Vec(s1), Operand::Imm(imm)) = (ops[0], ops[1], ops[3]) else {
                return Err(format!("'{mnem}' expects (vec, vec, xmm/mem, imm8)"));
            };
            let rm = vec_or_mem(ops[2], VecWidth::Xmm)?;
            let fe = mnem == "vinsertf32x4";
            return emit_simd(
                enc, 3, 1, d.width, 0, 0, 0x18, d.idx, s1.idx, rm,
                decs[0].k_mask, decs[0].zeroing, false, Some(imm as u8), fe,
            );
        }
        _ => {}
    }

    Err(format!("unknown x86-64 SIMD instruction '{mnem}'"))
}

fn vec_or_mem(op: Operand, expected_width: VecWidth) -> Result<Rm, String> {
    match op {
        Operand::Vec(v) => {
            if v.width != expected_width {
                return Err(format!("vector width mismatch (expected {expected_width:?}, got {:?})", v.width));
            }
            Ok(Rm::Reg(v.idx))
        }
        Operand::Mem(m) => Ok(Rm::Mem(m)),
        _ => Err("expected vector register or memory operand".into()),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_vec_2op(
    mnem: &str,
    ops: &[Operand],
    decs: &[EvexDec],
    map: u8,
    pp: u8,
    w_vex: u8,
    w_evex: u8,
    opcode: u8,
    force_evex: bool,
    enc: &mut X86Inst,
) -> Result<(), String> {
    expect_arity(mnem, ops, 2)?;
    let Operand::Vec(d) = ops[0] else {
        return Err(format!("'{mnem}' destination must be a vector register"));
    };
    let rm = vec_or_mem(ops[1], d.width)?;
    let dec = merge_dec(decs[0], decs[1])?;
    emit_simd(
        enc, map, pp, d.width, w_vex, w_evex, opcode, d.idx, 0, rm,
        dec.k_mask, dec.zeroing, dec.broadcast, None, force_evex,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_vec_3op(
    mnem: &str,
    ops: &[Operand],
    decs: &[EvexDec],
    map: u8,
    pp: u8,
    w_vex: u8,
    w_evex: u8,
    opcode: u8,
    force_evex: bool,
    enc: &mut X86Inst,
) -> Result<(), String> {
    expect_arity(mnem, ops, 3)?;
    let (Operand::Vec(d), Operand::Vec(s1)) = (ops[0], ops[1]) else {
        return Err(format!("'{mnem}' expects (vec, vec, vec/mem)"));
    };
    if d.width != s1.width {
        return Err(format!("'{mnem}' vector widths must match"));
    }
    let rm = vec_or_mem(ops[2], d.width)?;
    let dec = merge_dec(decs[0], decs[2])?;
    emit_simd(
        enc, map, pp, d.width, w_vex, w_evex, opcode, d.idx, s1.idx, rm,
        dec.k_mask, dec.zeroing, dec.broadcast, None, force_evex,
    )
}
