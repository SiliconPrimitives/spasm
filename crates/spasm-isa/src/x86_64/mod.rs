//! x86-64 (baseline / AVX2 / AVX-512) ISA support: operands, lowering, and disassembler.

pub mod asm;
pub mod encode;

use crate::{decode_bytecode, Arch, IsaError, Op};
use std::collections::HashMap;
use std::fmt::Write as _;

/// 64-bit x86-64 general-purpose registers (0..=15).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Gpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Gpr {
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Rax),
            1 => Some(Self::Rcx),
            2 => Some(Self::Rdx),
            3 => Some(Self::Rbx),
            4 => Some(Self::Rsp),
            5 => Some(Self::Rbp),
            6 => Some(Self::Rsi),
            7 => Some(Self::Rdi),
            8 => Some(Self::R8),
            9 => Some(Self::R9),
            10 => Some(Self::R10),
            11 => Some(Self::R11),
            12 => Some(Self::R12),
            13 => Some(Self::R13),
            14 => Some(Self::R14),
            15 => Some(Self::R15),
            _ => None,
        }
    }

    pub const fn name(self, sz: GprSize) -> &'static str {
        const N64: [&str; 16] = [
            "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11",
            "r12", "r13", "r14", "r15",
        ];
        const N32: [&str; 16] = [
            "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d",
            "r12d", "r13d", "r14d", "r15d",
        ];
        const N16: [&str; 16] = [
            "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w",
            "r13w", "r14w", "r15w",
        ];
        const N8: [&str; 16] = [
            "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b",
            "r12b", "r13b", "r14b", "r15b",
        ];
        let i = self as usize;
        match sz {
            GprSize::B64 => N64[i],
            GprSize::B32 => N32[i],
            GprSize::B16 => N16[i],
            GprSize::B8 => N8[i],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GprSize {
    B8,
    B16,
    B32,
    B64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecWidth {
    Xmm,
    Ymm,
    Zmm,
}

impl VecWidth {
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Xmm => "xmm",
            Self::Ymm => "ymm",
            Self::Zmm => "zmm",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VecReg {
    pub idx: u8,
    pub width: VecWidth,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KReg(pub u8);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EvexDec {
    pub k_mask: u8,
    pub zeroing: bool,
    pub broadcast: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemOp {
    pub base: Option<Gpr>,
    pub index: Option<(Gpr, u8)>,
    pub disp: i32,
    pub size_hint: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand {
    Gpr(Gpr, GprSize),
    Vec(VecReg),
    K(KReg),
    Mem(MemOp),
    Imm(i64),
    Label(u32),
}

/// Symbolic rel32 branch/call kinds encoded in bytecode (`Op::X86_64Branch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BranchKind {
    Jmp = 0x00,
    Call = 0x01,
    Jo = 0x10,
    Jno = 0x11,
    Jb = 0x12,
    Jae = 0x13,
    Je = 0x14,
    Jne = 0x15,
    Jbe = 0x16,
    Ja = 0x17,
    Js = 0x18,
    Jns = 0x19,
    Jl = 0x1C,
    Jge = 0x1D,
    Jle = 0x1E,
    Jg = 0x1F,
}

impl BranchKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(Self::Jmp),
            0x01 => Some(Self::Call),
            0x10 => Some(Self::Jo),
            0x11 => Some(Self::Jno),
            0x12 => Some(Self::Jb),
            0x13 => Some(Self::Jae),
            0x14 => Some(Self::Je),
            0x15 => Some(Self::Jne),
            0x16 => Some(Self::Jbe),
            0x17 => Some(Self::Ja),
            0x18 => Some(Self::Js),
            0x19 => Some(Self::Jns),
            0x1C => Some(Self::Jl),
            0x1D => Some(Self::Jge),
            0x1E => Some(Self::Jle),
            0x1F => Some(Self::Jg),
            _ => None,
        }
    }

    pub fn from_mnemonic(m: &str) -> Option<Self> {
        match m {
            "jmp" => Some(Self::Jmp),
            "call" => Some(Self::Call),
            "jo" => Some(Self::Jo),
            "jno" => Some(Self::Jno),
            "jb" | "jc" | "jnae" => Some(Self::Jb),
            "jae" | "jnb" | "jnc" => Some(Self::Jae),
            "je" | "jz" => Some(Self::Je),
            "jne" | "jnz" => Some(Self::Jne),
            "jbe" | "jna" => Some(Self::Jbe),
            "ja" | "jnbe" => Some(Self::Ja),
            "js" => Some(Self::Js),
            "jns" => Some(Self::Jns),
            "jl" | "jnge" => Some(Self::Jl),
            "jge" | "jnl" => Some(Self::Jge),
            "jle" | "jng" => Some(Self::Jle),
            "jg" | "jnle" => Some(Self::Jg),
            _ => None,
        }
    }

    pub const fn jcc_code(self) -> Option<u8> {
        let v = self as u8;
        if v >= 0x10 {
            Some(v & 0x0F)
        } else {
            None
        }
    }
}

/// Lowered x86-64 machine code + metadata.
#[derive(Debug, Clone)]
pub struct LoweredX86_64 {
    pub arch: Arch,
    pub code: Vec<u8>,
    pub lds_bytes: u32,
    pub kernarg_size: u32,
    pub kernel_flags: u16,
}

/// Two-pass lowering of x86-64 `spasm` bytecode -> raw machine bytes with resolved rel32 labels.
pub fn lower_detailed(bytecode: &[u8]) -> Result<LoweredX86_64, IsaError> {
    let decoded = decode_bytecode(bytecode)?;
    if !decoded.arch.is_x86_64() {
        return Err(IsaError::UnsupportedArch(decoded.arch as u32));
    }

    // Pass 1: record byte offsets of all labels.
    let mut label_offsets: HashMap<u32, usize> = HashMap::new();
    let mut byte_off = 0usize;
    for &op in &decoded.ops {
        match op {
            Op::Label(id) => {
                if label_offsets.insert(id, byte_off).is_some() {
                    return Err(IsaError::InvalidBytecode("duplicate label in x86-64 bytecode"));
                }
            }
            Op::X86_64Raw { len, .. } => {
                byte_off += len as usize;
            }
            Op::X86_64Branch { kind, .. } => {
                let bk = BranchKind::from_u8(kind)
                    .ok_or(IsaError::InvalidBytecode("invalid x86-64 branch kind"))?;
                byte_off += encode::branch_encoded_len(bk);
            }
            _ => {
                return Err(IsaError::InvalidBytecode(
                    "non-x86-64 op in x86-64 bytecode",
                ));
            }
        }
    }

    // Pass 2: emit bytes and resolve relative branches.
    let mut code = Vec::with_capacity(byte_off);
    for &op in &decoded.ops {
        match op {
            Op::Label(_) => {}
            Op::X86_64Raw { bytes, len } => {
                code.extend_from_slice(&bytes[..len as usize]);
            }
            Op::X86_64Branch { kind, label } => {
                let bk = BranchKind::from_u8(kind)
                    .ok_or(IsaError::InvalidBytecode("invalid x86-64 branch kind"))?;
                let &target = label_offsets
                    .get(&label)
                    .ok_or(IsaError::InvalidBytecode("unresolved x86-64 branch label"))?;
                let next_ip = code.len() + encode::branch_encoded_len(bk);
                let delta = (target as isize) - (next_ip as isize);
                let rel32 = i32::try_from(delta)
                    .map_err(|_| IsaError::InvalidInstruction("x86-64 branch target out of rel32 range"))?;
                encode::emit_branch_bytes(bk, rel32, &mut code);
            }
            _ => unreachable!(),
        }
    }

    Ok(LoweredX86_64 {
        arch: decoded.arch,
        code,
        lds_bytes: decoded.lds_bytes,
        kernarg_size: decoded.kernarg_size,
        kernel_flags: decoded.flags,
    })
}

/// Clean diagnostic disassembler for x86-64 machine code emitted by `spasm`.
pub fn disassemble_to_string(code: &[u8]) -> Result<String, IsaError> {
    let mut out = String::new();
    let mut pos = 0usize;
    while pos < code.len() {
        let start = pos;
        let text = decode_one(code, &mut pos);
        let hex: String = code[start..pos]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(out, "  {start:04x}:  {text:<44} ; {hex}");
    }
    Ok(out)
}

fn decode_modrm(code: &[u8], pos: &mut usize, rex_x: u8, rex_b: u8, evex_x: bool) -> Option<(u8, String)> {
    let m = *code.get(*pos)?;
    *pos += 1;
    let mod_bits = m >> 6;
    let reg = (m >> 3) & 7;
    let rm = m & 7;
    if mod_bits == 3 {
        let r = rm | (rex_b << 3) | (if evex_x { rex_x << 4 } else { 0 });
        return Some((reg, format!("__REG:{r}")));
    }
    let (base_opt, idx_opt, force_disp32) = if rm == 4 {
        let sib = *code.get(*pos)?;
        *pos += 1;
        let scale = 1u8 << (sib >> 6);
        let idx = ((sib >> 3) & 7) | (rex_x << 3);
        let base = (sib & 7) | (rex_b << 3);
        let idx_o = if idx == 4 { None } else { Some((idx, scale)) };
        if mod_bits == 0 && (base & 7) == 5 {
            (None, idx_o, true)
        } else {
            (Some(base), idx_o, false)
        }
    } else if mod_bits == 0 && rm == 5 {
        let disp = read_i32_le(code, pos)?;
        return Some((reg, format!("[rip + {disp:#x}]")));
    } else {
        (Some(rm | (rex_b << 3)), None, false)
    };

    let disp: i32 = if force_disp32 || mod_bits == 2 {
        read_i32_le(code, pos)?
    } else if mod_bits == 1 {
        let d = *code.get(*pos)? as i8;
        *pos += 1;
        d as i32
    } else {
        0
    };

    let mut parts = Vec::new();
    if let Some(b) = base_opt {
        parts.push(Gpr::from_u8(b).unwrap().name(GprSize::B64).to_owned());
    }
    if let Some((ix, sc)) = idx_opt {
        let nm = Gpr::from_u8(ix).unwrap().name(GprSize::B64);
        if sc == 1 {
            parts.push(nm.to_owned());
        } else {
            parts.push(format!("{nm}*{sc}"));
        }
    }
    let mut mem = String::from("[");
    mem.push_str(&parts.join(" + "));
    if disp != 0 || parts.is_empty() {
        if parts.is_empty() {
            let _ = write!(mem, "{disp:#x}");
        } else if disp > 0 {
            let _ = write!(mem, " + {disp:#x}");
        } else {
            let _ = write!(mem, " - {:#x}", -(disp as i64));
        }
    }
    mem.push(']');
    Some((reg, mem))
}

fn read_i32_le(code: &[u8], pos: &mut usize) -> Option<i32> {
    let s = code.get(*pos..*pos + 4)?;
    *pos += 4;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn fmt_rm_gpr(rm_str: &str, sz: GprSize) -> String {
    if let Some(r) = rm_str.strip_prefix("__REG:") {
        let idx: u8 = r.parse().unwrap_or(0) & 15;
        Gpr::from_u8(idx).unwrap().name(sz).to_owned()
    } else {
        rm_str.to_owned()
    }
}

fn fmt_rm_vec(rm_str: &str, width: VecWidth) -> String {
    if let Some(r) = rm_str.strip_prefix("__REG:") {
        let idx: u8 = r.parse().unwrap_or(0);
        format!("{}{idx}", width.prefix())
    } else {
        rm_str.to_owned()
    }
}

fn jcc_name(cc: u8) -> &'static str {
    match cc & 0xF {
        0x0 => "jo",
        0x1 => "jno",
        0x2 => "jb",
        0x3 => "jae",
        0x4 => "je",
        0x5 => "jne",
        0x6 => "jbe",
        0x7 => "ja",
        0x8 => "js",
        0x9 => "jns",
        0xC => "jl",
        0xD => "jge",
        0xE => "jle",
        0xF => "jg",
        _ => "jcc",
    }
}

fn decode_one(code: &[u8], pos: &mut usize) -> String {
    let start = *pos;
    let b0 = code[*pos];

    // 1) VEX / EVEX
    if b0 == 0xC5 || b0 == 0xC4 || b0 == 0x62 {
        if let Some(s) = decode_vex_evex(code, pos) {
            return s;
        }
        *pos = start + 1;
        return format!(".byte 0x{b0:02x}");
    }

    // 2) Legacy prefixes (66 / F3 / REX)
    let mut p66 = false;
    let mut pf3 = false;
    let mut rex = 0u8;
    while *pos < code.len() {
        let b = code[*pos];
        if b == 0x66 {
            p66 = true;
            *pos += 1;
        } else if b == 0xF3 {
            pf3 = true;
            *pos += 1;
        } else if (0x40..=0x4F).contains(&b) {
            rex = b;
            *pos += 1;
            break;
        } else {
            break;
        }
    }
    if *pos >= code.len() {
        *pos = start + 1;
        return format!(".byte 0x{b0:02x}");
    }
    let op = code[*pos];
    *pos += 1;

    let rex_w = (rex & 8) != 0;
    let rex_r = (rex >> 2) & 1;
    let rex_x = (rex >> 1) & 1;
    let rex_b = rex & 1;
    let gsz = if rex_w {
        GprSize::B64
    } else if p66 {
        GprSize::B16
    } else {
        GprSize::B32
    };

    match op {
        0x90 if rex == 0 => return "nop".into(),
        0xC3 => return "ret".into(),
        0x50..=0x57 => {
            let g = Gpr::from_u8((op & 7) | (rex_b << 3)).unwrap();
            return format!("push {}", g.name(GprSize::B64));
        }
        0x58..=0x5F => {
            let g = Gpr::from_u8((op & 7) | (rex_b << 3)).unwrap();
            return format!("pop {}", g.name(GprSize::B64));
        }
        0xE8 | 0xE9 => {
            if let Some(rel) = read_i32_le(code, pos) {
                let target = (*pos as isize) + (rel as isize);
                let mn = if op == 0xE8 { "call" } else { "jmp" };
                return format!("{mn} 0x{target:x}");
            }
        }
        0xB8..=0xBF => {
            let g = Gpr::from_u8((op & 7) | (rex_b << 3)).unwrap();
            if rex_w {
                if let Some(s) = code.get(*pos..*pos + 8) {
                    *pos += 8;
                    let v = u64::from_le_bytes(s.try_into().unwrap());
                    return format!("mov {}, 0x{v:x}", g.name(GprSize::B64));
                }
            } else if let Some(v) = read_i32_le(code, pos) {
                return format!("mov {}, 0x{:x}", g.name(GprSize::B32), v as u32);
            }
        }
        0x88 | 0x89 | 0x8A | 0x8B | 0x8D | 0x63 => {
            let sz = if op == 0x88 || op == 0x8A { GprSize::B8 } else { gsz };
            if let Some((reg_lo, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                let r = Gpr::from_u8(reg_lo | (rex_r << 3)).unwrap();
                let rm = fmt_rm_gpr(&rm_s, if op == 0x63 { GprSize::B32 } else { sz });
                return match op {
                    0x88 | 0x89 => format!("mov {rm}, {}", r.name(sz)),
                    0x8A | 0x8B => format!("mov {}, {rm}", r.name(sz)),
                    0x8D => format!("lea {}, {rm}", r.name(sz)),
                    _ => format!("movsxd {}, {rm}", r.name(GprSize::B64)),
                };
            }
        }
        0xC7 => {
            if let Some((0, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                if let Some(imm) = read_i32_le(code, pos) {
                    return format!("mov {}, {imm:#x}", fmt_rm_gpr(&rm_s, gsz));
                }
            }
        }
        0x00..=0x3B if (op & 7) <= 3 => {
            let alu = ["add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"][(op >> 3) as usize];
            let sz = if (op & 1) == 0 { GprSize::B8 } else { gsz };
            if let Some((reg_lo, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                let r = Gpr::from_u8(reg_lo | (rex_r << 3)).unwrap();
                let rm = fmt_rm_gpr(&rm_s, sz);
                if (op & 2) == 0 {
                    return format!("{alu} {rm}, {}", r.name(sz));
                } else {
                    return format!("{alu} {}, {rm}", r.name(sz));
                }
            }
        }
        0x81 | 0x83 => {
            if let Some((ext, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                let alu = ["add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"][ext as usize];
                let imm = if op == 0x83 {
                    let v = code.get(*pos).map(|&b| b as i8 as i32);
                    if v.is_some() { *pos += 1; }
                    v
                } else {
                    read_i32_le(code, pos)
                };
                if let Some(imm) = imm {
                    return format!("{alu} {}, {imm:#x}", fmt_rm_gpr(&rm_s, gsz));
                }
            }
        }
        0x84 | 0x85 => {
            let sz = if op == 0x84 { GprSize::B8 } else { gsz };
            if let Some((reg_lo, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                let r = Gpr::from_u8(reg_lo | (rex_r << 3)).unwrap();
                return format!("test {}, {}", fmt_rm_gpr(&rm_s, sz), r.name(sz));
            }
        }
        0xC0 | 0xC1 => {
            let sz = if op == 0xC0 { GprSize::B8 } else { gsz };
            if let Some((ext, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                if let Some(&imm) = code.get(*pos) {
                    *pos += 1;
                    let mn = match ext {
                        4 => "shl",
                        5 => "shr",
                        7 => "sar",
                        _ => "shift",
                    };
                    return format!("{mn} {}, {imm}", fmt_rm_gpr(&rm_s, sz));
                }
            }
        }
        0x0F => {
            if let Some(&op2) = code.get(*pos) {
                *pos += 1;
                match op2 {
                    0x80..=0x8F => {
                        if let Some(rel) = read_i32_le(code, pos) {
                            let target = (*pos as isize) + (rel as isize);
                            return format!("{} 0x{target:x}", jcc_name(op2));
                        }
                    }
                    0xAF => {
                        if let Some((reg_lo, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                            let r = Gpr::from_u8(reg_lo | (rex_r << 3)).unwrap();
                            return format!("imul {}, {}", r.name(gsz), fmt_rm_gpr(&rm_s, gsz));
                        }
                    }
                    0x40..=0x4F => {
                        if let Some((reg_lo, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                            let r = Gpr::from_u8(reg_lo | (rex_r << 3)).unwrap();
                            let cc = &jcc_name(op2)[1..];
                            return format!("cmov{cc} {}, {}", r.name(gsz), fmt_rm_gpr(&rm_s, gsz));
                        }
                    }
                    0xB6 | 0xB7 | 0xBE | 0xBF => {
                        if let Some((reg_lo, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                            let r = Gpr::from_u8(reg_lo | (rex_r << 3)).unwrap();
                            let mn = if op2 < 0xBE { "movzx" } else { "movsx" };
                            let ssz = if (op2 & 1) == 0 { GprSize::B8 } else { GprSize::B16 };
                            return format!("{mn} {}, {}", r.name(gsz), fmt_rm_gpr(&rm_s, ssz));
                        }
                    }
                    0xB8 | 0xBC | 0xBD if pf3 => {
                        if let Some((reg_lo, rm_s)) = decode_modrm(code, pos, rex_x, rex_b, false) {
                            let r = Gpr::from_u8(reg_lo | (rex_r << 3)).unwrap();
                            let mn = match op2 {
                                0xB8 => "popcnt",
                                0xBD => "lzcnt",
                                _ => "tzcnt",
                            };
                            return format!("{mn} {}, {}", r.name(gsz), fmt_rm_gpr(&rm_s, gsz));
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }

    *pos = start + 1;
    format!(".byte 0x{b0:02x}")
}

fn decode_vex_evex(code: &[u8], pos: &mut usize) -> Option<String> {
    let b0 = *code.get(*pos)?;
    let (is_evex, map, pp, ll, w, r, rp, x, b, vvvv, aaa, z, bcast) = match b0 {
        0xC5 => {
            let p1 = *code.get(*pos + 1)?;
            *pos += 2;
            let r = (!p1 >> 7) & 1;
            let vvvv = (!p1 >> 3) & 0xF;
            let l = (p1 >> 2) & 1;
            let pp = p1 & 3;
            (false, 1u8, pp, l, 0u8, r, 0u8, 0u8, 0u8, vvvv, 0u8, false, false)
        }
        0xC4 => {
            let p1 = *code.get(*pos + 1)?;
            let p2 = *code.get(*pos + 2)?;
            *pos += 3;
            let r = (!p1 >> 7) & 1;
            let x = (!p1 >> 6) & 1;
            let b = (!p1 >> 5) & 1;
            let map = p1 & 0x1F;
            let w = (p2 >> 7) & 1;
            let vvvv = (!p2 >> 3) & 0xF;
            let l = (p2 >> 2) & 1;
            let pp = p2 & 3;
            (false, map, pp, l, w, r, 0u8, x, b, vvvv, 0u8, false, false)
        }
        0x62 => {
            let p0 = *code.get(*pos + 1)?;
            let p1 = *code.get(*pos + 2)?;
            let p2 = *code.get(*pos + 3)?;
            *pos += 4;
            let r = (!p0 >> 7) & 1;
            let x = (!p0 >> 6) & 1;
            let b = (!p0 >> 5) & 1;
            let rp = (!p0 >> 4) & 1;
            let map = p0 & 7;
            let w = (p1 >> 7) & 1;
            let v_lo = (!p1 >> 3) & 0xF;
            let pp = p1 & 3;
            let z = (p2 >> 7) != 0;
            let ll = (p2 >> 5) & 3;
            let bcast = ((p2 >> 4) & 1) != 0;
            let vp = (!p2 >> 3) & 1;
            let aaa = p2 & 7;
            (true, map, pp, ll, w, r, rp, x, b, v_lo | (vp << 4), aaa, z, bcast)
        }
        _ => return None,
    };

    let op = *code.get(*pos)?;
    *pos += 1;

    if !is_evex && map == 1 && pp == 0 && ll == 0 && op == 0x77 {
        return Some("vzeroupper".into());
    }

    let (reg_lo, rm_s) = decode_modrm(code, pos, x, b, is_evex)?;
    let reg = reg_lo | (r << 3) | (rp << 4);
    let width = match ll {
        0 => VecWidth::Xmm,
        1 => VecWidth::Ymm,
        _ => VecWidth::Zmm,
    };

    let mut kdec = String::new();
    if aaa != 0 {
        let _ = write!(kdec, "{{k{aaa}}}");
        if z {
            kdec.push_str("{z}");
        }
    }
    let bdec = if bcast { "{1toN}" } else { "" };

    // Opmask kmovw/d/q
    if !is_evex && map == 1 && matches!(op, 0x90..=0x93) {
        let gsz = if w != 0 { GprSize::B64 } else { GprSize::B32 };
        let mn = match (pp, w) {
            (0, 0) => "kmovw",
            (3, 0) | (1, 1) => "kmovd",
            _ => "kmovq",
        };
        return match op {
            0x92 => Some(format!("{mn} k{}, {}", reg & 7, fmt_rm_gpr(&rm_s, gsz))),
            0x93 => Some(format!(
                "{mn} {}, k{}",
                Gpr::from_u8(reg & 15).unwrap().name(gsz),
                rm_s.strip_prefix("__REG:").unwrap_or("0")
            )),
            0x90 => Some(format!("{mn} k{}, {rm_s}", reg & 7)),
            _ => Some(format!("{mn} {rm_s}, k{}", reg & 7)),
        };
    }

    let dname = format!("{}{reg}{kdec}", width.prefix());
    let s1name = format!("{}{vvvv}", width.prefix());
    let rm_vec = format!("{}{bdec}", fmt_rm_vec(&rm_s, width));

    match (map, pp, op) {
        (1, 0, 0x10) => Some(format!("vmovups {dname}, {rm_vec}")),
        (1, 0, 0x11) => Some(format!("vmovups {rm_vec}{kdec}, {}{reg}", width.prefix())),
        (1, 0, 0x28) => Some(format!("vmovaps {dname}, {rm_vec}")),
        (1, 0, 0x29) => Some(format!("vmovaps {rm_vec}{kdec}, {}{reg}", width.prefix())),
        (1, 2, 0x10) => Some(format!("vmovss xmm{reg}{kdec}, {rm_vec}")),
        (1, 2, 0x11) => Some(format!("vmovss {rm_vec}{kdec}, xmm{reg}")),
        (1, 2, 0x6F) | (1, 3, 0x6F) => {
            let mn = if !is_evex { "vmovdqu" } else if pp == 2 { if w == 0 { "vmovdqu32" } else { "vmovdqu64" } } else if w == 0 { "vmovdqu8" } else { "vmovdqu16" };
            Some(format!("{mn} {dname}, {rm_vec}"))
        }
        (1, 2, 0x7F) | (1, 3, 0x7F) => {
            let mn = if !is_evex { "vmovdqu" } else if pp == 2 { if w == 0 { "vmovdqu32" } else { "vmovdqu64" } } else if w == 0 { "vmovdqu8" } else { "vmovdqu16" };
            Some(format!("{mn} {rm_vec}{kdec}, {}{reg}", width.prefix()))
        }
        (1, 0, 0x58) => Some(format!("vaddps {dname}, {s1name}, {rm_vec}")),
        (1, 0, 0x5C) => Some(format!("vsubps {dname}, {s1name}, {rm_vec}")),
        (1, 0, 0x59) => Some(format!("vmulps {dname}, {s1name}, {rm_vec}")),
        (1, 0, 0x5E) => Some(format!("vdivps {dname}, {s1name}, {rm_vec}")),
        (1, 0, 0x5D) => Some(format!("vminps {dname}, {s1name}, {rm_vec}")),
        (1, 0, 0x5F) => Some(format!("vmaxps {dname}, {s1name}, {rm_vec}")),
        (1, 0, 0x57) => Some(format!("vxorps {dname}, {s1name}, {rm_vec}")),
        (1, 0, 0x51) => Some(format!("vsqrtps {dname}, {rm_vec}")),
        (1, 2, 0x58) => Some(format!("vaddss xmm{reg}{kdec}, xmm{vvvv}, {}", fmt_rm_vec(&rm_s, VecWidth::Xmm))),
        (1, 2, 0x59) => Some(format!("vmulss xmm{reg}{kdec}, xmm{vvvv}, {}", fmt_rm_vec(&rm_s, VecWidth::Xmm))),
        (1, 2, 0x51) => Some(format!("vsqrtss xmm{reg}{kdec}, xmm{vvvv}, {}", fmt_rm_vec(&rm_s, VecWidth::Xmm))),
        (1, 3, 0x7C) => Some(format!("vhaddps {dname}, {s1name}, {rm_vec}")),
        (2, 1, 0x18) => Some(format!("vbroadcastss {dname}, {}", fmt_rm_vec(&rm_s, VecWidth::Xmm))),
        (2, 1, 0xB8) => Some(format!("vfmadd231ps {dname}, {s1name}, {rm_vec}")),
        (2, 1, 0xA8) => Some(format!("vfmadd213ps {dname}, {s1name}, {rm_vec}")),
        (2, 1, 0x98) => Some(format!("vfmadd132ps {dname}, {s1name}, {rm_vec}")),
        (2, 1, 0x50) => Some(format!("vpdpbusd {dname}, {s1name}, {rm_vec}")),
        (2, 2, 0x52) => Some(format!("vdpbf16ps {dname}, {s1name}, {rm_vec}")),
        (2, 1, 0x4C) => Some(format!("vrcp14ps {dname}, {rm_vec}")),
        (2, 1, 0x4E) => Some(format!("vrsqrt14ps {dname}, {rm_vec}")),
        (1, 0, 0xC6) => {
            let imm = *code.get(*pos)?;
            *pos += 1;
            Some(format!("vshufps {dname}, {s1name}, {rm_vec}, 0x{imm:02x}"))
        }
        (1, 0, 0xC2) => {
            let imm = *code.get(*pos)?;
            *pos += 1;
            if is_evex {
                Some(format!("vcmpps k{}{kdec}, {s1name}, {rm_vec}, {imm}", reg & 7))
            } else {
                Some(format!("vcmpps {dname}, {s1name}, {rm_vec}, {imm}"))
            }
        }
        (3, 1, 0x19) | (3, 1, 0x1B) => {
            let imm = *code.get(*pos)?;
            *pos += 1;
            let mn = if !is_evex { "vextractf128" } else if op == 0x19 { "vextractf32x4" } else { "vextractf32x8" };
            let dw = if op == 0x1B { VecWidth::Ymm } else { VecWidth::Xmm };
            Some(format!("{mn} {}{kdec}, {}{reg}, {imm}", fmt_rm_vec(&rm_s, dw), width.prefix()))
        }
        _ => Some(format!(
            "{} map={map} pp={pp} w={w} op=0x{op:02x} {dname}, {s1name}, {rm_vec}",
            if is_evex { "evex" } else { "vex" }
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{assemble, assemble_with_options, disassemble_bytecode, lower_detailed, Pack, PackCodec};

    fn asm_bytes(src: &str) -> Vec<u8> {
        let bc = assemble(src, None).expect("assemble failed");
        let l = lower_detailed(&bc).expect("lower failed");
        assert!(l.arch.is_x86_64());
        l.code
    }

    #[test]
    fn x86_64_golden_scalar_and_branches() {
        let code = asm_bytes(
            "
            .arch x86_64
                push rbp
                mov  rbp, rsp
                mov  rax, [rdi + 0x10]
                lea  r12, [rax + rsi*4 + 0x20]
                add  ecx, 1
                cmp  ecx, edx
                jl   done
                xor  eax, eax
            done:
                pop  rbp
                ret
            ",
        );
        // Verify exact x86-64 encodings:
        // push rbp = 55
        // mov rbp, rsp = 48 89 e5
        // mov rax, [rdi + 0x10] = 48 8b 47 10
        // lea r12, [rax + rsi*4 + 0x20] = 4c 8d 64 b0 20
        // add ecx, 1 = 83 c1 01
        // cmp ecx, edx = 39 d1
        // jl done (rel32 = +2, skipping xor eax, eax) = 0f 8c 02 00 00 00
        // xor eax, eax = 31 c0
        // pop rbp = 5d
        // ret = c3
        let expected: &[u8] = &[
            0x55,
            0x48, 0x89, 0xE5,
            0x48, 0x8B, 0x47, 0x10,
            0x4C, 0x8D, 0x64, 0xB0, 0x20,
            0x83, 0xC1, 0x01,
            0x39, 0xD1,
            0x0F, 0x8C, 0x02, 0x00, 0x00, 0x00,
            0x31, 0xC0,
            0x5D,
            0xC3,
        ];
        assert_eq!(code.as_slice(), expected);
    }

    #[test]
    fn x86_64_golden_avx2_and_avx512_encodings() {
        let bc = assemble(
            "
            .arch x86_64_avx512
                vmovups     ymm0, [rdi]
                vfmadd231ps ymm0, ymm1, ymm2
                vmovups     zmm16{k1}{z}, [rsi]
                vfmadd231ps zmm16{k1}, zmm17, [rdx]{1to16}
                vpdpbusd    zmm0, zmm1, zmm2
                vdpbf16ps   zmm3, zmm4, zmm5
                kmovw       k1, eax
                vzeroupper
                ret
            ",
            None,
        )
        .expect("assemble avx512 failed");
        let l = lower_detailed(&bc).expect("lower failed");
        // Verify exact key instruction prefixes & opcodes:
        // vmovups ymm0, [rdi] = c5 fc 10 07
        assert_eq!(&l.code[0..4], &[0xC5, 0xFC, 0x10, 0x07]);
        // vfmadd231ps ymm0, ymm1, ymm2 = c4 e2 75 b8 c2
        assert_eq!(&l.code[4..9], &[0xC4, 0xE2, 0x75, 0xB8, 0xC2]);
        // vmovups zmm16{k1}{z}, [rsi] = 62 e1 7c c9 10 06
        assert_eq!(&l.code[9..15], &[0x62, 0xE1, 0x7C, 0xC9, 0x10, 0x06]);
        // vfmadd231ps zmm16{k1}, zmm17, [rdx]{1to16} = 62 e2 75 51 b8 02
        assert_eq!(&l.code[15..21], &[0x62, 0xE2, 0x75, 0x51, 0xB8, 0x02]);
        // vpdpbusd zmm0, zmm1, zmm2 = 62 f2 75 48 50 c2
        assert_eq!(&l.code[21..27], &[0x62, 0xF2, 0x75, 0x48, 0x50, 0xC2]);
        // vdpbf16ps zmm3, zmm4, zmm5 = 62 f2 5e 48 52 dd
        assert_eq!(&l.code[27..33], &[0x62, 0xF2, 0x5E, 0x48, 0x52, 0xDD]);
        // kmovw k1, eax = c5 f8 92 c8
        assert_eq!(&l.code[33..37], &[0xC5, 0xF8, 0x92, 0xC8]);
        // vzeroupper = c5 f8 77, ret = c3
        assert_eq!(&l.code[37..41], &[0xC5, 0xF8, 0x77, 0xC3]);

        let dis = disassemble_bytecode(&bc).expect("disassemble failed");
        assert!(dis.contains("vmovups"));
        assert!(dis.contains("vfmadd231ps"));
        assert!(dis.contains("vpdpbusd"));
        assert!(dis.contains("vdpbf16ps"));
        assert!(dis.contains("kmovw"));
        assert!(dis.contains("vzeroupper"));
    }

    #[test]
    fn x86_64_preprocessor_predefines_and_pack_overlay() {
        let src = "
            .arch x86_64_avx512
            .ifdef __X86_64__
              .ifdef __AVX512__
                mov eax, 512
              .else
                mov eax, 64
              .endif
            .endif
            ret
        ";
        let code = asm_bytes(src);
        // mov eax, 512 (0x200) = b8 00 02 00 00; ret = c3
        assert_eq!(code, vec![0xB8, 0x00, 0x02, 0x00, 0x00, 0xC3]);

        // Verify SPPACK overlay resolution for x86-64 AVX2 vs AVX-512
        let tmp = std::env::temp_dir().join(format!("spasm_x86_pack_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("cpu/x86_64/avx2")).unwrap();
        std::fs::create_dir_all(tmp.join("cpu/x86_64/avx512")).unwrap();
        std::fs::write(tmp.join("cpu/x86_64/avx2/k.spasm"), ".arch x86_64_avx2\nmov eax, 2\nret\n").unwrap();
        std::fs::write(tmp.join("cpu/x86_64/avx512/k.spasm"), ".arch x86_64_avx512\nmov eax, 5\nret\n").unwrap();
        let blob = Pack::pack_dir(&tmp, PackCodec::Lz4, true).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
        let pack = Pack::from_bytes(blob).unwrap();
        let bc2 = pack.assemble_kernel(Arch::X86_64Avx2, "k.spasm", None).unwrap();
        let bc5 = pack.assemble_kernel(Arch::X86_64Avx512, "k.spasm", None).unwrap();
        assert_eq!(lower_detailed(&bc2).unwrap().code, vec![0xB8, 2, 0, 0, 0, 0xC3]);
        assert_eq!(lower_detailed(&bc5).unwrap().code, vec![0xB8, 5, 0, 0, 0, 0xC3]);

        // Explicit arch override via assemble_with_options
        let bc_ovr = assemble_with_options(
            "mov eax, 7\nret\n",
            Some(Arch::X86_64Baseline),
            &[],
            |_| Err("no includes".into()),
        )
        .unwrap();
        assert_eq!(lower_detailed(&bc_ovr).unwrap().code, vec![0xB8, 7, 0, 0, 0, 0xC3]);
    }
}
