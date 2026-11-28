//! Table-driven RDNA4 (GFX12) disassembler built from the exact same `ISA_TABLE`
//! used by the encoder.

use crate::rdna4::operand::{
    format_scalar_range, format_scalar_reg, format_vgpr_range, Scope, Src, SGPR_NULL, SRC_LITERAL,
};
use crate::rdna4::table::{lookup, Format};
use crate::IsaError;

/// A single decoded GFX12 instruction with its byte offset, raw words, and native assembly text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedInst {
    pub byte_offset: usize,
    pub words: Vec<u32>,
    pub text: String,
}

fn sign_extend_24(v: u32) -> i32 {
    let raw = (v & 0x00FF_FFFF) as i32;
    if (raw & 0x0080_0000) != 0 {
        raw | !0x00FF_FFFF
    } else {
        raw
    }
}

/// Disassemble a slice of GFX12 32-bit machine words into native assembly lines.
pub fn disassemble(words: &[u32]) -> Result<Vec<DecodedInst>, IsaError> {
    let mut out = Vec::new();
    let mut i = 0;

    while i < words.len() {
        let start = i;
        let w0 = words[i];
        i += 1;

        let text = if (w0 & 0xFF80_0000) == 0xBF80_0000 {
            // SOPP (32-bit)
            let op = ((w0 >> 16) & 0x7F) as u16;
            let imm = (w0 & 0xFFFF) as u16;
            match lookup(Format::Sopp, op) {
                Some(d) if d.mnemonic == "s_endpgm" && imm == 0 => "s_endpgm".to_string(),
                Some(d) if d.mnemonic == "s_code_end" && imm == 0 => "s_code_end".to_string(),
                Some(d) if d.is_branch => {
                    let rel = imm as i16;
                    let target = ((start as isize + 1) + rel as isize) * 4;
                    format!("{} {:+} ; -> 0x{:x}", d.mnemonic, rel, target.max(0))
                }
                Some(d) => format!("{} 0x{:x}", d.mnemonic, imm),
                None => format!(".long 0x{w0:08x} ; unknown SOPP op 0x{op:02x}"),
            }
        } else if (w0 & 0xFF80_0000) == 0xBF00_0000 {
            // SOPC (32-bit + optional literal)
            let op = ((w0 >> 16) & 0x7F) as u16;
            let ssrc1 = ((w0 >> 8) & 0xFF) as u16;
            let ssrc0 = (w0 & 0xFF) as u16;
            let lit = if ssrc0 == SRC_LITERAL || ssrc1 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated SOPC literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup(Format::Sopc, op) {
                Some(d) => format!(
                    "{} {}, {}",
                    d.mnemonic,
                    Src::format_code(ssrc0, lit),
                    Src::format_code(ssrc1, lit)
                ),
                None => format!(".long 0x{w0:08x} ; unknown SOPC op 0x{op:02x}"),
            }
        } else if (w0 & 0xFF80_0000) == 0xBE80_0000 {
            // SOP1 (32-bit + optional literal)
            let sdst = ((w0 >> 16) & 0x7F) as u8;
            let op = ((w0 >> 8) & 0xFF) as u16;
            let ssrc0 = (w0 & 0xFF) as u16;
            let lit = if ssrc0 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated SOP1 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup(Format::Sop1, op) {
                Some(d) if d.dst_regs == 0 => {
                    format!("{} {}", d.mnemonic, Src::format_code(ssrc0, lit))
                }
                Some(d) => {
                    let dst_str = format_scalar_range(sdst, d.dst_regs);
                    let src_str = if d.src_regs > 1 && ssrc0 <= 105 {
                        format_scalar_range(ssrc0 as u8, d.src_regs)
                    } else {
                        Src::format_code(ssrc0, lit)
                    };
                    format!("{} {}, {}", d.mnemonic, dst_str, src_str)
                }
                None => format!(".long 0x{w0:08x} ; unknown SOP1 op 0x{op:02x}"),
            }
        } else if (w0 & 0xC000_0000) == 0x8000_0000 {
            // SOP2 (32-bit + optional literal)
            let op = ((w0 >> 23) & 0x7F) as u16;
            let sdst = ((w0 >> 16) & 0x7F) as u8;
            let ssrc1 = ((w0 >> 8) & 0xFF) as u16;
            let ssrc0 = (w0 & 0xFF) as u16;
            let lit = if ssrc0 == SRC_LITERAL || ssrc1 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated SOP2 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup(Format::Sop2, op) {
                Some(d) => format!(
                    "{} {}, {}, {}",
                    d.mnemonic,
                    format_scalar_reg(sdst),
                    Src::format_code(ssrc0, lit),
                    Src::format_code(ssrc1, lit)
                ),
                None => format!(".long 0x{w0:08x} ; unknown SOP2 op 0x{op:02x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x3D << 26) {
            // SMEM (64-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated SMEM word 1"))?;
            i += 1;
            let op = ((w0 >> 13) & 0x3F) as u16;
            let sdata = ((w0 >> 6) & 0x7F) as u8;
            let sbase = ((w0 & 0x3F) << 1) as u8;
            let scope = Scope::from_u8(((w0 >> 21) & 0x3) as u8).unwrap_or(Scope::Cu);
            let soffset = ((w1 >> 25) & 0x7F) as u8;
            let offset = sign_extend_24(w1);
            match lookup(Format::Smem, op) {
                Some(d) => {
                    let mut s = format!(
                        "{} {}, {}, ",
                        d.mnemonic,
                        format_scalar_range(sdata, d.dst_regs),
                        format_scalar_range(sbase, 2)
                    );
                    if soffset == SGPR_NULL {
                        s.push_str(&format!("0x{:x}", offset));
                    } else {
                        s.push_str(&format!("{} offset:0x{:x}", format_scalar_reg(soffset), offset));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown SMEM op 0x{op:02x}"),
            }
        } else if (w0 & 0xFE00_0000) == (0x3F << 25) {
            // VOP1 (32-bit + optional literal)
            let vdst = ((w0 >> 17) & 0xFF) as u8;
            let op = ((w0 >> 9) & 0xFF) as u16;
            let src0 = (w0 & 0x1FF) as u16;
            let lit = if src0 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP1 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup(Format::Vop1, op) {
                Some(d) if d.num_srcs == 0 => d.mnemonic.to_string(),
                Some(d) if d.mnemonic == "v_readfirstlane_b32" => {
                    format!("{} {}, {}", d.mnemonic, format_scalar_reg(vdst), Src::format_code(src0, lit))
                }
                Some(d) => format!("{} v{}, {}", d.mnemonic, vdst, Src::format_code(src0, lit)),
                None => format!(".long 0x{w0:08x} ; unknown VOP1 op 0x{op:02x}"),
            }
        } else if (w0 & 0xFE00_0000) == (0x3E << 25) {
            // VOPC (32-bit + optional literal)
            let op = ((w0 >> 17) & 0xFF) as u16;
            let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
            let src0 = (w0 & 0x1FF) as u16;
            let lit = if src0 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOPC literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup(Format::Vopc, op) {
                Some(d) => format!(
                    "{} vcc_lo, {}, v{}",
                    d.mnemonic,
                    Src::format_code(src0, lit),
                    vsrc1
                ),
                None => format!(".long 0x{w0:08x} ; unknown VOPC op 0x{op:02x}"),
            }
        } else if (w0 & 0x8000_0000) == 0 {
            // VOP2 (32-bit + optional literal)
            let op = ((w0 >> 25) & 0x3F) as u16;
            let vdst = ((w0 >> 17) & 0xFF) as u8;
            let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
            let src0 = (w0 & 0x1FF) as u16;
            let lit = if src0 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP2 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            match lookup(Format::Vop2, op) {
                Some(d) => format!(
                    "{} v{}, {}, v{}",
                    d.mnemonic,
                    vdst,
                    Src::format_code(src0, lit),
                    vsrc1
                ),
                None => format!(".long 0x{w0:08x} ; unknown VOP2 op 0x{op:02x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x35 << 26) {
            // VOP3 / VOP3b (64-bit + optional literal)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VOP3 word 1"))?;
            i += 1;
            let op = ((w0 >> 16) & 0x3FF) as u16;
            let sdst = ((w0 >> 8) & 0x7F) as u8;
            let vdst = (w0 & 0xFF) as u8;
            let src0 = (w1 & 0x1FF) as u16;
            let src1 = ((w1 >> 9) & 0x1FF) as u16;
            let src2 = ((w1 >> 18) & 0x1FF) as u16;
            let lit = if src0 == SRC_LITERAL || src1 == SRC_LITERAL || src2 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP3 literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            if let Some(d) = lookup(Format::Vop3, op) {
                let dst_str = if d.mnemonic == "v_readlane_b32" {
                    format_scalar_reg(vdst)
                } else {
                    format!("v{vdst}")
                };
                if d.num_srcs == 2 {
                    format!(
                        "{} {}, {}, {}",
                        d.mnemonic,
                        dst_str,
                        Src::format_code(src0, lit),
                        Src::format_code(src1, lit)
                    )
                } else {
                    format!(
                        "{} {}, {}, {}, {}",
                        d.mnemonic,
                        dst_str,
                        Src::format_code(src0, lit),
                        Src::format_code(src1, lit),
                        Src::format_code(src2, lit)
                    )
                }
            } else if let Some(d) = lookup(Format::Vop3b, op) {
                format!(
                    "{} v{}, {}, {}, {}",
                    d.mnemonic,
                    vdst,
                    format_scalar_reg(sdst),
                    Src::format_code(src0, lit),
                    Src::format_code(src1, lit)
                )
            } else {
                format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VOP3 op 0x{op:03x}")
            }
        } else if (w0 & 0xFC00_0000) == (0x33 << 26) {
            // VOP3P / WMMA (64-bit + optional literal)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VOP3P word 1"))?;
            i += 1;
            let op = ((w0 >> 16) & 0x3FF) as u16;
            let vdst = (w0 & 0xFF) as u8;
            let src0 = (w1 & 0x1FF) as u16;
            let src1 = ((w1 >> 9) & 0x1FF) as u16;
            let src2 = ((w1 >> 18) & 0x1FF) as u16;
            let lit = if src0 == SRC_LITERAL || src1 == SRC_LITERAL || src2 == SRC_LITERAL {
                let v = *words
                    .get(i)
                    .ok_or(IsaError::InvalidBytecode("truncated VOP3P literal"))?;
                i += 1;
                Some(v)
            } else {
                None
            };
            if let Some(d) = lookup(Format::Wmma, op) {
                format!(
                    "{} {}, {}, {}, {}",
                    d.mnemonic,
                    format_vgpr_range(vdst, d.dst_regs),
                    format_vgpr_range(src0.saturating_sub(256) as u8, d.src_regs),
                    format_vgpr_range(src1.saturating_sub(256) as u8, d.src_regs),
                    format_vgpr_range(src2.saturating_sub(256) as u8, d.dst_regs),
                )
            } else if let Some(d) = lookup(Format::Vop3p, op) {
                format!(
                    "{} v{}, {}, {}, {}",
                    d.mnemonic,
                    vdst,
                    Src::format_code(src0, lit),
                    Src::format_code(src1, lit),
                    Src::format_code(src2, lit),
                )
            } else {
                format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VOP3P op 0x{op:03x}")
            }
        } else if (w0 & 0xFC00_0000) == (0x36 << 26) {
            // VDS / LDS (64-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VDS word 1"))?;
            i += 1;
            let op = ((w0 >> 18) & 0xFF) as u16;
            let offset = (w0 & 0xFFFF) as u16;
            let vdst = ((w1 >> 24) & 0xFF) as u8;
            let vdata = ((w1 >> 8) & 0xFF) as u8;
            let vaddr = (w1 & 0xFF) as u8;
            match lookup(Format::Vds, op) {
                Some(d) => {
                    let mut s = if d.is_store {
                        format!(
                            "{} v{}, {}",
                            d.mnemonic,
                            vaddr,
                            format_vgpr_range(vdata, d.src_regs)
                        )
                    } else if d.num_srcs == 2 {
                        format!(
                            "{} {}, v{}, v{}",
                            d.mnemonic,
                            format_vgpr_range(vdst, d.dst_regs),
                            vaddr,
                            vdata
                        )
                    } else {
                        format!(
                            "{} {}, v{}",
                            d.mnemonic,
                            format_vgpr_range(vdst, d.dst_regs),
                            vaddr
                        )
                    };
                    if offset != 0 {
                        s.push_str(&format!(" offset:0x{offset:x}"));
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown VDS op 0x{op:02x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x3B << 26) {
            // VGLOBAL (96-bit)
            let w1 = *words
                .get(i)
                .ok_or(IsaError::InvalidBytecode("truncated VGLOBAL word 1"))?;
            let w2 = *words
                .get(i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VGLOBAL word 2"))?;
            i += 2;
            let op = ((w0 >> 14) & 0xFF) as u16;
            let saddr = (w0 & 0x7F) as u8;
            let vsrc = ((w1 >> 23) & 0xFF) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let vdst = (w1 & 0xFF) as u8;
            let vaddr = (w2 & 0xFF) as u8;
            let offset = sign_extend_24(w2 >> 8);
            let saddr_str = if saddr == SGPR_NULL {
                "off".to_string()
            } else {
                format_scalar_range(saddr, 2)
            };
            let vaddr_str = if saddr == SGPR_NULL {
                format_vgpr_range(vaddr, 2)
            } else {
                format!("v{vaddr}")
            };
            match lookup(Format::Vglobal, op) {
                Some(d) => {
                    let mut s = if d.is_store {
                        format!(
                            "{} {}, {}, {}",
                            d.mnemonic,
                            vaddr_str,
                            format_vgpr_range(vsrc, d.src_regs),
                            saddr_str
                        )
                    } else {
                        format!(
                            "{} {}, {}, {}",
                            d.mnemonic,
                            format_vgpr_range(vdst, d.dst_regs),
                            vaddr_str,
                            saddr_str
                        )
                    };
                    if offset != 0 {
                        s.push_str(&format!(" offset:{offset}"));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown VGLOBAL op 0x{op:02x}"
                ),
            }
        } else {
            format!(".long 0x{w0:08x} ; unknown encoding")
        };

        out.push(DecodedInst {
            byte_offset: start * 4,
            words: words[start..i].to_vec(),
            text,
        });
    }

    Ok(out)
}

/// Format disassembled instructions as a multi-line listing (stops before trailing `s_code_end` pad).
pub fn disassemble_to_string(words: &[u32], strip_code_end_pad: bool) -> Result<String, IsaError> {
    let mut insts = disassemble(words)?;
    if strip_code_end_pad {
        while insts.last().is_some_and(|d| d.text == "s_code_end") {
            insts.pop();
        }
    }
    let mut out = String::new();
    for inst in insts {
        out.push_str(&format!("{:04x}:  {}\n", inst.byte_offset, inst.text));
    }
    Ok(out)
}
