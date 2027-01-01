pub mod decode;
pub mod encode;
pub mod encode_full;
pub mod isa_gen;
pub mod operand;
pub mod table;

pub use decode::{disassemble, disassemble_to_string, DecodedInst};
pub use encode::{
    build_code_object, build_code_object_with_flags, AmdhsaKernelDescriptor, CODE_ENTRY_OFFSET,
    KERNEL_FLAG_TGID_Y, KERNEL_FLAG_TGID_Z, KERNEL_FLAG_TIDIG_SHIFT, KERNEL_FLAG_WAVE64,
    KERNEL_FLAG_WGP_MODE,
};
pub use operand::{
    Scope, Src, SGPR_EXEC_HI, SGPR_EXEC_LO, SGPR_M0, SGPR_NULL, SGPR_TTMP0, SGPR_TTMP7, SGPR_TTMP9,
    SGPR_VCC_HI, SGPR_VCC_LO,
};
pub use table::{
    lookup, lookup_mnemonic, Format, InstDesc, SmemOp, Sop1Op, Sop2Op, SopcOp, SoppOp, VdsOp,
    VglobalOp, Vop1Op, Vop2Op, Vop3Op, Vop3pOp, VopcOp, WmmaOp, ISA_TABLE,
};

use crate::{decode_bytecode, IsaError, Op};

/// Lowered RDNA4 machine code + kernel descriptor resource metadata.
#[derive(Debug, Clone)]
pub struct LoweredRdna4 {
    pub words: Vec<u32>,
    pub vgpr_count: u32,
    pub lds_bytes: u32,
    pub kernarg_size: u32,
    pub kernel_flags: u16,
}

/// Lower `spasm` bytecode to a ready-to-load RDNA4 (GFX12) code object blob.
pub fn lower_to_code_object(bytecode: &[u8]) -> Result<Vec<u8>, IsaError> {
    let l = lower_detailed(bytecode)?;
    Ok(build_code_object_with_flags(
        &l.words,
        l.vgpr_count,
        l.lds_bytes,
        l.kernarg_size,
        l.kernel_flags,
    ))
}

/// Lower `spasm` bytecode to raw GFX12 machine words + `(vgpr_count, lds_bytes, kernarg_size)`.
pub fn lower_to_words(bytecode: &[u8]) -> Result<(Vec<u32>, u32, u32, u32), IsaError> {
    let l = lower_detailed(bytecode)?;
    Ok((l.words, l.vgpr_count, l.lds_bytes, l.kernarg_size))
}

pub fn lower_detailed(bytecode: &[u8]) -> Result<LoweredRdna4, IsaError> {
    let decoded = decode_bytecode(bytecode)?;
    if !decoded.arch.is_rdna4() {
        return Err(IsaError::UnsupportedArch(decoded.arch as u32));
    }

    let mut words: Vec<u32> = Vec::with_capacity(decoded.ops.len() * 2);
    let mut max_vgpr: u32 = 1; // v0 is always allocated for workitem_id_x
    let mut labels: Vec<Option<usize>> = Vec::new();
    let mut fixups: Vec<(usize, bool, u8, u8, u32)> = Vec::new();

    for op in decoded.ops {
        match op {
            Op::Label(id) => {
                let idx = id as usize;
                if labels.len() <= idx {
                    labels.resize(idx + 1, None);
                }
                if labels[idx].is_some() {
                    return Err(IsaError::InvalidInstruction("duplicate label definition"));
                }
                labels[idx] = Some(words.len());
            }
            Op::Rdna4Sopp { op, simm16 } => {
                words.push(encode::encode_sopp(op, simm16));
            }
            Op::Rdna4Branch { op, label } => {
                let pos = words.len();
                fixups.push((pos, false, op as u8, 0, label));
                words.push(encode::encode_sopp(op, 0));
            }
            Op::Rdna4Sop1 { op, sdst, ssrc0 } => {
                encode::encode_sop1(op, sdst, ssrc0, &mut words)?;
            }
            Op::Rdna4Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
            } => {
                encode::encode_sop2(op, sdst, ssrc0, ssrc1, &mut words)?;
            }
            Op::Rdna4Sopc { op, ssrc0, ssrc1 } => {
                encode::encode_sopc(op, ssrc0, ssrc1, &mut words)?;
            }
            Op::Rdna4Smem {
                op,
                sdata,
                sbase,
                offset,
                scope,
            } => {
                words.extend_from_slice(&encode::encode_smem(op, sdata, sbase, offset, scope, 0)?);
            }
            Op::Rdna4Vop1 { op, vdst, src0 } => {
                if op != Vop1Op::VReadfirstlaneB32 {
                    max_vgpr = max_vgpr.max(vdst as u32 + 1);
                }
                if let Some(v) = src0.vgpr_index() {
                    max_vgpr = max_vgpr.max(v as u32 + 1);
                }
                encode::encode_vop1(op, vdst, src0, &mut words);
            }
            Op::Rdna4Vop2 {
                op,
                vdst,
                src0,
                vsrc1,
            } => {
                max_vgpr = max_vgpr.max(vdst as u32 + 1).max(vsrc1 as u32 + 1);
                if let Some(v) = src0.vgpr_index() {
                    max_vgpr = max_vgpr.max(v as u32 + 1);
                }
                encode::encode_vop2(op, vdst, src0, vsrc1, &mut words);
            }
            Op::Rdna4Vopc { op, src0, vsrc1 } => {
                max_vgpr = max_vgpr.max(vsrc1 as u32 + 1);
                if let Some(v) = src0.vgpr_index() {
                    max_vgpr = max_vgpr.max(v as u32 + 1);
                }
                encode::encode_vopc(op, src0, vsrc1, &mut words);
            }
            Op::Rdna4Vop3 {
                op,
                vdst,
                sdst,
                src0,
                src1,
                src2,
            } => {
                if op != Vop3Op::VReadlaneB32 {
                    max_vgpr = max_vgpr.max(vdst as u32 + 1);
                }
                for s in [Some(src0), Some(src1), src2].into_iter().flatten() {
                    if let Some(v) = s.vgpr_index() {
                        max_vgpr = max_vgpr.max(v as u32 + 1);
                    }
                }
                encode::encode_vop3(op, vdst, sdst, src0, src1, src2, &mut words)?;
            }
            Op::Rdna4Vop3p {
                op,
                vdst,
                src0,
                src1,
                src2,
            } => {
                max_vgpr = max_vgpr.max(vdst as u32 + 1);
                for s in [src0, src1, src2] {
                    if let Some(v) = s.vgpr_index() {
                        max_vgpr = max_vgpr.max(v as u32 + 1);
                    }
                }
                encode::encode_vop3p(op, vdst, src0, src1, src2, &mut words)?;
            }
            Op::Rdna4Wmma {
                op,
                vdst,
                vsrc0,
                vsrc1,
                vsrc2,
            } => {
                let ab = match op {
                    WmmaOp::F32_16x16x16F16 | WmmaOp::F32_16x16x16Bf16 => 4u32,
                    WmmaOp::I32_16x16x16I8
                    | WmmaOp::F32_16x16x16Fp8Fp8
                    | WmmaOp::F32_16x16x16Bf8Bf8 => 2u32,
                };
                max_vgpr = max_vgpr
                    .max(vdst as u32 + 8)
                    .max(vsrc0 as u32 + ab)
                    .max(vsrc1 as u32 + ab)
                    .max(vsrc2 as u32 + 8);
                words.extend_from_slice(&encode::encode_wmma(op, vdst, vsrc0, vsrc1, vsrc2));
            }
            Op::Rdna4Vds {
                op,
                vdst,
                vaddr,
                vdata,
                offset,
            } => {
                let d = lookup(Format::Vds, op as u16)
                    .ok_or(IsaError::InvalidInstruction("unknown VDS opcode"))?;
                max_vgpr = max_vgpr.max(vaddr as u32 + 1);
                if d.dst_regs > 0 {
                    max_vgpr = max_vgpr.max(vdst as u32 + d.dst_regs as u32);
                }
                if d.src_regs > 0 {
                    max_vgpr = max_vgpr.max(vdata as u32 + d.src_regs as u32);
                }
                words.extend_from_slice(&encode::encode_vds(op, vdst, vaddr, vdata, offset));
            }
            Op::Rdna4Vglobal {
                op,
                vdst,
                vaddr,
                vsrc,
                saddr,
                offset,
                scope,
            } => {
                let d = lookup(Format::Vglobal, op as u16)
                    .ok_or(IsaError::InvalidInstruction("unknown VGLOBAL opcode"))?;
                let vaddr_regs = if saddr == SGPR_NULL { 2u32 } else { 1u32 };
                max_vgpr = max_vgpr.max(vaddr as u32 + vaddr_regs);
                if d.dst_regs > 0 {
                    max_vgpr = max_vgpr.max(vdst as u32 + d.dst_regs as u32);
                }
                if d.src_regs > 0 {
                    max_vgpr = max_vgpr.max(vsrc as u32 + d.src_regs as u32);
                }
                words.extend_from_slice(&encode::encode_vglobal(
                    op, vdst, vaddr, vsrc, saddr, offset, scope, 0,
                )?);
            }
            Op::Rdna4Raw {
                words: raw_words,
                len,
                vgpr_count,
            } => {
                max_vgpr = max_vgpr.max(vgpr_count as u32);
                words.extend_from_slice(&raw_words[..(len as usize).min(4)]);
            }
            Op::Rdna4BranchRaw {
                is_sopk,
                opcode,
                sdst,
                label,
            } => {
                let pos = words.len();
                fixups.push((pos, is_sopk, opcode, sdst, label));
                let placeholder = if is_sopk {
                    encode_full::enc_sopk(opcode as u16, sdst, 0, None).words[0]
                } else {
                    encode_full::enc_sopp(opcode as u16, 0).words[0]
                };
                words.push(placeholder);
            }
            Op::Rdna35Raw { .. } | Op::Rdna35BranchRaw { .. } => {
                return Err(IsaError::InvalidInstruction(
                    "RDNA 3.5 instruction op cannot be lowered for RDNA4 target",
                ));
            }
            Op::X86_64Raw { .. } | Op::X86_64Branch { .. } => {
                return Err(IsaError::InvalidInstruction(
                    "x86-64 instruction op cannot be lowered for RDNA4 target",
                ));
            }
            Op::NvRaw { .. } | Op::NvBranch { .. } => {
                return Err(IsaError::InvalidInstruction(
                    "NVIDIA instruction op cannot be lowered for RDNA4 target",
                ));
            }
            Op::Gcn5Raw { .. } | Op::Gcn5BranchRaw { .. } => {
                return Err(IsaError::InvalidInstruction(
                    "GCN 5 instruction op cannot be lowered for RDNA4 target",
                ));
            }
        }
    }

    // Patch symbolic SOPP / SOPK branch offsets (`target_dword - (branch_dword + 1)`).
    for (pos, is_sopk, opcode, sdst, label_id) in fixups {
        let target = labels
            .get(label_id as usize)
            .and_then(|o| *o)
            .ok_or(IsaError::InvalidInstruction("branch to undefined label"))?;
        let rel = (target as isize) - ((pos as isize) + 1);
        let rel_i16 = i16::try_from(rel)
            .map_err(|_| IsaError::InvalidInstruction("branch offset out of i16 range"))?;
        words[pos] = if is_sopk {
            encode_full::enc_sopk(opcode as u16, sdst, rel_i16 as u16, None).words[0]
        } else {
            encode_full::enc_sopp(opcode as u16, rel_i16 as u16).words[0]
        };
    }

    Ok(LoweredRdna4 {
        words,
        vgpr_count: max_vgpr,
        lds_bytes: decoded.lds_bytes,
        kernarg_size: decoded.kernarg_size,
        kernel_flags: decoded.flags,
    })
}
