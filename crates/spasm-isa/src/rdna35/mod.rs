pub mod decode;
pub mod encode_full;
pub mod isa_gen;

pub use decode::{disassemble, disassemble_to_string, DecodedInst};
pub use crate::rdna4::encode::{
    AmdhsaKernelDescriptor, CODE_ENTRY_OFFSET, KERNEL_FLAG_TGID_Y, KERNEL_FLAG_TGID_Z,
    KERNEL_FLAG_TIDIG_SHIFT, KERNEL_FLAG_WAVE64, KERNEL_FLAG_WGP_MODE,
};

use crate::{decode_bytecode, IsaError, Op};

/// SOPP opcode for `s_code_end` on RDNA 3.5 (GFX11.5).
pub const SOPP_S_CODE_END: u16 = 0x1F;

/// Lowered RDNA 3.5 machine code + kernel descriptor resource metadata.
#[derive(Debug, Clone)]
pub struct LoweredRdna35 {
    pub words: Vec<u32>,
    pub vgpr_count: u32,
    pub lds_bytes: u32,
    pub kernarg_size: u32,
    pub kernel_flags: u16,
}

/// Build a ready-to-load RDNA 3.5 (GFX11.5) code object blob from encoded machine words
/// plus resource metadata (VGPR count, LDS bytes, kernarg size, and `rsrc2` grid flags).
pub fn build_code_object(
    words: &[u32],
    vgpr_count: u32,
    lds_bytes: u32,
    kernarg_size: u32,
) -> Vec<u8> {
    build_code_object_with_flags(words, vgpr_count, lds_bytes, kernarg_size, 0)
}

pub fn build_code_object_with_flags(
    words: &[u32],
    vgpr_count: u32,
    lds_bytes: u32,
    kernarg_size: u32,
    kernel_flags: u16,
) -> Vec<u8> {
    // Pad with 64 DWORDs (256 bytes) of `s_code_end` for SQ prefetch safety.
    let total_words = words.len() + 64;
    let wave64 = (kernel_flags & KERNEL_FLAG_WAVE64) != 0;
    let wgp_mode = u32::from((kernel_flags & KERNEL_FLAG_WGP_MODE) != 0);
    let gran_step = if wave64 { 4 } else { 8 };
    let gran_vgprs = ((vgpr_count.max(1) - 1) / gran_step).min(0x3F);

    // COMPUTE_PGM_RSRC1 (GFX11 / RDNA 3.5):
    // - GRANULATED_WORKITEM_VGPR_COUNT [5:0]
    // - FLOAT_DENORM_MODE_16_64 [19:18] = 3 (preserve denorms)
    // - WGP_MODE [29]
    // - MEM_ORDERED [30] = 1
    // - FWD_PROGRESS [31] = 1
    let rsrc1: u32 = (gran_vgprs & 0x3F) | (3 << 18) | (wgp_mode << 29) | (1 << 30) | (1 << 31);

    // COMPUTE_PGM_RSRC2:
    // - USER_SGPR_COUNT [5:1] = 2 (kernarg_segment_ptr in s[0:1])
    // - ENABLE_SGPR_WORKGROUP_ID_X [7] = 1
    // - ENABLE_SGPR_WORKGROUP_ID_Y [8] = from kernel_flags bit 0
    // - ENABLE_SGPR_WORKGROUP_ID_Z [9] = from kernel_flags bit 1
    // - ENABLE_VGPR_WORKITEM_ID [12:11] = from kernel_flags bits [3:2]
    let tgid_y = u32::from((kernel_flags & KERNEL_FLAG_TGID_Y) != 0);
    let tgid_z = u32::from((kernel_flags & KERNEL_FLAG_TGID_Z) != 0);
    let tidig = ((kernel_flags >> KERNEL_FLAG_TIDIG_SHIFT) & 0x3) as u32;
    let rsrc2: u32 = (2 << 1) | (1 << 7) | (tgid_y << 8) | (tgid_z << 9) | (tidig << 11);

    // COMPUTE_PGM_RSRC3 (GFX11):
    // - SHARED_VGPR_COUNT [3:0] = 0
    // - INST_PREF_SIZE [9:4] = code size in 128-byte units (0..=63)
    let code_bytes = (words.len() * 4) as u32;
    let inst_pref_size = code_bytes.div_ceil(128).min(63);
    let rsrc3: u32 = (inst_pref_size & 0x3F) << 4;

    // kernel_code_properties:
    // - ENABLE_SGPR_KERNARG_SEGMENT_PTR [3] = 1
    // - ENABLE_WAVEFRONT_SIZE32 [10] = 1 unless wave64 is requested
    let wave32_bit: u16 = if wave64 { 0 } else { 1 << 10 };
    let props: u16 = (1 << 3) | wave32_bit;

    let desc = AmdhsaKernelDescriptor {
        group_segment_fixed_size: lds_bytes,
        private_segment_fixed_size: 0,
        kernarg_size,
        reserved0: 0,
        kernel_code_entry_byte_offset: CODE_ENTRY_OFFSET as i64,
        reserved1: [0; 20],
        compute_pgm_rsrc3: rsrc3,
        compute_pgm_rsrc1: rsrc1,
        compute_pgm_rsrc2: rsrc2,
        kernel_code_properties: props,
        reserved2: [0; 6],
    };

    let mut blob = vec![0u8; CODE_ENTRY_OFFSET + total_words * 4];
    let desc_bytes: [u8; 64] = unsafe { std::mem::transmute(desc) };
    blob[0..64].copy_from_slice(&desc_bytes);

    for (i, w) in words.iter().enumerate() {
        let off = CODE_ENTRY_OFFSET + i * 4;
        blob[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    let pad_word = encode_full::enc_sopp(SOPP_S_CODE_END, 0).words[0].to_le_bytes();
    for i in words.len()..total_words {
        let off = CODE_ENTRY_OFFSET + i * 4;
        blob[off..off + 4].copy_from_slice(&pad_word);
    }

    blob
}

/// Lower `spasm` bytecode to a ready-to-load RDNA 3.5 (GFX11.5) code object blob.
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

/// Lower `spasm` bytecode to raw GFX11.5 machine words + `(vgpr_count, lds_bytes, kernarg_size)`.
pub fn lower_to_words(bytecode: &[u8]) -> Result<(Vec<u32>, u32, u32, u32), IsaError> {
    let l = lower_detailed(bytecode)?;
    Ok((l.words, l.vgpr_count, l.lds_bytes, l.kernarg_size))
}

pub fn lower_detailed(bytecode: &[u8]) -> Result<LoweredRdna35, IsaError> {
    let decoded = decode_bytecode(bytecode)?;
    if !decoded.arch.is_rdna35() {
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
            Op::Rdna35Raw {
                words: raw_words,
                len,
                vgpr_count,
            } => {
                max_vgpr = max_vgpr.max(vgpr_count as u32);
                words.extend_from_slice(&raw_words[..(len as usize).min(4)]);
            }
            Op::Rdna35BranchRaw {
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
            _ => {
                return Err(IsaError::InvalidInstruction(
                    "RDNA4 instruction op cannot be lowered for RDNA 3.5 target",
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

    Ok(LoweredRdna35 {
        words,
        vgpr_count: max_vgpr,
        lds_bytes: decoded.lds_bytes,
        kernarg_size: decoded.kernarg_size,
        kernel_flags: decoded.flags,
    })
}
