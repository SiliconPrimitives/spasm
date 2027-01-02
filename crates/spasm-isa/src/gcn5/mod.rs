pub mod decode;
pub mod encode_full;
pub mod isa_gen;

pub use crate::rdna4::encode::{
    AmdhsaKernelDescriptor, CODE_ENTRY_OFFSET, KERNEL_FLAG_TGID_Y, KERNEL_FLAG_TGID_Z,
    KERNEL_FLAG_TIDIG_SHIFT, KERNEL_FLAG_WAVE64,
};
pub use decode::{disassemble, disassemble_to_string, DecodedInst};

use crate::{decode_bytecode, IsaError, Op};

/// SOPP opcode for `s_nop` on GCN 5 (GFX9).
pub const SOPP_S_NOP: u16 = 0x00;
/// SOPP opcode for `s_endpgm` on GCN 5 (GFX9).
pub const SOPP_S_ENDPGM: u16 = 0x01;

/// Lowered GCN 5 (GFX9) machine code + kernel descriptor resource metadata.
#[derive(Debug, Clone)]
pub struct LoweredGcn5 {
    pub words: Vec<u32>,
    pub vgpr_count: u32,
    pub sgpr_count: u32,
    pub lds_bytes: u32,
    pub kernarg_size: u32,
    pub kernel_flags: u16,
}

/// Build a ready-to-load GCN 5 / Vega (GFX9 / `gfx90c`) code object blob from encoded machine words
/// plus resource metadata (VGPR count, SGPR count, LDS bytes, kernarg size, and `rsrc2` grid flags).
pub fn build_code_object_with_flags(
    words: &[u32],
    vgpr_count: u32,
    sgpr_count: u32,
    lds_bytes: u32,
    kernarg_size: u32,
    kernel_flags: u16,
) -> Vec<u8> {
    // Pad with 64 DWORDs (256 bytes) of `s_endpgm` for SQ instruction-prefetch safety.
    let total_words = words.len() + 64;

    // GFX9 VGPR allocation granularity is 4 VGPRs (Wave64): 0..=63 -> 4..=256 VGPRs.
    let gran_vgprs = ((vgpr_count.max(1) - 1) / 4).min(0x3F);
    // GFX9 SGPR allocation granularity is 8 SGPRs: 0..=12 -> 8..=104 SGPRs.
    // Add 4 extra SGPRs for hardware-allocated VCC (+2) and flat_scratch/xnack margin (+2).
    let eff_sgprs = sgpr_count.max(8).saturating_add(4).min(102);
    let gran_sgprs = ((eff_sgprs - 1) / 8).min(0x0F);

    // COMPUTE_PGM_RSRC1 (GFX9 / Vega):
    // - GRANULATED_WORKITEM_VGPR_COUNT  [5:0]
    // - GRANULATED_WAVEFRONT_SGPR_COUNT [9:6]
    // - FLOAT_DENORM_MODE_16_64         [19:18] = 3 (preserve fp16/fp64 denorms)
    // - DX10_CLAMP                      [21]    = 1
    // - IEEE_MODE                       [23]    = 1
    let rsrc1: u32 = (gran_vgprs & 0x3F)
        | ((gran_sgprs & 0x0F) << 6)
        | (3 << 18)
        | (1 << 21)
        | (1 << 23);

    // COMPUTE_PGM_RSRC2 (GFX9 / Vega):
    // - USER_SGPR_COUNT            [5:1]   = 2 (kernarg_segment_ptr in s[0:1])
    // - ENABLE_SGPR_WORKGROUP_ID_X [7]     = 1
    // - ENABLE_SGPR_WORKGROUP_ID_Y [8]     = from kernel_flags
    // - ENABLE_SGPR_WORKGROUP_ID_Z [9]     = from kernel_flags
    // - ENABLE_VGPR_WORKITEM_ID    [12:11] = from kernel_flags
    // - LDS_SIZE                   [23:15] = lds_bytes / 512 (128-dword granularity)
    let tgid_y = u32::from((kernel_flags & KERNEL_FLAG_TGID_Y) != 0);
    let tgid_z = u32::from((kernel_flags & KERNEL_FLAG_TGID_Z) != 0);
    let tidig = ((kernel_flags >> KERNEL_FLAG_TIDIG_SHIFT) & 0x3) as u32;
    let lds_gran = lds_bytes.div_ceil(512).min(0x1FF);
    let rsrc2: u32 =
        (2 << 1) | (1 << 7) | (tgid_y << 8) | (tgid_z << 9) | (tidig << 11) | (lds_gran << 15);

    // kernel_code_properties:
    // - ENABLE_SGPR_KERNARG_SEGMENT_PTR [3] = 1
    // - Wave64 only (ENABLE_WAVEFRONT_SIZE32 [10] = 0)
    let props: u16 = 1 << 3;

    let desc = AmdhsaKernelDescriptor {
        group_segment_fixed_size: lds_bytes,
        private_segment_fixed_size: 0,
        kernarg_size,
        reserved0: 0,
        kernel_code_entry_byte_offset: CODE_ENTRY_OFFSET as i64,
        reserved1: [0; 20],
        compute_pgm_rsrc3: 0,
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
    let pad_word = encode_full::enc_sopp(SOPP_S_ENDPGM, 0).words[0].to_le_bytes();
    for i in words.len()..total_words {
        let off = CODE_ENTRY_OFFSET + i * 4;
        blob[off..off + 4].copy_from_slice(&pad_word);
    }

    blob
}

pub fn lower_to_code_object(bytecode: &[u8]) -> Result<Vec<u8>, IsaError> {
    let l = lower_detailed(bytecode)?;
    Ok(build_code_object_with_flags(
        &l.words,
        l.vgpr_count,
        l.sgpr_count,
        l.lds_bytes,
        l.kernarg_size,
        l.kernel_flags,
    ))
}

pub fn lower_detailed(bytecode: &[u8]) -> Result<LoweredGcn5, IsaError> {
    let decoded = decode_bytecode(bytecode)?;
    if !decoded.arch.is_gcn5() {
        return Err(IsaError::UnsupportedArch(decoded.arch as u32));
    }

    let mut words: Vec<u32> = Vec::with_capacity(decoded.ops.len() * 2);
    let mut max_vgpr: u32 = 1; // v0 is always allocated for workitem_id_x
    let mut max_sgpr: u32 = 8; // s[0:1] kernarg + s2..s4 tgid + scratch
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
            Op::Gcn5Raw {
                words: raw_words,
                len,
                vgpr_count,
                sgpr_count,
            } => {
                max_vgpr = max_vgpr.max(vgpr_count as u32);
                max_sgpr = max_sgpr.max(sgpr_count as u32);
                words.extend_from_slice(&raw_words[..len as usize]);
            }
            Op::Gcn5BranchRaw {
                is_sopk,
                op,
                sdst,
                label,
            } => {
                let pos = words.len();
                if is_sopk && sdst <= 101 {
                    max_sgpr = max_sgpr.max(sdst as u32 + 1);
                }
                words.push(0);
                fixups.push((pos, is_sopk, op, sdst, label));
            }
            _ => {
                return Err(IsaError::InvalidInstruction(
                    "non-GCN5 opcode inside GCN5 bytecode stream",
                ));
            }
        }
    }

    for (pos, is_sopk, op, sdst, label) in fixups {
        let target = labels
            .get(label as usize)
            .and_then(|o| *o)
            .ok_or(IsaError::InvalidInstruction("branch to undefined label"))?;
        let rel = (target as isize) - (pos as isize) - 1;
        if !(i16::MIN as isize..=i16::MAX as isize).contains(&rel) {
            return Err(IsaError::InvalidInstruction("branch target out of i16 range"));
        }
        let imm16 = (rel as i16) as u16;
        words[pos] = if is_sopk {
            encode_full::enc_sopk(op as u16, sdst, imm16, None).words[0]
        } else {
            encode_full::enc_sopp(op as u16, imm16).words[0]
        };
    }

    Ok(LoweredGcn5 {
        words,
        vgpr_count: max_vgpr,
        sgpr_count: max_sgpr,
        lds_bytes: decoded.lds_bytes,
        kernarg_size: decoded.kernarg_size,
        kernel_flags: decoded.flags | KERNEL_FLAG_WAVE64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{assemble, lower_detailed, Arch};

    #[test]
    fn gcn5_assemble_disassemble_reassemble_roundtrip() {
        let src = r#"
            .arch gfx90c
            .lds 256
            .kernarg 16
            s_load_dwordx4 s[4:7], s[0:1], 0x0
            s_waitcnt lgkmcnt(0)
            s_movk_i32 s10, 0x03e8
            s_and_saveexec_b64 s[2:3], s[4:5]
            s_andn2_b64 s[8:9], exec, s[4:5]
            s_bcnt1_i32_b64 s11, s[8:9]
            s_mov_b64 exec, s[2:3]
            v_add_u32 v1, s10, v0
            v_mov_b32 v5, s5
            v_add_co_u32 v4, vcc, s4, v0
            v_addc_co_u32 v5, vcc, v5, v1, vcc
            v_cmp_lt_u32_e64 s[12:13], v0, 32
            v_cndmask_b32_e64 v2, v0, v1, s[12:13]
            v_mbcnt_lo_u32_b32 v3, s12, 0
            v_mbcnt_hi_u32_b32 v3, s13, v3
            v_bfe_u32 v6, v0, 8, 8
            v_bfe_i32 v7, v1, 16, 8
            v_mad_i32_i24 v8, v6, v7, v2
            v_cvt_pkrtz_f16_f32 v9, v1, v2
            v_pk_fma_f16 v9, v9, v9, v9 op_sel:[0,0,0] op_sel_hi:[0,1,1]
            s_nop 1
            v_add_f32_dpp v3, v3, v3 quad_perm:[1,0,3,2]
            s_nop 1
            v_add_f32_dpp v3, v3, v3 row_shr:4 row_mask:0xf bank_mask:0xe
            s_nop 1
            v_add_f32_dpp v3, v3, v3 row_bcast:15 row_mask:0xa bank_mask:0xf
            s_nop 1
            v_add_f32_dpp v3, v3, v3 row_bcast:31 row_mask:0xc bank_mask:0xf
            v_readlane_b32 s14, v3, 63
            ds_write_b32 v1, v2 offset:16
            ds_read_b32 v2, v1 offset:16
            ds_bpermute_b32 v8, v1, v2
            s_waitcnt lgkmcnt(0)
            s_barrier
            global_load_dword v10, v1, s[4:5] offset:64
            global_store_dword v1, v10, s[4:5] offset:64
            s_waitcnt vmcnt(0)
            s_endpgm
        "#;
        let bc1 = assemble(src, Some(Arch::Gcn5Gfx90c)).expect("assemble gfx90c");
        let l1 = lower_detailed(&bc1).expect("lower gfx90c");
        assert_eq!(l1.arch, Arch::Gcn5Gfx90c);
        assert!(l1.vgpr_count >= 11);
        assert!(l1.sgpr_count >= 15);
        let insts = disassemble(&l1.words).expect("disassemble gfx90c");
        let dis = insts
            .iter()
            .map(|i| i.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let re_src = format!(".arch gfx90c\n.lds 256\n.kernarg 16\n{dis}\n");
        let bc2 = assemble(&re_src, Some(Arch::Gcn5Gfx90c))
            .unwrap_or_else(|e| panic!("reassemble failed: {e}\n--- dis ---\n{dis}"));
        let l2 = lower_detailed(&bc2).expect("lower roundtrip");
        assert_eq!(l1.words, l2.words, "roundtrip binary mismatch!\n--- dis ---\n{dis}");
    }

    #[test]
    fn gcn5_rejects_constant_bus_violations() {
        // VOP2 carry-in reads implicit `vcc`, so `s5` cannot also use the single scalar bus.
        assert!(assemble(".arch gfx90c\nv_addc_co_u32 v5, vcc, s5, v1, vcc\n", Some(Arch::Gcn5Gfx90c)).is_err());
        // VOP3 cannot read two distinct SGPRs.
        assert!(assemble(".arch gfx90c\nv_fma_f32 v0, s4, s5, v1\n", Some(Arch::Gcn5Gfx90c)).is_err());
        // Same SGPR twice is legal on GFX9.
        assert!(assemble(".arch gfx90c\nv_fma_f32 v0, s4, s4, v1\n", Some(Arch::Gcn5Gfx90c)).is_ok());
        // VOP2 carry-in with VGPR + inline constant is legal.
        assert!(assemble(".arch gfx90c\nv_addc_co_u32 v5, vcc, 0, v1, vcc\n", Some(Arch::Gcn5Gfx90c)).is_ok());
    }
}
