//! Table-driven RDNA4 (GFX12) binary instruction encoder and code-object builder.

use crate::rdna4::operand::{Scope, Src, SGPR_NULL, SRC_LITERAL};
use crate::rdna4::table::*;
use crate::IsaError;
use std::mem::size_of;

pub const SOPP_PREFIX: u32 = 0xBF80_0000; // [31:23] = 101111111
pub const SOP1_PREFIX: u32 = 0xBE80_0000; // [31:23] = 101111101
pub const SOP2_PREFIX: u32 = 0x8000_0000; // [31:30] = 10
pub const SOPC_PREFIX: u32 = 0xBF00_0000; // [31:23] = 101111110
pub const SMEM_PREFIX: u32 = 0x3D << 26; // [31:26] = 111101
pub const VOP1_PREFIX: u32 = 0x3F << 25; // [31:25] = 0111111
pub const VOPC_PREFIX: u32 = 0x3E << 25; // [31:25] = 0111110
pub const VOP3_PREFIX: u32 = 0x35 << 26; // [31:26] = 110101
pub const VOP3P_PREFIX: u32 = 0x33 << 26; // [31:26] = 110011
pub const VDS_PREFIX: u32 = 0x36 << 26; // [31:26] = 110110
pub const VFLAT_PREFIX: u32 = 0x3B << 26; // [31:26] = 111011
pub const VFLAT_SEG_GLOBAL: u32 = 2 << 24;

#[inline]
pub const fn encode_sopp(op: SoppOp, simm16: u16) -> u32 {
    SOPP_PREFIX | (((op as u32) & 0x7F) << 16) | (simm16 as u32)
}

pub fn encode_sop1(op: Sop1Op, sdst: u8, ssrc0: Src, out: &mut Vec<u32>) -> Result<(), IsaError> {
    let (src0_code, lit) = ssrc0
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOP1 source cannot be a VGPR"))?;
    let w0 = SOP1_PREFIX
        | (((sdst as u32) & 0x7F) << 16)
        | (((op as u32) & 0xFF) << 8)
        | (src0_code as u32);
    out.push(w0);
    if let Some(v) = lit {
        out.push(v);
    }
    Ok(())
}

pub fn encode_sop2(
    op: Sop2Op,
    sdst: u8,
    ssrc0: Src,
    ssrc1: Src,
    out: &mut Vec<u32>,
) -> Result<(), IsaError> {
    let (c0, lit0) = ssrc0
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOP2 ssrc0 cannot be a VGPR"))?;
    let (c1, lit1) = ssrc1
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOP2 ssrc1 cannot be a VGPR"))?;
    let lit = match (lit0, lit1) {
        (Some(a), Some(b)) if a != b => {
            return Err(IsaError::InvalidInstruction(
                "SOP2 supports at most one distinct 32-bit literal",
            ));
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    };
    let w0 = SOP2_PREFIX
        | (((op as u32) & 0x7F) << 23)
        | (((sdst as u32) & 0x7F) << 16)
        | ((c1 as u32) << 8)
        | (c0 as u32);
    out.push(w0);
    if let Some(v) = lit {
        out.push(v);
    }
    Ok(())
}

pub fn encode_sopc(op: SopcOp, ssrc0: Src, ssrc1: Src, out: &mut Vec<u32>) -> Result<(), IsaError> {
    let (c0, lit0) = ssrc0
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOPC ssrc0 cannot be a VGPR"))?;
    let (c1, lit1) = ssrc1
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOPC ssrc1 cannot be a VGPR"))?;
    let lit = match (lit0, lit1) {
        (Some(a), Some(b)) if a != b => {
            return Err(IsaError::InvalidInstruction(
                "SOPC supports at most one distinct 32-bit literal",
            ));
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    };
    let w0 = SOPC_PREFIX | (((op as u32) & 0x7F) << 16) | ((c1 as u32) << 8) | (c0 as u32);
    out.push(w0);
    if let Some(v) = lit {
        out.push(v);
    }
    Ok(())
}

/// Encode 64-bit GFX12 SMEM load (`soffset = SGPR_NULL` for immediate offset).
pub fn encode_smem(
    op: SmemOp,
    sdata: u8,
    sbase: u8,
    offset: i32,
    scope: Scope,
    th: u8,
) -> Result<[u32; 2], IsaError> {
    if (sbase & 1) != 0 || sbase > 104 {
        return Err(IsaError::InvalidInstruction(
            "SMEM sbase must be an even SGPR <= 104",
        ));
    }
    if !(-(1 << 23)..(1 << 23)).contains(&offset) {
        return Err(IsaError::InvalidInstruction(
            "SMEM offset out of 24-bit signed range",
        ));
    }
    let w0 = SMEM_PREFIX
        | (((th as u32) & 0x7) << 23)
        | (((scope as u32) & 0x3) << 21)
        | (((op as u32) & 0x3F) << 13)
        | (((sdata as u32) & 0x7F) << 6)
        | (((sbase as u32) >> 1) & 0x3F);
    let w1 = ((SGPR_NULL as u32) << 25) | ((offset as u32) & 0x00FF_FFFF);
    Ok([w0, w1])
}

pub fn encode_vop1(op: Vop1Op, vdst: u8, src0: Src, out: &mut Vec<u32>) {
    let (c0, lit) = src0.encode_9bit();
    let w0 = VOP1_PREFIX | ((vdst as u32) << 17) | (((op as u32) & 0xFF) << 9) | (c0 as u32);
    out.push(w0);
    if let Some(v) = lit {
        out.push(v);
    }
}

pub fn encode_vop2(op: Vop2Op, vdst: u8, src0: Src, vsrc1: u8, out: &mut Vec<u32>) {
    let (c0, lit) = src0.encode_9bit();
    let w0 = (((op as u32) & 0x3F) << 25)
        | ((vdst as u32) << 17)
        | ((vsrc1 as u32) << 9)
        | (c0 as u32);
    out.push(w0);
    if let Some(v) = lit {
        out.push(v);
    }
}

pub fn encode_vopc(op: VopcOp, src0: Src, vsrc1: u8, out: &mut Vec<u32>) {
    let (c0, lit) = src0.encode_9bit();
    let w0 = VOPC_PREFIX | (((op as u32) & 0xFF) << 17) | ((vsrc1 as u32) << 9) | (c0 as u32);
    out.push(w0);
    if let Some(v) = lit {
        out.push(v);
    }
}

pub fn encode_vop3(
    op: Vop3Op,
    vdst: u8,
    sdst: u8,
    src0: Src,
    src1: Src,
    src2: Option<Src>,
    out: &mut Vec<u32>,
) -> Result<(), IsaError> {
    let (c0, l0) = src0.encode_9bit();
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = match src2 {
        Some(s) => s.encode_9bit(),
        None => (0x80, None), // unused src2 encodes as inline 0 (0x80)
    };
    let mut lit: Option<u32> = None;
    for l in [l0, l1, l2].into_iter().flatten() {
        if let Some(prev) = lit {
            if prev != l {
                return Err(IsaError::InvalidInstruction(
                    "VOP3 supports at most one distinct 32-bit literal",
                ));
            }
        } else {
            lit = Some(l);
        }
    }
    let w0 = VOP3_PREFIX
        | (((op as u32) & 0x3FF) << 16)
        | (((sdst as u32) & 0x7F) << 8)
        | (vdst as u32);
    let w1 = ((c2 as u32) << 18) | ((c1 as u32) << 9) | (c0 as u32);
    out.push(w0);
    out.push(w1);
    if let Some(v) = lit {
        out.push(v);
    }
    Ok(())
}

/// Encode GFX12 VOP3P dot-product instruction (`v_dot2_f32_f16`, `v_dot2_f32_bf16`).
pub fn encode_vop3p(
    op: Vop3pOp,
    vdst: u8,
    src0: Src,
    src1: Src,
    src2: Src,
    out: &mut Vec<u32>,
) -> Result<(), IsaError> {
    let (c0, l0) = src0.encode_9bit();
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = src2.encode_9bit();
    let mut lit: Option<u32> = None;
    for l in [l0, l1, l2].into_iter().flatten() {
        if let Some(prev) = lit {
            if prev != l {
                return Err(IsaError::InvalidInstruction(
                    "VOP3P supports at most one distinct 32-bit literal",
                ));
            }
        } else {
            lit = Some(l);
        }
    }
    let neg_lo = if matches!(op, Vop3pOp::VDot4I32I8) {
        3u32 << 29 // neg_lo:[1,1,0] -> signed i8 x signed i8
    } else {
        0u32
    };
    let w0 = VOP3P_PREFIX | (((op as u32) & 0x3FF) << 16) | (1 << 14) | (vdst as u32);
    let w1 = neg_lo | (3 << 27) | ((c2 as u32) << 18) | ((c1 as u32) << 9) | (c0 as u32);
    out.push(w0);
    out.push(w1);
    if let Some(v) = lit {
        out.push(v);
    }
    Ok(())
}

/// Encode GFX12 Wave32 VOP3P-WMMA instruction (`v_wmma_*`).
#[inline]
pub const fn encode_wmma(op: WmmaOp, vdst: u8, vsrc0: u8, vsrc1: u8, vsrc2: u8) -> [u32; 2] {
    // VOP3P sets op_sel_hi = 0b111 by default (bit 14 in word 0, bits 28:27 in word 1).
    // Signed integer WMMA (iu8) uses neg_lo[1:0] = 0b11 (bits 30:29 in word 1) for signed A & B.
    let neg_lo = match op {
        WmmaOp::I32_16x16x16I8 => 3u32 << 29,
        _ => 0u32,
    };
    let w0 = VOP3P_PREFIX | (((op as u32) & 0x3FF) << 16) | (1 << 14) | (vdst as u32);
    let w1 = neg_lo
        | (3 << 27)
        | ((256 + vsrc2 as u32) << 18)
        | ((256 + vsrc1 as u32) << 9)
        | (256 + vsrc0 as u32);
    [w0, w1]
}

/// Encode 64-bit GFX12 VDS (LDS) load or store instruction.
#[inline]
pub const fn encode_vds(op: VdsOp, vdst: u8, vaddr: u8, vdata: u8, offset: u16) -> [u32; 2] {
    let w0 = VDS_PREFIX | (((op as u32) & 0xFF) << 18) | (offset as u32);
    let w1 = ((vdst as u32) << 24) | ((vdata as u32) << 8) | (vaddr as u32);
    [w0, w1]
}

/// Encode 96-bit GFX12 VGLOBAL load, store, or atomic instruction.
pub fn encode_vglobal(
    op: VglobalOp,
    vdst: u8,
    vaddr: u8,
    vsrc: u8,
    saddr: u8,
    offset: i32,
    scope: Scope,
    th: u8,
) -> Result<[u32; 3], IsaError> {
    if saddr != SGPR_NULL && (saddr > 104 || (saddr & 1) != 0) {
        return Err(IsaError::InvalidInstruction(
            "VGLOBAL saddr must be an even SGPR <= 104 or SGPR_NULL (0x7C)",
        ));
    }
    if !(-(1 << 23)..(1 << 23)).contains(&offset) {
        return Err(IsaError::InvalidInstruction(
            "VGLOBAL offset out of 24-bit signed range",
        ));
    }
    let w0 = VFLAT_PREFIX | VFLAT_SEG_GLOBAL | (((op as u32) & 0xFF) << 14) | ((saddr as u32) & 0x7F);
    let w1 = ((vsrc as u32) << 23)
        | (((th as u32) & 0x7) << 20)
        | (((scope as u32) & 0x3) << 18)
        | (vdst as u32);
    let w2 = (((offset as u32) & 0x00FF_FFFF) << 8) | (vaddr as u32);
    Ok([w0, w1, w2])
}

/// 64-byte AMDHSA Kernel Descriptor (Code Object V3/V4/V5+).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AmdhsaKernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub reserved0: u32,
    pub kernel_code_entry_byte_offset: i64,
    pub reserved1: [u8; 20],
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub reserved2: [u8; 6],
}

const _: () = assert!(size_of::<AmdhsaKernelDescriptor>() == 64);

/// Byte offset from the descriptor base to the 256-byte-aligned code entry.
pub const CODE_ENTRY_OFFSET: usize = 256;

/// Build a ready-to-load RDNA4 (GFX12) code object blob from encoded machine words
/// plus resource metadata (VGPR count, LDS bytes, kernarg size, and `rsrc2` grid flags).
pub fn build_code_object(
    words: &[u32],
    vgpr_count: u32,
    lds_bytes: u32,
    kernarg_size: u32,
) -> Vec<u8> {
    build_code_object_with_flags(words, vgpr_count, lds_bytes, kernarg_size, 0)
}

/// Bit flags packed into `spasm` bytecode header `flags` for RDNA4 kernel launch dimensions:
/// - bit 0: enable `TGID_Y_EN` (2D/3D workgroup IDs)
/// - bit 1: enable `TGID_Z_EN` (3D workgroup IDs)
/// - bits 3..2: `TIDIG_COMP_CNT` (0 = X only, 1 = X+Y, 2 = X+Y+Z packed in `v0`)
/// - bit 4: `WAVE64` (0 = Wave32 default, 1 = Wave64)
/// - bit 5: `WGP_MODE` (0 = CU mode default, 1 = WGP mode)
pub const KERNEL_FLAG_TGID_Y: u16 = 1 << 0;
pub const KERNEL_FLAG_TGID_Z: u16 = 1 << 1;
pub const KERNEL_FLAG_TIDIG_SHIFT: u16 = 2;
pub const KERNEL_FLAG_WAVE64: u16 = 1 << 4;
pub const KERNEL_FLAG_WGP_MODE: u16 = 1 << 5;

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

    // COMPUTE_PGM_RSRC1 (GFX12):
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
    let pad_word = encode_sopp(SoppOp::SCodeEnd, 0).to_le_bytes();
    for i in words.len()..total_words {
        let off = CODE_ENTRY_OFFSET + i * 4;
        blob[off..off + 4].copy_from_slice(&pad_word);
    }

    blob
}

#[allow(dead_code)]
const _CHECK_SRC_LITERAL: u16 = SRC_LITERAL;
