use crate::{decode_bytecode, IsaError, Op, Scope};
use std::mem::size_of;

/// Special SGPR encoding for `null` / `off` on GFX10/11/12.
pub const SGPR_NULL: u8 = 0x7C;

/// GFX12 (RDNA4) SOPP encoding prefix: bits [31:23] = 0b101111111 = 0x17F.
const SOPP_PREFIX: u32 = 0xBF80_0000;

/// GFX12 SOPP opcodes (bits [22:16]).
const SOPP_OP_S_NOP: u32 = 0x00;
const SOPP_OP_S_CODE_END: u32 = 0x1F;
const SOPP_OP_S_ENDPGM: u32 = 0x30;
const SOPP_OP_S_WAIT_STORECNT: u32 = 0x41;
const SOPP_OP_S_WAIT_KMCNT: u32 = 0x47;

/// GFX12 SMEM encoding prefix: bits [31:26] = 0x3D (0b111101).
const SMEM_PREFIX: u32 = 0x3D << 26;
const SMEM_OP_S_LOAD_B64: u32 = 0x01;

/// GFX12 VOP1 `_e32` prefix: bits [31:25] = 0x3F (0b0111111).
const VOP1_PREFIX: u32 = 0x3F << 25;
const VOP1_OP_V_MOV_B32: u32 = 0x01;

/// GFX12 VFLAT/VGLOBAL/VSCRATCH 96-bit encoding prefix: bits [31:26] = 0x3B (0b111011).
const VFLAT_PREFIX: u32 = 0x3B << 26;
const VFLAT_SEG_GLOBAL: u32 = 2 << 24;
const VGLOBAL_OP_STORE_B32: u32 = 0x1A;

#[inline]
pub const fn encode_sopp(op: u32, simm16: u16) -> u32 {
    SOPP_PREFIX | ((op & 0x7F) << 16) | (simm16 as u32)
}

#[inline]
pub const fn encode_s_nop(simm16: u16) -> u32 {
    encode_sopp(SOPP_OP_S_NOP, simm16)
}

#[inline]
pub const fn encode_s_endpgm() -> u32 {
    encode_sopp(SOPP_OP_S_ENDPGM, 0)
}

#[inline]
pub const fn encode_s_code_end() -> u32 {
    encode_sopp(SOPP_OP_S_CODE_END, 0)
}

#[inline]
pub const fn encode_s_wait_kmcnt(simm16: u16) -> u32 {
    encode_sopp(SOPP_OP_S_WAIT_KMCNT, simm16)
}

#[inline]
pub const fn encode_s_wait_storecnt(simm16: u16) -> u32 {
    encode_sopp(SOPP_OP_S_WAIT_STORECNT, simm16)
}

/// Encode GFX12 64-bit `s_load_b64 s[sdst:sdst+1], s[sbase:sbase+1], offset24s`.
#[inline]
pub const fn encode_s_load_b64(sdst: u8, sbase: u8, offset: i32, scope: Scope) -> [u32; 2] {
    let w0 = SMEM_PREFIX
        | (((scope as u32) & 0x3) << 21)
        | (SMEM_OP_S_LOAD_B64 << 13)
        | (((sdst as u32) & 0x7F) << 6)
        | (((sbase as u32) >> 1) & 0x3F);
    let w1 = ((SGPR_NULL as u32) << 25) | ((offset as u32) & 0x00FF_FFFF);
    [w0, w1]
}

/// Encode GFX12 `v_mov_b32_e32 vdst, imm` (32-bit if inline integer 0..=64, else 64-bit literal).
pub fn encode_v_mov_b32_imm(vdst: u8, imm: u32, out: &mut Vec<u32>) {
    if imm <= 64 {
        let src0 = 0x80u32 + imm;
        let w0 = VOP1_PREFIX | ((vdst as u32) << 17) | (VOP1_OP_V_MOV_B32 << 9) | src0;
        out.push(w0);
    } else {
        let w0 = VOP1_PREFIX | ((vdst as u32) << 17) | (VOP1_OP_V_MOV_B32 << 9) | 0xFF;
        out.push(w0);
        out.push(imm);
    }
}

/// Encode GFX12 96-bit `global_store_b32 vaddr, vsrc, saddr offset:offset scope:scope`.
#[inline]
pub const fn encode_global_store_b32(
    vaddr: u8,
    vsrc: u8,
    saddr: u8,
    offset: i32,
    scope: Scope,
) -> [u32; 3] {
    let w0 = VFLAT_PREFIX
        | VFLAT_SEG_GLOBAL
        | (VGLOBAL_OP_STORE_B32 << 14)
        | ((saddr as u32) & 0x7F);
    let w1 = ((vsrc as u32) << 23) | (((scope as u32) & 0x3) << 18);
    let w2 = (((offset as u32) & 0x00FF_FFFF) << 8) | (vaddr as u32);
    [w0, w1, w2]
}

/// 64-byte AMDHSA Kernel Descriptor (Code Object V3/V4/V5+).
/// Placed at a 64-byte-aligned address; `kernel_code_entry_byte_offset` points
/// to the 256-byte-aligned instruction entry point.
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

/// Lower `spasm` bytecode to a ready-to-load RDNA4 (GFX12) code object blob:
/// `[0..64]   AmdhsaKernelDescriptor`
/// `[64..256] Zero padding`
/// `[256..]   GFX12 machine words + `s_code_end` prefetch padding`
pub fn lower_to_code_object(bytecode: &[u8]) -> Result<Vec<u8>, IsaError> {
    let decoded = decode_bytecode(bytecode)?;
    if !decoded.arch.is_rdna4() {
        return Err(IsaError::UnsupportedArch(decoded.arch as u32));
    }

    let mut max_vgpr: u32 = 0;
    let mut words = Vec::with_capacity(decoded.ops.len() * 3 + 64);

    for op in decoded.ops {
        match op {
            Op::Rdna4SNop(imm) => words.push(encode_s_nop(imm)),
            Op::Rdna4SEndpgm => words.push(encode_s_endpgm()),
            Op::Rdna4SWaitKmcnt(cnt) => words.push(encode_s_wait_kmcnt(cnt)),
            Op::Rdna4SWaitStorecnt(cnt) => words.push(encode_s_wait_storecnt(cnt)),
            Op::Rdna4SLoadB64 {
                sdst,
                sbase,
                offset,
                scope,
            } => {
                words.extend_from_slice(&encode_s_load_b64(sdst, sbase, offset, scope));
            }
            Op::Rdna4VMovB32Imm { vdst, imm } => {
                max_vgpr = max_vgpr.max(vdst as u32 + 1);
                encode_v_mov_b32_imm(vdst, imm, &mut words);
            }
            Op::Rdna4GlobalStoreB32 {
                vaddr,
                vsrc,
                saddr,
                offset,
                scope,
            } => {
                max_vgpr = max_vgpr.max(vaddr as u32 + 1).max(vsrc as u32 + 1);
                words.extend_from_slice(&encode_global_store_b32(
                    vaddr, vsrc, saddr, offset, scope,
                ));
            }
        }
    }

    // Pad with 64 DWORDs (256 bytes) of `s_code_end` so SQ instruction prefetch
    // never fetches past the end of valid code.
    for _ in 0..64 {
        words.push(encode_s_code_end());
    }

    // Wave32 VGPR granularity on GFX12 is 8 VGPRs: granulated = (max(1, count) - 1) / 8.
    let gran_vgprs = (max_vgpr.max(1) - 1) / 8;

    // COMPUTE_PGM_RSRC1 for GFX12 Wave32:
    // - GRANULATED_WORKITEM_VGPR_COUNT [5:0]
    // - FLOAT_DENORM_MODE_16_64 [19:18] = 3 (preserve denorms)
    // - MEM_ORDERED [30] = 1
    // - FWD_PROGRESS [31] = 1
    let rsrc1: u32 = (gran_vgprs & 0x3F) | (3 << 18) | (1 << 30) | (1 << 31);

    // COMPUTE_PGM_RSRC2:
    // - ENABLE_PRIVATE_SEGMENT [0] = 0
    // - USER_SGPR_COUNT [5:1] = 2 (kernarg_segment_ptr in s[0:1])
    // - ENABLE_SGPR_WORKGROUP_ID_X [7] = 1
    let rsrc2: u32 = (2 << 1) | (1 << 7);

    // COMPUTE_PGM_RSRC3 (GFX12): 0
    let rsrc3: u32 = 0;

    // kernel_code_properties:
    // - ENABLE_SGPR_KERNARG_SEGMENT_PTR [3] = 1
    // - ENABLE_WAVEFRONT_SIZE32 [10] = 1
    let props: u16 = (1 << 3) | (1 << 10);

    let desc = AmdhsaKernelDescriptor {
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        kernarg_size: 0,
        reserved0: 0,
        kernel_code_entry_byte_offset: CODE_ENTRY_OFFSET as i64,
        reserved1: [0; 20],
        compute_pgm_rsrc3: rsrc3,
        compute_pgm_rsrc1: rsrc1,
        compute_pgm_rsrc2: rsrc2,
        kernel_code_properties: props,
        reserved2: [0; 6],
    };

    let mut blob = vec![0u8; CODE_ENTRY_OFFSET + words.len() * 4];
    let desc_bytes: [u8; 64] = unsafe { std::mem::transmute(desc) };
    blob[0..64].copy_from_slice(&desc_bytes);

    for (i, w) in words.iter().enumerate() {
        let off = CODE_ENTRY_OFFSET + i * 4;
        blob[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }

    Ok(blob)
}
