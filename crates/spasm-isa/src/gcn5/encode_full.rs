//! Complete GCN 5 / Vega (GFX9 / `gfx90c`) instruction encoders for all 21 encoding formats,
//! VOP3/VOP3P modifiers, and DPP16.
//!
//! Bit positions verified against AMD official GFX9 XML (`amdgpu_isa_cdna1.xml`).

pub use crate::rdna4::encode_full::{DppExt, EncodedInst, Vop3Mods, Vop3pMods};
use crate::rdna4::operand::Src;
use crate::IsaError;

// GFX9 special scalar register encodings
pub const GFX9_SGPR_VCC_LO: u8 = 0x6A;
pub const GFX9_SGPR_VCC_HI: u8 = 0x6B;
pub const GFX9_SGPR_M0: u8 = 0x7C; // NOTE: M0 is 0x7C on GFX9 (vs 0x7D on RDNA!)
pub const GFX9_SGPR_EXEC_LO: u8 = 0x7E;
pub const GFX9_SGPR_EXEC_HI: u8 = 0x7F;
pub const GFX9_FLAT_SADDR_OFF: u8 = 0x7F; // `off` in FLAT/GLOBAL/SCRATCH saddr field

// Encoding prefixes (word 0 MSB fields, verified against AMD GFX9 XML)
pub const PREF_SOPP: u32    = 0x17F << 23; // 101111111
pub const PREF_SOP1: u32    = 0x17D << 23; // 101111101
pub const PREF_SOPC: u32    = 0x17E << 23; // 101111110
pub const PREF_SOPK: u32    = 0xB   << 28; // 1011
pub const PREF_SOP2: u32    = 0x2   << 30; // 10
pub const PREF_SMEM: u32    = 0x30  << 26; // 110000
pub const PREF_VOP1: u32    = 0x3F  << 25; // 0111111
pub const PREF_VOPC: u32    = 0x3E  << 25; // 0111110
pub const PREF_VOP3: u32    = 0x34  << 26; // 110100
pub const PREF_VOP3P: u32   = 0x1A7 << 23; // 110100111
pub const PREF_VINTRP: u32  = 0x35  << 26; // 110101
pub const PREF_DS: u32      = 0x36  << 26; // 110110
pub const PREF_FLAT: u32    = 0x37  << 26; // 110111
pub const PREF_MUBUF: u32   = 0x38  << 26; // 111000
pub const PREF_MTBUF: u32   = 0x3A  << 26; // 111010
pub const PREF_MIMG: u32    = 0x3C  << 26; // 111100
pub const PREF_EXP: u32     = 0x31  << 26; // 110001

// FLAT segment selectors (bits [15:14] of word 0 on GFX9)
pub const FLAT_SEG_FLAT: u32    = 0 << 14;
pub const FLAT_SEG_SCRATCH: u32 = 1 << 14;
pub const FLAT_SEG_GLOBAL: u32  = 2 << 14;

/// Encode GFX9 `s_waitcnt` 16-bit immediate:
/// - `VM_CNT`   split `[3:0]` (low 4 bits) and `[15:14]` (high 2 bits) = 6 bits (`0x3F` = no wait)
/// - `EXP_CNT`  `[6:4]`  (3 bits, `0x07` = no wait)
/// - `LGKM_CNT` `[11:8]` (4 bits, `0x0F` = no wait)
#[inline]
pub const fn encode_waitcnt(vmcnt: Option<u8>, lgkmcnt: Option<u8>, expcnt: Option<u8>) -> u16 {
    let vm = match vmcnt {
        Some(v) if v <= 0x3F => v as u16,
        _ => 0x3F,
    };
    let lgkm = match lgkmcnt {
        Some(v) if v <= 0x0F => v as u16,
        _ => 0x0F,
    };
    let exp = match expcnt {
        Some(v) if v <= 0x07 => v as u16,
        _ => 0x07,
    };
    (((vm >> 4) & 0x3) << 14) | ((lgkm & 0xF) << 8) | ((exp & 0x7) << 4) | (vm & 0xF)
}

fn merge_lit(lits: &[Option<u32>]) -> Result<Option<u32>, IsaError> {
    let mut out = None;
    for &l in lits {
        if let Some(v) = l {
            if let Some(prev) = out {
                if prev != v {
                    return Err(IsaError::InvalidInstruction(
                        "instruction supports at most one distinct 32-bit literal",
                    ));
                }
            } else {
                out = Some(v);
            }
        }
    }
    Ok(out)
}

pub fn enc_sopp(op: u16, simm16: u16) -> EncodedInst {
    let w0 = PREF_SOPP | (((op as u32) & 0x7F) << 16) | (simm16 as u32);
    EncodedInst::from_slice(&[w0])
}

pub fn enc_sop1(op: u16, sdst: u8, ssrc0: Src) -> Result<EncodedInst, IsaError> {
    let (c0, lit) = ssrc0
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOP1 ssrc0 cannot be a VGPR"))?;
    let w0 = PREF_SOP1
        | (((sdst as u32) & 0x7F) << 16)
        | (((op as u32) & 0xFF) << 8)
        | (c0 as u32);
    if let Some(v) = lit {
        Ok(EncodedInst::from_slice(&[w0, v]))
    } else {
        Ok(EncodedInst::from_slice(&[w0]))
    }
}

pub fn enc_sop2(
    op: u16,
    sdst: u8,
    ssrc0: Src,
    ssrc1: Src,
    mandatory_lit: Option<u32>,
) -> Result<EncodedInst, IsaError> {
    let (c0, l0) = ssrc0
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOP2 ssrc0 cannot be a VGPR"))?;
    let (c1, l1) = ssrc1
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOP2 ssrc1 cannot be a VGPR"))?;
    let lit = merge_lit(&[l0, l1, mandatory_lit])?;
    let w0 = PREF_SOP2
        | (((op as u32) & 0x7F) << 23)
        | (((sdst as u32) & 0x7F) << 16)
        | ((c1 as u32) << 8)
        | (c0 as u32);
    if let Some(v) = lit {
        Ok(EncodedInst::from_slice(&[w0, v]))
    } else {
        Ok(EncodedInst::from_slice(&[w0]))
    }
}

pub fn enc_sopc(op: u16, ssrc0: Src, ssrc1: Src) -> Result<EncodedInst, IsaError> {
    let (c0, l0) = ssrc0
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOPC ssrc0 cannot be a VGPR"))?;
    let (c1, l1) = ssrc1
        .encode_8bit_scalar()
        .ok_or(IsaError::InvalidInstruction("SOPC ssrc1 cannot be a VGPR"))?;
    let lit = merge_lit(&[l0, l1])?;
    let w0 = PREF_SOPC | (((op as u32) & 0x7F) << 16) | ((c1 as u32) << 8) | (c0 as u32);
    if let Some(v) = lit {
        Ok(EncodedInst::from_slice(&[w0, v]))
    } else {
        Ok(EncodedInst::from_slice(&[w0]))
    }
}

pub fn enc_sopk(op: u16, sdst: u8, simm16: u16, mandatory_lit: Option<u32>) -> EncodedInst {
    let w0 = PREF_SOPK
        | (((op as u32) & 0x1F) << 23)
        | (((sdst as u32) & 0x7F) << 16)
        | (simm16 as u32);
    if let Some(v) = mandatory_lit {
        EncodedInst::from_slice(&[w0, v])
    } else {
        EncodedInst::from_slice(&[w0])
    }
}

/// Encode 64-bit GFX9 SMEM instruction.
/// - `sbase` is an even SGPR (`0..=100`), stored shifted right by 1 in `[5:0]`.
/// - `offset` is a 21-bit unsigned byte offset (`0..=0x1F_FFFF`) when `imm = true`.
/// - `soffset`: optional SGPR byte offset (if `Some(reg)` and `offset == 0`, uses `imm=0` mode
///   with `offset = reg`; if both `Some(reg)` and `offset != 0`, uses `imm=1, soffset_en=1`).
#[allow(clippy::too_many_arguments)]
pub fn enc_smem(
    op: u16,
    sdata: u8,
    sbase: u8,
    soffset: Option<u8>,
    offset: u32,
    glc: bool,
    nv: bool,
) -> Result<EncodedInst, IsaError> {
    if (sbase & 1) != 0 || sbase > 100 {
        return Err(IsaError::InvalidInstruction(
            "GFX9 SMEM sbase must be an even SGPR <= 100",
        ));
    }
    if offset > 0x001F_FFFF {
        return Err(IsaError::InvalidInstruction(
            "GFX9 SMEM offset out of 21-bit unsigned range (0..=0x1FFFFF)",
        ));
    }
    let (imm_bit, soff_en_bit, w1) = match soffset {
        None => (1u32, 0u32, offset & 0x001F_FFFF),
        Some(sreg) if offset == 0 => (0u32, 0u32, (sreg as u32) & 0x7F),
        Some(sreg) => (
            1u32,
            1u32,
            (((sreg as u32) & 0x7F) << 25) | (offset & 0x001F_FFFF),
        ),
    };
    let w0 = PREF_SMEM
        | (((op as u32) & 0xFF) << 18)
        | (imm_bit << 17)
        | (u32::from(glc) << 16)
        | (u32::from(nv) << 15)
        | (soff_en_bit << 14)
        | (((sdata as u32) & 0x7F) << 6)
        | (((sbase as u32) >> 1) & 0x3F);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

pub fn enc_vop1(op: u16, vdst: u8, src0: Src, dpp: DppExt) -> Result<EncodedInst, IsaError> {
    if matches!(dpp, DppExt::Dpp8 { .. }) {
        return Err(IsaError::InvalidInstruction("GFX9 does not support DPP8"));
    }
    let (c0, ext) = if let Some(m) = dpp.src0_marker() {
        (m, dpp.ext_word())
    } else {
        src0.encode_9bit()
    };
    let w0 = PREF_VOP1 | ((vdst as u32) << 17) | (((op as u32) & 0xFF) << 9) | (c0 as u32);
    if let Some(w1) = ext {
        Ok(EncodedInst::from_slice(&[w0, w1]))
    } else {
        Ok(EncodedInst::from_slice(&[w0]))
    }
}

pub fn enc_vop2(
    op: u16,
    vdst: u8,
    src0: Src,
    vsrc1: u8,
    mandatory_lit: Option<u32>,
    dpp: DppExt,
) -> Result<EncodedInst, IsaError> {
    if matches!(dpp, DppExt::Dpp8 { .. }) {
        return Err(IsaError::InvalidInstruction("GFX9 does not support DPP8"));
    }
    let (c0, ext) = if let Some(m) = dpp.src0_marker() {
        if mandatory_lit.is_some() {
            return Err(IsaError::InvalidInstruction(
                "VOP2 cannot combine DPP with literal",
            ));
        }
        (m, dpp.ext_word())
    } else {
        let (c, l) = src0.encode_9bit();
        (c, merge_lit(&[l, mandatory_lit])?)
    };
    let w0 = (((op as u32) & 0x3F) << 25)
        | ((vdst as u32) << 17)
        | ((vsrc1 as u32) << 9)
        | (c0 as u32);
    if let Some(w1) = ext {
        Ok(EncodedInst::from_slice(&[w0, w1]))
    } else {
        Ok(EncodedInst::from_slice(&[w0]))
    }
}

pub fn enc_vopc(op: u16, src0: Src, vsrc1: u8, dpp: DppExt) -> Result<EncodedInst, IsaError> {
    if !matches!(dpp, DppExt::None) {
        return Err(IsaError::InvalidInstruction(
            "GFX9 VOPC does not support DPP",
        ));
    }
    let (c0, ext) = src0.encode_9bit();
    let w0 = PREF_VOPC | (((op as u32) & 0xFF) << 17) | ((vsrc1 as u32) << 9) | (c0 as u32);
    if let Some(w1) = ext {
        Ok(EncodedInst::from_slice(&[w0, w1]))
    } else {
        Ok(EncodedInst::from_slice(&[w0]))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vop3(
    op: u16,
    vdst: u8,
    src0: Src,
    src1: Src,
    src2: Option<Src>,
    mods: Vop3Mods,
    dpp: DppExt,
) -> Result<EncodedInst, IsaError> {
    if !matches!(dpp, DppExt::None) {
        return Err(IsaError::InvalidInstruction(
            "GFX9 VOP3 does not support DPP",
        ));
    }
    let (c0, l0) = src0.encode_9bit();
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = match src2 {
        Some(s) => s.encode_9bit(),
        None => (0x80, None),
    };
    if l0.is_some() || l1.is_some() || l2.is_some() {
        return Err(IsaError::InvalidInstruction(
            "GFX9 VOP3 does not support 32-bit literal constants (use SGPR or VOP1/VOP2)",
        ));
    }
    let w0 = PREF_VOP3
        | (((op as u32) & 0x3FF) << 16)
        | (u32::from(mods.clamp) << 15)
        | (((mods.opsel as u32) & 0xF) << 11)
        | (((mods.abs as u32) & 0x7) << 8)
        | (vdst as u32);
    let w1 = (((mods.neg as u32) & 0x7) << 29)
        | (((mods.omod as u32) & 0x3) << 27)
        | ((c2 as u32) << 18)
        | ((c1 as u32) << 9)
        | (c0 as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vop3_sdst(
    op: u16,
    vdst: u8,
    sdst: u8,
    src0: Src,
    src1: Src,
    src2: Option<Src>,
    mods: Vop3Mods,
    dpp: DppExt,
) -> Result<EncodedInst, IsaError> {
    if !matches!(dpp, DppExt::None) {
        return Err(IsaError::InvalidInstruction(
            "GFX9 VOP3_SDST does not support DPP",
        ));
    }
    let (c0, l0) = src0.encode_9bit();
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = match src2 {
        Some(s) => s.encode_9bit(),
        None => (0x80, None),
    };
    if l0.is_some() || l1.is_some() || l2.is_some() {
        return Err(IsaError::InvalidInstruction(
            "GFX9 VOP3_SDST does not support 32-bit literal constants",
        ));
    }
    let w0 = PREF_VOP3
        | (((op as u32) & 0x3FF) << 16)
        | (u32::from(mods.clamp) << 15)
        | (((sdst as u32) & 0x7F) << 8)
        | (vdst as u32);
    let w1 = (((mods.neg as u32) & 0x7) << 29)
        | (((mods.omod as u32) & 0x3) << 27)
        | ((c2 as u32) << 18)
        | ((c1 as u32) << 9)
        | (c0 as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vop3p(
    op: u16,
    vdst: u8,
    src0: Src,
    src1: Src,
    src2: Option<Src>,
    mods: Vop3pMods,
    dpp: DppExt,
) -> Result<EncodedInst, IsaError> {
    if !matches!(dpp, DppExt::None) {
        return Err(IsaError::InvalidInstruction(
            "GFX9 VOP3P does not support DPP",
        ));
    }
    let (c0, l0) = src0.encode_9bit();
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = match src2 {
        Some(s) => s.encode_9bit(),
        None => (0x80, None),
    };
    if l0.is_some() || l1.is_some() || l2.is_some() {
        return Err(IsaError::InvalidInstruction(
            "GFX9 VOP3P does not support 32-bit literal constants",
        ));
    }
    let hi2 = ((mods.opsel_hi >> 2) & 1) as u32;
    let hi01 = (mods.opsel_hi & 3) as u32;
    let w0 = PREF_VOP3P
        | (((op as u32) & 0x7F) << 16)
        | (u32::from(mods.clamp) << 15)
        | (hi2 << 14)
        | (((mods.opsel as u32) & 7) << 11)
        | (((mods.neg_hi as u32) & 7) << 8)
        | (vdst as u32);
    let w1 = (((mods.neg_lo as u32) & 7) << 29)
        | (hi01 << 27)
        | ((c2 as u32) << 18)
        | ((c1 as u32) << 9)
        | (c0 as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

pub fn enc_vinterp(op: u16, vdst: u8, vsrc: u8, attr: u8, attr_chan: u8) -> EncodedInst {
    let w0 = PREF_VINTRP
        | ((vdst as u32) << 18)
        | (((op as u32) & 0x3) << 16)
        | (((attr as u32) & 0x3F) << 10)
        | (((attr_chan as u32) & 0x3) << 8)
        | (vsrc as u32);
    EncodedInst::from_slice(&[w0])
}

#[allow(clippy::too_many_arguments)]
pub fn enc_ds(
    op: u16,
    vdst: u8,
    addr: u8,
    data0: u8,
    data1: u8,
    offset0: u8,
    offset1: u8,
    gds: bool,
) -> EncodedInst {
    // GFX9 DS: OP at [24:17] (8 bits), GDS at [16], OFFSET1 [15:8], OFFSET0 [7:0]
    let w0 = PREF_DS
        | (((op as u32) & 0xFF) << 17)
        | (u32::from(gds) << 16)
        | ((offset1 as u32) << 8)
        | (offset0 as u32);
    let w1 = ((vdst as u32) << 24)
        | ((data1 as u32) << 16)
        | ((data0 as u32) << 8)
        | (addr as u32);
    EncodedInst::from_slice(&[w0, w1])
}

/// Encode 64-bit GFX9 FLAT / GLOBAL / SCRATCH instruction.
/// - `seg`: `FLAT_SEG_FLAT`, `FLAT_SEG_SCRATCH`, or `FLAT_SEG_GLOBAL`.
/// - `offset`: 13-bit signed (`-4096..=4095`) for GLOBAL/SCRATCH, 12-bit unsigned (`0..=4095`) for FLAT.
/// - `saddr`: even SGPR base `<= 100` (or `GFX9_FLAT_SADDR_OFF = 0x7F` when unused).
#[allow(clippy::too_many_arguments)]
pub fn enc_flat_seg(
    seg: u32,
    op: u16,
    vdst: u8,
    addr: u8,
    data: u8,
    saddr: u8,
    offset: i32,
    glc: bool,
    slc: bool,
    lds: bool,
    nv: bool,
) -> Result<EncodedInst, IsaError> {
    if seg == FLAT_SEG_FLAT {
        if !(0..=4095).contains(&offset) {
            return Err(IsaError::InvalidInstruction(
                "GFX9 FLAT offset out of 12-bit unsigned range (0..=4095)",
            ));
        }
    } else if !(-4096..=4095).contains(&offset) {
        return Err(IsaError::InvalidInstruction(
            "GFX9 GLOBAL/SCRATCH offset out of 13-bit signed range (-4096..=4095)",
        ));
    }
    if seg == FLAT_SEG_GLOBAL && saddr != GFX9_FLAT_SADDR_OFF && (saddr > 100 || (saddr & 1) != 0) {
        return Err(IsaError::InvalidInstruction(
            "GFX9 GLOBAL saddr must be an even SGPR <= 100 or off",
        ));
    }
    let off_mask = if seg == FLAT_SEG_FLAT { 0x0FFF } else { 0x1FFF };
    let w0 = PREF_FLAT
        | (((op as u32) & 0x7F) << 18)
        | (u32::from(slc) << 17)
        | (u32::from(glc) << 16)
        | (seg & (3 << 14))
        | (u32::from(lds) << 13)
        | ((offset as u32) & off_mask);
    let w1 = ((vdst as u32) << 24)
        | (u32::from(nv) << 23)
        | (((saddr as u32) & 0x7F) << 16)
        | ((data as u32) << 8)
        | (addr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

/// Encode 64-bit GFX9 MUBUF instruction.
#[allow(clippy::too_many_arguments)]
pub fn enc_mubuf(
    op: u16,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    soffset: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    lds: bool,
    tfe: bool,
    glc: bool,
    slc: bool,
) -> Result<EncodedInst, IsaError> {
    if offset > 0xFFF {
        return Err(IsaError::InvalidInstruction(
            "MUBUF offset out of 12-bit unsigned range (0..=4095)",
        ));
    }
    if (srsrc & 3) != 0 || srsrc > 100 {
        return Err(IsaError::InvalidInstruction(
            "GFX9 MUBUF srsrc must be 4-SGPR aligned (<= 100)",
        ));
    }
    let w0 = PREF_MUBUF
        | (((op as u32) & 0x7F) << 18)
        | (u32::from(slc) << 17)
        | (u32::from(lds) << 16)
        | (u32::from(glc) << 14)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | ((offset as u32) & 0xFFF);
    let w1 = ((soffset as u32) << 24)
        | (u32::from(tfe) << 23)
        | ((((srsrc as u32) >> 2) & 0x1F) << 16)
        | ((vdata as u32) << 8)
        | (vaddr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

/// Encode 64-bit GFX9 MTBUF instruction.
#[allow(clippy::too_many_arguments)]
pub fn enc_mtbuf(
    op: u16,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    soffset: u8,
    offset: u16,
    dfmt: u8,
    nfmt: u8,
    offen: bool,
    idxen: bool,
    tfe: bool,
    glc: bool,
    slc: bool,
) -> Result<EncodedInst, IsaError> {
    if offset > 0xFFF {
        return Err(IsaError::InvalidInstruction(
            "MTBUF offset out of 12-bit unsigned range (0..=4095)",
        ));
    }
    if (srsrc & 3) != 0 || srsrc > 100 {
        return Err(IsaError::InvalidInstruction(
            "GFX9 MTBUF srsrc must be 4-SGPR aligned (<= 100)",
        ));
    }
    let w0 = PREF_MTBUF
        | (((nfmt as u32) & 0x7) << 23)
        | (((dfmt as u32) & 0xF) << 19)
        | (((op as u32) & 0xF) << 15)
        | (u32::from(glc) << 14)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | ((offset as u32) & 0xFFF);
    let w1 = ((soffset as u32) << 24)
        | (u32::from(tfe) << 23)
        | (u32::from(slc) << 22)
        | ((((srsrc as u32) >> 2) & 0x1F) << 16)
        | ((vdata as u32) << 8)
        | (vaddr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

/// Encode 64-bit GFX9 MIMG instruction.
#[allow(clippy::too_many_arguments)]
pub fn enc_mimg(
    op: u16,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    ssamp: u8,
    dmask: u8,
    unorm: bool,
    glc: bool,
    da: bool,
    a16: bool,
    tfe: bool,
    lwe: bool,
    slc: bool,
    d16: bool,
) -> Result<EncodedInst, IsaError> {
    if (srsrc & 3) != 0 || srsrc > 100 {
        return Err(IsaError::InvalidInstruction(
            "GFX9 MIMG srsrc must be 4-SGPR aligned (<= 100)",
        ));
    }
    if (ssamp & 3) != 0 || ssamp > 100 {
        return Err(IsaError::InvalidInstruction(
            "GFX9 MIMG ssamp must be 4-SGPR aligned (<= 100)",
        ));
    }
    let w0 = PREF_MIMG
        | (u32::from(slc) << 25)
        | ((((op as u32) >> 1) & 0x7F) << 18)
        | (u32::from(lwe) << 17)
        | (u32::from(tfe) << 16)
        | (u32::from(a16) << 15)
        | (u32::from(da) << 14)
        | (u32::from(glc) << 13)
        | (u32::from(unorm) << 12)
        | (((dmask as u32) & 0xF) << 8)
        | ((op as u32) & 1);
    let w1 = (u32::from(d16) << 31)
        | ((((ssamp as u32) >> 2) & 0x1F) << 21)
        | ((((srsrc as u32) >> 2) & 0x1F) << 16)
        | ((vdata as u32) << 8)
        | (vaddr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

pub fn enc_exp(tgt: u8, en: u8, vsrc: [u8; 4], done: bool, compr: bool, vm: bool) -> EncodedInst {
    let w0 = PREF_EXP
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (((tgt as u32) & 0x3F) << 4)
        | ((en as u32) & 0xF);
    let w1 = ((vsrc[3] as u32) << 24)
        | ((vsrc[2] as u32) << 16)
        | ((vsrc[1] as u32) << 8)
        | (vsrc[0] as u32);
    EncodedInst::from_slice(&[w0, w1])
}
