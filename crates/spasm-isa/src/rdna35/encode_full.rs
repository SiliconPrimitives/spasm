//! Complete RDNA 3.5 (GFX11.5) instruction encoders for all 24 encoding formats,
//! VOP3/VOP3P modifiers, DPP8/DPP16, and VOPD dual-issue packets.
//!
//! Bit positions verified against AMD official `amdgpu_isa_rdna3_5.xml`.

pub use crate::rdna4::encode_full::{DppExt, EncodedInst, Vop3Mods, Vop3pMods};
use crate::rdna4::operand::{Src, SGPR_NULL};
use crate::IsaError;

// Encoding prefixes (word 0 MSB fields)
pub const PREF_SOPP: u32    = 0x17F << 23; // 101111111
pub const PREF_SOP1: u32    = 0x17D << 23; // 101111101
pub const PREF_SOPC: u32    = 0x17E << 23; // 101111110
pub const PREF_SOPK: u32    = 0xB   << 28; // 1011
pub const PREF_SOP2: u32    = 0x2   << 30; // 10
pub const PREF_SMEM: u32    = 0x3D  << 26; // 111101
pub const PREF_VOP1: u32    = 0x3F  << 25; // 0111111
pub const PREF_VOPC: u32    = 0x3E  << 25; // 0111110
pub const PREF_VOP3: u32    = 0x35  << 26; // 110101
pub const PREF_VOP3P: u32   = 0xCC  << 24; // 11001100
pub const PREF_VINTERP: u32 = 0xCD  << 24; // 11001101
pub const PREF_LDSDIR: u32  = 0xCE  << 24; // 11001110
pub const PREF_VOPD: u32    = 0x32  << 26; // 110010
pub const PREF_DS: u32      = 0x36  << 26; // 110110
pub const PREF_FLAT: u32    = 0x37  << 26; // 110111
pub const PREF_MUBUF: u32   = 0x38  << 26; // 111000
pub const PREF_MTBUF: u32   = 0x3A  << 26; // 111010
pub const PREF_MIMG: u32    = 0x3C  << 26; // 111100
pub const PREF_EXP: u32     = 0x3E  << 26; // 111110

// FLAT segment selectors (bits [17:16] of word 0)
pub const FLAT_SEG_FLAT: u32    = 0 << 16;
pub const FLAT_SEG_SCRATCH: u32 = 1 << 16;
pub const FLAT_SEG_GLOBAL: u32  = 2 << 16;

/// Encode GFX11 `s_waitcnt` 16-bit immediate:
/// - `VM_CNT`   `[15:10]` (6 bits, 0x3F = do not wait)
/// - `LGKM_CNT` `[9:4]`   (6 bits, 0x3F = do not wait)
/// - `EXP_CNT`  `[2:0]`   (3 bits, 0x07 = do not wait)
#[inline]
pub const fn encode_waitcnt(vmcnt: Option<u8>, lgkmcnt: Option<u8>, expcnt: Option<u8>) -> u16 {
    let vm = match vmcnt {
        Some(v) if v <= 0x3F => v as u16,
        _ => 0x3F,
    };
    let lgkm = match lgkmcnt {
        Some(v) if v <= 0x3F => v as u16,
        _ => 0x3F,
    };
    let exp = match expcnt {
        Some(v) if v <= 0x07 => v as u16,
        _ => 0x07,
    };
    (vm << 10) | (lgkm << 4) | exp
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

/// Encode 64-bit GFX11.5 SMEM instruction.
/// - `sbase` is an even SGPR (`0..=104`), stored shifted right by 1 in `[5:0]`.
/// - `offset` is a 21-bit signed byte offset (`-(1<<20)..(1<<20)`).
/// - `soffset` is `SGPR_NULL` (0x7C) when unused.
#[allow(clippy::too_many_arguments)]
pub fn enc_smem(
    op: u16,
    sdata: u8,
    sbase: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> Result<EncodedInst, IsaError> {
    if (sbase & 1) != 0 || sbase > 104 {
        return Err(IsaError::InvalidInstruction(
            "SMEM sbase must be an even SGPR <= 104",
        ));
    }
    if !(-(1 << 20)..(1 << 20)).contains(&offset) {
        return Err(IsaError::InvalidInstruction(
            "SMEM offset out of 21-bit signed range",
        ));
    }
    let w0 = PREF_SMEM
        | (((op as u32) & 0xFF) << 18)
        | (u32::from(glc) << 14)
        | (u32::from(dlc) << 13)
        | (((sdata as u32) & 0x7F) << 6)
        | (((sbase as u32) >> 1) & 0x3F);
    let w1 = (((soffset as u32) & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

pub fn enc_vop1(op: u16, vdst: u8, src0: Src, dpp: DppExt) -> Result<EncodedInst, IsaError> {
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
    let (c0, ext) = if let Some(m) = dpp.src0_marker() {
        (m, dpp.ext_word())
    } else {
        src0.encode_9bit()
    };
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
    let (c0, l0) = if let Some(m) = dpp.src0_marker() {
        (m, None)
    } else {
        src0.encode_9bit()
    };
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = match src2 {
        Some(s) => s.encode_9bit(),
        None => (0x80, None),
    };
    let lit = merge_lit(&[l0, l1, l2])?;
    if lit.is_some() && !matches!(dpp, DppExt::None) {
        return Err(IsaError::InvalidInstruction(
            "VOP3 cannot combine DPP and 32-bit literal",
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
    if let Some(w2) = dpp.ext_word().or(lit) {
        Ok(EncodedInst::from_slice(&[w0, w1, w2]))
    } else {
        Ok(EncodedInst::from_slice(&[w0, w1]))
    }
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
    let (c0, l0) = if let Some(m) = dpp.src0_marker() {
        (m, None)
    } else {
        src0.encode_9bit()
    };
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = match src2 {
        Some(s) => s.encode_9bit(),
        None => (0x80, None),
    };
    let lit = merge_lit(&[l0, l1, l2])?;
    if lit.is_some() && !matches!(dpp, DppExt::None) {
        return Err(IsaError::InvalidInstruction(
            "VOP3_SDST cannot combine DPP and 32-bit literal",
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
    if let Some(w2) = dpp.ext_word().or(lit) {
        Ok(EncodedInst::from_slice(&[w0, w1, w2]))
    } else {
        Ok(EncodedInst::from_slice(&[w0, w1]))
    }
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
    let (c0, l0) = if let Some(m) = dpp.src0_marker() {
        (m, None)
    } else {
        src0.encode_9bit()
    };
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = match src2 {
        Some(s) => s.encode_9bit(),
        None => (0x80, None),
    };
    let lit = merge_lit(&[l0, l1, l2])?;
    if lit.is_some() && !matches!(dpp, DppExt::None) {
        return Err(IsaError::InvalidInstruction(
            "VOP3P cannot combine DPP and 32-bit literal",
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
    if let Some(w2) = dpp.ext_word().or(lit) {
        Ok(EncodedInst::from_slice(&[w0, w1, w2]))
    } else {
        Ok(EncodedInst::from_slice(&[w0, w1]))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vopd(
    opx: u16,
    opy: u16,
    vdstx: u8,
    srcx0: Src,
    vsrcx1: u8,
    vdsty: u8,
    srcy0: Src,
    vsrcy1: u8,
    mandatory_lit: Option<u32>,
) -> Result<EncodedInst, IsaError> {
    if (vdstx & 1) == (vdsty & 1) {
        return Err(IsaError::InvalidInstruction(
            "VOPD vdstx and vdsty must have opposite parity (one even, one odd)",
        ));
    }
    let (cx0, lx) = srcx0.encode_9bit();
    let (cy0, ly) = srcy0.encode_9bit();
    let lit = merge_lit(&[lx, ly, mandatory_lit])?;
    let w0 = PREF_VOPD
        | (((opx as u32) & 0xF) << 22)
        | (((opy as u32) & 0x1F) << 17)
        | ((vsrcx1 as u32) << 9)
        | (cx0 as u32);
    let w1 = ((vdstx as u32) << 24)
        | (((vdsty as u32) >> 1) << 17)
        | ((vsrcy1 as u32) << 9)
        | (cy0 as u32);
    if let Some(w2) = lit {
        Ok(EncodedInst::from_slice(&[w0, w1, w2]))
    } else {
        Ok(EncodedInst::from_slice(&[w0, w1]))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vinterp(
    op: u16,
    vdst: u8,
    src0: Src,
    src1: Src,
    src2: Src,
    wait_exp: u8,
    opsel: u8,
    clamp: bool,
    neg: u8,
) -> Result<EncodedInst, IsaError> {
    let (c0, l0) = src0.encode_9bit();
    let (c1, l1) = src1.encode_9bit();
    let (c2, l2) = src2.encode_9bit();
    if l0.is_some() || l1.is_some() || l2.is_some() {
        return Err(IsaError::InvalidInstruction(
            "VINTERP does not support 32-bit literals",
        ));
    }
    let w0 = PREF_VINTERP
        | (((op as u32) & 0x7F) << 16)
        | (u32::from(clamp) << 15)
        | (((opsel as u32) & 0xF) << 11)
        | (((wait_exp as u32) & 0x7) << 8)
        | (vdst as u32);
    let w1 = (((neg as u32) & 0x7) << 29)
        | ((c2 as u32) << 18)
        | ((c1 as u32) << 9)
        | (c0 as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

pub fn enc_ldsdir(
    op: u16,
    vdst: u8,
    attr: u8,
    attr_chan: u8,
    wait_vdst: u8,
) -> EncodedInst {
    let w0 = PREF_LDSDIR
        | (((op as u32) & 3) << 20)
        | (((wait_vdst as u32) & 0xF) << 16)
        | (((attr as u32) & 0x3F) << 10)
        | (((attr_chan as u32) & 3) << 8)
        | (vdst as u32);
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
    let w0 = PREF_DS
        | (((op as u32) & 0xFF) << 18)
        | (u32::from(gds) << 17)
        | ((offset1 as u32) << 8)
        | (offset0 as u32);
    let w1 = ((vdst as u32) << 24)
        | ((data1 as u32) << 16)
        | ((data0 as u32) << 8)
        | (addr as u32);
    EncodedInst::from_slice(&[w0, w1])
}

/// Encode 64-bit GFX11.5 FLAT / GLOBAL / SCRATCH instruction.
/// - `seg`: `FLAT_SEG_FLAT`, `FLAT_SEG_SCRATCH`, or `FLAT_SEG_GLOBAL`.
/// - `offset`: 13-bit signed byte offset (`-4096..=4095`).
/// - `saddr`: SGPR base (or `SGPR_NULL` = `0x7C` when unused).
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
    dlc: bool,
    sve: bool,
) -> Result<EncodedInst, IsaError> {
    if !(-4096..=4095).contains(&offset) {
        return Err(IsaError::InvalidInstruction(
            "FLAT/GLOBAL/SCRATCH offset out of 13-bit signed range (-4096..=4095)",
        ));
    }
    if seg == FLAT_SEG_GLOBAL && saddr != SGPR_NULL && (saddr > 104 || (saddr & 1) != 0) {
        return Err(IsaError::InvalidInstruction(
            "GLOBAL saddr must be an even SGPR <= 104 or off/null",
        ));
    }
    let w0 = PREF_FLAT
        | (((op as u32) & 0x7F) << 18)
        | (seg & (3 << 16))
        | (u32::from(slc) << 15)
        | (u32::from(glc) << 14)
        | (u32::from(dlc) << 13)
        | ((offset as u32) & 0x1FFF);
    let w1 = ((vdst as u32) << 24)
        | (u32::from(sve) << 23)
        | (((saddr as u32) & 0x7F) << 16)
        | ((data as u32) << 8)
        | (addr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

/// Encode 64-bit GFX11.5 MUBUF instruction.
/// - `srsrc` is a 4-SGPR-aligned base (`0, 4, 8, ..., 100`), stored as `srsrc >> 2`.
/// - `offset` is a 12-bit unsigned byte offset (`0..=4095`).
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
    tfe: bool,
    glc: bool,
    slc: bool,
    dlc: bool,
) -> Result<EncodedInst, IsaError> {
    if offset > 0xFFF {
        return Err(IsaError::InvalidInstruction(
            "MUBUF offset out of 12-bit unsigned range (0..=4095)",
        ));
    }
    if (srsrc & 3) != 0 || srsrc > 104 {
        return Err(IsaError::InvalidInstruction(
            "MUBUF srsrc must be 4-SGPR aligned (<= 104)",
        ));
    }
    let w0 = PREF_MUBUF
        | (((op as u32) & 0xFF) << 18)
        | (u32::from(glc) << 14)
        | (u32::from(dlc) << 13)
        | (u32::from(slc) << 12)
        | ((offset as u32) & 0xFFF);
    let w1 = ((soffset as u32) << 24)
        | (u32::from(idxen) << 23)
        | (u32::from(offen) << 22)
        | (u32::from(tfe) << 21)
        | ((((srsrc as u32) >> 2) & 0x1F) << 16)
        | ((vdata as u32) << 8)
        | (vaddr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

/// Encode 64-bit GFX11.5 MTBUF instruction.
#[allow(clippy::too_many_arguments)]
pub fn enc_mtbuf(
    op: u16,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    soffset: u8,
    offset: u16,
    format: u8,
    offen: bool,
    idxen: bool,
    tfe: bool,
    glc: bool,
    slc: bool,
    dlc: bool,
) -> Result<EncodedInst, IsaError> {
    if offset > 0xFFF {
        return Err(IsaError::InvalidInstruction(
            "MTBUF offset out of 12-bit unsigned range (0..=4095)",
        ));
    }
    if (srsrc & 3) != 0 || srsrc > 104 {
        return Err(IsaError::InvalidInstruction(
            "MTBUF srsrc must be 4-SGPR aligned (<= 104)",
        ));
    }
    let w0 = PREF_MTBUF
        | (((format as u32) & 0x7F) << 19)
        | (((op as u32) & 0xF) << 15)
        | (u32::from(glc) << 14)
        | (u32::from(dlc) << 13)
        | (u32::from(slc) << 12)
        | ((offset as u32) & 0xFFF);
    let w1 = ((soffset as u32) << 24)
        | (u32::from(idxen) << 23)
        | (u32::from(offen) << 22)
        | (u32::from(tfe) << 21)
        | ((((srsrc as u32) >> 2) & 0x1F) << 16)
        | ((vdata as u32) << 8)
        | (vaddr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

/// Encode 64-bit (contiguous `vaddr`) or 96-bit (NSA1 `vaddr[0..5]`) GFX11.5 MIMG instruction.
#[allow(clippy::too_many_arguments)]
pub fn enc_mimg(
    op: u16,
    vdata: u8,
    vaddr: [u8; 5],
    nsa: bool,
    srsrc: u8,
    ssamp: u8,
    dmask: u8,
    dim: u8,
    unorm: bool,
    r128: bool,
    d16: bool,
    a16: bool,
    lwe: bool,
    tfe: bool,
    glc: bool,
    slc: bool,
    dlc: bool,
) -> Result<EncodedInst, IsaError> {
    if (srsrc & 3) != 0 || srsrc > 104 {
        return Err(IsaError::InvalidInstruction(
            "MIMG srsrc must be 4-SGPR aligned (<= 104)",
        ));
    }
    if (ssamp & 3) != 0 || ssamp > 104 {
        return Err(IsaError::InvalidInstruction(
            "MIMG ssamp must be 4-SGPR aligned (<= 104)",
        ));
    }
    let w0 = PREF_MIMG
        | (((op as u32) & 0xFF) << 18)
        | (u32::from(d16) << 17)
        | (u32::from(a16) << 16)
        | (u32::from(r128) << 15)
        | (u32::from(glc) << 14)
        | (u32::from(dlc) << 13)
        | (u32::from(slc) << 12)
        | (((dmask as u32) & 0xF) << 8)
        | (u32::from(unorm) << 7)
        | (((dim as u32) & 7) << 2)
        | u32::from(nsa);
    let w1 = ((((ssamp as u32) >> 2) & 0x1F) << 26)
        | (u32::from(lwe) << 22)
        | (u32::from(tfe) << 21)
        | ((((srsrc as u32) >> 2) & 0x1F) << 16)
        | ((vdata as u32) << 8)
        | (vaddr[0] as u32);
    if nsa {
        let w2 = ((vaddr[4] as u32) << 24)
            | ((vaddr[3] as u32) << 16)
            | ((vaddr[2] as u32) << 8)
            | (vaddr[1] as u32);
        Ok(EncodedInst::from_slice(&[w0, w1, w2]))
    } else {
        Ok(EncodedInst::from_slice(&[w0, w1]))
    }
}

pub fn enc_exp(tgt: u8, en: u8, vsrc: [u8; 4], done: bool, row_en: bool) -> EncodedInst {
    let w0 = PREF_EXP
        | (u32::from(row_en) << 13)
        | (u32::from(done) << 11)
        | (((tgt as u32) & 0x3F) << 4)
        | ((en as u32) & 0xF);
    let w1 = ((vsrc[3] as u32) << 24)
        | ((vsrc[2] as u32) << 16)
        | ((vsrc[1] as u32) << 8)
        | (vsrc[0] as u32);
    EncodedInst::from_slice(&[w0, w1])
}
