//! Complete RDNA4 (GFX12) instruction encoders for all 24 encoding formats,
//! VOP3/VOP3P modifiers, DPP8/DPP16, and VOPD dual-issue packets.
//!
//! Bit positions verified against AMD official `amdgpu_isa_rdna4.xml` and LLVM GFX12 MC test vectors.

use crate::rdna4::operand::{Scope, Src, SRC_DPP16, SRC_DPP8, SRC_DPP8_FI};
use crate::IsaError;

// Encoding prefixes (word 0 MSB fields)
pub const PREF_SOPP: u32     = 0x17F << 23; // 101111111
pub const PREF_SOP1: u32     = 0x17D << 23; // 101111101
pub const PREF_SOPC: u32     = 0x17E << 23; // 101111110
pub const PREF_SOPK: u32     = 0xB   << 28; // 1011
pub const PREF_SOP2: u32     = 0x2   << 30; // 10
pub const PREF_SMEM: u32     = 0x3D  << 26; // 111101
pub const PREF_VOP1: u32     = 0x3F  << 25; // 0111111
pub const PREF_VOPC: u32     = 0x3E  << 25; // 0111110
pub const PREF_VOP3: u32     = 0x35  << 26; // 110101
pub const PREF_VOP3P: u32    = 0xCC  << 24; // 11001100
pub const PREF_VINTERP: u32  = 0xCD  << 24; // 11001101
pub const PREF_VDSDIR: u32   = 0xCE  << 24; // 11001110
pub const PREF_VOPD: u32     = 0x32  << 26; // 110010
pub const PREF_VDS: u32      = 0x36  << 26; // 110110
pub const PREF_VBUFFER: u32  = 0x31  << 26; // 110001
pub const PREF_VIMAGE: u32   = 0x34  << 26; // 110100
pub const PREF_VSAMPLE: u32  = 0x39  << 26; // 111001
pub const PREF_VEXPORT: u32  = 0x3E  << 26; // 111110
pub const PREF_VFLAT: u32    = 0xEC  << 24; // 11101100
pub const PREF_VSCRATCH: u32 = 0xED  << 24; // 11101101
pub const PREF_VGLOBAL: u32  = 0xEE  << 24; // 11101110

/// Optional DPP8 or DPP16 extension word attached to VOP1/VOP2/VOPC/VOP3/VOP3P.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DppExt {
    None,
    Dpp8 {
        vsrc0: u8,
        lanes: [u8; 8],
        fi: bool,
    },
    Dpp16 {
        vsrc0: u8,
        dpp_ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        fi: bool,
        src0_neg: bool,
        src0_abs: bool,
        src1_neg: bool,
        src1_abs: bool,
    },
}

impl DppExt {
    pub fn src0_marker(self) -> Option<u16> {
        match self {
            Self::None => None,
            Self::Dpp8 { fi, .. } => Some(if fi { SRC_DPP8_FI } else { SRC_DPP8 }),
            Self::Dpp16 { .. } => Some(SRC_DPP16),
        }
    }

    pub fn ext_word(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Dpp8 { vsrc0, lanes, .. } => {
                let mut w = vsrc0 as u32;
                for (i, &sel) in lanes.iter().enumerate() {
                    w |= ((sel as u32) & 7) << (8 + i * 3);
                }
                Some(w)
            }
            Self::Dpp16 {
                vsrc0,
                dpp_ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
                src0_neg,
                src0_abs,
                src1_neg,
                src1_abs,
            } => {
                let w = (vsrc0 as u32)
                    | (((dpp_ctrl as u32) & 0x1FF) << 8)
                    | (u32::from(fi) << 18)
                    | (u32::from(bound_ctrl) << 19)
                    | (u32::from(src0_neg) << 20)
                    | (u32::from(src0_abs) << 21)
                    | (u32::from(src1_neg) << 22)
                    | (u32::from(src1_abs) << 23)
                    | (((bank_mask as u32) & 0xF) << 24)
                    | (((row_mask as u32) & 0xF) << 28);
                Some(w)
            }
        }
    }
}

/// Modifiers for 64-bit VOP3 / VOP3_SDST instructions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vop3Mods {
    pub abs: u8,    // bits [2:0] -> src0..src2 abs
    pub neg: u8,    // bits [2:0] -> src0..src2 neg
    pub opsel: u8,  // bits [3:0] -> src0..src2, dst opsel (1 = hi 16b)
    pub clamp: bool,
    pub omod: u8,   // 0=none, 1=mul:2, 2=mul:4, 3=div:2
}

/// Modifiers for 64-bit VOP3P instructions (packed, dot, WMMA, SWMMAC).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vop3pMods {
    pub neg_lo: u8,   // bits [2:0]
    pub neg_hi: u8,   // bits [2:0]
    pub opsel: u8,    // bits [2:0]
    pub opsel_hi: u8, // bits [2:0] (default 0b111 for packed/dot/wmma)
    pub clamp: bool,
}

/// Packed encoded instruction words (up to 4 DWORDs = 128 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodedInst {
    pub words: [u32; 4],
    pub len: u8,
}

impl EncodedInst {
    pub fn from_slice(s: &[u32]) -> Self {
        let mut words = [0u32; 4];
        let len = s.len().min(4);
        words[..len].copy_from_slice(&s[..len]);
        Self { words, len: len as u8 }
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.words[..self.len as usize]
    }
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

#[allow(clippy::too_many_arguments)]
pub fn enc_smem(
    op: u16,
    sdata: u8,
    sbase: u8,
    soffset: u8,
    ioffset: i32,
    scope: Scope,
    th: u8,
    nv: bool,
) -> Result<EncodedInst, IsaError> {
    if !(-(1 << 23)..(1 << 23)).contains(&ioffset) {
        return Err(IsaError::InvalidInstruction("SMEM ioffset out of 24-bit signed range"));
    }
    let w0 = PREF_SMEM
        | (((th as u32) & 3) << 23)
        | (((scope as u32) & 3) << 21)
        | (u32::from(nv) << 20)
        | (((op as u32) & 0x3F) << 13)
        | (((sdata as u32) & 0x7F) << 6)
        | (((sbase as u32) >> 1) & 0x3F);
    let w1 = (((soffset as u32) & 0x7F) << 25) | ((ioffset as u32) & 0x00FF_FFFF);
    Ok(EncodedInst::from_slice(&[w0, w1]))
}

pub fn enc_vop1(op: u16, vdst: u8, src0: Src, dpp: DppExt) -> Result<EncodedInst, IsaError> {
    let (c0, ext) = if let Some(m) = dpp.src0_marker() {
        (m, dpp.ext_word())
    } else {
        src0.encode_9bit()
    };
    let w0 = PREF_VOP1 | ((vdst as u32) << 17) | (((op as u32) & 0x7F) << 9) | (c0 as u32);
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
            return Err(IsaError::InvalidInstruction("VOP2 cannot combine DPP with literal"));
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
        return Err(IsaError::InvalidInstruction("VOP3 cannot combine DPP and 32-bit literal"));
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
        return Err(IsaError::InvalidInstruction("VOP3_SDST cannot combine DPP and 32-bit literal"));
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
        return Err(IsaError::InvalidInstruction("VOP3P cannot combine DPP and 32-bit literal"));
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
        return Err(IsaError::InvalidInstruction("VINTERP does not support 32-bit literals"));
    }
    let w0 = PREF_VINTERP
        | (((op as u32) & 0x1F) << 16)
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

pub fn enc_vdsdir(
    op: u16,
    vdst: u8,
    attr: u8,
    attr_chan: u8,
    wait_va_vdst: u8,
    wait_vm_vsrc: bool,
) -> EncodedInst {
    let w0 = PREF_VDSDIR
        | (u32::from(wait_vm_vsrc) << 23)
        | (((op as u32) & 3) << 20)
        | (((wait_va_vdst as u32) & 0xF) << 16)
        | (((attr as u32) & 0x3F) << 10)
        | (((attr_chan as u32) & 3) << 8)
        | (vdst as u32);
    EncodedInst::from_slice(&[w0])
}

pub fn enc_vds(
    op: u16,
    vdst: u8,
    addr: u8,
    data0: u8,
    data1: u8,
    offset0: u8,
    offset1: u8,
) -> EncodedInst {
    let w0 = PREF_VDS
        | (((op as u32) & 0xFF) << 18)
        | ((offset1 as u32) << 8)
        | (offset0 as u32);
    let w1 = ((vdst as u32) << 24)
        | ((data1 as u32) << 16)
        | ((data0 as u32) << 8)
        | (addr as u32);
    EncodedInst::from_slice(&[w0, w1])
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vflat_seg(
    seg_prefix: u32,
    op: u16,
    vdst: u8,
    vaddr: u8,
    vsrc: u8,
    saddr: u8,
    ioffset: i32,
    scope: Scope,
    th: u8,
    sve: bool,
    nv: bool,
) -> Result<EncodedInst, IsaError> {
    if !(-(1 << 23)..(1 << 23)).contains(&ioffset) {
        return Err(IsaError::InvalidInstruction("VFLAT/VGLOBAL/VSCRATCH offset out of 24-bit signed range"));
    }
    let w0 = seg_prefix
        | (((op as u32) & 0xFF) << 14)
        | (u32::from(nv) << 7)
        | ((saddr as u32) & 0x7F);
    let w1 = ((vsrc as u32) << 23)
        | (((th as u32) & 7) << 20)
        | (((scope as u32) & 3) << 18)
        | (u32::from(sve) << 17)
        | (vdst as u32);
    let w2 = (((ioffset as u32) & 0x00FF_FFFF) << 8) | (vaddr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1, w2]))
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vbuffer(
    op: u16,
    vdata: u8,
    vaddr: u8,
    rsrc: u8,
    soffset: u8,
    ioffset: i32,
    format: u8,
    offen: bool,
    idxen: bool,
    tfe: bool,
    scope: Scope,
    th: u8,
    nv: bool,
) -> Result<EncodedInst, IsaError> {
    if !(-(1 << 23)..(1 << 23)).contains(&ioffset) {
        return Err(IsaError::InvalidInstruction("VBUFFER offset out of 24-bit signed range"));
    }
    let w0 = PREF_VBUFFER
        | (u32::from(tfe) << 22)
        | (((op as u32) & 0xFF) << 14)
        | (u32::from(nv) << 7)
        | ((soffset as u32) & 0x7F);
    let w1 = (u32::from(idxen) << 31)
        | (u32::from(offen) << 30)
        | (((format as u32) & 0x7F) << 23)
        | (((th as u32) & 7) << 20)
        | (((scope as u32) & 3) << 18)
        | (((rsrc as u32) & 0x1FF) << 9)
        | (vdata as u32);
    let w2 = (((ioffset as u32) & 0x00FF_FFFF) << 8) | (vaddr as u32);
    Ok(EncodedInst::from_slice(&[w0, w1, w2]))
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vimage(
    op: u16,
    vdata: u8,
    vaddr: [u8; 5],
    rsrc: u8,
    dmask: u8,
    dim: u8,
    r128: bool,
    d16: bool,
    a16: bool,
    tfe: bool,
    scope: Scope,
    th: u8,
    nv: bool,
) -> EncodedInst {
    let w0 = PREF_VIMAGE
        | (((dmask as u32) & 0xF) << 22)
        | (((op as u32) & 0xFF) << 14)
        | (u32::from(nv) << 7)
        | (u32::from(a16) << 6)
        | (u32::from(d16) << 5)
        | (u32::from(r128) << 4)
        | ((dim as u32) & 7);
    let w1 = ((vaddr[4] as u32) << 24)
        | (u32::from(tfe) << 23)
        | (((th as u32) & 7) << 20)
        | (((scope as u32) & 3) << 18)
        | (((rsrc as u32) & 0x1FF) << 9)
        | (vdata as u32);
    let w2 = ((vaddr[3] as u32) << 24)
        | ((vaddr[2] as u32) << 16)
        | ((vaddr[1] as u32) << 8)
        | (vaddr[0] as u32);
    EncodedInst::from_slice(&[w0, w1, w2])
}

#[allow(clippy::too_many_arguments)]
pub fn enc_vsample(
    op: u16,
    vdata: u8,
    vaddr: [u8; 4],
    rsrc: u8,
    samp: u8,
    dmask: u8,
    dim: u8,
    unorm: bool,
    r128: bool,
    d16: bool,
    a16: bool,
    lwe: bool,
    tfe: bool,
    scope: Scope,
    th: u8,
    nv: bool,
) -> EncodedInst {
    let w0 = PREF_VSAMPLE
        | (((dmask as u32) & 0xF) << 22)
        | (((op as u32) & 0xFF) << 14)
        | (u32::from(unorm) << 13)
        | (u32::from(nv) << 7)
        | (u32::from(a16) << 6)
        | (u32::from(d16) << 5)
        | (u32::from(r128) << 4)
        | (u32::from(tfe) << 3)
        | ((dim as u32) & 7);
    let w1 = (((samp as u32) & 0x1FF) << 23)
        | (((th as u32) & 7) << 20)
        | (((scope as u32) & 3) << 18)
        | (((rsrc as u32) & 0x1FF) << 9)
        | (u32::from(lwe) << 8)
        | (vdata as u32);
    let w2 = ((vaddr[3] as u32) << 24)
        | ((vaddr[2] as u32) << 16)
        | ((vaddr[1] as u32) << 8)
        | (vaddr[0] as u32);
    EncodedInst::from_slice(&[w0, w1, w2])
}

pub fn enc_vexport(
    tgt: u8,
    en: u8,
    vsrc: [u8; 4],
    done: bool,
    row_en: bool,
) -> EncodedInst {
    let w0 = PREF_VEXPORT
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
