//! RDNA 3.5 (GFX11.5) disassembler hooks plugged into [`crate::decode_rdna`].

pub use crate::decode_rdna::DecodedInst;
use crate::decode_rdna::{
    disassemble_rdna, disassemble_rdna_to_string, reg_count, CommonFmt, CommonInstView,
    CommonOpKind, CommonOpRole, CommonOpSpec, RdnaDecodeArch,
};
use crate::rdna35::isa_gen::{
    lookup_full_by_fmt_op, lookup_full_by_mnemonic, EncFmt, FullInstDesc, OpKind, OpRole, OpSpec,
    FLAG_BRANCH, FLAG_IS_ATOMIC, FLAG_MANDATORY_LIT, FLAG_TRUE16, FLAG_VOP3P_HI_DEFAULT,
    FLAG_WAVE_MASK_DST,
};
use crate::rdna4::operand::{
    format_img_dim, format_scalar_range, format_scalar_reg, format_vgpr_range, Src, SGPR_NULL,
};
use crate::IsaError;

fn sign_extend_13(v: u32) -> i32 {
    let raw = (v & 0x1FFF) as i32;
    if (raw & 0x1000) != 0 {
        raw | !0x1FFF
    } else {
        raw
    }
}

fn sign_extend_21(v: u32) -> i32 {
    let raw = (v & 0x001F_FFFF) as i32;
    if (raw & 0x0010_0000) != 0 {
        raw | !0x001F_FFFF
    } else {
        raw
    }
}

fn format_waitcnt(imm: u16) -> String {
    // Bit 3 is unused; if set, emit raw hex so re-assembly preserves exact bits.
    if (imm & 0x0008) != 0 {
        return format!("s_waitcnt 0x{imm:x}");
    }
    let vm = (imm >> 10) & 0x3F;
    let lgkm = (imm >> 4) & 0x3F;
    let exp = imm & 0x07;
    let mut parts = Vec::new();
    if vm != 0x3F {
        parts.push(format!("vmcnt({vm})"));
    }
    if exp != 0x07 {
        parts.push(format!("expcnt({exp})"));
    }
    if lgkm != 0x3F {
        parts.push(format!("lgkmcnt({lgkm})"));
    }
    if parts.is_empty() {
        format!("s_waitcnt 0x{imm:x}")
    } else {
        format!("s_waitcnt {}", parts.join(" "))
    }
}


fn map_op_spec(spec: OpSpec) -> CommonOpSpec {
    let role = match spec.role {
        OpRole::None => CommonOpRole::None,
        OpRole::Sdst => CommonOpRole::Sdst,
        OpRole::Ssrc0 => CommonOpRole::Ssrc0,
        OpRole::Ssrc1 => CommonOpRole::Ssrc1,
        OpRole::Simm16 => CommonOpRole::Simm16,
        OpRole::Vdst => CommonOpRole::Vdst,
        OpRole::Src0 => CommonOpRole::Src0,
        OpRole::Src1 => CommonOpRole::Src1,
        OpRole::Src2 => CommonOpRole::Src2,
        OpRole::Vsrc1 => CommonOpRole::Vsrc1,
        OpRole::Vcc => CommonOpRole::Vcc,
        OpRole::Lit => CommonOpRole::Lit,
        OpRole::DsAddr => CommonOpRole::DsAddr,
        OpRole::DsData0 => CommonOpRole::DsData0,
        OpRole::DsData1 => CommonOpRole::DsData1,
        _ => CommonOpRole::Other,
    };
    let kind = match spec.kind {
        OpKind::Sgpr => CommonOpKind::Sgpr,
        OpKind::Vgpr => CommonOpKind::Vgpr,
        OpKind::Vcc => CommonOpKind::Vcc,
        OpKind::Exec => CommonOpKind::Exec,
        OpKind::Imm => CommonOpKind::Imm,
        _ => CommonOpKind::Other,
    };
    CommonOpSpec { role, kind, bits: spec.bits }
}

fn map_desc(d: &'static FullInstDesc) -> CommonInstView {
    CommonInstView {
        mnemonic: d.mnemonic,
        n_ops: d.n_ops,
        ops: [
            map_op_spec(d.ops[0]),
            map_op_spec(d.ops[1]),
            map_op_spec(d.ops[2]),
            map_op_spec(d.ops[3]),
            map_op_spec(d.ops[4]),
        ],
        is_branch: (d.flags & FLAG_BRANCH) != 0,
        mandatory_lit: (d.flags & FLAG_MANDATORY_LIT) != 0,
        true16: (d.flags & FLAG_TRUE16) != 0,
        wave_mask_dst: (d.flags & FLAG_WAVE_MASK_DST) != 0,
        vop3p_hi_default: (d.flags & FLAG_VOP3P_HI_DEFAULT) != 0,
    }
}

struct Rdna35Decode;

impl RdnaDecodeArch for Rdna35Decode {
    const VOP1_OP_MASK: u32 = 0xFF;
    const VINTERP_OP_MASK: u32 = 0x7F;
    const EXPORT_MNEMONIC: &'static str = "exp";
    const DS_HAS_GDS: bool = true;
    const DS_NAME: &'static str = "DS";

    fn lookup_common(fmt: CommonFmt, op: u16) -> Option<CommonInstView> {
        let ef = match fmt {
            CommonFmt::Sopp => EncFmt::Sopp,
            CommonFmt::Sop1 => EncFmt::Sop1,
            CommonFmt::Sop2 => EncFmt::Sop2,
            CommonFmt::Sopc => EncFmt::Sopc,
            CommonFmt::Sopk => EncFmt::Sopk,
            CommonFmt::Vop1 => EncFmt::Vop1,
            CommonFmt::Vop2 => EncFmt::Vop2,
            CommonFmt::Vopc => EncFmt::Vopc,
            CommonFmt::Vop3 => EncFmt::Vop3,
            CommonFmt::Vop3Sdst => EncFmt::Vop3Sdst,
            CommonFmt::Vop3p => EncFmt::Vop3p,
            CommonFmt::VopdX => EncFmt::VopdX,
            CommonFmt::VopdY => EncFmt::VopdY,
            CommonFmt::Vinterp => EncFmt::Vinterp,
            CommonFmt::Ds => EncFmt::Ds,
        };
        lookup_full_by_fmt_op(ef, op).map(map_desc)
    }

    fn has_e32_form(mnemonic: &str) -> bool {
        lookup_full_by_mnemonic(mnemonic)
            .iter()
            .any(|d| matches!(d.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc))
    }

    fn format_sopp_special(mnemonic: &str, imm: u16) -> Option<String> {
        if mnemonic == "s_waitcnt" {
            Some(format_waitcnt(imm))
        } else {
            None
        }
    }

    fn decode_arch_specific(
        w0: u32,
        words: &[u32],
        i: &mut usize,
    ) -> Result<Option<String>, IsaError> {
        let text =         if (w0 & 0xFC00_0000) == (0x3D << 26) {
            // SMEM (64-bit, GFX11.5)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated SMEM word 1"))?;
            *i += 1;
            let op = ((w0 >> 18) & 0xFF) as u16;
            let glc = ((w0 >> 14) & 1) != 0;
            let dlc = ((w0 >> 13) & 1) != 0;
            let sdata = ((w0 >> 6) & 0x7F) as u8;
            let sbase = ((w0 & 0x3F) << 1) as u8;
            let soffset = ((w1 >> 25) & 0x7F) as u8;
            let offset = sign_extend_21(w1);
            match lookup_full_by_fmt_op(EncFmt::Smem, op) {
                Some(d) if d.n_ops == 0 => d.mnemonic.to_string(),
                Some(d) => {
                    let is_atc = d.mnemonic.starts_with("s_atc_probe");
                    let mut s = if is_atc {
                        let base_regs = reg_count(d.ops[1].bits);
                        let off_part = if soffset == SGPR_NULL {
                            if offset >= 0 {
                                format!("0x{offset:x}")
                            } else {
                                format!("{offset}")
                            }
                        } else {
                            format!("{} offset:0x{offset:x}", format_scalar_reg(soffset))
                        };
                        format!(
                            "{} 0x{:x}, {}, {}",
                            d.mnemonic,
                            sdata,
                            format_scalar_range(sbase, base_regs),
                            off_part
                        )
                    } else {
                        let data_regs = reg_count(d.ops[0].bits);
                        let base_regs = reg_count(d.ops[1].bits);
                        let mut out_s = format!(
                            "{} {}, {}, ",
                            d.mnemonic,
                            format_scalar_range(sdata, data_regs),
                            format_scalar_range(sbase, base_regs)
                        );
                        if soffset == SGPR_NULL {
                            if offset >= 0 {
                                out_s.push_str(&format!("0x{offset:x}"));
                            } else {
                                out_s.push_str(&format!("{offset}"));
                            }
                        } else {
                            out_s.push_str(&format!(
                                "{} offset:{}",
                                format_scalar_reg(soffset),
                                offset
                            ));
                        }
                        out_s
                    };
                    if glc {
                        s.push_str(" glc");
                    }
                    if dlc {
                        s.push_str(" dlc");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown SMEM op 0x{op:02x}"),
            }
        } else if (w0 & 0xFF00_0000) == 0xCE00_0000 {
            // LDSDIR (32-bit)
            let op = ((w0 >> 20) & 3) as u16;
            let wait_vdst = ((w0 >> 16) & 0xF) as u8;
            let attr = ((w0 >> 10) & 0x3F) as u8;
            let chan = ((w0 >> 8) & 3) as usize;
            let vdst = (w0 & 0xFF) as u8;
            const CHANS: [&str; 4] = ["x", "y", "z", "w"];
            match lookup_full_by_fmt_op(EncFmt::Ldsdir, op) {
                Some(d) => {
                    let mut s = if d.n_ops >= 2 {
                        format!("{} v{}, attr{}.{}", d.mnemonic, vdst, attr, CHANS[chan])
                    } else {
                        format!("{} v{}", d.mnemonic, vdst)
                    };
                    if wait_vdst != 0 {
                        s.push_str(&format!(" wait_vdst:{wait_vdst}"));
                    }
                    s
                }
                None => format!(".long 0x{w0:08x} ; unknown LDSDIR op 0x{op:x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x37 << 26) {
            // FLAT / SCRATCH / GLOBAL (64-bit, GFX11.5)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated FLAT/GLOBAL/SCRATCH word 1"))?;
            *i += 1;
            let op = ((w0 >> 18) & 0x7F) as u16;
            let seg = (w0 >> 16) & 3;
            let slc = ((w0 >> 15) & 1) != 0;
            let glc = ((w0 >> 14) & 1) != 0;
            let dlc = ((w0 >> 13) & 1) != 0;
            let offset = sign_extend_13(w0);
            let vdst = ((w1 >> 24) & 0xFF) as u8;
            let sve = ((w1 >> 23) & 1) != 0;
            let saddr = ((w1 >> 16) & 0x7F) as u8;
            let data = ((w1 >> 8) & 0xFF) as u8;
            let addr = (w1 & 0xFF) as u8;
            let fmt = match seg {
                0 => EncFmt::Flat,
                1 => EncFmt::FlatScratch,
                _ => EncFmt::FlatGlobal,
            };
            match lookup_full_by_fmt_op(fmt, op) {
                Some(d) => {
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let atomic_rtn = is_atomic && glc;
                    let mut parts = Vec::with_capacity(d.n_ops as usize);
                    for idx in 0..d.n_ops as usize {
                        let spec = d.ops[idx];
                        match spec.role {
                            OpRole::Vdst => {
                                if !is_atomic || atomic_rtn {
                                    parts.push(format_vgpr_range(vdst, reg_count(spec.bits)));
                                }
                            }
                            OpRole::Vaddr => {
                                if fmt == EncFmt::FlatScratch && !sve && addr == 0 {
                                    parts.push("off".to_string());
                                } else if fmt == EncFmt::Flat
                                    || (fmt == EncFmt::FlatGlobal && saddr == SGPR_NULL)
                                {
                                    parts.push(format_vgpr_range(addr, 2));
                                } else {
                                    parts.push(format!("v{addr}"));
                                }
                            }
                            OpRole::Vdata => {
                                parts.push(format_vgpr_range(data, reg_count(spec.bits)));
                            }
                            OpRole::Saddr => {
                                if saddr == SGPR_NULL {
                                    parts.push("off".to_string());
                                } else if fmt == EncFmt::FlatScratch {
                                    parts.push(format_scalar_reg(saddr));
                                } else {
                                    parts.push(format_scalar_range(saddr, 2));
                                }
                            }
                            _ => {}
                        }
                    }
                    let mut s = if parts.is_empty() {
                        d.mnemonic.to_string()
                    } else {
                        format!("{} {}", d.mnemonic, parts.join(", "))
                    };
                    if offset != 0 {
                        s.push_str(&format!(" offset:{offset}"));
                    }
                    if glc {
                        s.push_str(" glc");
                    }
                    if slc {
                        s.push_str(" slc");
                    }
                    if dlc {
                        s.push_str(" dlc");
                    }
                    if sve {
                        s.push_str(" sve");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x} ; unknown {fmt:?} op 0x{op:02x}"
                ),
            }
        } else if (w0 & 0xFC00_0000) == (0x38 << 26) {
            // MUBUF (64-bit)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated MUBUF word 1"))?;
            *i += 1;
            let op = ((w0 >> 18) & 0xFF) as u16;
            let glc = ((w0 >> 14) & 1) != 0;
            let dlc = ((w0 >> 13) & 1) != 0;
            let slc = ((w0 >> 12) & 1) != 0;
            let offset = (w0 & 0xFFF) as u16;
            let soffset = ((w1 >> 24) & 0xFF) as u16;
            let idxen = ((w1 >> 23) & 1) != 0;
            let offen = ((w1 >> 22) & 1) != 0;
            let tfe = ((w1 >> 21) & 1) != 0;
            let srsrc = (((w1 >> 16) & 0x1F) << 2) as u8;
            let vdata = ((w1 >> 8) & 0xFF) as u8;
            let vaddr = (w1 & 0xFF) as u8;
            match lookup_full_by_fmt_op(EncFmt::Mubuf, op) {
                Some(d) if d.n_ops == 0 => d.mnemonic.to_string(),
                Some(d) => {
                    let vdata_regs = reg_count(d.ops[0].bits);
                    let vaddr_str = if !idxen && !offen && vaddr == 0 {
                        "off".to_string()
                    } else if idxen && offen {
                        format_vgpr_range(vaddr, 2)
                    } else {
                        format!("v{vaddr}")
                    };
                    let mut s = format!(
                        "{} {}, {}, {}, {}",
                        d.mnemonic,
                        format_vgpr_range(vdata, vdata_regs),
                        vaddr_str,
                        format_scalar_range(srsrc, 4),
                        Src::format_code(soffset, None),
                    );
                    if idxen {
                        s.push_str(" idxen");
                    }
                    if offen {
                        s.push_str(" offen");
                    }
                    if offset != 0 {
                        s.push_str(&format!(" offset:{offset}"));
                    }
                    if tfe {
                        s.push_str(" tfe");
                    }
                    if glc {
                        s.push_str(" glc");
                    }
                    if slc {
                        s.push_str(" slc");
                    }
                    if dlc {
                        s.push_str(" dlc");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown MUBUF op 0x{op:02x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x3A << 26) {
            // MTBUF (64-bit)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated MTBUF word 1"))?;
            *i += 1;
            let format = ((w0 >> 19) & 0x7F) as u8;
            let op = ((w0 >> 15) & 0xF) as u16;
            let glc = ((w0 >> 14) & 1) != 0;
            let dlc = ((w0 >> 13) & 1) != 0;
            let slc = ((w0 >> 12) & 1) != 0;
            let offset = (w0 & 0xFFF) as u16;
            let soffset = ((w1 >> 24) & 0xFF) as u16;
            let idxen = ((w1 >> 23) & 1) != 0;
            let offen = ((w1 >> 22) & 1) != 0;
            let tfe = ((w1 >> 21) & 1) != 0;
            let srsrc = (((w1 >> 16) & 0x1F) << 2) as u8;
            let vdata = ((w1 >> 8) & 0xFF) as u8;
            let vaddr = (w1 & 0xFF) as u8;
            match lookup_full_by_fmt_op(EncFmt::Mtbuf, op) {
                Some(d) => {
                    let vdata_regs = reg_count(d.ops[0].bits);
                    let vaddr_str = if !idxen && !offen && vaddr == 0 {
                        "off".to_string()
                    } else if idxen && offen {
                        format_vgpr_range(vaddr, 2)
                    } else {
                        format!("v{vaddr}")
                    };
                    let mut s = format!(
                        "{} {}, {}, {}, {} format:{}",
                        d.mnemonic,
                        format_vgpr_range(vdata, vdata_regs),
                        vaddr_str,
                        format_scalar_range(srsrc, 4),
                        Src::format_code(soffset, None),
                        format,
                    );
                    if idxen {
                        s.push_str(" idxen");
                    }
                    if offen {
                        s.push_str(" offen");
                    }
                    if offset != 0 {
                        s.push_str(&format!(" offset:{offset}"));
                    }
                    if tfe {
                        s.push_str(" tfe");
                    }
                    if glc {
                        s.push_str(" glc");
                    }
                    if slc {
                        s.push_str(" slc");
                    }
                    if dlc {
                        s.push_str(" dlc");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown MTBUF op 0x{op:02x}"),
            }
        } else if (w0 & 0xFC00_0000) == (0x3C << 26) {
            // MIMG (64-bit) or MIMG_NSA1 (96-bit)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated MIMG word 1"))?;
            *i += 1;
            let op = ((w0 >> 18) & 0xFF) as u16;
            let d16 = ((w0 >> 17) & 1) != 0;
            let a16 = ((w0 >> 16) & 1) != 0;
            let r128 = ((w0 >> 15) & 1) != 0;
            let glc = ((w0 >> 14) & 1) != 0;
            let dlc = ((w0 >> 13) & 1) != 0;
            let slc = ((w0 >> 12) & 1) != 0;
            let dmask = ((w0 >> 8) & 0xF) as u8;
            let unorm = ((w0 >> 7) & 1) != 0;
            let dim = ((w0 >> 2) & 7) as u8;
            let nsa = (w0 & 1) != 0;
            let ssamp = (((w1 >> 26) & 0x1F) << 2) as u8;
            let lwe = ((w1 >> 22) & 1) != 0;
            let tfe = ((w1 >> 21) & 1) != 0;
            let srsrc = (((w1 >> 16) & 0x1F) << 2) as u8;
            let vdata = ((w1 >> 8) & 0xFF) as u8;
            let vaddr0 = (w1 & 0xFF) as u8;
            let nsa_word = if nsa {
                let w2 = *words
                    .get(*i)
                    .ok_or(IsaError::InvalidBytecode("truncated MIMG NSA1 word 2"))?;
                *i += 1;
                Some(w2)
            } else {
                None
            };
            match lookup_full_by_fmt_op(EncFmt::Mimg, op) {
                Some(d) => {
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let has_samp = d.n_ops >= 4;
                    let data_regs = if d.mnemonic.starts_with("image_gather4") {
                        4
                    } else if dmask != 0 && !is_atomic {
                        dmask.count_ones() as u8
                    } else {
                        reg_count(d.ops[0].bits)
                    };
                    let vaddr_str = if let Some(w2) = nsa_word {
                        let vaddrs = [
                            vaddr0,
                            (w2 & 0xFF) as u8,
                            ((w2 >> 8) & 0xFF) as u8,
                            ((w2 >> 16) & 0xFF) as u8,
                            ((w2 >> 24) & 0xFF) as u8,
                        ];
                        let mut last_nz = 1usize;
                        for (idx, &v) in vaddrs.iter().enumerate() {
                            if v != 0 {
                                last_nz = last_nz.max(idx);
                            }
                        }
                        let list: Vec<String> = vaddrs[..=last_nz]
                            .iter()
                            .map(|v| format!("v{v}"))
                            .collect();
                        format!("[{}]", list.join(", "))
                    } else {
                        format!("v{vaddr0}")
                    };
                    let rsrc_regs = if r128 { 4 } else { 8 };
                    let mut s = if has_samp {
                        format!(
                            "{} {}, {}, {}, {} dmask:0x{:x} dim:{}",
                            d.mnemonic,
                            format_vgpr_range(vdata, data_regs),
                            vaddr_str,
                            format_scalar_range(srsrc, rsrc_regs),
                            format_scalar_range(ssamp, 4),
                            dmask,
                            format_img_dim(dim),
                        )
                    } else {
                        format!(
                            "{} {}, {}, {} dmask:0x{:x} dim:{}",
                            d.mnemonic,
                            format_vgpr_range(vdata, data_regs),
                            vaddr_str,
                            format_scalar_range(srsrc, rsrc_regs),
                            dmask,
                            format_img_dim(dim),
                        )
                    };
                    if unorm {
                        s.push_str(" unorm");
                    }
                    if r128 {
                        s.push_str(" r128");
                    }
                    if d16 {
                        s.push_str(" d16");
                    }
                    if a16 {
                        s.push_str(" a16");
                    }
                    if lwe {
                        s.push_str(" lwe");
                    }
                    if tfe {
                        s.push_str(" tfe");
                    }
                    if glc {
                        s.push_str(" glc");
                    }
                    if slc {
                        s.push_str(" slc");
                    }
                    if dlc {
                        s.push_str(" dlc");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown MIMG op 0x{op:02x}"),
            }
        } else {
            return Ok(None);
        };
        Ok(Some(text))
    }
}

/// Disassemble a slice of GFX11.5 (RDNA 3.5) 32-bit machine words into native assembly lines.
pub fn disassemble(words: &[u32]) -> Result<Vec<DecodedInst>, IsaError> {
    disassemble_rdna::<Rdna35Decode>(words)
}

/// Format disassembled instructions as a multi-line listing (stops before trailing `s_code_end` pad).
pub fn disassemble_to_string(words: &[u32], strip_code_end_pad: bool) -> Result<String, IsaError> {
    disassemble_rdna_to_string::<Rdna35Decode>(words, strip_code_end_pad)
}
