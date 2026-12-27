//! RDNA4 (GFX12) disassembler hooks plugged into [`crate::decode_rdna`].

pub use crate::decode_rdna::DecodedInst;
use crate::decode_rdna::{
    disassemble_rdna, disassemble_rdna_to_string, reg_count, CommonFmt, CommonInstView,
    CommonOpKind, CommonOpRole, CommonOpSpec, RdnaDecodeArch,
};
use crate::rdna4::isa_gen::{
    lookup_full_by_fmt_op, lookup_full_by_mnemonic, EncFmt, FullInstDesc, OpKind, OpRole, OpSpec,
    FLAG_BRANCH, FLAG_IS_ATOMIC, FLAG_IS_STORE, FLAG_MANDATORY_LIT, FLAG_TRUE16,
    FLAG_VOP3P_HI_DEFAULT, FLAG_WAVE_MASK_DST,
};
use crate::rdna4::operand::{
    format_img_dim, format_scalar_range, format_scalar_reg, format_th, format_vgpr_range, Scope,
    SGPR_NULL,
};
use crate::IsaError;

fn sign_extend_24(v: u32) -> i32 {
    let raw = (v & 0x00FF_FFFF) as i32;
    if (raw & 0x0080_0000) != 0 {
        raw | !0x00FF_FFFF
    } else {
        raw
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

struct Rdna4Decode;

impl RdnaDecodeArch for Rdna4Decode {
    const VOP1_OP_MASK: u32 = 0x7F;
    const VINTERP_OP_MASK: u32 = 0x1F;
    const EXPORT_MNEMONIC: &'static str = "export";
    const DS_HAS_GDS: bool = false;
    const DS_NAME: &'static str = "VDS";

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
            CommonFmt::Ds => EncFmt::Vds,
        };
        lookup_full_by_fmt_op(ef, op).map(map_desc)
    }

    fn has_e32_form(mnemonic: &str) -> bool {
        lookup_full_by_mnemonic(mnemonic)
            .iter()
            .any(|d| matches!(d.fmt, EncFmt::Vop1 | EncFmt::Vop2 | EncFmt::Vopc))
    }

    fn decode_arch_specific(
        w0: u32,
        words: &[u32],
        i: &mut usize,
    ) -> Result<Option<String>, IsaError> {
        let text =         if (w0 & 0xFC00_0000) == (0x3D << 26) {
            // SMEM (64-bit)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated SMEM word 1"))?;
            *i += 1;
            let th = ((w0 >> 23) & 0x3) as u8;
            let scope = Scope::from_u8(((w0 >> 21) & 0x3) as u8).unwrap_or(Scope::Cu);
            let nv = ((w0 >> 20) & 1) != 0;
            let op = ((w0 >> 13) & 0x3F) as u16;
            let sdata = ((w0 >> 6) & 0x7F) as u8;
            let sbase = ((w0 & 0x3F) << 1) as u8;
            let soffset = ((w1 >> 25) & 0x7F) as u8;
            let offset = sign_extend_24(w1);
            match lookup_full_by_fmt_op(EncFmt::Smem, op) {
                Some(d) if d.n_ops == 0 => d.mnemonic.to_string(),
                Some(d) => {
                    let is_prefetch = d.mnemonic.starts_with("s_prefetch_");
                    let is_atc = d.mnemonic.starts_with("s_atc_probe");
                    let mut s = if is_prefetch {
                        let sbase_spec = d.ops[..d.n_ops as usize]
                            .iter()
                            .find(|o| o.role == OpRole::Sbase);
                        let mut parts = Vec::new();
                        if let Some(sb) = sbase_spec {
                            parts.push(format_scalar_range(sbase, reg_count(sb.bits)));
                        }
                        if soffset == SGPR_NULL {
                            parts.push(if offset >= 0 {
                                format!("0x{offset:x}")
                            } else {
                                format!("{offset}")
                            });
                            parts.push("null".to_string());
                        } else {
                            parts.push(format!("0x{offset:x}"));
                            parts.push(format_scalar_reg(soffset));
                        }
                        parts.push(format!("0x{sdata:x}"));
                        format!("{} {}", d.mnemonic, parts.join(", "))
                    } else if is_atc {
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
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, false, false)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x}, 0x{w1:08x} ; unknown SMEM op 0x{op:02x}"),
            }
        } else if (w0 & 0xFF00_0000) == 0xCE00_0000 {
            // VDSDIR (32-bit)
            let wait_vm_vsrc = ((w0 >> 23) & 1) != 0;
            let op = ((w0 >> 20) & 3) as u16;
            let wait_va_vdst = ((w0 >> 16) & 0xF) as u8;
            let attr = ((w0 >> 10) & 0x3F) as u8;
            let chan = ((w0 >> 8) & 3) as usize;
            let vdst = (w0 & 0xFF) as u8;
            const CHANS: [&str; 4] = ["x", "y", "z", "w"];
            match lookup_full_by_fmt_op(EncFmt::Vdsdir, op) {
                Some(d) => {
                    let mut s = if d.n_ops >= 2 {
                        format!("{} v{}, attr{}.{}", d.mnemonic, vdst, attr, CHANS[chan])
                    } else {
                        format!("{} v{}", d.mnemonic, vdst)
                    };
                    if wait_va_vdst != 0 {
                        s.push_str(&format!(" wait_va_vdst:{wait_va_vdst}"));
                    }
                    if wait_vm_vsrc {
                        s.push_str(" wait_vm_vsrc:1");
                    }
                    s
                }
                None => format!(".long 0x{w0:08x} ; unknown VDSDIR op 0x{op:x}"),
            }
        } else if matches!(w0 & 0xFF00_0000, 0xEC00_0000 | 0xED00_0000 | 0xEE00_0000) {
            // VFLAT (0xEC), VSCRATCH (0xED), VGLOBAL (0xEE) — 96-bit
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated VFLAT/VGLOBAL/VSCRATCH word 1"))?;
            let w2 = *words
                .get(*i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VFLAT/VGLOBAL/VSCRATCH word 2"))?;
            *i += 2;
            let fmt = match w0 & 0xFF00_0000 {
                0xEC00_0000 => EncFmt::Vflat,
                0xED00_0000 => EncFmt::Vscratch,
                _ => EncFmt::Vglobal,
            };
            let op = ((w0 >> 14) & 0xFF) as u16;
            let nv = ((w0 >> 7) & 1) != 0;
            let saddr = (w0 & 0x7F) as u8;
            let vsrc = ((w1 >> 23) & 0xFF) as u8;
            let th = ((w1 >> 20) & 0x7) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let sve = ((w1 >> 17) & 1) != 0;
            let vdst = (w1 & 0xFF) as u8;
            let vaddr = (w2 & 0xFF) as u8;
            let offset = sign_extend_24(w2 >> 8);
            match lookup_full_by_fmt_op(fmt, op) {
                Some(d) => {
                    let is_store = (d.flags & FLAG_IS_STORE) != 0;
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let atomic_rtn = is_atomic && ((th & 1) != 0);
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
                                if fmt == EncFmt::Vscratch && !sve && vaddr == 0 {
                                    parts.push("off".to_string());
                                } else if fmt == EncFmt::Vflat
                                    || (fmt == EncFmt::Vglobal && saddr == SGPR_NULL)
                                {
                                    parts.push(format_vgpr_range(vaddr, 2));
                                } else {
                                    parts.push(format!("v{vaddr}"));
                                }
                            }
                            OpRole::Vsrc => {
                                parts.push(format_vgpr_range(vsrc, reg_count(spec.bits)));
                            }
                            OpRole::Saddr => {
                                if saddr == SGPR_NULL {
                                    parts.push("off".to_string());
                                } else if fmt == EncFmt::Vscratch {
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
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, is_store, is_atomic)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if sve {
                        s.push_str(" sve");
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown {fmt:?} op 0x{op:02x}"
                ),
            }
        } else if (w0 & 0xFC00_0000) == (0x31 << 26) {
            // VBUFFER (MUBUF / MTBUF, 96-bit)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated VBUFFER word 1"))?;
            let w2 = *words
                .get(*i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VBUFFER word 2"))?;
            *i += 2;
            let tfe = ((w0 >> 22) & 1) != 0;
            let op = ((w0 >> 14) & 0xFF) as u16;
            let nv = ((w0 >> 7) & 1) != 0;
            let soffset = (w0 & 0x7F) as u8;
            let idxen = ((w1 >> 31) & 1) != 0;
            let offen = ((w1 >> 30) & 1) != 0;
            let format = ((w1 >> 23) & 0x7F) as u8;
            let th = ((w1 >> 20) & 0x7) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let rsrc = ((w1 >> 9) & 0x1FF) as u8;
            let vdata = (w1 & 0xFF) as u8;
            let vaddr = (w2 & 0xFF) as u8;
            let offset = sign_extend_24(w2 >> 8);
            match lookup_full_by_fmt_op(EncFmt::Vbuffer, op) {
                Some(d) => {
                    let is_store = (d.flags & FLAG_IS_STORE) != 0;
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let is_tbuf = d.mnemonic.starts_with("tbuffer_");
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
                        format_scalar_range(rsrc, 4),
                        format_scalar_reg(soffset),
                    );
                    if is_tbuf || format != 1 {
                        s.push_str(&format!(" format:{format}"));
                    }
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
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, is_store, is_atomic)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown VBUFFER op 0x{op:02x}"
                ),
            }
        } else if (w0 & 0xFC00_0000) == (0x34 << 26) {
            // VIMAGE (96-bit)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated VIMAGE word 1"))?;
            let w2 = *words
                .get(*i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VIMAGE word 2"))?;
            *i += 2;
            let dmask = ((w0 >> 22) & 0xF) as u8;
            let op = ((w0 >> 14) & 0xFF) as u16;
            let nv = ((w0 >> 7) & 1) != 0;
            let a16 = ((w0 >> 6) & 1) != 0;
            let d16 = ((w0 >> 5) & 1) != 0;
            let r128 = ((w0 >> 4) & 1) != 0;
            let dim = (w0 & 7) as u8;
            let vaddr4 = ((w1 >> 24) & 0xFF) as u8;
            let tfe = ((w1 >> 23) & 1) != 0;
            let th = ((w1 >> 20) & 0x7) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let rsrc = ((w1 >> 9) & 0x1FF) as u8;
            let vdata = (w1 & 0xFF) as u8;
            let vaddrs = [
                (w2 & 0xFF) as u8,
                ((w2 >> 8) & 0xFF) as u8,
                ((w2 >> 16) & 0xFF) as u8,
                ((w2 >> 24) & 0xFF) as u8,
                vaddr4,
            ];
            match lookup_full_by_fmt_op(EncFmt::Vimage, op) {
                Some(d) => {
                    let is_store = (d.flags & FLAG_IS_STORE) != 0;
                    let is_atomic = (d.flags & FLAG_IS_ATOMIC) != 0;
                    let data_regs = if dmask != 0 && !is_atomic {
                        dmask.count_ones() as u8
                    } else {
                        reg_count(d.ops[0].bits)
                    };
                    let mut last_nz = 0usize;
                    for (idx, &v) in vaddrs.iter().enumerate() {
                        if v != 0 {
                            last_nz = idx;
                        }
                    }
                    let vaddr_str = if last_nz == 0 {
                        format!("v{}", vaddrs[0])
                    } else {
                        let list: Vec<String> = vaddrs[..=last_nz]
                            .iter()
                            .map(|v| format!("v{v}"))
                            .collect();
                        format!("[{}]", list.join(", "))
                    };
                    let rsrc_regs = if r128 { 4 } else { 8 };
                    let mut s = format!(
                        "{} {}, {}, {} dmask:0x{:x} dim:{}",
                        d.mnemonic,
                        format_vgpr_range(vdata, data_regs),
                        vaddr_str,
                        format_scalar_range(rsrc, rsrc_regs),
                        dmask,
                        format_img_dim(dim),
                    );
                    if r128 {
                        s.push_str(" r128");
                    }
                    if d16 {
                        s.push_str(" d16");
                    }
                    if a16 {
                        s.push_str(" a16");
                    }
                    if tfe {
                        s.push_str(" tfe");
                    }
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, is_store, is_atomic)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown VIMAGE op 0x{op:02x}"
                ),
            }
        } else if (w0 & 0xFC00_0000) == (0x39 << 26) {
            // VSAMPLE (96-bit)
            let w1 = *words
                .get(*i)
                .ok_or(IsaError::InvalidBytecode("truncated VSAMPLE word 1"))?;
            let w2 = *words
                .get(*i + 1)
                .ok_or(IsaError::InvalidBytecode("truncated VSAMPLE word 2"))?;
            *i += 2;
            let dmask = ((w0 >> 22) & 0xF) as u8;
            let op = ((w0 >> 14) & 0xFF) as u16;
            let unorm = ((w0 >> 13) & 1) != 0;
            let nv = ((w0 >> 7) & 1) != 0;
            let a16 = ((w0 >> 6) & 1) != 0;
            let d16 = ((w0 >> 5) & 1) != 0;
            let r128 = ((w0 >> 4) & 1) != 0;
            let tfe = ((w0 >> 3) & 1) != 0;
            let dim = (w0 & 7) as u8;
            let samp = ((w1 >> 23) & 0x1FF) as u8;
            let th = ((w1 >> 20) & 0x7) as u8;
            let scope = Scope::from_u8(((w1 >> 18) & 0x3) as u8).unwrap_or(Scope::Cu);
            let rsrc = ((w1 >> 9) & 0x1FF) as u8;
            let lwe = ((w1 >> 8) & 1) != 0;
            let vdata = (w1 & 0xFF) as u8;
            let vaddrs = [
                (w2 & 0xFF) as u8,
                ((w2 >> 8) & 0xFF) as u8,
                ((w2 >> 16) & 0xFF) as u8,
                ((w2 >> 24) & 0xFF) as u8,
            ];
            match lookup_full_by_fmt_op(EncFmt::Vsample, op) {
                Some(d) => {
                    let has_samp = d.n_ops >= 4;
                    let data_regs = if d.mnemonic.starts_with("image_gather4") {
                        4
                    } else if dmask != 0 {
                        dmask.count_ones() as u8
                    } else {
                        reg_count(d.ops[0].bits)
                    };
                    let mut last_nz = 0usize;
                    for (idx, &v) in vaddrs.iter().enumerate() {
                        if v != 0 {
                            last_nz = idx;
                        }
                    }
                    let vaddr_str = if last_nz == 0 {
                        format!("v{}", vaddrs[0])
                    } else {
                        let list: Vec<String> = vaddrs[..=last_nz]
                            .iter()
                            .map(|v| format!("v{v}"))
                            .collect();
                        format!("[{}]", list.join(", "))
                    };
                    let rsrc_regs = if r128 { 4 } else { 8 };
                    let mut s = if has_samp {
                        format!(
                            "{} {}, {}, {}, {} dmask:0x{:x} dim:{}",
                            d.mnemonic,
                            format_vgpr_range(vdata, data_regs),
                            vaddr_str,
                            format_scalar_range(rsrc, rsrc_regs),
                            format_scalar_range(samp, 4),
                            dmask,
                            format_img_dim(dim),
                        )
                    } else {
                        format!(
                            "{} {}, {}, {} dmask:0x{:x} dim:{}",
                            d.mnemonic,
                            format_vgpr_range(vdata, data_regs),
                            vaddr_str,
                            format_scalar_range(rsrc, rsrc_regs),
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
                    if th != 0 {
                        s.push_str(&format!(" th:{}", format_th(th, false, false)));
                    }
                    if scope != Scope::Cu {
                        s.push_str(&format!(" scope:{}", scope.asm_name()));
                    }
                    if nv {
                        s.push_str(" nv");
                    }
                    s
                }
                None => format!(
                    ".long 0x{w0:08x}, 0x{w1:08x}, 0x{w2:08x} ; unknown VSAMPLE op 0x{op:02x}"
                ),
            }
        } else {
            return Ok(None);
        };
        Ok(Some(text))
    }
}

/// Disassemble a slice of GFX12 32-bit machine words into native assembly lines.
pub fn disassemble(words: &[u32]) -> Result<Vec<DecodedInst>, IsaError> {
    disassemble_rdna::<Rdna4Decode>(words)
}

/// Format disassembled instructions as a multi-line listing (stops before trailing `s_code_end` pad).
pub fn disassemble_to_string(words: &[u32], strip_code_end_pad: bool) -> Result<String, IsaError> {
    disassemble_rdna_to_string::<Rdna4Decode>(words, strip_code_end_pad)
}
