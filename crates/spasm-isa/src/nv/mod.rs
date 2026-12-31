//! NVIDIA GPU ISA support (`sm_75` Turing SASS assembler, lowering, and disassembler).

pub mod asm;
pub mod sm75;

use crate::{decode_bytecode, Arch, IsaError, Op};
use std::collections::HashMap;

/// Lowered NVIDIA SASS machine words + resource metadata.
#[derive(Debug, Clone)]
pub struct LoweredNv {
    pub arch: Arch,
    pub words: Vec<u32>,
    pub reg_count: u32,
    pub lds_bytes: u32,
    pub kernarg_size: u32,
    pub kernel_flags: u16,
}

fn max_gpr_in_inst(w: [u32; 4]) -> u32 {
    let inst = sm75::Inst(w);
    let op12 = inst.get_bits(0, 11) as u16;
    let op9 = inst.get_bits(0, 8) as u16;
    let mut hi = 0u32;
    let mut note = |r: u8, cnt: u8| {
        if r < 255 {
            hi = hi.max(r as u32 + cnt as u32);
        }
    };
    match op12 {
        0x918 | 0x94d | 0xb1d | 0x947 => {}
        0x919 => note(inst.get_bits(16, 23) as u8, 1),
        0x981 | 0x984 => {
            let mt = inst.get_bits(73, 75) as u8;
            let cnt = match mt {
                5 => 2,
                6 => 4,
                _ => 1,
            };
            note(inst.get_bits(16, 23) as u8, cnt);
            note(inst.get_bits(24, 31) as u8, if op12 == 0x981 { 2 } else { 1 });
        }
        0x986 | 0x988 => {
            let mt = inst.get_bits(73, 75) as u8;
            let cnt = match mt {
                5 => 2,
                6 => 4,
                _ => 1,
            };
            note(inst.get_bits(24, 31) as u8, if op12 == 0x986 { 2 } else { 1 });
            note(inst.get_bits(32, 39) as u8, cnt);
        }
        0x98c => {
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(32, 39) as u8, 1);
        }
        0x389 => {
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(32, 39) as u8, 1);
            note(inst.get_bits(64, 71) as u8, 1);
        }
        0x589 => {
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(32, 39) as u8, 1);
        }
        0x989 => {
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(64, 71) as u8, 1);
        }
        0xf89 => {
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, 1);
        }
        0x806 => {
            note(inst.get_bits(16, 23) as u8, 1);
        }
        0xb82 => {
            let mt = inst.get_bits(73, 75) as u8;
            let cnt = match mt {
                5 => 2,
                6 => 4,
                _ => 1,
            };
            note(inst.get_bits(16, 23) as u8, cnt);
        }
        _ => {
            let form = inst.get_bits(9, 11) as u8;
            // Standard ALU instructions write dst in 16..23 (IMAD.WIDE writes 2 regs)
            if op9 != 0x00c && op9 != 0x00b {
                let cnt = if op9 == 0x025 { 2 } else { 1 };
                note(inst.get_bits(16, 23) as u8, cnt);
            }
            note(inst.get_bits(24, 31) as u8, 1);
            if form == 1 {
                note(inst.get_bits(32, 39) as u8, 1);
            }
            if form == 1 || form == 2 || form == 3 || form == 4 || form == 5 {
                let has_s2 = matches!(op9, 0x010 | 0x012 | 0x016 | 0x019 | 0x023 | 0x024 | 0x025 | 0x026);
                if has_s2 {
                    let s2_cnt = if op9 == 0x025 && (form == 1 || form == 4 || form == 5) { 2 } else { 1 };
                    note(inst.get_bits(64, 71) as u8, s2_cnt);
                }
            }
        }
    }
    hi
}

/// Lower NVIDIA `spasm` bytecode to 128-bit Turing `sm_75` machine words.
pub fn lower_detailed(bytecode: &[u8]) -> Result<LoweredNv, IsaError> {
    let decoded = decode_bytecode(bytecode)?;
    if !decoded.arch.is_nvidia() {
        return Err(IsaError::UnsupportedArch(decoded.arch as u32));
    }

    // Pass 1: record instruction index (each SM75 SASS instruction is 16 bytes / 4 u32 words).
    let mut label_offsets: HashMap<u32, usize> = HashMap::new();
    let mut pc_bytes = 0usize;
    for op in &decoded.ops {
        match op {
            Op::Label(id) => {
                label_offsets.insert(*id, pc_bytes);
            }
            Op::NvRaw { .. } | Op::NvBranch { .. } => {
                pc_bytes += 16;
            }
            _ => return Err(IsaError::InvalidInstruction("non-NVIDIA op in NVIDIA bytecode")),
        }
    }

    // Pass 2: emit words + resolve BRA relative offsets + track max GPR count.
    let mut words = Vec::with_capacity(pc_bytes / 4);
    let mut max_regs = 16u32;
    let mut cur_bytes = 0usize;
    for op in &decoded.ops {
        match *op {
            Op::Label(_) => {}
            Op::NvRaw { words: w } => {
                max_regs = max_regs.max(max_gpr_in_inst(w));
                words.extend_from_slice(&w);
                cur_bytes += 16;
            }
            Op::NvBranch {
                pred,
                pred_inv,
                delay,
                wt_mask,
                label,
            } => {
                let &target = label_offsets
                    .get(&label)
                    .ok_or(IsaError::InvalidInstruction("undefined NVIDIA branch label"))?;
                let rel_bytes = (target as i64) - (cur_bytes as i64) - 16;
                let sched = sm75::Sched {
                    delay,
                    wt_mask,
                    ..sm75::Sched::default()
                };
                let inst = sm75::encode_bra(
                    sm75::Guard { pred, inv: pred_inv },
                    rel_bytes,
                    sched,
                )
                .map_err(|_| IsaError::InvalidInstruction("invalid NVIDIA BRA offset"))?;
                words.extend_from_slice(&inst.0);
                cur_bytes += 16;
            }
            _ => return Err(IsaError::InvalidInstruction("non-NVIDIA op in NVIDIA bytecode")),
        }
    }

    // Turing hardware reserves 2 GPRs per thread (`hw_reserved_gprs = 2`), and QMD aligns up to 8 (min 16).
    let reg_count = ((max_regs + 2 + 7) & !7).max(16);

    Ok(LoweredNv {
        arch: decoded.arch,
        words,
        reg_count,
        lds_bytes: decoded.lds_bytes,
        kernarg_size: decoded.kernarg_size,
        kernel_flags: decoded.flags,
    })
}

/// Disassemble `sm_75` machine words to readable text.
pub fn disassemble_to_string(words: &[u32]) -> Result<String, IsaError> {
    if words.len() % 4 != 0 {
        return Err(IsaError::InvalidBytecode("SM75 code size not multiple of 16 bytes"));
    }
    Ok(sm75::disassemble_to_string(words))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble;

    #[test]
    fn assemble_and_lower_sm75_vector_add() {
        let src = r#"
.arch sm75
.kernarg 32
    S2R R0, SR_TID.X
    S2R R1, SR_CTAID.X
    MOV R2, c[0][0x1C]
    IMAD R0, R1, R2, R0
    ISETP.GE.U32.AND P0, PT, R0, c[0][0x18], PT
    @P0 EXIT
    MOV R4, c[0][0x00]
    MOV R5, c[0][0x04]
    MOV R6, c[0][0x08]
    MOV R7, c[0][0x0C]
    MOV R8, c[0][0x10]
    MOV R9, c[0][0x14]
    IMAD.WIDE.U32 R4, R0, 4, R4
    IMAD.WIDE.U32 R6, R0, 4, R6
    IMAD.WIDE.U32 R8, R0, 4, R8
    LDG.E.SYS R2, [R4.64]
    LDG.E.SYS R3, [R6.64]
    FADD R2, R2, R3
    STG.E.SYS [R8.64], R2
    EXIT
"#;
        let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
        let lowered = lower_detailed(&bc).unwrap();
        assert_eq!(lowered.arch, Arch::NvTuringSm75);
        assert_eq!(lowered.words.len(), 20 * 4);
        assert!(lowered.reg_count >= 16);
        let dis = disassemble_to_string(&lowered.words).unwrap();
        assert!(dis.contains("FADD R2, R2, R3"));
        assert!(dis.contains("EXIT"));
    }

    #[test]
    fn assemble_sm75_branch_and_loop() {
        let src = r#"
.arch sm75
    MOV R0, 0
loop:
    IADD3 R0, R0, 1, RZ
    ISETP.LT.U32.AND P0, PT, R0, 16, PT
    @P0 BRA loop
    EXIT
"#;
        let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
        let lowered = lower_detailed(&bc).unwrap();
        assert_eq!(lowered.words.len(), 5 * 4);
        let dis = disassemble_to_string(&lowered.words).unwrap();
        assert!(dis.contains("@P0 BRA -48"), "unexpected dis:\n{dis}");
    }

    #[test]
    fn assemble_sm75_extended_spcl_ops() {
        let src = r#"
.arch sm75
.lds 256
    SHFL.BFLY R2, R1, 16, 0x1f
    SHFL.IDX R3, R1, R0, 0x1f
    ISETP.NE.U32.AND P0, PT, R2, RZ, PT
    VOTE.ANY R4, P1, P0
    POPC R5, R4
    SEL R6, R2, R3, P0
    FMNMX R7, R2, R3, PT
    FMNMX R8, R2, R3, !PT
    IMNMX.S32 R9, R2, R3, PT
    F2I.S32.F32.RZ R10, R7
    I2F.F32.S32.RN R11, R10
    F2F.F16.F32.RN R12, R11
    F2F.F32.F16.RN R13, R12
    FRND.F32.RM R14, R13
    PRMT R15, R2, 0x3210, R3
    IADD3 R16, P2, R2, R3, RZ
    IADD3.X R17, R4, R5, RZ, P2
    SHF.R.S32.W.HI R18, RZ, 3, R17
    ATOMS.ADD.U32 R19, [R0 + 16], R1
    EXIT
"#;
        let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
        let lowered = lower_detailed(&bc).unwrap();
        assert_eq!(lowered.words.len(), 20 * 4);
        assert!(lowered.reg_count >= 24); // max R19 -> 20 + 2 = 22 -> align 8 = 24
        let dis = disassemble_to_string(&lowered.words).unwrap();
        assert!(dis.contains("SHFL.BFLY"));
        assert!(dis.contains("VOTE"));
        assert!(dis.contains("POPC"));
        assert!(dis.contains("ATOMS"));
    }
}
