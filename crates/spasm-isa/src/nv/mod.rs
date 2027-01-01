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
    let mem_cnt = |mt: u8| -> u8 {
        match mt {
            5 => 2,
            6 => 4,
            _ => 1,
        }
    };
    let atom_cnt = |aty: u8| -> u8 {
        match aty {
            2 | 5 | 6 => 2,
            _ => 1,
        }
    };
    match op12 {
        // Control / fence / predicate / uniform-only ops touching no vector GPRs
        0x918 | 0x94d | 0xb1d | 0x947 | 0x992 | 0x81c | 0x89c | 0x9c3 | 0x886 | 0xab9
        | 0x8b8 | 0x882 | 0xc82 | 0x941 | 0x942 | 0x945 | 0x95b | 0x3d0 | 0x3d3 | 0x9d4 => {}
        0x31d => {
            // BAR.SYNC / ARV / RED / SCAN
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(32, 39) as u8, 1);
        }
        0x355 => {
            // BMOV Rd, Bn (or BCLEAR with dst=RZ)
            note(inst.get_bits(16, 23) as u8, 1);
        }
        0x356 => {
            // BMOV Bn, Rs
            note(inst.get_bits(32, 39) as u8, 1);
        }
        0x98f => {
            // CCTL [Raddr.64 + off]
            note(inst.get_bits(24, 31) as u8, 2);
        }
        0x83b => {
            // LDSM.16.<M88|MT88>.<1|2|4>
            let cnt = match inst.get_bits(72, 73) {
                1 => 2,
                2 => 4,
                _ => 1,
            };
            note(inst.get_bits(16, 23) as u8, cnt);
            note(inst.get_bits(24, 31) as u8, 1);
        }
        0x23a => {
            // MOVM.16.MT88
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, 1);
        }
        0x23c => {
            // HMMA.1688 / HMMA.16816
            let is_16816 = inst.get_bits(75, 75) != 0;
            let dcnt = if inst.get_bits(76, 76) != 0 { 4 } else { 2 };
            let acnt = if is_16816 { 4 } else { 2 };
            let bcnt = if is_16816 { 2 } else { 1 };
            note(inst.get_bits(16, 23) as u8, dcnt);
            note(inst.get_bits(24, 31) as u8, acnt);
            note(inst.get_bits(32, 39) as u8, bcnt);
            note(inst.get_bits(64, 71) as u8, dcnt);
        }
        0x237 => {
            // IMMA.8816 / IMMA.8832
            note(inst.get_bits(16, 23) as u8, 2);
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(32, 39) as u8, 1);
            note(inst.get_bits(64, 71) as u8, 2);
        }
        0x822 => {
            // FSWZADD: dst=16..23, s0=24..31, subop=32..39, s1=64..71
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(64, 71) as u8, 1);
        }
        0x582 => {
            // Bindless LDC
            let cnt = mem_cnt(inst.get_bits(73, 75) as u8);
            note(inst.get_bits(16, 23) as u8, cnt);
            note(inst.get_bits(64, 71) as u8, 1);
        }
        0xb60 | 0x361 | 0xb66 | 0x367 | 0xb63 | 0x364 | 0xb69 | 0x36a | 0xb6c | 0x36d
        | 0xb6f | 0x370 => {
            let mask = inst.get_bits(72, 75) as u8;
            let dcnt = (mask.count_ones() as u8).max(1);
            note(inst.get_bits(16, 23) as u8, dcnt);
            note(inst.get_bits(64, 71) as u8, 2);
            note(inst.get_bits(24, 31) as u8, 4);
            if !matches!(op12, 0xb6f | 0x370) {
                note(inst.get_bits(32, 39) as u8, 4);
            }
        }
        0x99a | 0x998 => {
            let cnt = if op12 == 0x99a {
                mem_cnt(inst.get_bits(73, 75) as u8)
            } else {
                (inst.get_bits(72, 75).count_ones() as u8).max(1)
            };
            note(inst.get_bits(16, 23) as u8, cnt);
            note(inst.get_bits(24, 31) as u8, 4);
            note(inst.get_bits(64, 71) as u8, 1);
        }
        0x99e | 0x99c => {
            let cnt = if op12 == 0x99e {
                mem_cnt(inst.get_bits(73, 75) as u8)
            } else {
                (inst.get_bits(72, 75).count_ones() as u8).max(1)
            };
            note(inst.get_bits(24, 31) as u8, 4);
            note(inst.get_bits(32, 39) as u8, cnt);
            note(inst.get_bits(64, 71) as u8, 1);
        }
        0x394 | 0x396 | 0x3a0 => {
            let cnt = atom_cnt(inst.get_bits(73, 75) as u8);
            if op12 != 0x3a0 {
                note(inst.get_bits(16, 23) as u8, cnt);
            }
            note(inst.get_bits(24, 31) as u8, 4);
            note(inst.get_bits(32, 39) as u8, if op12 == 0x396 { cnt * 2 } else { cnt });
            note(inst.get_bits(64, 71) as u8, 1);
        }
        0x920 | 0x923 => {
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, 1);
        }
        0x927 => {
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(32, 39) as u8, 1);
        }
        0x321 => {
            let comps = (inst.get_bits(74, 75) as u8) + 1;
            note(inst.get_bits(16, 23) as u8, comps);
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(32, 39) as u8, 1);
        }
        0x322 => {
            let comps = (inst.get_bits(74, 75) as u8) + 1;
            note(inst.get_bits(24, 31) as u8, 1);
            note(inst.get_bits(32, 39) as u8, comps);
            note(inst.get_bits(64, 71) as u8, 1);
        }
        0x326 => {
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(32, 39) as u8, 1);
        }
        0x3ad | 0x925 => {
            note(inst.get_bits(16, 23) as u8, 1);
        }
        0x3d1 => {
            note(inst.get_bits(32, 39) as u8, 4);
            note(inst.get_bits(64, 71) as u8, 4);
        }
        0x3d2 => {
            note(inst.get_bits(16, 23) as u8, 4);
            note(inst.get_bits(64, 71) as u8, 4);
        }
        0x919 => note(inst.get_bits(16, 23) as u8, 1),
        0x805 => {
            let cnt = if inst.get_bits(80, 80) != 0 { 2 } else { 1 };
            note(inst.get_bits(16, 23) as u8, cnt);
        }
        0x3c2 => {
            // R2UR udst, Rsrc
            note(inst.get_bits(24, 31) as u8, 1);
        }
        0x981 | 0x984 | 0x983 => {
            let cnt = mem_cnt(inst.get_bits(73, 75) as u8);
            note(inst.get_bits(16, 23) as u8, cnt);
            let addr_cnt = if op12 == 0x981 && inst.get_bits(90, 90) != 0 {
                2
            } else {
                1
            };
            note(inst.get_bits(24, 31) as u8, addr_cnt);
        }
        0x986 | 0x988 | 0x987 => {
            let cnt = mem_cnt(inst.get_bits(73, 75) as u8);
            let addr_cnt = if op12 == 0x986 && inst.get_bits(90, 90) != 0 {
                2
            } else {
                1
            };
            note(inst.get_bits(24, 31) as u8, addr_cnt);
            note(inst.get_bits(32, 39) as u8, cnt);
        }
        0x98c | 0x9a8 => {
            let cnt = atom_cnt(inst.get_bits(73, 75) as u8);
            note(inst.get_bits(16, 23) as u8, cnt);
            note(inst.get_bits(24, 31) as u8, if op12 == 0x9a8 { 2 } else { 1 });
            note(inst.get_bits(32, 39) as u8, cnt);
        }
        0x98e => {
            let cnt = atom_cnt(inst.get_bits(73, 75) as u8);
            note(inst.get_bits(24, 31) as u8, 2);
            note(inst.get_bits(32, 39) as u8, cnt);
        }
        0x38d | 0x3a9 => {
            let cnt = atom_cnt(inst.get_bits(73, 75) as u8);
            note(inst.get_bits(16, 23) as u8, cnt);
            note(inst.get_bits(24, 31) as u8, if op12 == 0x3a9 { 2 } else { 1 });
            note(inst.get_bits(32, 39) as u8, cnt);
            note(inst.get_bits(64, 71) as u8, cnt);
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
        0x3a1 => {
            // MATCH.ANY / MATCH.ALL
            let scnt = if inst.get_bits(73, 73) != 0 { 2 } else { 1 };
            note(inst.get_bits(16, 23) as u8, 1);
            note(inst.get_bits(24, 31) as u8, scnt);
        }
        0xb82 => {
            let cnt = mem_cnt(inst.get_bits(73, 75) as u8);
            note(inst.get_bits(16, 23) as u8, cnt);
            note(inst.get_bits(24, 31) as u8, 1);
        }
        _ => {
            // Uniform ALU opcodes touch only UR/UP registers, never vector GPRs.
            if matches!(
                op9,
                0x087
                    | 0x08c
                    | 0x090
                    | 0x091
                    | 0x092
                    | 0x096
                    | 0x099
                    | 0x09a
                    | 0x09b
                    | 0x0a4
                    | 0x0a5
                    | 0x0bd
                    | 0x0be
                    | 0x0bf
            ) {
                return 0;
            }
            let form = inst.get_bits(9, 11) as u8;
            let is_fp64 = matches!(op9, 0x028 | 0x029 | 0x02a | 0x02b);
            let is_cvt64 = matches!(op9, 0x110 | 0x111 | 0x112 | 0x113);
            // Destination GPR in 16..23 (absent for predicate-only / sync ops; 2 regs for IMAD.WIDE / FP64 / 64-bit cvt).
            if !matches!(op9, 0x00b | 0x00c | 0x02a | 0x034 | 0x148 | 0x15d) {
                let cnt = if op9 == 0x025 || matches!(op9, 0x028 | 0x029 | 0x02b) {
                    2
                } else if is_cvt64 && inst.get_bits(75, 76) == 3 {
                    2
                } else {
                    1
                };
                note(inst.get_bits(16, 23) as u8, cnt);
            }
            // Src0 GPR in 24..31 (absent for s1-only unary/sync ops).
            if !matches!(
                op9,
                0x002
                    | 0x013
                    | 0x100
                    | 0x101
                    | 0x104
                    | 0x105
                    | 0x106
                    | 0x107
                    | 0x108
                    | 0x109
                    | 0x110
                    | 0x111
                    | 0x112
                    | 0x113
                    | 0x148
                    | 0x15d
            ) {
                note(inst.get_bits(24, 31) as u8, if is_fp64 { 2 } else { 1 });
            }
            // Src1 GPR in 32..39 ONLY for form 1 (forms 6/7 hold UR in 32..37!).
            if form == 1 {
                let s1_cnt = if is_fp64 {
                    2
                } else if is_cvt64
                    && ((op9 == 0x113 && inst.get_bits(75, 76) == 3)
                        || (op9 != 0x113 && inst.get_bits(84, 85) == 3))
                {
                    2
                } else {
                    1
                };
                note(inst.get_bits(32, 39) as u8, s1_cnt);
            }
            // Slot2 GPR in 64..71 for 3-source vector ALU ops (plus DADD / DSETP s2 form).
            let is_3src = matches!(
                op9,
                0x010
                    | 0x011
                    | 0x012
                    | 0x016
                    | 0x019
                    | 0x023
                    | 0x024
                    | 0x025
                    | 0x026
                    | 0x029
                    | 0x02a
                    | 0x02b
                    | 0x031
            );
            if is_3src {
                let s2_cnt = if is_fp64 || (op9 == 0x025 && matches!(form, 1 | 4 | 5 | 6)) {
                    2
                } else {
                    1
                };
                note(inst.get_bits(64, 71) as u8, s2_cnt);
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
    let mut max_regs = 0u32;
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

    #[test]
    fn sm75_all_opcodes_assemble_disassemble_reassemble_roundtrip() {
        // Exercises every supported SM 7.5 mnemonic, operand form (GPR/UR/Imm/CBuf),
        // FP16x2 swizzles & modifiers, atomics, local mem, sync, predicates, and uniform ALU.
        let src = r#"
.arch sm75
.lds 512
.kernarg 64
    NOP
    S2R R0, SR_TID.X
    S2R R1, SR_CTAID.X
    CS2R R2, SR_CLOCKLO
    CS2R.64 R4, SR_CLOCKLO
    MOV R6, 0x3f800000
    MOV R7, c[0][0x10]
    MOV R8, R6
    MOV R9, UR4
    LDC.32 R10, c[0][0x20]
    LDC.64 R12, c[0][0x28]
    ; Vector integer & bit ALU
    IADD3 R1, R0, R2, R3
    IADD3 R1, P0, R0, 42, RZ
    IADD3.X R2, R1, R3, RZ, P0
    IADD3 R3, R0, UR4, R2
    IMAD.U32 R4, R0, R1, R2
    IMAD.S32 R5, R0, 7, R2
    IMAD.WIDE.U32 R6, R0, 4, R4
    IMAD.WIDE.S32 R8, R0, R1, R6
    IDP4A.U8.S8 R10, R1, R2, R3
    IDP4A.S8.S8 R11, R1, UR4, R3
    LOP3 R12, R1, R2, R3, 0x96
    SHF.L.U32.W R13, R1, 5, RZ
    SHF.R.S32.W.HI R14, RZ, 3, R13
    SHF.R.U64.HI R15, R1, R2, R3
    LEA R1, R2, R3, 2
    LEA R1, P1, R2, R3, 4
    LEA.HI R2, R1, R3, R4, 3
    LEA.HI.X R3, P2, R1, R2, R4, 2, P1
    BMSK R4, R1, R2
    BMSK.W R5, R1, 8
    SGXT.S32 R6, R1, 16
    SGXT.U32 R7, R1, 12
    FLO.U32 R8, R1
    FLO.S32.SH R9, R1
    BREV R10, R1
    IABS R11, R1
    POPC R12, R1
    PRMT R13, R1, 0x3210, R2
    SEL R14, R1, R2, P0
    IMNMX.U32 R15, R1, R2, PT
    IMNMX.S32 R15, R1, R2, !PT
    ISETP.LT.S32.AND P0, PT, R1, R2, PT
    ISETP.GE.U32.OR P1, PT, R1, c[0][0x18], PT
    ; Vector FP32 & MUFU & conversions
    FADD R1, R2, R3
    FADD R1, R2, UR5
    FADD R1, R2, 0x3f800000
    FMUL R2, R1, R3
    FMUL R2, -|R1|, c[0][0x14]
    FFMA R3, R1, R2, R4
    FFMA R3, R1, UR4, R4
    FMNMX R4, R1, R2, PT
    FSETP.GT.AND P2, PT, R1, R2, PT
    FSETP.NUM.XOR P3, PT, R1, R2, PT
    MUFU.RCP R5, R1
    MUFU.RSQ R6, R1
    MUFU.SIN R7, R1
    MUFU.COS R8, R1
    MUFU.EX2 R9, R1
    MUFU.LG2 R10, R1
    MUFU.SQRT R11, R1
    MUFU.TANH R12, R1
    F2I.S32.F32.RZ R13, R5
    F2I.U32.F32.RN R14, R5
    I2F.F32.S32.RN R15, R13
    I2F.F32.U32.RP R15, R14
    F2F.F16.F32.RN R1, R15
    F2F.F32.F16.RN R2, R1
    FRND.F32.RM R3, R2
    ; Packed FP16x2
    HADD2 R4, R1, R2
    HADD2.SAT.F32.FTZ R5, R1.H0_H0, R2.H1_H1
    HADD2 R6, R1, UR6.H0_H0
    HMUL2 R7, R1, R2
    HMUL2.DNZ.SAT.FTZ R8, -|R1|.H1_H1, R2.H0_H0
    HFMA2 R9, R1, R2, R3
    HFMA2.DNZ.SAT.F32.FTZ R10, R1.H0_H0, UR7.H1_H1, -R3
    HSET2.GT.AND.BF.FTZ R11, R1, R2
    HSET2.EQ.OR R12, R1, UR6
    HSETP2.LT.AND.H_AND.FTZ P0, P1, R1, R2, PT
    HSETP2.GE.XOR P2, PT, R1, UR6, PT
    ; Warp, predicate, sync, memory & atomics
    SHFL.BFLY R1, R2, 16, 0x1f
    SHFL.IDX P0, R1, R2, R3, 0x1f
    SHFL.UP R1, R2, 1, R4
    SHFL.DOWN R1, R2, R3, R4
    VOTE.ANY R5, P1, P0
    VOTE.ALL R6, P2, !P1
    MATCH.ANY R7, R1
    MATCH.ALL.U64 R8, P3, R4
    PLOP3.LUT P4, P5, P0, !P1, P2, 0xfe, 0x80
    MEMBAR.CTA
    MEMBAR.GPU
    MEMBAR.SYS
    WARPSYNC 0xffffffff
    WARPSYNC R1
    BAR.SYNC 0
    LDG.E.32.SYS R1, [R4.64]
    LDG.E.32 R2, [R4.64 + 0x04]
    LDG.E.32 R3, [UR6.64 + R0 + 0x08]
    LDG.E.64 R4, [UR6.64]
    LDG.E.128.CONSTANT R8, [R4.64 + 0x10]
    LDG.E.128.GPU R8, [R4.64 + 0x20]
    STG.E.64.SYS [R4.64 + 0x10], R6
    STG.E.32 [R4.64 + 0x18], R2
    STG.E.32 [UR6.64 + R0 + 0x0c], R3
    LDS.32 R1, [R0 + 0x40]
    LDS.32 R2, [UR4 + R0.X4 + 0x20]
    STS.64 [R0 + 0x80], R6
    STS.32 [UR4 + R0.X4 + 0x20], R2
    LDL.32 R2, [R0 + 0x10]
    STL.32 [R0 + 0x10], R2
    ATOMS.ADD.U32 R3, [R0 + 0x10], R1
    ATOMS.CAS.U32 R4, [R0 + 0x10], R1, R2
    ATOMG.E.ADD.U32.GPU R5, [R4.64 + 0x4], R1
    ATOMG.E.ADD.F32.SYS R6, [R4.64], R2
    RED.E.ADD.U32.GPU [R4.64 + 0x8], R1
    ATOMG.E.CAS.U32.GPU R7, [R4.64 + 0xc], R1, R2
    ; Uniform datapath (UR0..UR62, UP0..UP6)
    S2UR UR0, SR_CTAID.X
    R2UR UR1, R0
    UMOV UR2, 0x12345678
    UMOV UR3, UR2
    ULDC.32 UR4, c[0][0x00]
    ULDC.64 UR6, c[0][0x08]
    ULDCG.32 UR8, [UR6.64 + 0x10]
    UIADD3 UR9, UR0, UR1, UR2
    UIADD3 UR10, UP0, UR0, 100, URZ
    UIADD3.X UR11, UR9, UR10, URZ, UP0
    UIMAD.U32 UR12, UR0, UR1, UR2
    UIMAD.WIDE.U32 UR14, UR0, 4, UR6
    ULOP3 UR16, UR0, UR1, UR2, 0x96
    USHF.L.U32.W UR17, UR0, 3, URZ
    USHF.R.S32.W.HI UR18, URZ, 2, UR17
    ULEA UR19, UR0, UR1, 2
    ULEA UR20, UP1, UR0, UR1, 3
    ULEA.HI.X UR21, UP2, UR0, UR1, UR2, 2, UP1
    UBMSK UR22, UR0, 8
    UBMSK.W UR23, UR0, UR1
    USGXT.S32 UR24, UR0, 16
    USGXT.U32 UR25, UR0, 12
    UFLO.U32 UR26, UR0
    UFLO.S32.SH UR27, UR1
    UBREV UR28, UR0
    UPOPC UR29, UR0
    UPRMT UR30, UR0, 0x3210, UR1
    UISETP.LT.S32.AND UP3, UPT, UR0, UR1, UPT
    USEL UR31, UR0, UR1, UP3
    UPLOP3.LUT UP4, UP5, UP0, !UP1, UP3, 0xfe, 0x80
    UVOTE.ANY UR32, P6, P0
    ; FP64 + 64-bit conversions + FSET + FSWZADD
    DADD R16, R18, R20
    DADD.RM R16, -|R18|, R20
    DMUL R16, R18, R20
    DMUL.RP R16, R18, -R20
    DFMA R16, R18, R20, R22
    DFMA.RZ R16, R18, R20, -R22
    DSETP.LT.AND P0, P1, R16, R18, PT
    DSETP.GEU.OR P2, PT, R16, -|R18|, P0
    F2F.F64.F32.RN R16, R1
    F2F.F32.F64.RM R2, R16
    F2I.S64.F64.RZ R18, R16
    F2I.U64.F32.RN R20, R2
    I2F.F64.S64.RN R16, R18
    I2F.F64.U32.RP R16, R3
    FRND.F64.RM R16, R18
    FSET.GT.AND R3, R1, R2
    FSET.LTU.OR.BF.FTZ R4, -R1, |R2|
    FSWZADD.RN R5, R1, R2, 0x39
    FSWZADD.NDV.FTZ.RM R6, R1, R2, 0x1b
    ; Convergence, barriers, sleep, cache control, matrix ISA
    BAR.SYNC R1, R2
    BAR.ARV R1, R2
    BAR.RED.POPC R4, R1, RZ, P0
    BAR.RED.AND P1, R1, RZ, !P0
    BAR.RED.OR P2, R1, RZ, P0
    BAR.SCAN R1, R2
    BCLEAR B0
    BMOV R5, B1
    BMOV.CLEAR R6, B2
    BMOV B3, R5
    BMOV.CLEAR B4, R6
    BSSY B0, +0x20
    BSYNC B0
    BSYNC B1, P0
    BREAK B0
    BREAK B2, !P1
    NANOSLEEP 0x40
    NANOSLEEP R1
    CCTL.PF1 [R4.64 + 0x40]
    CCTL.WB [R4.64]
    CCTL.IVALL [R4.64]
    LDSM.16.M88.1 R8, [R0 + 0x20]
    LDSM.16.MT88.4 R8, [UR4 + R0 + 0x40]
    MOVM.16.MT88 R7, R8
    HMMA.1688.F32 R8, R12, R14, R16
    HMMA.16816.F16 R8, R12, R16, R18
    IMMA.8816.S8.U8 R8, R10, R11, R12
    IMMA.8832.S4.S4.SAT R8, R10, R11, R12
    ; Indexed & bindless LDC / ULDC
    LDC.32 R1, c[0x0][R2 + 0x10]
    LDC.64.IL R4, c[0x2][R2 + 0x20]
    LDC.128 R8, cx[UR4][R2 + 0x30]
    LDC.32 R3, cx[UR4][0x40]
    ULDC.64 UR8, cx[UR4][0x10]
    ; Texture ops (bound & bindless)
    TEX.2D.LZ R4, R8, c[0x0][0x20], 0xf
    TEX.B.2D.AOFFI.NDV.DC.LB.NODEP.EL P0, R4, R6, R8, R12, 0xf
    TLD.2D.LZ R4, R8, R12, c[0x0][0x40], 0xf
    TLD.B.ARRAY_2D.MS.LL.EF R4, R8, R12, 0x3
    TLD4.2D.CR R4, R8, c[0x0][0x60], 0xf
    TLD4.B.CUBE.CA.PTP.DC.LU P1, R4, R8, R12, 0xf
    TMML.2D.NDV R4, R8, c[0x0][0x80], 0x3
    TMML.B.3D.NODEP R4, R6, R8, R12, 0xf
    TXD.2D.AOFFI R4, R8, R12, c[0x0][0xa0], 0xf
    TXD.B.2D.NA P2, R4, R8, R12, 0xf
    TXQ.DIMENSION R4, R8, c[0x0][0xc0], 0x7
    TXQ.B.TEXTURE_TYPE.NODEP R4, R6, R8, 0x1
    ; Surface ops (binary, formatted, atomics, reductions)
    SULD.D.2D.32.GPU R4, R8, R12
    SULD.P.2D_ARRAY.SYS.EL P0, R4, R8, R12, 0xf
    SUST.D.1D_BUFFER.64.CTA R8, R4, R12
    SUST.P.3D.NA R8, R4, R12, 0x3
    SUATOM.2D.ADD.U32.GPU R4, R8, R12, R14
    SUATOM.2D.CAS.U64.SYS P1, R4, R8, R12, R14
    SURED.1D.MAX.S32.GPU R8, R12, R14
    ; Graphics / Attribute / Interpolation / Geometry / Pixel ops
    AL2P R4, [R0 + 0x10]
    AL2P.O R5, [0x20]
    ALD.128.O R4, [R0 + 0x10], R2
    ALD.64.P.PHYS R8, [0x40]
    AST.96 [R0 + 0x20], R4, R2
    AST.P [0x80], R4
    IPA.PASS R4, [0x10]
    IPA.CONSTANT.CENTROID R5, [0x20], R2
    IPA.STATE.OFFSET R6, [0x30], R3
    LDTRAM R4, [0x10]
    LDTRAM.C R5, [0x20]
    ISBERD.B32.ATTRIBUTE R4, R0
    ISBERD.U16.PATCH.SKEW.O R5, R1
    ISBEWR.U8.MAP.O R0, R4
    KILL
    PIXLD.COVMASK R4
    PIXLD.INNER_COVERAGE R5
    OUT.EMIT R4, R5, 0
    OUT.CUT R4, R5, R6
    OUT.EMIT.CUT R4, R5, 1
    OUT.FINAL R5
    ; Turing Ray-Tracing / TTU ops
    TTUOPEN
    TTUOPEN.DUAL
    TTUST [0x10], R4, R8
    TTULD R4, [0x20]
    TTULD.CLOSE R4, R8, [0x30]
    TTUGO
    TTUMACROFUSE 0x15
    @P0 EXIT
    EXIT
"#;
        let bc1 = assemble(src, Some(Arch::NvTuringSm75)).expect("first assemble failed");
        let l1 = lower_detailed(&bc1).expect("first lower failed");
        let dis1 = disassemble_to_string(&l1.words).expect("disassemble failed");

        // Ensure zero `.raw` fallbacks anywhere in the disassembly!
        assert!(
            !dis1.contains(".raw"),
            "unexpected .raw fallback in disassembly:\n{dis1}"
        );

        // Strip leading `0000: ` PC prefix from every line and reassemble verbatim (including `[d=..., wr=..., rd=..., wt=...]`).
        let mut reasm_src = String::from(".arch sm75\n.lds 512\n.kernarg 64\n");
        for line in dis1.lines() {
            let (_, body) = line.split_once(": ").expect("expected PC prefix");
            reasm_src.push_str(body);
            reasm_src.push('\n');
        }
        let bc2 = assemble(&reasm_src, Some(Arch::NvTuringSm75))
            .unwrap_or_else(|e| panic!("reassemble failed: {e}\n--- dis1 ---\n{dis1}"));
        let l2 = lower_detailed(&bc2).expect("second lower failed");

        assert_eq!(l1.words.len(), l2.words.len(), "instruction count mismatch");
        for (i, (c1, c2)) in l1
            .words
            .chunks_exact(4)
            .zip(l2.words.chunks_exact(4))
            .enumerate()
        {
            assert_eq!(
                c1,
                c2,
                "bit-exact roundtrip mismatch at inst {i}:\n  orig: {}\n  re:   {}",
                sm75::disassemble_inst(sm75::Inst([c1[0], c1[1], c1[2], c1[3]])),
                sm75::disassemble_inst(sm75::Inst([c2[0], c2[1], c2[2], c2[3]])),
            );
        }
    }

    #[test]
    fn max_gpr_uniform_only_does_not_inflate_regs() {
        // Using UR50..UR60 should not inflate vector GPR reg_count above the 16-reg minimum.
        let src = r#"
.arch sm75
    UMOV UR50, 123
    UMOV UR51, 456
    UIADD3 UR52, UR50, UR51, URZ
    ULDC.64 UR54, c[0][0x00]
    ULDCG.32 UR56, [UR54.64]
    MOV R2, UR52
    IADD3 R3, R2, UR56, RZ
    EXIT
"#;
        let bc = assemble(src, Some(Arch::NvTuringSm75)).unwrap();
        let lowered = lower_detailed(&bc).unwrap();
        assert_eq!(lowered.reg_count, 16, "uniform regs inflated vector reg_count");
    }

    #[test]
    fn sm75_new_isa_bit_exact_encodings() {
        // Verify raw SM 7.5 instruction bit fields directly against MIT Mesa NAK definitions.
        let one = |line: &str| -> sm75::Inst {
            let src = format!(".arch sm75\n{line}\n");
            let bc = assemble(&src, Some(Arch::NvTuringSm75)).unwrap();
            let l = lower_detailed(&bc).unwrap();
            assert_eq!(l.words.len(), 4, "expected 1 inst for '{line}'");
            sm75::Inst([l.words[0], l.words[1], l.words[2], l.words[3]])
        };

        // HMMA.16816.F32 R8, R12, R16, R20
        let hmma = one("HMMA.16816.F32 R8, R12, R16, R20");
        assert_eq!(hmma.get_bits(0, 11), 0x23c);
        assert_eq!(hmma.get_bits(16, 23), 8);
        assert_eq!(hmma.get_bits(24, 31), 12);
        assert_eq!(hmma.get_bits(32, 39), 16);
        assert_eq!(hmma.get_bits(64, 71), 20);
        assert_eq!(hmma.get_bits(75, 75), 1); // M16N8K16
        assert_eq!(hmma.get_bits(76, 76), 1); // F32 dst
        assert_eq!(hmma.get_bits(82, 83), 0); // F16 src

        // IMMA.8832.S4.U4.SAT R4, R6, R8, R10
        let imma = one("IMMA.8832.S4.U4.SAT R4, R6, R8, R10");
        assert_eq!(imma.get_bits(0, 11), 0x237);
        assert_eq!(imma.get_bits(74, 74), 1); // SRC1.COL
        assert_eq!(imma.get_bits(75, 75), 0); // shape bit 0
        assert_eq!(imma.get_bits(85, 86), 1); // shape bits 1..2 (M8N8K32 = 2)
        assert_eq!(imma.get_bits(76, 76), 1); // A signed
        assert_eq!(imma.get_bits(78, 78), 0); // B unsigned
        assert_eq!(imma.get_bits(82, 82), 1); // SAT
        assert_eq!(imma.get_bits(83, 83), 1); // A 4-bit
        assert_eq!(imma.get_bits(84, 84), 1); // B 4-bit

        // LDSM.16.MT88.4 R8, [UR4 + R2 + 0x40]
        let ldsm = one("LDSM.16.MT88.4 R8, [UR4 + R2 + 0x40]");
        assert_eq!(ldsm.get_bits(0, 11), 0x83b);
        assert_eq!(ldsm.get_bits(16, 23), 8);
        assert_eq!(ldsm.get_bits(24, 31), 2);
        assert_eq!(ldsm.get_bits(32, 37), 4);
        assert_eq!(ldsm.get_bits(40, 63), 0x40);
        assert_eq!(ldsm.get_bits(72, 73), 2); // 4 matrices
        assert_eq!(ldsm.get_bits(78, 79), 1); // MT88
        assert_eq!(ldsm.get_bits(91, 91), 1); // UGPR active

        // MOVM.16.MT88 R3, R4
        let movm = one("MOVM.16.MT88 R3, R4");
        assert_eq!(movm.get_bits(0, 11), 0x23a);
        assert_eq!(movm.get_bits(16, 23), 3);
        assert_eq!(movm.get_bits(24, 31), 4);
        assert_eq!(movm.get_bits(78, 79), 0);

        // DFMA.RZ R4, R6, R8, -R10
        let dfma = one("DFMA.RZ R4, R6, R8, -R10");
        assert_eq!(dfma.get_bits(0, 8), 0x02b);
        assert_eq!(dfma.get_bits(16, 23), 4);
        assert_eq!(dfma.get_bits(24, 31), 6);
        assert_eq!(dfma.get_bits(32, 39), 8);
        assert_eq!(dfma.get_bits(64, 71), 10);
        assert_eq!(dfma.get_bits(75, 75), 1); // neg src2
        assert_eq!(dfma.get_bits(78, 79), 3); // RZ

        // BSSY with label target + BSYNC
        let bssy_src = ".arch sm75\n    BSSY B0, conv\n    NOP\nconv:\n    BSYNC B0\n    EXIT\n";
        let bc = assemble(bssy_src, Some(Arch::NvTuringSm75)).unwrap();
        let l = lower_detailed(&bc).unwrap();
        let i0 = sm75::Inst([l.words[0], l.words[1], l.words[2], l.words[3]]);
        assert_eq!(i0.get_bits(0, 11), 0x945);
        assert_eq!(i0.get_bits(16, 19), 0); // B0
        // target at PC=32, cur=0, rel_bytes = 32 - 0 - 16 = 16 -> rel_words = 4
        assert_eq!(i0.get_bits(34, 63), 4);

        // Bindless LDC & ULDC
        let bldc = one("LDC.64 R4, cx[UR2][R1 + 0x20]");
        assert_eq!(bldc.get_bits(0, 11), 0x582);
        assert_eq!(bldc.get_bits(16, 23), 4);
        assert_eq!(bldc.get_bits(24, 29), 2);
        assert_eq!(bldc.get_bits(38, 53), 0x20);
        assert_eq!(bldc.get_bits(64, 71), 1);
        assert_eq!(bldc.get_bits(73, 75), 5); // B64
        assert_eq!(bldc.get_bits(91, 91), 1);

        let buldc = one("ULDC.64 UR8, cx[UR2][0x10]");
        assert_eq!(buldc.get_bits(0, 11), 0xab9);
        assert_eq!(buldc.get_bits(16, 21), 8);
        assert_eq!(buldc.get_bits(24, 29), 2);
        assert_eq!(buldc.get_bits(38, 53), 0x10);
        assert_eq!(buldc.get_bits(91, 91), 1);

        // TEX.B.2D.AOFFI.LZ P0, R4, R6, R8, R12, 0xf
        let tex = one("TEX.B.2D.AOFFI.LZ P0, R4, R6, R8, R12, 0xf");
        assert_eq!(tex.get_bits(0, 11), 0x361);
        assert_eq!(tex.get_bits(59, 59), 1); // .B
        assert_eq!(tex.get_bits(61, 63), 1); // 2D
        assert_eq!(tex.get_bits(16, 23), 4);
        assert_eq!(tex.get_bits(64, 71), 6);
        assert_eq!(tex.get_bits(24, 31), 8);
        assert_eq!(tex.get_bits(32, 39), 12);
        assert_eq!(tex.get_bits(72, 75), 0xf);
        assert_eq!(tex.get_bits(76, 76), 1); // AOFFI
        assert_eq!(tex.get_bits(81, 83), 0); // P0
        assert_eq!(tex.get_bits(87, 89), 1); // LZ

        // SULD.P.2D.GPU R4, R8, R12, 0xf
        let suld = one("SULD.P.2D.GPU R4, R8, R12, 0xf");
        assert_eq!(suld.get_bits(0, 11), 0x998);
        assert_eq!(suld.get_bits(61, 63), 3); // ImageDim::D2
        assert_eq!(suld.get_bits(72, 75), 0xf);
        assert_eq!(suld.get_bits(77, 78), 2); // GPU
        assert_eq!(suld.get_bits(79, 80), 2); // Strong

        // TTULD.CLOSE R4, R8, [0x30]
        let ttuld = one("TTULD.CLOSE R4, R8, [0x30]");
        assert_eq!(ttuld.get_bits(0, 11), 0x3d2);
        assert_eq!(ttuld.get_bits(16, 23), 4);
        assert_eq!(ttuld.get_bits(40, 55), 0x30);
        assert_eq!(ttuld.get_bits(64, 71), 8);
        assert_eq!(ttuld.get_bits(74, 74), 1); // CLOSE
    }
}
