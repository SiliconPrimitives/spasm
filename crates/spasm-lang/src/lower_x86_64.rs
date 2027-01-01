//! IR-based x86-64 (`x86_64_avx512`, `x86_64_avx2`, `x86_64`) backend for `.spcl`.
//!
//! Consumes the optimized SSA `IrModule` (`ir.rs` + `opt.rs`) and shared linear-scan
//! register allocator (`regalloc.rs`), emitting register-allocated GPRs, coalesced SIMD
//! accumulators, immediate ALU operands, compare-branch fusion, addressing-mode folding
//! (`[reg + disp]`), and memory-operand FMA folding (`vfmadd231ps zmm, zmm, [reg + disp]`).

use crate::ast::{BinOp, ScalarType, UnOp};
use crate::ir::*;
use crate::lower_rdna::expand_asm_placeholders;
use crate::opt;
use crate::regalloc::{self, CopyOp, PhysLoc, RegAllocConfig, RegAllocResult, RegClass};
use crate::typeck::CheckedProgram;
use crate::LangError;
use spasm_isa::Arch;
use std::collections::HashMap;
use std::fmt::Write;

// Physical GPR numbering (matches x86-64 hardware codes):
//   Scratch (never allocated): 0=rax, 1=rcx, 2=rdx
//   Frame/stack (reserved):    4=rsp, 5=rbp
//   Allocatable (11 GPRs, caller-saved first to minimize prologue pushes):
const SCALAR_GPRS: &[u16] = &[8, 9, 10, 11, 6, 7, 3, 12, 13, 14, 15];
const CALLEE_SAVED_GPRS: &[u16] = &[3, 12, 13, 14, 15]; // rbx, r12, r13, r14, r15

const VEC_REGS_AVX512: &[u16] = &[
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31,
];
const VEC_REGS_AVX2: &[u16] = &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

// Fixed frame offsets below rbp (after up to 5 callee-saved pushes = 40 bytes):
const SLOT_KERNARG: u32 = 48;
const SLOT_GIDX: u32 = 56;
const SLOT_GIDY: u32 = 64;
const SLOT_GIDZ: u32 = 72;
const SLOT_GDIMX: u32 = 80;
const SLOT_GDIMY: u32 = 88;
const SLOT_TMP0: u32 = 96;
const SLOT_TMP1: u32 = 104;
const SLOT_LANE_VEC: u32 = 176; // 64B
const SLOT_GATHER_OFF: u32 = 240; // 64B
const SLOT_GATHER_VAL: u32 = 304; // 64B
const SLOT_GATHER_OFF_HI: u32 = 368; // 64B
const SLOT_VEC4_0: u32 = 432; // 64B
const SLOT_VEC4_1: u32 = 496; // 64B
const SLOT_VEC4_2: u32 = 560; // 64B
const SLOT_VEC4_3: u32 = 624; // 64B

fn gpr64(r: u16) -> &'static str {
    match r {
        0 => "rax",
        1 => "rcx",
        2 => "rdx",
        3 => "rbx",
        4 => "rsp",
        5 => "rbp",
        6 => "rsi",
        7 => "rdi",
        8 => "r8",
        9 => "r9",
        10 => "r10",
        11 => "r11",
        12 => "r12",
        13 => "r13",
        14 => "r14",
        15 => "r15",
        _ => unreachable!(),
    }
}

fn gpr32(r: u16) -> &'static str {
    match r {
        0 => "eax",
        1 => "ecx",
        2 => "edx",
        3 => "ebx",
        4 => "esp",
        5 => "ebp",
        6 => "esi",
        7 => "edi",
        8 => "r8d",
        9 => "r9d",
        10 => "r10d",
        11 => "r11d",
        12 => "r12d",
        13 => "r13d",
        14 => "r14d",
        15 => "r15d",
        _ => unreachable!(),
    }
}

fn class_of_avx512(ty: IrType) -> Option<RegClass> {
    match ty {
        IrType::Scalar(_) | IrType::Ptr(_) | IrType::Mask => Some(RegClass::Scalar),
        IrType::Vec(_) => Some(RegClass::Vec),
        IrType::Quad(_) | IrType::Tuple | IrType::Void => None,
    }
}

fn class_of_avx2(ty: IrType) -> Option<RegClass> {
    match ty {
        IrType::Scalar(_) | IrType::Ptr(_) => Some(RegClass::Scalar),
        IrType::Vec(_) | IrType::Mask => Some(RegClass::Vec),
        IrType::Quad(_) | IrType::Tuple | IrType::Void => None,
    }
}

/// Entry point: compile `CheckedProgram` via shared SSA IR + optimizer + linear-scan regalloc
/// into x86-64 `.spasm` assembly.
pub fn lower_to_x86_64(prog: &CheckedProgram, arch: Arch) -> Result<String, LangError> {
    let mut module = build_ir(prog, arch)?;
    opt::optimize(&mut module);
    if let Err(msg) = module.verify() {
        return Err(LangError::new(
            0,
            0,
            format!("post-opt IR verification error: {msg}"),
        ));
    }
    emit_x86_64_from_ir(&module)
}

#[derive(Debug, Clone, Copy)]
struct FoldedFmaLoad {
    /// Which FMA operand (`0` for `a`, `1` for `b`) is folded from memory.
    op_idx: u8,
    ptr: ValueId,
}

#[derive(Debug, Clone, Copy)]
struct FoldedBinLoad {
    /// Which Binary operand (`0` for `lhs`, `1` for `rhs`) is folded from memory (commutative).
    op_idx: u8,
    ptr: ValueId,
}

#[derive(Debug, Clone, Copy)]
enum FoldedSelectOp {
    VLoad32(ValueId),
    Splat(ValueId),
}

struct FoldAnalysis {
    skip_alloc: Vec<bool>,
    folded_fma_load: HashMap<InstId, FoldedFmaLoad>,
    folded_bin_load: HashMap<InstId, FoldedBinLoad>,
    folded_scalar_f32_load: HashMap<InstId, FoldedBinLoad>,
    folded_splat_load: HashMap<ValueId, ValueId>,
    folded_splat_f32_bin: HashMap<ValueId, InstId>,
    folded_select_t: HashMap<InstId, FoldedSelectOp>,
    folded_select_f: HashMap<InstId, FoldedSelectOp>,
    folded_branch_cmp: HashMap<BlockId, InstId>,
}

fn analyze_folds(m: &IrModule) -> FoldAnalysis {
    let n_vals = m.values.len();
    let rpo = m.rpo_blocks();

    // Count uses and track single user block/inst for every ValueId
    let mut use_count = vec![0u32; n_vals];
    let mut mem_only_ptr = vec![true; n_vals];
    let mut single_inst_user: Vec<Option<(BlockId, InstId)>> = vec![None; n_vals];
    let mut single_term_user: Vec<Option<BlockId>> = vec![None; n_vals];

    let is_mem_ptr_use = |op: &IrOp, v: ValueId| -> bool {
        match *op {
            IrOp::Load { ptr, .. }
            | IrOp::VLoad { ptr, .. }
            | IrOp::VLoadMasked { ptr, .. }
            | IrOp::VLoad4 { ptr, .. }
            | IrOp::VLoad4Masked { ptr, .. } => ptr == v,
            IrOp::Store { ptr, val, .. }
            | IrOp::VStore { ptr, val, .. } => ptr == v && val != v,
            IrOp::VStoreMasked { ptr, val, mask, .. } => ptr == v && val != v && mask != v,
            IrOp::VStore4 { ptr, .. } | IrOp::VStore4Masked { ptr, .. } => ptr == v,
            IrOp::PtrAdd { base, idx, .. } => base == v && idx != v,
            IrOp::ByteOffset { base, off } => base == v && off != v,
            IrOp::Cast { src, to } => src == v && to.is_ptr(),
            _ => false,
        }
    };

    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            inst.op.for_each_operand(|v| {
                let vi = v.0 as usize;
                use_count[vi] += 1;
                if use_count[vi] == 1 {
                    single_inst_user[vi] = Some((bb, iid));
                } else {
                    single_inst_user[vi] = None;
                }
                if m.val_ty(v).is_ptr() && !is_mem_ptr_use(&inst.op, v) {
                    mem_only_ptr[vi] = false;
                }
            });
        }
        b.term.for_each_operand(|v| {
            let vi = v.0 as usize;
            use_count[vi] += 1;
            single_inst_user[vi] = None;
            if use_count[vi] == 1 {
                single_term_user[vi] = Some(bb);
            } else {
                single_term_user[vi] = None;
            }
            if m.val_ty(v).is_ptr() {
                mem_only_ptr[vi] = false;
            }
        });
    }

    // Propagate `mem_only_ptr = false` backward through pointer casts and pointer arithmetic
    // so a pointer whose derived alias is passed to a block param or non-mem op is never folded.
    let mut prop_changed = true;
    while prop_changed {
        prop_changed = false;
        for &bb in &rpo {
            for &iid in &m.blocks[bb.0 as usize].insts {
                let inst = &m.insts[iid.0 as usize];
                let Some(res) = inst.result else { continue };
                if !m.val_ty(res).is_ptr() || mem_only_ptr[res.0 as usize] {
                    continue;
                }
                let base_opt = match inst.op {
                    IrOp::Cast { src, .. } if m.val_ty(src).is_ptr() => Some(src),
                    IrOp::PtrAdd { base, .. } | IrOp::ByteOffset { base, .. } => Some(base),
                    _ => None,
                };
                if let Some(base) = base_opt {
                    if mem_only_ptr[base.0 as usize] {
                        mem_only_ptr[base.0 as usize] = false;
                        prop_changed = true;
                    }
                }
            }
        }
    }

    let mut skip_alloc = vec![false; n_vals];

    // 1) Scalar constants (ConstInt, ConstFloat, ConstBool) and Undef never need a GPR
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            match inst.op {
                IrOp::ConstInt(_) | IrOp::ConstFloat(_) | IrOp::ConstBool(_) | IrOp::Undef => {
                    skip_alloc[res.0 as usize] = true;
                }
                IrOp::Cast { src, to } if m.val_ty(src).is_ptr() && to.is_ptr() => {
                    // Pointer type casts are zero-cost aliases on x86-64
                    skip_alloc[res.0 as usize] = true;
                }
                _ => {}
            }
        }
    }

    // 2) Constant-displacement pointer arithmetic used only by memory ops / other folded ptr ops
    let const_i32 = |v: ValueId| -> Option<i32> {
        if let ValueOrigin::Inst(iid) = m.values[v.0 as usize].origin {
            if let IrOp::ConstInt(c) = m.insts[iid.0 as usize].op {
                return i32::try_from(c).ok();
            }
        }
        None
    };

    // Iterate to handle chains like `(pa + 2) + 16`
    for _ in 0..3 {
        for &bb in &rpo {
            for &iid in &m.blocks[bb.0 as usize].insts {
                let inst = &m.insts[iid.0 as usize];
                let Some(res) = inst.result else { continue };
                let ri = res.0 as usize;
                if skip_alloc[ri] || !m.val_ty(res).is_ptr() || !mem_only_ptr[ri] {
                    continue;
                }
                let ok = match inst.op {
                    IrOp::PtrAdd {
                        idx, elem_bytes, ..
                    } => const_i32(idx)
                        .and_then(|c| c.checked_mul(elem_bytes as i32))
                        .is_some(),
                    IrOp::ByteOffset { off, .. } => const_i32(off).is_some(),
                    _ => false,
                };
                if ok {
                    skip_alloc[ri] = true;
                }
            }
        }
    }

    // 3) Single-use F32 VLoad folded into Fma or commutative Vec<F32> Add/Mul in the SAME block
    //    with no intervening side effects; plus scalar Load->F32Bin, Load->Splat, F32Bin->Splat,
    //    and AVX-512 zero-only Splat(0) -> Dot4U8I8 zero-idiom `vpxord`.
    let mut folded_fma_load = HashMap::new();
    let mut folded_bin_load = HashMap::new();
    let mut folded_scalar_f32_load = HashMap::new();
    let mut folded_splat_load = HashMap::new();
    let mut folded_splat_f32_bin = HashMap::new();
    let mut folded_select_t = HashMap::new();
    let mut folded_select_f = HashMap::new();

    // Helper: is `v` a constant zero integer/float scalar?
    let is_const_zero_scalar = |v: ValueId| -> bool {
        if let ValueOrigin::Inst(iid) = m.values[v.0 as usize].origin {
            match m.insts[iid.0 as usize].op {
                IrOp::ConstInt(0) => return true,
                IrOp::ConstFloat(0) => return true,
                _ => {}
            }
        }
        false
    };

    // 3a) On AVX-512, if a Splat(0) is used ONLY as `acc` of Dot4U8I8 (never as `a`/`b` or any
    //     other op / block arg), skip allocating a ZMM for it and emit `vpxord` zero-idiom!
    if m.arch == Arch::X86_64Avx512 {
        let mut dot4_zero_only = vec![true; n_vals];
        for &bb in &rpo {
            let b = &m.blocks[bb.0 as usize];
            for &iid in &b.insts {
                let op = &m.insts[iid.0 as usize].op;
                match *op {
                    IrOp::Dot4U8I8 { a, b, acc } => {
                        dot4_zero_only[a.0 as usize] = false;
                        dot4_zero_only[b.0 as usize] = false;
                        if acc == a || acc == b {
                            dot4_zero_only[acc.0 as usize] = false;
                        }
                    }
                    _ => {
                        op.for_each_operand(|v| dot4_zero_only[v.0 as usize] = false);
                    }
                }
            }
            b.term.for_each_operand(|v| dot4_zero_only[v.0 as usize] = false);
        }
        for &bb in &rpo {
            for &iid in &m.blocks[bb.0 as usize].insts {
                let inst = &m.insts[iid.0 as usize];
                let Some(res) = inst.result else { continue };
                if let IrOp::Splat(s) = inst.op {
                    if use_count[res.0 as usize] > 0
                        && dot4_zero_only[res.0 as usize]
                        && is_const_zero_scalar(s)
                    {
                        skip_alloc[res.0 as usize] = true;
                    }
                }
            }
        }
    }

    for &bb in &rpo {
        let insts = &m.blocks[bb.0 as usize].insts;
        let mut pos_in_bb: HashMap<InstId, usize> = HashMap::with_capacity(insts.len());
        for (pos, &iid) in insts.iter().enumerate() {
            pos_in_bb.insert(iid, pos);
        }
        let no_side_effects_between = |start_pos: usize, end_pos: usize| -> bool {
            for p in (start_pos + 1)..end_pos {
                if m.insts[insts[p].0 as usize].op.is_side_effecting() {
                    return false;
                }
            }
            true
        };

        // Pass 3b: First fold single-use Splat -> AVX-512 Select and single-use VLoad -> FMA/Bin/Select/Dot4
        // Track the final emission position of any Splat that was folded into a Select in this block.
        let mut splat_final_pos: HashMap<InstId, usize> = HashMap::new();
        for (pos, &iid) in insts.iter().enumerate() {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            if use_count[res.0 as usize] != 1 {
                continue;
            }
            let Some((ubb, uiid)) = single_inst_user[res.0 as usize] else {
                continue;
            };
            if ubb != bb {
                continue;
            }
            let upos = pos_in_bb[&uiid];
            if upos <= pos {
                continue;
            }
            // Fold single-use Splat(scalar) directly into AVX-512 merge-masked Select!
            if m.arch == Arch::X86_64Avx512 {
                if let IrOp::Splat(s) = inst.op {
                    if let IrOp::Select { t, f, .. } = m.insts[uiid.0 as usize].op {
                        if t != f {
                            if t == res && !folded_select_t.contains_key(&uiid) {
                                skip_alloc[res.0 as usize] = true;
                                folded_select_t.insert(uiid, FoldedSelectOp::Splat(s));
                                splat_final_pos.insert(iid, upos);
                                continue;
                            } else if f == res && !folded_select_f.contains_key(&uiid) {
                                skip_alloc[res.0 as usize] = true;
                                folded_select_f.insert(uiid, FoldedSelectOp::Splat(s));
                                splat_final_pos.insert(iid, upos);
                                continue;
                            }
                        }
                    }
                }
            }
            let IrOp::VLoad { ptr, elem } = inst.op else {
                continue;
            };
            if !matches!(elem, ScalarType::F32 | ScalarType::U32 | ScalarType::I32) {
                continue;
            }
            if !no_side_effects_between(pos, upos) {
                continue;
            }
            match m.insts[uiid.0 as usize].op {
                IrOp::Select { t, f, .. } if m.arch == Arch::X86_64Avx512 && t != f => {
                    if t == res && !folded_select_t.contains_key(&uiid) {
                        skip_alloc[res.0 as usize] = true;
                        folded_select_t.insert(uiid, FoldedSelectOp::VLoad32(ptr));
                    } else if f == res && !folded_select_f.contains_key(&uiid) {
                        skip_alloc[res.0 as usize] = true;
                        folded_select_f.insert(uiid, FoldedSelectOp::VLoad32(ptr));
                    }
                }
                IrOp::Fma { a, b, c }
                    if elem == ScalarType::F32 && m.val_ty(c) == IrType::Vec(ScalarType::F32) =>
                {
                    if !folded_fma_load.contains_key(&uiid) {
                        if b == res && a != res && c != res {
                            skip_alloc[res.0 as usize] = true;
                            folded_fma_load.insert(uiid, FoldedFmaLoad { op_idx: 1, ptr });
                        } else if a == res && b != res && c != res {
                            skip_alloc[res.0 as usize] = true;
                            folded_fma_load.insert(uiid, FoldedFmaLoad { op_idx: 0, ptr });
                        }
                    }
                }
                IrOp::Dot4U8I8 { a, b, acc }
                    if m.arch == Arch::X86_64Avx512
                        && matches!(elem, ScalarType::U32 | ScalarType::I32) =>
                {
                    if !folded_fma_load.contains_key(&uiid) && b == res && a != res && acc != res {
                        skip_alloc[res.0 as usize] = true;
                        folded_fma_load.insert(uiid, FoldedFmaLoad { op_idx: 1, ptr });
                    }
                }
                IrOp::Binary {
                    op: BinOp::Add | BinOp::Mul,
                    lhs,
                    rhs,
                } if elem == ScalarType::F32 && m.val_ty(lhs) == IrType::Vec(ScalarType::F32) => {
                    if !folded_bin_load.contains_key(&uiid) {
                        if rhs == res && lhs != res {
                            skip_alloc[res.0 as usize] = true;
                            folded_bin_load.insert(uiid, FoldedBinLoad { op_idx: 1, ptr });
                        } else if lhs == res && rhs != res {
                            skip_alloc[res.0 as usize] = true;
                            folded_bin_load.insert(uiid, FoldedBinLoad { op_idx: 0, ptr });
                        }
                    }
                }
                _ => {}
            }
        }

        // Pass 3c: Fold single-use scalar F32 Binary -> Splat (eliminates vmovss stack spill +
        //          vpbroadcastd store-forwarding stall!), and single-use 32-bit scalar Load
        //          (optionally through BitcastF32/U32) -> Splat or Scalar F32 Binary!
        let mut scalar_f32_bin_final_pos: HashMap<InstId, usize> = HashMap::new();
        for (pos, &iid) in insts.iter().enumerate() {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            if use_count[res.0 as usize] != 1 {
                continue;
            }
            let Some((ubb, uiid)) = single_inst_user[res.0 as usize] else {
                continue;
            };
            if ubb != bb {
                continue;
            }
            let upos = pos_in_bb[&uiid];
            if upos <= pos {
                continue;
            }
            if let IrOp::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div,
                lhs,
                ..
            } = inst.op
            {
                if m.val_ty(lhs) == IrType::Scalar(ScalarType::F32) {
                    if let IrOp::Splat(s) = m.insts[uiid.0 as usize].op {
                        if s == res {
                            let final_pos = splat_final_pos.get(&uiid).copied().unwrap_or(upos);
                            skip_alloc[res.0 as usize] = true;
                            folded_splat_f32_bin.insert(res, iid);
                            scalar_f32_bin_final_pos.insert(iid, final_pos);
                        }
                    }
                }
            }
        }

        for (pos, &iid) in insts.iter().enumerate() {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let IrOp::Load { ptr, elem } = inst.op else {
                continue;
            };
            if !matches!(elem, ScalarType::F32 | ScalarType::U32 | ScalarType::I32) {
                continue;
            }
            if use_count[res.0 as usize] != 1 {
                continue;
            }
            let Some((ubb, uiid)) = single_inst_user[res.0 as usize] else {
                continue;
            };
            if ubb != bb {
                continue;
            }
            let upos = pos_in_bb[&uiid];
            if upos <= pos {
                continue;
            }
            match m.insts[uiid.0 as usize].op {
                IrOp::Splat(s) if s == res => {
                    let final_pos = splat_final_pos.get(&uiid).copied().unwrap_or(upos);
                    if no_side_effects_between(pos, final_pos) {
                        skip_alloc[res.0 as usize] = true;
                        folded_splat_load.insert(res, ptr);
                    }
                }
                IrOp::BitcastF32(src) | IrOp::BitcastU32(src) if src == res => {
                    if let Some(bc_res) = m.insts[uiid.0 as usize].result {
                        if use_count[bc_res.0 as usize] == 1 {
                            if let Some((bc_ubb, bc_uiid)) = single_inst_user[bc_res.0 as usize] {
                                if bc_ubb == bb {
                                    let bc_upos = pos_in_bb[&bc_uiid];
                                    if let IrOp::Splat(s) = m.insts[bc_uiid.0 as usize].op {
                                        if s == bc_res && bc_upos > upos {
                                            let final_pos =
                                                splat_final_pos.get(&bc_uiid).copied().unwrap_or(bc_upos);
                                            if no_side_effects_between(pos, final_pos) {
                                                skip_alloc[res.0 as usize] = true;
                                                skip_alloc[bc_res.0 as usize] = true;
                                                folded_splat_load.insert(bc_res, ptr);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                IrOp::Binary {
                    op: op @ (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div),
                    lhs,
                    rhs,
                } if elem == ScalarType::F32 && m.val_ty(lhs) == IrType::Scalar(ScalarType::F32) => {
                    let final_pos = scalar_f32_bin_final_pos.get(&uiid).copied().unwrap_or(upos);
                    if no_side_effects_between(pos, final_pos) && !folded_scalar_f32_load.contains_key(&uiid) {
                        if rhs == res && lhs != res {
                            skip_alloc[res.0 as usize] = true;
                            folded_scalar_f32_load.insert(uiid, FoldedBinLoad { op_idx: 1, ptr });
                        } else if lhs == res && rhs != res && matches!(op, BinOp::Add | BinOp::Mul) {
                            skip_alloc[res.0 as usize] = true;
                            folded_scalar_f32_load.insert(uiid, FoldedBinLoad { op_idx: 0, ptr });
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 4) Single-use scalar comparison folded into Branch in the same block
    let mut folded_branch_cmp = HashMap::new();
    for &bb in &rpo {
        let Terminator::Branch { cond, .. } = m.blocks[bb.0 as usize].term else {
            continue;
        };
        if use_count[cond.0 as usize] != 1 || single_term_user[cond.0 as usize] != Some(bb) {
            continue;
        }
        let ValueOrigin::Inst(ciid) = m.values[cond.0 as usize].origin else {
            continue;
        };
        if !m.blocks[bb.0 as usize].insts.contains(&ciid) {
            continue;
        }
        let foldable = match m.insts[ciid.0 as usize].op {
            IrOp::Binary {
                op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
                lhs,
                ..
            } => matches!(m.val_ty(lhs), IrType::Scalar(st) if st.is_int() || st == ScalarType::Bool),
            IrOp::IsNull(_) => true,
            _ => false,
        };
        if foldable {
            skip_alloc[cond.0 as usize] = true;
            folded_branch_cmp.insert(bb, ciid);
        }
    }

    FoldAnalysis {
        skip_alloc,
        folded_fma_load,
        folded_bin_load,
        folded_scalar_f32_load,
        folded_splat_load,
        folded_splat_f32_bin,
        folded_select_t,
        folded_select_f,
        folded_branch_cmp,
    }
}

struct X86IrEmit<'a> {
    m: &'a IrModule,
    arch: Arch,
    ra: RegAllocResult,
    folds: FoldAnalysis,
    hoisted_consts: HashMap<u32, u16>,
    hoisted_const_list: Vec<(u32, u16)>,
    lds_base_off: u32,
    scalar_spill_base: u32,
    vec_spill_base: u32,
    frame_size: u32,
    uses_lane_id: bool,
    body_out: String,
    next_label: u32,
}

fn emit_x86_64_from_ir(m: &IrModule) -> Result<String, LangError> {
    let arch = m.arch;
    let is_avx512 = arch == Arch::X86_64Avx512;
    let folds = analyze_folds(m);
    let cfg = RegAllocConfig {
        scalar_regs: SCALAR_GPRS,
        vec_regs: if is_avx512 {
            VEC_REGS_AVX512
        } else {
            VEC_REGS_AVX2
        },
        mask_regs: &[],
        class_of: if is_avx512 {
            class_of_avx512
        } else {
            class_of_avx2
        },
        width_align_of: |_| (1, 1),
        vec_lru_bucket: None,
    };
    let ra = regalloc::allocate(m, &cfg, &folds.skip_alloc);

    let lds_base_off = SLOT_VEC4_3 + ((m.lds_bytes + 15) & !15);
    let scalar_spill_base = lds_base_off + 8;
    let scalar_spill_bytes = ra.num_scalar_spills * 8;
    let vec_spill_base = ((scalar_spill_base + scalar_spill_bytes + 63) & !63) + 64;
    let vec_spill_bytes = ra.num_vec_spills * 64;
    let raw_end = if ra.num_vec_spills > 0 {
        vec_spill_base + vec_spill_bytes
    } else {
        scalar_spill_base + scalar_spill_bytes
    };
    // Keep 16-byte stack alignment: 5 callee-saved pushes = 40B + saved rbp (8B) + ret addr (8B) = 56B -> sub rsp must be 8 mod 16
    let frame_size = ((raw_end + 15) & !15) + 8;

    // Hoist repeated transcendental (exp2/exp/tanh) constants into provably unused vector
    // registers (zero register-pressure impact, skipped if kernel contains @asm).
    let mut has_vec_exp = false;
    let mut has_inline_asm = false;
    for inst in &m.insts {
        match inst.op {
            IrOp::UnaryMath {
                op: MathOp::Exp2 | MathOp::Exp | MathOp::Tanh,
                ..
            } => {
                if let Some(res) = inst.result {
                    if m.val_ty(res) == IrType::Vec(ScalarType::F32) {
                        has_vec_exp = true;
                    }
                }
            }
            IrOp::InlineAsm { .. } => has_inline_asm = true,
            _ => {}
        }
    }
    let mut hoisted_consts = HashMap::new();
    let mut hoisted_const_list = Vec::new();
    if has_vec_exp && !has_inline_asm {
        let pool = if is_avx512 {
            VEC_REGS_AVX512
        } else {
            VEC_REGS_AVX2
        };
        let free_vecs: Vec<u16> = pool
            .iter()
            .rev()
            .copied()
            .filter(|r| !ra.used_vec_regs.contains(r))
            .collect();
        const EXP_CONSTS: &[u32] = &[
            0x3f80_0000, // 1.0
            0x3f31_7218, // ln(2)
            0x3e75_fdf0,
            0x3d63_5847,
            0x3c1d_955b,
            0x3aae_c3ff,
            0x3921_8489,
            0x377f_e5fe,
            0x4301_0000, // 129.0
            0xc316_0000, // -150.0
            0x0000_007f, // 127i32
            0x3fb8_aa3b, // log2(e)
            0x4038_aa3b, // 2*log2(e)
        ];
        for (&bits, &vreg_idx) in EXP_CONSTS.iter().zip(free_vecs.iter()) {
            hoisted_consts.insert(bits, vreg_idx);
            hoisted_const_list.push((bits, vreg_idx));
        }
    }

    let mut e = X86IrEmit {
        m,
        arch,
        ra,
        folds,
        hoisted_consts,
        hoisted_const_list,
        lds_base_off,
        scalar_spill_base,
        vec_spill_base,
        frame_size,
        uses_lane_id: false,
        body_out: String::with_capacity(4096),
        next_label: 0,
    };
    e.emit_all_blocks()?;
    Ok(e.assemble_full())
}

impl<'a> X86IrEmit<'a> {
    fn is_avx512(&self) -> bool {
        self.arch == Arch::X86_64Avx512
    }

    fn is_avx2(&self) -> bool {
        self.arch == Arch::X86_64Avx2
    }

    fn width(&self) -> u32 {
        self.m.lane_width
    }

    fn vreg(&self, idx: u16) -> String {
        match self.arch {
            Arch::X86_64Avx512 => format!("zmm{idx}"),
            Arch::X86_64Avx2 => format!("ymm{idx}"),
            _ => format!("xmm{idx}"),
        }
    }

    fn half_vreg(&self, idx: u16) -> String {
        match self.arch {
            Arch::X86_64Avx512 => format!("ymm{idx}"),
            _ => format!("xmm{idx}"),
        }
    }

    fn vmov_int(&self) -> &'static str {
        if self.is_avx512() {
            "vmovdqu32"
        } else {
            "vmovdqu"
        }
    }

    fn line(&mut self, s: impl AsRef<str>) {
        self.body_out.push_str("    ");
        self.body_out.push_str(s.as_ref());
        self.body_out.push('\n');
    }

    fn raw(&mut self, s: impl AsRef<str>) {
        self.body_out.push_str(s.as_ref());
        self.body_out.push('\n');
    }

    fn new_label(&mut self, pfx: &str) -> String {
        let id = self.next_label;
        self.next_label += 1;
        format!(".L_{pfx}_{id}")
    }

    fn loc(&self, v: ValueId) -> PhysLoc {
        // Trace through zero-cost pointer Cast aliases
        let mut cur = v;
        for _ in 0..8 {
            if let ValueOrigin::Inst(iid) = self.m.values[cur.0 as usize].origin {
                if let IrOp::Cast { src, to } = self.m.insts[iid.0 as usize].op {
                    if self.m.val_ty(src).is_ptr() && to.is_ptr() {
                        cur = src;
                        continue;
                    }
                }
            }
            break;
        }
        self.ra.locs[cur.0 as usize]
    }

    fn scalar_spill_off(&self, slot: u32) -> u32 {
        self.scalar_spill_base + slot * 8
    }

    fn vec_spill_off(&self, slot: u32) -> u32 {
        self.vec_spill_base + slot * 64
    }

    fn const_int(&self, v: ValueId) -> Option<i64> {
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if let IrOp::ConstInt(c) = self.m.insts[iid.0 as usize].op {
                return Some(c);
            }
        }
        None
    }

    fn const_float_bits(&self, v: ValueId) -> Option<u32> {
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if let IrOp::ConstFloat(bits) = self.m.insts[iid.0 as usize].op {
                return Some(bits);
            }
        }
        None
    }

    fn const_bool(&self, v: ValueId) -> Option<bool> {
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if let IrOp::ConstBool(b) = self.m.insts[iid.0 as usize].op {
                return Some(b);
            }
        }
        None
    }

    fn is_undef(&self, v: ValueId) -> bool {
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            return matches!(self.m.insts[iid.0 as usize].op, IrOp::Undef);
        }
        false
    }

    fn is_64bit_scalar(&self, ty: IrType) -> bool {
        matches!(
            ty,
            IrType::Ptr(_) | IrType::Scalar(ScalarType::U64 | ScalarType::I64)
        )
    }

    /// Load a scalar/ptr/mask value into a specific scratch GPR (`0=rax`, `1=rcx`, `2=rdx`),
    /// returning its register name (64-bit if `wide`, else 32-bit).
    fn load_scalar_into(&mut self, v: ValueId, scratch: u16, wide: bool) -> &'static str {
        let reg = if wide { gpr64(scratch) } else { gpr32(scratch) };
        if let Some(c) = self.const_int(v) {
            if wide {
                if c == 0 {
                    self.line(format!("xor {}, {}", gpr32(scratch), gpr32(scratch)));
                } else if c > 0 && c <= u32::MAX as i64 {
                    self.line(format!("mov {}, 0x{:x}", gpr32(scratch), c as u32));
                } else if c >= i32::MIN as i64 && c <= i32::MAX as i64 {
                    self.line(format!("mov {reg}, {c}"));
                } else {
                    self.line(format!("movabs {reg}, 0x{:016x}", c as u64));
                }
            } else if c == 0 {
                self.line(format!("xor {reg}, {reg}"));
            } else {
                self.line(format!("mov {reg}, 0x{:x}", c as u32));
            }
            return reg;
        }
        if let Some(bits) = self.const_float_bits(v) {
            if bits == 0 {
                self.line(format!("xor {}, {}", gpr32(scratch), gpr32(scratch)));
            } else {
                self.line(format!("mov {}, 0x{bits:08x}", gpr32(scratch)));
            }
            return reg;
        }
        if let Some(b) = self.const_bool(v) {
            if b {
                self.line(format!("mov {}, 1", gpr32(scratch)));
            } else {
                self.line(format!("xor {}, {}", gpr32(scratch), gpr32(scratch)));
            }
            return reg;
        }
        if self.is_undef(v) {
            self.line(format!("xor {}, {}", gpr32(scratch), gpr32(scratch)));
            return reg;
        }
        // If this is a folded pointer offset, materialize base + disp into `scratch`
        if self.folds.skip_alloc[v.0 as usize] && self.m.val_ty(v).is_ptr() {
            let (base, disp) = self.peel_ptr_disp(v);
            let _ = self.load_scalar_into(base, scratch, true);
            if disp != 0 {
                self.line(format!("add {reg}, {disp}"));
            }
            return reg;
        }
        match self.loc(v) {
            PhysLoc::Reg(RegClass::Scalar, r) => {
                if r != scratch {
                    if wide {
                        self.line(format!("mov {reg}, {}", gpr64(r)));
                    } else {
                        self.line(format!("mov {reg}, {}", gpr32(r)));
                    }
                }
            }
            PhysLoc::Spill(RegClass::Scalar, s) => {
                let off = self.scalar_spill_off(s);
                self.line(format!("mov {reg}, [rbp - {off}]"));
            }
            other => panic!("expected scalar loc for v{}, got {other:?}", v.0),
        }
        reg
    }

    /// Return an allocated GPR name directly if `v` is in a GPR, otherwise load into `scratch`.
    fn get_scalar_reg(&mut self, v: ValueId, scratch: u16, wide: bool) -> &'static str {
        if !self.folds.skip_alloc[v.0 as usize] {
            if let PhysLoc::Reg(RegClass::Scalar, r) = self.loc(v) {
                return if wide { gpr64(r) } else { gpr32(r) };
            }
        }
        self.load_scalar_into(v, scratch, wide)
    }

    /// Store from scratch GPR (`src_gpr`) into `v`'s allocated location.
    fn store_scalar_from(&mut self, dst: ValueId, src_gpr: u16, wide: bool) {
        let src_reg = if wide { gpr64(src_gpr) } else { gpr32(src_gpr) };
        match self.loc(dst) {
            PhysLoc::Reg(RegClass::Scalar, r) => {
                if r != src_gpr {
                    let dr = if wide { gpr64(r) } else { gpr32(r) };
                    self.line(format!("mov {dr}, {src_reg}"));
                }
            }
            PhysLoc::Spill(RegClass::Scalar, s) => {
                let off = self.scalar_spill_off(s);
                self.line(format!("mov [rbp - {off}], {src_reg}"));
            }
            PhysLoc::None => {}
            other => panic!("unexpected scalar dst loc {other:?}"),
        }
    }

    /// Return destination GPR if `dst` is allocated to a GPR, else `scratch`.
    fn dst_scalar_reg(&self, dst: ValueId, scratch: u16) -> u16 {
        match self.loc(dst) {
            PhysLoc::Reg(RegClass::Scalar, r) => r,
            _ => scratch,
        }
    }

    /// Load a scalar `f32` value into `xmm{xmm_idx}`.
    fn load_f32_xmm(&mut self, v: ValueId, xmm_idx: u16) {
        if let Some(bits) = self.const_float_bits(v) {
            if bits == 0 {
                self.line(format!("vxorps xmm{xmm_idx}, xmm{xmm_idx}, xmm{xmm_idx}"));
            } else {
                self.line(format!("mov eax, 0x{bits:08x}"));
                self.line(format!("vmovd xmm{xmm_idx}, eax"));
            }
            return;
        }
        if self.is_undef(v) {
            self.line(format!("vxorps xmm{xmm_idx}, xmm{xmm_idx}, xmm{xmm_idx}"));
            return;
        }
        match self.loc(v) {
            PhysLoc::Reg(RegClass::Scalar, r) => {
                self.line(format!("vmovd xmm{xmm_idx}, {}", gpr32(r)));
            }
            PhysLoc::Spill(RegClass::Scalar, s) => {
                let off = self.scalar_spill_off(s);
                self.line(format!("vmovss xmm{xmm_idx}, [rbp - {off}]"));
            }
            other => panic!("expected scalar f32 loc for v{}, got {other:?}", v.0),
        }
    }

    /// Store `xmm{xmm_idx}` into scalar `f32` destination `dst`.
    fn store_f32_xmm(&mut self, dst: ValueId, xmm_idx: u16) {
        match self.loc(dst) {
            PhysLoc::Reg(RegClass::Scalar, r) => {
                self.line(format!("vmovd {}, xmm{xmm_idx}", gpr32(r)));
            }
            PhysLoc::Spill(RegClass::Scalar, s) => {
                let off = self.scalar_spill_off(s);
                self.line(format!("vmovss [rbp - {off}], xmm{xmm_idx}"));
            }
            PhysLoc::None => {}
            other => panic!("unexpected scalar f32 dst loc {other:?}"),
        }
    }

    /// Get vector register index for `v`, loading from spill slot into `scratch_v` if spilled.
    fn get_vec_reg(&mut self, v: ValueId, scratch_v: u16) -> u16 {
        if self.is_undef(v) {
            let rv = self.vreg(scratch_v);
            let xor = if self.is_avx512() { "vpxord" } else { "vpxor" };
            self.line(format!("{xor} {rv}, {rv}, {rv}"));
            return scratch_v;
        }
        match self.loc(v) {
            PhysLoc::Reg(RegClass::Vec, r) => r,
            PhysLoc::Spill(RegClass::Vec, s) => {
                let off = self.vec_spill_off(s);
                let rv = self.vreg(scratch_v);
                self.line(format!("vmovups {rv}, [rbp - {off}]"));
                scratch_v
            }
            other => panic!("expected vec loc for v{}, got {other:?}", v.0),
        }
    }

    fn dst_vec_reg(&self, dst: ValueId, scratch_v: u16) -> u16 {
        match self.loc(dst) {
            PhysLoc::Reg(RegClass::Vec, r) => r,
            _ => scratch_v,
        }
    }

    fn store_vec_from(&mut self, dst: ValueId, src_v: u16) {
        match self.loc(dst) {
            PhysLoc::Reg(RegClass::Vec, r) => {
                if r != src_v {
                    let (rd, rs) = (self.vreg(r), self.vreg(src_v));
                    self.line(format!("vmovups {rd}, {rs}"));
                }
            }
            PhysLoc::Spill(RegClass::Vec, s) => {
                let off = self.vec_spill_off(s);
                let rs = self.vreg(src_v);
                self.line(format!("vmovups [rbp - {off}], {rs}"));
            }
            PhysLoc::None => {}
            other => panic!("unexpected vec dst loc {other:?}"),
        }
    }

    /// Peel folded pointer casts and constant-displacement `PtrAdd`/`ByteOffset` into `(base, disp)`.
    fn peel_ptr_disp(&self, mut p: ValueId) -> (ValueId, i32) {
        let mut total_disp: i64 = 0;
        for _ in 0..16 {
            let ValueOrigin::Inst(iid) = self.m.values[p.0 as usize].origin else {
                break;
            };
            match self.m.insts[iid.0 as usize].op {
                IrOp::Cast { src, to } if self.m.val_ty(src).is_ptr() && to.is_ptr() => {
                    p = src;
                }
                IrOp::PtrAdd {
                    base,
                    idx,
                    elem_bytes,
                } if self.folds.skip_alloc[p.0 as usize] => {
                    if let Some(c) = self.const_int(idx) {
                        let next = total_disp + c * (elem_bytes as i64);
                        if i32::try_from(next).is_ok() {
                            total_disp = next;
                            p = base;
                            continue;
                        }
                    }
                    break;
                }
                IrOp::ByteOffset { base, off } if self.folds.skip_alloc[p.0 as usize] => {
                    if let Some(c) = self.const_int(off) {
                        let next = total_disp + c;
                        if i32::try_from(next).is_ok() {
                            total_disp = next;
                            p = base;
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        (p, total_disp as i32)
    }

    /// Format a memory operand `[base_reg + disp]` using `scratch` GPR only if `base` is spilled.
    fn format_mem_addr(&mut self, p: ValueId, scratch: u16) -> String {
        let (base, disp) = self.peel_ptr_disp(p);
        let breg = self.get_scalar_reg(base, scratch, true);
        if disp == 0 {
            format!("[{breg}]")
        } else if disp > 0 {
            format!("[{breg} + {disp}]")
        } else {
            format!("[{breg} - {}]", -(disp as i64))
        }
    }

    fn is_const_zero_vec(&self, v: ValueId) -> bool {
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if let IrOp::Splat(s) = self.m.insts[iid.0 as usize].op {
                return self.const_int(s) == Some(0) || self.const_float_bits(s) == Some(0);
            }
        }
        false
    }

    fn emit_vbroadcast_f32(&mut self, v_idx: u16, bits: u32) {
        let rv = self.vreg(v_idx);
        if bits == 0 {
            let xor = if self.is_avx512() { "vpxord" } else { "vxorps" };
            self.line(format!("{xor} {rv}, {rv}, {rv}"));
        } else if self.is_avx512() {
            self.line(format!("mov eax, 0x{bits:08x}"));
            self.line(format!("vpbroadcastd {rv}, eax"));
        } else {
            self.line(format!("mov eax, 0x{bits:08x}"));
            self.line(format!("vmovd xmm{v_idx}, eax"));
            self.line(format!("vbroadcastss {rv}, xmm{v_idx}"));
        }
    }

    fn emit_vbroadcast_i32(&mut self, v_idx: u16, bits: u32) {
        let rv = self.vreg(v_idx);
        if bits == 0 {
            let xor = if self.is_avx512() { "vpxord" } else { "vpxor" };
            self.line(format!("{xor} {rv}, {rv}, {rv}"));
        } else if self.is_avx512() {
            self.line(format!("mov eax, 0x{bits:08x}"));
            self.line(format!("vpbroadcastd {rv}, eax"));
        } else {
            self.line(format!("mov eax, 0x{bits:08x}"));
            self.line(format!("vmovd xmm{v_idx}, eax"));
            self.line(format!("vpbroadcastd {rv}, xmm{v_idx}"));
        }
    }

    fn get_const_vreg(&mut self, bits: u32, scratch_v: u16, is_int: bool) -> String {
        if let Some(&r) = self.hoisted_consts.get(&bits) {
            return self.vreg(r);
        }
        if is_int {
            self.emit_vbroadcast_i32(scratch_v, bits);
        } else {
            self.emit_vbroadcast_f32(scratch_v, bits);
        }
        self.vreg(scratch_v)
    }

    /// Emit AVX-512 / AVX2 mask extraction into `scratch` GPR (bitmask in low W bits).
    fn load_mask_bitmask(&mut self, mask: ValueId, scratch: u16) -> &'static str {
        if self.is_avx512() {
            self.load_scalar_into(mask, scratch, false)
        } else {
            let mv = self.get_vec_reg(mask, 0);
            let rm = self.vreg(mv);
            let r32 = gpr32(scratch);
            self.line(format!("vmovmskps {r32}, {rm}"));
            r32
        }
    }

    // =========================================================================
    // Half-precision widening/narrowing & full-precision transcendental math
    // =========================================================================

    fn emit_narrow_half_x86(&mut self, dst_half: u16, src_v: u16, elem: ScalarType) {
        let rs = self.vreg(src_v);
        let rh = self.half_vreg(dst_half);
        match elem {
            ScalarType::F16 => {
                self.line(format!("vcvtps2ph {rh}, {rs}, 4"));
            }
            ScalarType::BF16 => {
                let (r0, r1, r2) = (self.vreg(0), self.vreg(1), self.vreg(2));
                let and_op = if self.is_avx512() { "vpandd" } else { "vpand" };
                self.line(format!("vpsrld {r1}, {rs}, 16"));
                self.emit_vbroadcast_i32(2, 1);
                self.line(format!("{and_op} {r1}, {r1}, {r2}"));
                self.emit_vbroadcast_i32(2, 0x7fff);
                self.line(format!("vpaddd {r0}, {rs}, {r2}"));
                self.line(format!("vpaddd {r0}, {r0}, {r1}"));
                self.line(format!("vpsrld {r0}, {r0}, 16"));
                if self.is_avx512() {
                    self.line(format!("vpmovdw {rh}, {r0}"));
                } else {
                    let mov_int = self.vmov_int();
                    self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {r0}"));
                    let w = self.width();
                    let lbl = self.new_label("pack_bf16");
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl}:"));
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                    self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*2], ax"));
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl}"));
                    self.line(format!("vmovdqu {rh}, [rbp - {SLOT_GATHER_VAL}]"));
                }
            }
            ScalarType::U16 | ScalarType::I16 => {
                if self.is_avx512() {
                    self.line(format!("vpmovdw {rh}, {rs}"));
                } else {
                    let mov_int = self.vmov_int();
                    self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {rs}"));
                    let w = self.width();
                    let lbl = self.new_label("pack16");
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl}:"));
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                    self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*2], ax"));
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl}"));
                    self.line(format!("vmovdqu {rh}, [rbp - {SLOT_GATHER_VAL}]"));
                }
            }
            _ => unreachable!(),
        }
    }

    fn emit_widen_half_x86(&mut self, dst_v: u16, src_half: u16, elem: ScalarType) {
        let rd = self.vreg(dst_v);
        let rh = self.half_vreg(src_half);
        match elem {
            ScalarType::F16 => self.line(format!("vcvtph2ps {rd}, {rh}")),
            ScalarType::BF16 => {
                self.line(format!("vpmovzxwd {rd}, {rh}"));
                self.line(format!("vpslld {rd}, {rd}, 16"));
            }
            ScalarType::U16 => self.line(format!("vpmovzxwd {rd}, {rh}")),
            ScalarType::I16 => self.line(format!("vpmovsxwd {rd}, {rh}")),
            _ => unreachable!(),
        }
    }

    fn emit_vec_exp2(&mut self, dst_v: u16, src_v: u16) {
        let (rd, ra, r0, r1, r2) = (
            self.vreg(dst_v),
            self.vreg(src_v),
            self.vreg(0),
            self.vreg(1),
            self.vreg(2),
        );
        let c_hi = self.get_const_vreg(129.0f32.to_bits(), 1, false);
        self.line(format!("vminps {r0}, {c_hi}, {ra}"));
        let c_lo = self.get_const_vreg((-150.0f32).to_bits(), 1, false);
        self.line(format!("vmaxps {r0}, {c_lo}, {r0}"));
        self.line(format!("vcvtps2dq {r1}, {r0}"));
        self.line(format!("vcvtdq2ps {r2}, {r1}"));
        self.line(format!("vsubps {r0}, {r0}, {r2}"));
        if let Some(&hr) = self.hoisted_consts.get(&0x377f_e5fe) {
            let rh = self.vreg(hr);
            self.line(format!("vmovups {rd}, {rh}"));
        } else {
            self.emit_vbroadcast_f32(dst_v, 0x377f_e5fe);
        }
        for coeff in [
            0x3921_8489u32,
            0x3aae_c3ffu32,
            0x3c1d_955bu32,
            0x3d63_5847u32,
            0x3e75_fdf0u32,
            0x3f31_7218u32,
            0x3f80_0000u32,
        ] {
            let rc = self.get_const_vreg(coeff, 2, false);
            self.line(format!("vfmadd213ps {rd}, {r0}, {rc}"));
        }
        self.line(format!("vpsrad {r0}, {r1}, 1"));
        self.line(format!("vpsubd {r1}, {r1}, {r0}"));
        let c127 = self.get_const_vreg(127, 2, true);
        self.line(format!("vpaddd {r0}, {r0}, {c127}"));
        self.line(format!("vpslld {r0}, {r0}, 23"));
        self.line(format!("vpaddd {r1}, {r1}, {c127}"));
        self.line(format!("vpslld {r1}, {r1}, 23"));
        self.line(format!("vmulps {rd}, {rd}, {r0}"));
        self.line(format!("vmulps {rd}, {rd}, {r1}"));
    }

    fn emit_unary_f32_vec(&mut self, op: MathOp, dst_v: u16, src_v: u16) {
        // dst_v must not be 0..=2 (for exp2/sin/cos/log2, dst_v >= 4; if dst_v == 3, copy first).
        let (rd, ra, r0, r1, r2, r3) = (
            self.vreg(dst_v),
            self.vreg(src_v),
            self.vreg(0),
            self.vreg(1),
            self.vreg(2),
            self.vreg(3),
        );
        match op {
            MathOp::Sqrt => self.line(format!("vsqrtps {rd}, {ra}")),
            MathOp::Rsqrt => {
                self.emit_vbroadcast_f32(0, 0x3f80_0000);
                self.line(format!("vsqrtps {rd}, {ra}"));
                self.line(format!("vdivps {rd}, {r0}, {rd}"));
            }
            MathOp::Rcp => {
                self.emit_vbroadcast_f32(0, 0x3f80_0000);
                self.line(format!("vdivps {rd}, {r0}, {ra}"));
            }
            MathOp::Abs => {
                let and_op = if self.is_avx512() { "vpandd" } else { "vandps" };
                self.emit_vbroadcast_i32(0, 0x7fff_ffff);
                self.line(format!("{and_op} {rd}, {ra}, {r0}"));
            }
            MathOp::Exp2 => self.emit_vec_exp2(dst_v, src_v),
            MathOp::Exp => {
                let c_log2e = self.get_const_vreg(0x3fb8_aa3b, 0, false);
                self.line(format!("vmulps {r3}, {ra}, {c_log2e}"));
                self.emit_vec_exp2(dst_v, 3);
            }
            MathOp::Tanh => {
                self.emit_vbroadcast_f32(0, 0x4120_0000);
                self.line(format!("vminps {r3}, {ra}, {r0}"));
                self.emit_vbroadcast_f32(0, 0xc120_0000);
                self.line(format!("vmaxps {r3}, {r3}, {r0}"));
                let c_2log2e = self.get_const_vreg(0x4038_aa3b, 0, false);
                self.line(format!("vmulps {r3}, {r3}, {c_2log2e}"));
                self.emit_vec_exp2(dst_v, 3);
                let c_one = self.get_const_vreg(0x3f80_0000, 0, false);
                self.line(format!("vsubps {r1}, {rd}, {c_one}"));
                self.line(format!("vaddps {r2}, {rd}, {c_one}"));
                self.line(format!("vdivps {rd}, {r1}, {r2}"));
            }
            MathOp::Log2 => {
                let and_op = if self.is_avx512() { "vpandd" } else { "vandps" };
                let or_op = if self.is_avx512() { "vpord" } else { "vorps" };
                self.line(format!("vpsrld {r1}, {ra}, 23"));
                self.emit_vbroadcast_i32(2, 127);
                self.line(format!("vpsubd {r1}, {r1}, {r2}"));
                self.line(format!("vcvtdq2ps {r1}, {r1}"));
                self.emit_vbroadcast_i32(2, 0x007f_ffff);
                self.line(format!("{and_op} {r0}, {ra}, {r2}"));
                self.emit_vbroadcast_i32(2, 0x3f80_0000);
                self.line(format!("{or_op} {r0}, {r0}, {r2}"));
                self.line(format!("vsubps {r3}, {r0}, {r2}"));
                self.line(format!("vaddps {r2}, {r0}, {r2}"));
                self.line(format!("vdivps {r0}, {r3}, {r2}"));
                self.line(format!("vmulps {r3}, {r0}, {r0}"));
                self.emit_vbroadcast_f32(dst_v, 0x3e86_4d42);
                for coeff in [
                    0x3ea4_258au32,
                    0x3ed3_0be6u32,
                    0x3f13_bbcdu32,
                    0x3f76_384fu32,
                    0x4038_aa3bu32,
                ] {
                    self.emit_vbroadcast_f32(2, coeff);
                    self.line(format!("vfmadd213ps {rd}, {r3}, {r2}"));
                }
                self.line(format!("vfmadd213ps {rd}, {r0}, {r1}"));
            }
            MathOp::Sin | MathOp::Cos => {
                self.line(format!("vmovups {r3}, {ra}"));
                self.emit_vbroadcast_f32(0, 0x3f22_f983);
                self.line(format!("vmulps {r1}, {r3}, {r0}"));
                self.line(format!("vcvtps2dq {r1}, {r1}"));
                self.line(format!("vcvtdq2ps {r2}, {r1}"));
                self.emit_vbroadcast_f32(0, 0x3fc9_0000);
                self.line(format!("vfnmadd231ps {r3}, {r2}, {r0}"));
                self.emit_vbroadcast_f32(0, 0x39fd_0000);
                self.line(format!("vfnmadd231ps {r3}, {r2}, {r0}"));
                self.emit_vbroadcast_f32(0, 0x35aa_2217);
                self.line(format!("vfnmadd231ps {r3}, {r2}, {r0}"));
                if op == MathOp::Cos {
                    self.emit_vbroadcast_i32(0, 1);
                    self.line(format!("vpaddd {r1}, {r1}, {r0}"));
                }
                self.line(format!("vmulps {r0}, {r3}, {r3}"));
                self.emit_vbroadcast_f32(dst_v, 0x3638_ef1d);
                for coeff in [
                    0xb950_0d01u32,
                    0x3c08_8889u32,
                    0xbe2a_aaabu32,
                    0x3f80_0000u32,
                ] {
                    self.emit_vbroadcast_f32(2, coeff);
                    self.line(format!("vfmadd213ps {rd}, {r0}, {r2}"));
                }
                self.line(format!("vmulps {rd}, {rd}, {r3}"));
                self.emit_vbroadcast_f32(3, 0xb493_f27e);
                for coeff in [
                    0x37d0_0d01u32,
                    0xbab6_0b61u32,
                    0x3d2a_aaabu32,
                    0xbf00_0000u32,
                    0x3f80_0000u32,
                ] {
                    self.emit_vbroadcast_f32(2, coeff);
                    self.line(format!("vfmadd213ps {r3}, {r0}, {r2}"));
                }
                let xor_op = if self.is_avx512() { "vpxord" } else { "vpxor" };
                let and_op = if self.is_avx512() { "vpandd" } else { "vpand" };
                self.line(format!("vpslld {r0}, {r1}, 31"));
                self.line(format!("vpsrad {r0}, {r0}, 31"));
                self.line(format!("{xor_op} {r3}, {r3}, {rd}"));
                self.line(format!("{and_op} {r3}, {r3}, {r0}"));
                self.line(format!("{xor_op} {rd}, {rd}, {r3}"));
                self.line(format!("vpslld {r0}, {r1}, 30"));
                self.emit_vbroadcast_i32(2, 0x8000_0000);
                self.line(format!("{and_op} {r0}, {r0}, {r2}"));
                self.line(format!("{xor_op} {rd}, {rd}, {r0}"));
            }
            MathOp::Floor | MathOp::Ceil | MathOp::Trunc => {
                let imm = match op {
                    MathOp::Floor => 0x09,
                    MathOp::Ceil => 0x0A,
                    _ => 0x0B,
                };
                let insn = if self.is_avx512() {
                    "vrndscaleps"
                } else {
                    "vroundps"
                };
                self.line(format!("{insn} {rd}, {ra}, {imm}"));
            }
        }
    }

    // =========================================================================
    // Block & Instruction Emission
    // =========================================================================

    fn emit_all_blocks(&mut self) -> Result<(), LangError> {
        let rpo = self.ra.rpo.clone();
        for (rpo_idx, &bb) in rpo.iter().enumerate() {
            let next_bb = rpo.get(rpo_idx + 1).copied();
            if rpo_idx > 0 {
                self.raw(format!(".L_bb_{}:", bb.0));
            }
            let insts = self.m.blocks[bb.0 as usize].insts.clone();
            for iid in insts {
                let inst = &self.m.insts[iid.0 as usize];
                if let Some(res) = inst.result {
                    if self.folds.skip_alloc[res.0 as usize] {
                        continue;
                    }
                }
                self.emit_inst(iid)?;
            }
            self.emit_term(bb, next_bb)?;
        }
        Ok(())
    }

    fn emit_edge_copies(&mut self, target: BlockId, args: &[ValueId]) {
        let params = &self.m.blocks[target.0 as usize].params;
        let mut scalar_moves: Vec<(PhysLoc, PhysLoc)> = Vec::new();
        let mut vec_moves: Vec<(PhysLoc, PhysLoc)> = Vec::new();
        let mut const_inits: Vec<(ValueId, ValueId)> = Vec::new();

        for (&p, &a) in params.iter().zip(args.iter()) {
            let dloc = self.loc(p);
            if dloc == PhysLoc::None {
                continue;
            }
            let sloc = self.loc(a);
            if sloc == PhysLoc::None {
                const_inits.push((p, a));
                continue;
            }
            if sloc == dloc {
                continue;
            }
            match dloc {
                PhysLoc::Reg(RegClass::Scalar, _) | PhysLoc::Spill(RegClass::Scalar, _) => {
                    scalar_moves.push((dloc, sloc));
                }
                PhysLoc::Reg(RegClass::Vec, _) | PhysLoc::Spill(RegClass::Vec, _) => {
                    vec_moves.push((dloc, sloc));
                }
                _ => {}
            }
        }

        // Resolve parallel scalar copies (using rax as scratch)
        for step in regalloc::resolve_parallel_copies(&scalar_moves) {
            match step {
                CopyOp::SaveToScratch { src } => match src {
                    PhysLoc::Reg(RegClass::Scalar, r) => self.line(format!("mov rax, {}", gpr64(r))),
                    PhysLoc::Spill(RegClass::Scalar, s) => {
                        let off = self.scalar_spill_off(s);
                        self.line(format!("mov rax, [rbp - {off}]"));
                    }
                    _ => unreachable!(),
                },
                CopyOp::LoadFromScratch { dst } => match dst {
                    PhysLoc::Reg(RegClass::Scalar, r) => self.line(format!("mov {}, rax", gpr64(r))),
                    PhysLoc::Spill(RegClass::Scalar, s) => {
                        let off = self.scalar_spill_off(s);
                        self.line(format!("mov [rbp - {off}], rax"));
                    }
                    _ => unreachable!(),
                },
                CopyOp::Move { dst, src } => match (dst, src) {
                    (PhysLoc::Reg(RegClass::Scalar, dr), PhysLoc::Reg(RegClass::Scalar, sr)) => {
                        self.line(format!("mov {}, {}", gpr64(dr), gpr64(sr)));
                    }
                    (PhysLoc::Reg(RegClass::Scalar, dr), PhysLoc::Spill(RegClass::Scalar, ss)) => {
                        let off = self.scalar_spill_off(ss);
                        self.line(format!("mov {}, [rbp - {off}]", gpr64(dr)));
                    }
                    (PhysLoc::Spill(RegClass::Scalar, ds), PhysLoc::Reg(RegClass::Scalar, sr)) => {
                        let off = self.scalar_spill_off(ds);
                        self.line(format!("mov [rbp - {off}], {}", gpr64(sr)));
                    }
                    (PhysLoc::Spill(RegClass::Scalar, ds), PhysLoc::Spill(RegClass::Scalar, ss)) => {
                        let so = self.scalar_spill_off(ss);
                        let do_ = self.scalar_spill_off(ds);
                        self.line(format!("mov rcx, [rbp - {so}]"));
                        self.line(format!("mov [rbp - {do_}], rcx"));
                    }
                    _ => unreachable!(),
                },
            }
        }

        // Resolve parallel vector copies (using vreg(0) as scratch)
        let r0 = self.vreg(0);
        for step in regalloc::resolve_parallel_copies(&vec_moves) {
            match step {
                CopyOp::SaveToScratch { src } => match src {
                    PhysLoc::Reg(RegClass::Vec, r) => {
                        let rs = self.vreg(r);
                        self.line(format!("vmovups {r0}, {rs}"));
                    }
                    PhysLoc::Spill(RegClass::Vec, s) => {
                        let off = self.vec_spill_off(s);
                        self.line(format!("vmovups {r0}, [rbp - {off}]"));
                    }
                    _ => unreachable!(),
                },
                CopyOp::LoadFromScratch { dst } => match dst {
                    PhysLoc::Reg(RegClass::Vec, r) => {
                        let rd = self.vreg(r);
                        self.line(format!("vmovups {rd}, {r0}"));
                    }
                    PhysLoc::Spill(RegClass::Vec, s) => {
                        let off = self.vec_spill_off(s);
                        self.line(format!("vmovups [rbp - {off}], {r0}"));
                    }
                    _ => unreachable!(),
                },
                CopyOp::Move { dst, src } => match (dst, src) {
                    (PhysLoc::Reg(RegClass::Vec, dr), PhysLoc::Reg(RegClass::Vec, sr)) => {
                        let (rd, rs) = (self.vreg(dr), self.vreg(sr));
                        self.line(format!("vmovups {rd}, {rs}"));
                    }
                    (PhysLoc::Reg(RegClass::Vec, dr), PhysLoc::Spill(RegClass::Vec, ss)) => {
                        let rd = self.vreg(dr);
                        let off = self.vec_spill_off(ss);
                        self.line(format!("vmovups {rd}, [rbp - {off}]"));
                    }
                    (PhysLoc::Spill(RegClass::Vec, ds), PhysLoc::Reg(RegClass::Vec, sr)) => {
                        let rs = self.vreg(sr);
                        let off = self.vec_spill_off(ds);
                        self.line(format!("vmovups [rbp - {off}], {rs}"));
                    }
                    (PhysLoc::Spill(RegClass::Vec, ds), PhysLoc::Spill(RegClass::Vec, ss)) => {
                        let so = self.vec_spill_off(ss);
                        let do_ = self.vec_spill_off(ds);
                        let r1 = self.vreg(1);
                        self.line(format!("vmovups {r1}, [rbp - {so}]"));
                        self.line(format!("vmovups [rbp - {do_}], {r1}"));
                    }
                    _ => unreachable!(),
                },
            }
        }

        // Materialize constant / undef / folded-ptr arguments into destination params
        for (p, a) in const_inits {
            if self.is_undef(a) {
                continue;
            }
            let wide = self.is_64bit_scalar(self.m.val_ty(p));
            let d = self.dst_scalar_reg(p, 0);
            let _ = self.load_scalar_into(a, d, wide);
            self.store_scalar_from(p, d, wide);
        }
    }

    fn edge_has_copies(&self, target: BlockId, args: &[ValueId]) -> bool {
        let params = &self.m.blocks[target.0 as usize].params;
        for (&p, &a) in params.iter().zip(args.iter()) {
            let dloc = self.loc(p);
            if dloc == PhysLoc::None {
                continue;
            }
            let sloc = self.loc(a);
            if sloc == PhysLoc::None {
                if !self.is_undef(a) {
                    return true;
                }
                continue;
            }
            if sloc != dloc {
                return true;
            }
        }
        false
    }

    fn emit_term(&mut self, bb: BlockId, next_bb: Option<BlockId>) -> Result<(), LangError> {
        let term = self.m.blocks[bb.0 as usize].term.clone();
        match term {
            Terminator::Return => {
                if next_bb.is_some() {
                    self.line("jmp .L_epilogue");
                }
            }
            Terminator::Jump { target, args } => {
                self.emit_edge_copies(target, &args);
                if next_bb != Some(target) {
                    self.line(format!("jmp .L_bb_{}", target.0));
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let then_has = self.edge_has_copies(then_bb, &then_args);
                let else_has = self.edge_has_copies(else_bb, &else_args);

                // Emit condition test and obtain the jcc mnemonic that jumps when cond is FALSE
                // (or TRUE depending on layout).
                let (jcc_true, jcc_false) = self.emit_branch_cond(bb, cond);

                if !then_has && !else_has {
                    if next_bb == Some(then_bb) {
                        self.line(format!("{jcc_false} .L_bb_{}", else_bb.0));
                    } else if next_bb == Some(else_bb) {
                        self.line(format!("{jcc_true} .L_bb_{}", then_bb.0));
                    } else {
                        self.line(format!("{jcc_true} .L_bb_{}", then_bb.0));
                        self.line(format!("jmp .L_bb_{}", else_bb.0));
                    }
                } else if !else_has {
                    // Fall through to then-copies when cond is true; jump to else_bb when false
                    self.line(format!("{jcc_false} .L_bb_{}", else_bb.0));
                    self.emit_edge_copies(then_bb, &then_args);
                    if next_bb != Some(then_bb) {
                        self.line(format!("jmp .L_bb_{}", then_bb.0));
                    }
                } else if !then_has {
                    self.line(format!("{jcc_true} .L_bb_{}", then_bb.0));
                    self.emit_edge_copies(else_bb, &else_args);
                    if next_bb != Some(else_bb) {
                        self.line(format!("jmp .L_bb_{}", else_bb.0));
                    }
                } else {
                    let lbl_else = self.new_label("br_else");
                    self.line(format!("{jcc_false} {lbl_else}"));
                    self.emit_edge_copies(then_bb, &then_args);
                    self.line(format!("jmp .L_bb_{}", then_bb.0));
                    self.raw(format!("{lbl_else}:"));
                    self.emit_edge_copies(else_bb, &else_args);
                    if next_bb != Some(else_bb) {
                        self.line(format!("jmp .L_bb_{}", else_bb.0));
                    }
                }
            }
        }
        Ok(())
    }

    /// Emit comparison/test for a branch condition and return `(jcc_if_true, jcc_if_false)`.
    fn emit_branch_cond(&mut self, bb: BlockId, cond: ValueId) -> (&'static str, &'static str) {
        if let Some(&ciid) = self.folds.folded_branch_cmp.get(&bb) {
            match self.m.insts[ciid.0 as usize].op {
                IrOp::IsNull(p) => {
                    let pr = self.get_scalar_reg(p, 0, true);
                    self.line(format!("test {pr}, {pr}"));
                    return ("jz", "jnz");
                }
                IrOp::Binary { op, lhs, rhs } => {
                    let lty = self.m.val_ty(lhs);
                    let wide = self.is_64bit_scalar(lty);
                    let signed = matches!(lty, IrType::Scalar(st) if st.is_signed());
                    let lr = self.get_scalar_reg(lhs, 0, wide);
                    if let Some(rc) = self.const_int(rhs) {
                        if let Ok(imm) = i32::try_from(rc) {
                            if imm == 0 && matches!(op, BinOp::Eq | BinOp::Ne) {
                                self.line(format!("test {lr}, {lr}"));
                            } else {
                                self.line(format!("cmp {lr}, {imm}"));
                            }
                        } else {
                            let rr = self.load_scalar_into(rhs, 1, wide);
                            self.line(format!("cmp {lr}, {rr}"));
                        }
                    } else {
                        let rr = self.get_scalar_reg(rhs, 1, wide);
                        self.line(format!("cmp {lr}, {rr}"));
                    }
                    return match (op, signed) {
                        (BinOp::Eq, _) => ("je", "jne"),
                        (BinOp::Ne, _) => ("jne", "je"),
                        (BinOp::Lt, true) => ("jl", "jge"),
                        (BinOp::Le, true) => ("jle", "jg"),
                        (BinOp::Gt, true) => ("jg", "jle"),
                        (BinOp::Ge, true) => ("jge", "jl"),
                        (BinOp::Lt, false) => ("jb", "jae"),
                        (BinOp::Le, false) => ("jbe", "ja"),
                        (BinOp::Gt, false) => ("ja", "jbe"),
                        (BinOp::Ge, false) => ("jae", "jb"),
                        _ => unreachable!(),
                    };
                }
                _ => {}
            }
        }
        let cr = self.get_scalar_reg(cond, 0, false);
        self.line(format!("test {cr}, {cr}"));
        ("jnz", "jz")
    }

    fn emit_inst(&mut self, iid: InstId) -> Result<(), LangError> {
        let inst = self.m.insts[iid.0 as usize].clone();
        let res = inst.result;
        let sp = inst.span;

        match inst.op {
            IrOp::Undef | IrOp::ConstInt(_) | IrOp::ConstFloat(_) | IrOp::ConstBool(_) => {}
            IrOp::Copy(src) => {
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                if ty.is_vec() || (ty == IrType::Mask && !self.is_avx512()) {
                    let sv = self.get_vec_reg(src, 0);
                    self.store_vec_from(dst, sv);
                } else {
                    let wide = self.is_64bit_scalar(ty);
                    let d = self.dst_scalar_reg(dst, 0);
                    let _ = self.load_scalar_into(src, d, wide);
                    self.store_scalar_from(dst, d, wide);
                }
            }
            IrOp::Param(idx) => {
                let dst = res.unwrap();
                let p = &self.m.params[idx as usize];
                let off = p.offset;
                let wide = p.size == 8;
                let d = self.dst_scalar_reg(dst, 0);
                self.line(format!("mov rax, [rbp - {SLOT_KERNARG}]"));
                match p.size {
                    8 => self.line(format!("mov {}, [rax + 0x{off:x}]", gpr64(d))),
                    4 => self.line(format!("mov {}, [rax + 0x{off:x}]", gpr32(d))),
                    2 => {
                        let op = match p.ty {
                            crate::ast::Type::Scalar(ScalarType::I16) => "movsx",
                            _ => "movzx",
                        };
                        self.line(format!("{op} {}, word ptr [rax + 0x{off:x}]", gpr32(d)));
                    }
                    1 => {
                        let op = match p.ty {
                            crate::ast::Type::Scalar(ScalarType::I8) => "movsx",
                            _ => "movzx",
                        };
                        self.line(format!("{op} {}, byte ptr [rax + 0x{off:x}]", gpr32(d)));
                    }
                    _ => unreachable!(),
                }
                self.store_scalar_from(dst, d, wide);
            }
            IrOp::Gid(c) => {
                let dst = res.unwrap();
                let slot = match c {
                    0 => SLOT_GIDX,
                    1 => SLOT_GIDY,
                    _ => SLOT_GIDZ,
                };
                let d = self.dst_scalar_reg(dst, 0);
                self.line(format!("mov {}, [rbp - {slot}]", gpr32(d)));
                self.store_scalar_from(dst, d, false);
            }
            IrOp::Gdim(c) => {
                let dst = res.unwrap();
                let slot = if c == 0 { SLOT_GDIMX } else { SLOT_GDIMY };
                let d = self.dst_scalar_reg(dst, 0);
                self.line(format!("mov {}, [rbp - {slot}]", gpr32(d)));
                self.store_scalar_from(dst, d, false);
            }
            IrOp::LaneId => {
                self.uses_lane_id = true;
                let dst = res.unwrap();
                let dv = self.dst_vec_reg(dst, 0);
                let rd = self.vreg(dv);
                let mov = self.vmov_int();
                self.line(format!("{mov} {rd}, [rbp - {SLOT_LANE_VEC}]"));
                self.store_vec_from(dst, dv);
            }
            IrOp::WaveId => {
                let dst = res.unwrap();
                let d = self.dst_scalar_reg(dst, 0);
                self.line(format!("xor {}, {}", gpr32(d), gpr32(d)));
                self.store_scalar_from(dst, d, false);
            }
            IrOp::Barrier => {}
            IrOp::Unary { op, src } => {
                self.emit_unary(res.unwrap(), op, src)?;
            }
            IrOp::Binary { op, lhs, rhs } => {
                self.emit_binary(iid, res.unwrap(), op, lhs, rhs, sp)?;
            }
            IrOp::Cast { src, to } => {
                self.emit_cast(res.unwrap(), src, to, sp)?;
            }
            IrOp::PtrAdd {
                base,
                idx,
                elem_bytes,
            } => {
                let dst = res.unwrap();
                let d = self.dst_scalar_reg(dst, 0);
                let d64 = gpr64(d);
                if let Some(c) = self.const_int(idx) {
                    let disp = c * (elem_bytes as i64);
                    let _ = self.load_scalar_into(base, d, true);
                    if disp != 0 {
                        if let Ok(imm) = i32::try_from(disp) {
                            self.line(format!("add {d64}, {imm}"));
                        } else {
                            self.line(format!("movabs rcx, 0x{:016x}", disp as u64));
                            self.line(format!("add {d64}, rcx"));
                        }
                    }
                    self.store_scalar_from(dst, d, true);
                } else {
                    let b64 = self.get_scalar_reg(base, 0, true);
                    let is_signed = matches!(self.m.val_ty(idx), IrType::Scalar(st) if st.is_signed());
                    let is_64 = self.is_64bit_scalar(self.m.val_ty(idx));
                    if is_64 {
                        let _ = self.load_scalar_into(idx, 1, true);
                    } else if is_signed {
                        let r32 = self.get_scalar_reg(idx, 1, false);
                        self.line(format!("movsxd rcx, {r32}"));
                    } else {
                        let _ = self.load_scalar_into(idx, 1, false); // zero-extends into rcx
                    }
                    match elem_bytes {
                        1 => self.line(format!("lea {d64}, [{b64} + rcx]")),
                        2 => self.line(format!("lea {d64}, [{b64} + rcx*2]")),
                        4 => self.line(format!("lea {d64}, [{b64} + rcx*4]")),
                        8 => self.line(format!("lea {d64}, [{b64} + rcx*8]")),
                        _ => unreachable!(),
                    }
                    self.store_scalar_from(dst, d, true);
                }
            }
            IrOp::ByteOffset { base, off } => {
                let dst = res.unwrap();
                let d = self.dst_scalar_reg(dst, 0);
                let d64 = gpr64(d);
                if let Some(c) = self.const_int(off) {
                    let _ = self.load_scalar_into(base, d, true);
                    if c != 0 {
                        if let Ok(imm) = i32::try_from(c) {
                            self.line(format!("add {d64}, {imm}"));
                        } else {
                            self.line(format!("movabs rcx, 0x{:016x}", c as u64));
                            self.line(format!("add {d64}, rcx"));
                        }
                    }
                    self.store_scalar_from(dst, d, true);
                } else {
                    let b64 = self.get_scalar_reg(base, 0, true);
                    let is_signed = matches!(self.m.val_ty(off), IrType::Scalar(st) if st.is_signed());
                    let is_64 = self.is_64bit_scalar(self.m.val_ty(off));
                    if is_64 {
                        let o64 = self.get_scalar_reg(off, 1, true);
                        self.line(format!("lea {d64}, [{b64} + {o64}]"));
                    } else if is_signed {
                        let r32 = self.get_scalar_reg(off, 1, false);
                        self.line(format!("movsxd rcx, {r32}"));
                        self.line(format!("lea {d64}, [{b64} + rcx]"));
                    } else {
                        let _ = self.load_scalar_into(off, 1, false); // zero-extends to rcx
                        self.line(format!("lea {d64}, [{b64} + rcx]"));
                    }
                    self.store_scalar_from(dst, d, true);
                }
            }
            IrOp::Splat(src) => {
                let dst = res.unwrap();
                let dv = self.dst_vec_reg(dst, 0);
                self.emit_splat_into(dv, src, false);
                self.store_vec_from(dst, dv);
            }
            IrOp::Select { cond, t, f } => {
                let dst = res.unwrap();
                let dv = self.dst_vec_reg(dst, 3);
                let rd = self.vreg(dv);
                if self.is_avx512() {
                    let ft = self.folds.folded_select_t.get(&iid).copied();
                    let ff = self.folds.folded_select_f.get(&iid).copied();
                    // If `t` is not folded and happens to alias `dv`, save `t` to zmm0 before
                    // overwriting `dv` with `f`.
                    let mut saved_t_in_0 = false;
                    let tv_unfolded = if ft.is_none() {
                        let tv = self.get_vec_reg(t, 1);
                        if tv == dv {
                            let r0 = self.vreg(0);
                            let rt = self.vreg(tv);
                            self.line(format!("vmovups {r0}, {rt}"));
                            saved_t_in_0 = true;
                        }
                        Some(tv)
                    } else {
                        None
                    };
                    // 1) Materialize `f` into `dv`
                    match ff {
                        Some(FoldedSelectOp::VLoad32(ptr_f)) => {
                            let mem = self.format_mem_addr(ptr_f, 0);
                            self.line(format!("vmovups {rd}, {mem}"));
                        }
                        Some(FoldedSelectOp::Splat(sf)) => {
                            self.emit_splat_into(dv, sf, false);
                        }
                        None => {
                            let fv = self.get_vec_reg(f, 2);
                            if dv != fv {
                                let rf = self.vreg(fv);
                                self.line(format!("vmovups {rd}, {rf}"));
                            }
                        }
                    }
                    // 2) Load mask `cond` into k1 and merge `t` into `dv{k1}`
                    let mr = self.get_scalar_reg(cond, 0, false);
                    self.line(format!("kmovw k1, {mr}"));
                    match ft {
                        Some(FoldedSelectOp::VLoad32(ptr_t)) => {
                            let mem = self.format_mem_addr(ptr_t, 0);
                            self.line(format!("vmovups {rd}{{k1}}, {mem}"));
                        }
                        Some(FoldedSelectOp::Splat(st)) => {
                            self.emit_splat_into(dv, st, true);
                        }
                        None => {
                            let rt = if saved_t_in_0 {
                                self.vreg(0)
                            } else {
                                self.vreg(tv_unfolded.unwrap())
                            };
                            self.line(format!("vmovups {rd}{{k1}}, {rt}"));
                        }
                    }
                } else {
                    let tv = self.get_vec_reg(t, 1);
                    let fv = self.get_vec_reg(f, 2);
                    let (rt, rf) = (self.vreg(tv), self.vreg(fv));
                    let mv = self.get_vec_reg(cond, 0);
                    let rm = self.vreg(mv);
                    self.line(format!("vblendvps {rd}, {rf}, {rt}, {rm}"));
                }
                self.store_vec_from(dst, dv);
            }
            IrOp::Fma { a, b, c } => {
                let dst = res.unwrap();
                if self.m.val_ty(dst) == IrType::Scalar(ScalarType::F32) {
                    self.load_f32_xmm(a, 0);
                    self.load_f32_xmm(b, 1);
                    self.load_f32_xmm(c, 2);
                    self.line("vfmadd231ss xmm2, xmm0, xmm1");
                    self.store_f32_xmm(dst, 2);
                } else {
                    let dv = self.dst_vec_reg(dst, 3);
                    if let Some(&fl) = self.folds.folded_fma_load.get(&iid) {
                        let other = if fl.op_idx == 1 { a } else { b };
                        let ov = self.get_vec_reg(other, 1);
                        let cv = self.get_vec_reg(c, 2);
                        let mem = self.format_mem_addr(fl.ptr, 0);
                        let rd = self.vreg(dv);
                        if dv == cv {
                            let ro = self.vreg(ov);
                            self.line(format!("vfmadd231ps {rd}, {ro}, {mem}"));
                        } else if dv == ov {
                            let r0 = self.vreg(0);
                            let rc = self.vreg(cv);
                            self.line(format!("vmovups {r0}, {rd}"));
                            self.line(format!("vmovups {rd}, {rc}"));
                            self.line(format!("vfmadd231ps {rd}, {r0}, {mem}"));
                        } else {
                            let ro = self.vreg(ov);
                            let rc = self.vreg(cv);
                            self.line(format!("vmovups {rd}, {rc}"));
                            self.line(format!("vfmadd231ps {rd}, {ro}, {mem}"));
                        }
                    } else {
                        let av = self.get_vec_reg(a, 0);
                        let bv = self.get_vec_reg(b, 1);
                        let cv = self.get_vec_reg(c, 2);
                        let (rd, ra, rb, rc) =
                            (self.vreg(dv), self.vreg(av), self.vreg(bv), self.vreg(cv));
                        if dv == cv {
                            self.line(format!("vfmadd231ps {rd}, {ra}, {rb}"));
                        } else if dv == av {
                            self.line(format!("vfmadd132ps {rd}, {rc}, {rb}"));
                        } else if dv == bv {
                            self.line(format!("vfmadd213ps {rd}, {ra}, {rc}"));
                        } else {
                            self.line(format!("vmovups {rd}, {rc}"));
                            self.line(format!("vfmadd231ps {rd}, {ra}, {rb}"));
                        }
                    }
                    self.store_vec_from(dst, dv);
                }
            }
            IrOp::Lut16B8 { lut, idx } => {
                let dst = res.unwrap();
                let lv = self.get_vec_reg(lut, 0);
                let iv = self.get_vec_reg(idx, 1);
                let dv = self.dst_vec_reg(dst, 2);
                let (rl, ri, rd) = (self.vreg(lv), self.vreg(iv), self.vreg(dv));
                self.line(format!("vpshufb {rd}, {rl}, {ri}"));
                self.store_vec_from(dst, dv);
            }
            IrOp::VPerm { src, idx } => {
                let dst = res.unwrap();
                let sv = self.get_vec_reg(src, 0);
                let iv = self.get_vec_reg(idx, 1);
                let dv = self.dst_vec_reg(dst, 2);
                let (rs, ri, rd) = (self.vreg(sv), self.vreg(iv), self.vreg(dv));
                if self.is_avx512() || self.is_avx2() {
                    self.line(format!("vpermd {rd}, {ri}, {rs}"));
                } else {
                    let w = self.width();
                    let mask = w - 1;
                    self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rs}"));
                    self.line(format!("vmovdqu [rbp - {SLOT_GATHER_OFF}], {ri}"));
                    let lbl = self.new_label("vperm");
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl}:"));
                    self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                    self.line(format!("and edx, {mask}"));
                    self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rdx*4]"));
                    self.line(format!("mov [rbp - {SLOT_GATHER_OFF_HI} + rcx*4], eax"));
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl}"));
                    self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_OFF_HI}]"));
                }
                self.store_vec_from(dst, dv);
            }
            IrOp::PackF16x2 { lo, hi } => {
                let dst = res.unwrap();
                let lov = self.get_vec_reg(lo, 2);
                let hiv = self.get_vec_reg(hi, 3);
                let dv = self.dst_vec_reg(dst, 2);
                self.emit_narrow_half_x86(0, lov, ScalarType::F16);
                let (r0, h0) = (self.vreg(0), self.half_vreg(0));
                self.line(format!("vpmovzxwd {r0}, {h0}"));
                self.emit_narrow_half_x86(1, hiv, ScalarType::F16);
                let (r1, h1) = (self.vreg(1), self.half_vreg(1));
                self.line(format!("vpmovzxwd {r1}, {h1}"));
                self.line(format!("vpslld {r1}, {r1}, 16"));
                let rd = self.vreg(dv);
                let or_op = if self.is_avx512() { "vpord" } else { "vpor" };
                self.line(format!("{or_op} {rd}, {r0}, {r1}"));
                self.store_vec_from(dst, dv);
            }
            IrOp::SplatF16x2(x) => {
                let dst = res.unwrap();
                let xv = self.get_vec_reg(x, 2);
                let dv = self.dst_vec_reg(dst, 2);
                self.emit_narrow_half_x86(0, xv, ScalarType::F16);
                let (r0, h0, r1, rd) = (self.vreg(0), self.half_vreg(0), self.vreg(1), self.vreg(dv));
                self.line(format!("vpmovzxwd {r0}, {h0}"));
                self.line(format!("vpslld {r1}, {r0}, 16"));
                let or_op = if self.is_avx512() { "vpord" } else { "vpor" };
                self.line(format!("{or_op} {rd}, {r0}, {r1}"));
                self.store_vec_from(dst, dv);
            }
            IrOp::UnpackF16x2Lo(x) | IrOp::UnpackF16x2Hi(x) => {
                let is_hi = matches!(inst.op, IrOp::UnpackF16x2Hi(_));
                let dst = res.unwrap();
                let xv = self.get_vec_reg(x, 0);
                let dv = self.dst_vec_reg(dst, 1);
                let (rx, rd) = (self.vreg(xv), self.vreg(dv));
                let w = self.width();
                let off_b = if is_hi { 2 } else { 0 };
                let lbl = self.new_label("unpack_f16x2");
                self.line(format!("vmovdqu [rbp - {SLOT_GATHER_VAL}], {rx}"));
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!(
                    "movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*4 + {off_b}]"
                ));
                self.line("vmovd xmm0, eax");
                self.line("vcvtph2ps xmm0, xmm0");
                self.line(format!("vmovss [rbp - {SLOT_GATHER_OFF_HI} + rcx*4], xmm0"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_OFF_HI}]"));
                self.store_vec_from(dst, dv);
            }
            IrOp::HFma2 { a, b, c, swizzle } => {
                let dst = res.unwrap();
                let av = self.get_vec_reg(a, 0);
                let bv = self.get_vec_reg(b, 1);
                let cv = self.get_vec_reg(c, 2);
                let dv = self.dst_vec_reg(dst, 3);
                let (ra, rb, rc, rd) = (self.vreg(av), self.vreg(bv), self.vreg(cv), self.vreg(dv));
                let w = self.width();
                let a_lo_off = if swizzle == 2 { 2 } else { 0 };
                let a_hi_off = if swizzle == 1 { 0 } else { 2 };
                let lbl = self.new_label("hfma2");
                self.line(format!("vmovdqu [rbp - {SLOT_GATHER_VAL}], {ra}"));
                self.line(format!("vmovdqu [rbp - {SLOT_GATHER_OFF}], {rb}"));
                self.line(format!("vmovdqu [rbp - {SLOT_GATHER_OFF_HI}], {rc}"));
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                // lo half
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*4 + {a_lo_off}]"));
                self.line("vmovd xmm0, eax");
                self.line("vcvtph2ps xmm0, xmm0");
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line("vmovd xmm1, eax");
                self.line("vcvtph2ps xmm1, xmm1");
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_OFF_HI} + rcx*4]"));
                self.line("vmovd xmm2, eax");
                self.line("vcvtph2ps xmm2, xmm2");
                self.line("vfmadd231ss xmm2, xmm0, xmm1");
                self.line("vcvtps2ph xmm2, xmm2, 4");
                self.line("vmovd edx, xmm2");
                self.line("and edx, 0xffff");
                // hi half
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*4 + {a_hi_off}]"));
                self.line("vmovd xmm0, eax");
                self.line("vcvtph2ps xmm0, xmm0");
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_OFF} + rcx*4 + 2]"));
                self.line("vmovd xmm1, eax");
                self.line("vcvtph2ps xmm1, xmm1");
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_OFF_HI} + rcx*4 + 2]"));
                self.line("vmovd xmm2, eax");
                self.line("vcvtph2ps xmm2, xmm2");
                self.line("vfmadd231ss xmm2, xmm0, xmm1");
                self.line("vcvtps2ph xmm2, xmm2, 4");
                self.line("vmovd eax, xmm2");
                self.line("shl eax, 16");
                self.line("or eax, edx");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                self.line(format!("vmovdqu {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                self.store_vec_from(dst, dv);
            }
            IrOp::HMul2 { a, b } | IrOp::HAdd2 { a, b } => {
                let is_mul = matches!(inst.op, IrOp::HMul2 { .. });
                let dst = res.unwrap();
                let av = self.get_vec_reg(a, 0);
                let bv = self.get_vec_reg(b, 1);
                let dv = self.dst_vec_reg(dst, 2);
                let (ra, rb, rd) = (self.vreg(av), self.vreg(bv), self.vreg(dv));
                let w = self.width();
                let sop = if is_mul { "vmulss" } else { "vaddss" };
                let lbl = self.new_label("hbin2");
                self.line(format!("vmovdqu [rbp - {SLOT_GATHER_VAL}], {ra}"));
                self.line(format!("vmovdqu [rbp - {SLOT_GATHER_OFF}], {rb}"));
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                self.line("vmovd xmm0, eax");
                self.line("vcvtph2ps xmm0, xmm0");
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line("vmovd xmm1, eax");
                self.line("vcvtph2ps xmm1, xmm1");
                self.line(format!("{sop} xmm0, xmm0, xmm1"));
                self.line("vcvtps2ph xmm0, xmm0, 4");
                self.line("vmovd edx, xmm0");
                self.line("and edx, 0xffff");
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*4 + 2]"));
                self.line("vmovd xmm0, eax");
                self.line("vcvtph2ps xmm0, xmm0");
                self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_OFF} + rcx*4 + 2]"));
                self.line("vmovd xmm1, eax");
                self.line("vcvtph2ps xmm1, xmm1");
                self.line(format!("{sop} xmm0, xmm0, xmm1"));
                self.line("vcvtps2ph xmm0, xmm0, 4");
                self.line("vmovd eax, xmm0");
                self.line("shl eax, 16");
                self.line("or eax, edx");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                self.line(format!("vmovdqu {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                self.store_vec_from(dst, dv);
            }
            IrOp::Dot4U8I8 { a, b, acc } => {
                let dst = res.unwrap();
                let dv = self.dst_vec_reg(dst, 3);
                if self.is_avx512() {
                    let rd = self.vreg(dv);
                    let acc_zero = self.is_const_zero_vec(acc);
                    if let Some(&fl) = self.folds.folded_fma_load.get(&iid) {
                        let av = self.get_vec_reg(a, 1);
                        let mem = self.format_mem_addr(fl.ptr, 0);
                        if acc_zero {
                            if dv == av {
                                let r0 = self.vreg(0);
                                self.line(format!("vmovdqu32 {r0}, {rd}"));
                                self.line(format!("vpxord {rd}, {rd}, {rd}"));
                                self.line(format!("vpdpbusd {rd}, {r0}, {mem}"));
                            } else {
                                let ra = self.vreg(av);
                                self.line(format!("vpxord {rd}, {rd}, {rd}"));
                                self.line(format!("vpdpbusd {rd}, {ra}, {mem}"));
                            }
                        } else {
                            let cv = self.get_vec_reg(acc, 2);
                            if dv == cv {
                                let ra = self.vreg(av);
                                self.line(format!("vpdpbusd {rd}, {ra}, {mem}"));
                            } else if dv == av {
                                let r0 = self.vreg(0);
                                let rc = self.vreg(cv);
                                self.line(format!("vmovdqu32 {r0}, {rd}"));
                                self.line(format!("vmovdqu32 {rd}, {rc}"));
                                self.line(format!("vpdpbusd {rd}, {r0}, {mem}"));
                            } else {
                                let ra = self.vreg(av);
                                let rc = self.vreg(cv);
                                self.line(format!("vmovdqu32 {rd}, {rc}"));
                                self.line(format!("vpdpbusd {rd}, {ra}, {mem}"));
                            }
                        }
                    } else {
                        let av = self.get_vec_reg(a, 0);
                        let bv = self.get_vec_reg(b, 1);
                        let (ra, rb) = (self.vreg(av), self.vreg(bv));
                        if acc_zero {
                            if dv != av && dv != bv {
                                self.line(format!("vpxord {rd}, {rd}, {rd}"));
                                self.line(format!("vpdpbusd {rd}, {ra}, {rb}"));
                            } else {
                                let r3 = self.vreg(3);
                                self.line(format!("vpxord {r3}, {r3}, {r3}"));
                                self.line(format!("vpdpbusd {r3}, {ra}, {rb}"));
                                self.line(format!("vmovdqu32 {rd}, {r3}"));
                            }
                        } else {
                            let cv = self.get_vec_reg(acc, 2);
                            let rc = self.vreg(cv);
                            if dv == cv {
                                self.line(format!("vpdpbusd {rd}, {ra}, {rb}"));
                            } else if dv != av && dv != bv {
                                self.line(format!("vmovdqu32 {rd}, {rc}"));
                                self.line(format!("vpdpbusd {rd}, {ra}, {rb}"));
                            } else {
                                let r3 = self.vreg(3);
                                self.line(format!("vmovdqu32 {r3}, {rc}"));
                                self.line(format!("vpdpbusd {r3}, {ra}, {rb}"));
                                self.line(format!("vmovdqu32 {rd}, {r3}"));
                            }
                        }
                    }
                } else {
                    self.emit_dot4_avx2(dv, a, b, acc, false);
                }
                self.store_vec_from(dst, dv);
            }
            IrOp::Dot4I8I8 { a, b, acc } => {
                let dst = res.unwrap();
                let dv = self.dst_vec_reg(dst, 3);
                if self.is_avx512() {
                    let av = self.get_vec_reg(a, 0);
                    let bv = self.get_vec_reg(b, 1);
                    let cv = self.get_vec_reg(acc, 2);
                    let (rd, ra, rb, rc) =
                        (self.vreg(dv), self.vreg(av), self.vreg(bv), self.vreg(cv));
                    let (r0, r2, r3) = (self.vreg(0), self.vreg(2), self.vreg(3));
                    self.line("mov eax, 0x80808080");
                    self.line("vmovd xmm3, eax");
                    self.line(format!("vpbroadcastd {r3}, xmm3"));
                    self.line(format!("vpxord {r0}, {ra}, {r3}"));
                    if cv != 2 {
                        self.line(format!("vmovdqu32 {r2}, {rc}"));
                    }
                    self.line(format!("vpdpbusd {r2}, {r0}, {rb}"));
                    self.line(format!("vpxord {r0}, {r0}, {r0}"));
                    self.line(format!("vpdpbusd {r0}, {r3}, {rb}"));
                    self.line(format!("vpsubd {rd}, {r2}, {r0}"));
                } else {
                    self.emit_dot4_avx2(dv, a, b, acc, true);
                }
                self.store_vec_from(dst, dv);
            }
            IrOp::Min { a, b } | IrOp::Max { a, b } => {
                let is_min = matches!(inst.op, IrOp::Min { .. });
                let dst = res.unwrap();
                match self.m.val_ty(dst) {
                    IrType::Scalar(ScalarType::F32) => {
                        self.load_f32_xmm(a, 0);
                        self.load_f32_xmm(b, 1);
                        let op = if is_min { "vminss" } else { "vmaxss" };
                        self.line(format!("{op} xmm0, xmm0, xmm1"));
                        self.store_f32_xmm(dst, 0);
                    }
                    IrType::Scalar(st) => {
                        let wide = st.is_64bit();
                        let d = self.dst_scalar_reg(dst, 0);
                        let ar = self.get_scalar_reg(a, 0, wide);
                        let br = self.get_scalar_reg(b, 1, wide);
                        let dr = if wide { gpr64(d) } else { gpr32(d) };
                        let cmov = match (is_min, st.is_signed()) {
                            (true, true) => "cmovg",
                            (true, false) => "cmova",
                            (false, true) => "cmovl",
                            (false, false) => "cmovb",
                        };
                        if dr == br && dr != ar {
                            self.line(format!("mov {}, {br}", if wide { "rdx" } else { "edx" }));
                            let tmp_b = if wide { "rdx" } else { "edx" };
                            self.line(format!("mov {dr}, {ar}"));
                            self.line(format!("cmp {dr}, {tmp_b}"));
                            self.line(format!("{cmov} {dr}, {tmp_b}"));
                        } else {
                            if dr != ar {
                                self.line(format!("mov {dr}, {ar}"));
                            }
                            self.line(format!("cmp {dr}, {br}"));
                            self.line(format!("{cmov} {dr}, {br}"));
                        }
                        self.store_scalar_from(dst, d, wide);
                    }
                    IrType::Vec(st) => {
                        let dv = self.dst_vec_reg(dst, 2);
                        let av = self.get_vec_reg(a, 0);
                        let bv = self.get_vec_reg(b, 1);
                        let (rd, ra, rb) = (self.vreg(dv), self.vreg(av), self.vreg(bv));
                        let op = match (st, is_min) {
                            (ScalarType::F32, true) => "vminps",
                            (ScalarType::F32, false) => "vmaxps",
                            (ScalarType::I32, true) => "vpminsd",
                            (ScalarType::I32, false) => "vpmaxsd",
                            (_, true) => "vpminud",
                            (_, false) => "vpmaxud",
                        };
                        self.line(format!("{op} {rd}, {ra}, {rb}"));
                        self.store_vec_from(dst, dv);
                    }
                    _ => unreachable!(),
                }
            }
            IrOp::MulWide { a, b } => {
                let dst = res.unwrap();
                let d = self.dst_scalar_reg(dst, 0);
                let _ = self.load_scalar_into(a, 0, false); // zero-extends to rax
                let _ = self.load_scalar_into(b, 1, false); // zero-extends to rcx
                self.line("imul rax, rcx");
                self.line(format!("mov {}, rax", gpr64(d)));
                self.store_scalar_from(dst, d, true);
            }
            IrOp::MulHi { a, b } => {
                let dst = res.unwrap();
                match self.m.val_ty(dst) {
                    IrType::Scalar(ScalarType::U32) => {
                        let d = self.dst_scalar_reg(dst, 0);
                        let _ = self.load_scalar_into(a, 0, false);
                        let _ = self.load_scalar_into(b, 1, false);
                        self.line("imul rax, rcx");
                        self.line("shr rax, 32");
                        self.line(format!("mov {}, eax", gpr32(d)));
                        self.store_scalar_from(dst, d, false);
                    }
                    IrType::Vec(ScalarType::U32) => {
                        let dv = self.dst_vec_reg(dst, 3);
                        let av = self.get_vec_reg(a, 0);
                        let bv = self.get_vec_reg(b, 1);
                        let (ra, rb, rd) = (self.vreg(av), self.vreg(bv), self.vreg(dv));
                        let mov_int = self.vmov_int();
                        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ra}"));
                        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF_HI}], {rb}"));
                        let lbl = self.new_label("mulhi");
                        let w = self.width();
                        self.line("xor ecx, ecx");
                        self.raw(format!("{lbl}:"));
                        self.line(format!("mov eax, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                        self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF_HI} + rcx*4]"));
                        self.line("imul rax, rdx");
                        self.line("shr rax, 32");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                        self.line("inc ecx");
                        self.line(format!("cmp ecx, {w}"));
                        self.line(format!("jl {lbl}"));
                        self.line(format!("{mov_int} {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                        self.store_vec_from(dst, dv);
                    }
                    _ => unreachable!(),
                }
            }
            IrOp::IsNull(p) => {
                let dst = res.unwrap();
                let d = self.dst_scalar_reg(dst, 0);
                let pr = self.get_scalar_reg(p, 0, true);
                self.line(format!("test {pr}, {pr}"));
                self.line("sete al");
                self.line(format!("movzx {}, al", gpr32(d)));
                self.store_scalar_from(dst, d, false);
            }
            IrOp::BitcastU32(src) | IrOp::BitcastF32(src) => {
                let dst = res.unwrap();
                if self.m.val_ty(dst).is_vec() {
                    let sv = self.get_vec_reg(src, 0);
                    self.store_vec_from(dst, sv);
                } else {
                    let d = self.dst_scalar_reg(dst, 0);
                    let _ = self.load_scalar_into(src, d, false);
                    self.store_scalar_from(dst, d, false);
                }
            }
            IrOp::UnaryMath { op, src } => {
                let dst = res.unwrap();
                match self.m.val_ty(dst) {
                    IrType::Scalar(ScalarType::F32) => match op {
                        MathOp::Sqrt => {
                            self.load_f32_xmm(src, 0);
                            self.line("vsqrtss xmm0, xmm0, xmm0");
                            self.store_f32_xmm(dst, 0);
                        }
                        MathOp::Rsqrt => {
                            self.load_f32_xmm(src, 1);
                            self.line("vsqrtss xmm1, xmm1, xmm1");
                            self.line("mov eax, 0x3f800000");
                            self.line("vmovd xmm0, eax");
                            self.line("vdivss xmm0, xmm0, xmm1");
                            self.store_f32_xmm(dst, 0);
                        }
                        MathOp::Rcp => {
                            self.load_f32_xmm(src, 1);
                            self.line("mov eax, 0x3f800000");
                            self.line("vmovd xmm0, eax");
                            self.line("vdivss xmm0, xmm0, xmm1");
                            self.store_f32_xmm(dst, 0);
                        }
                        MathOp::Abs => {
                            let d = self.dst_scalar_reg(dst, 0);
                            let _ = self.load_scalar_into(src, d, false);
                            self.line(format!("and {}, 0x7fffffff", gpr32(d)));
                            self.store_scalar_from(dst, d, false);
                        }
                        _ => {
                            // Evaluate via vector helper in scratch `v3` -> spill to `v0`?
                            // `emit_unary_f32_vec` needs `dst_v` not in `0..=3`, so we can
                            // broadcast into `xmm3` and use an unused temp or save/restore `v4`?
                            // Even simpler: use `SLOT_VEC4_0` to preserve `v4` if `v4` is allocated,
                            // OR check if `v4` is live! Wait: saving `vreg(4)` to `SLOT_GATHER_OFF`
                            // around scalar transcendental is 2 instructions and 100% safe!
                            self.load_f32_xmm(src, 3);
                            let r3 = self.vreg(3);
                            let r4 = self.vreg(4);
                            self.line(format!("vmovups [rbp - {SLOT_GATHER_OFF}], {r4}"));
                            self.line(format!("vbroadcastss {r3}, xmm3"));
                            self.emit_unary_f32_vec(op, 4, 3);
                            self.store_f32_xmm(dst, 4);
                            self.line(format!("vmovups {r4}, [rbp - {SLOT_GATHER_OFF}]"));
                        }
                    },
                    IrType::Vec(ScalarType::F32) => {
                        let sv = self.get_vec_reg(src, 3);
                        let (dv, saved_r4) = match self.loc(dst) {
                            PhysLoc::Reg(RegClass::Vec, r) => (r, false),
                            _ => {
                                let r4 = self.vreg(4);
                                self.line(format!("vmovups [rbp - {SLOT_GATHER_OFF}], {r4}"));
                                (4, true)
                            }
                        };
                        self.emit_unary_f32_vec(op, dv, sv);
                        self.store_vec_from(dst, dv);
                        if saved_r4 {
                            let r4 = self.vreg(4);
                            self.line(format!("vmovups {r4}, [rbp - {SLOT_GATHER_OFF}]"));
                        }
                    }
                    _ => unreachable!(),
                }
            }
            IrOp::Reduce { op, src } => {
                self.emit_reduce(res.unwrap(), op, src);
            }
            IrOp::WaveShuffleXor { src, mask } => {
                let dst = res.unwrap();
                let sv = self.get_vec_reg(src, 1);
                let dv = self.dst_vec_reg(dst, 0);
                let m = mask & (self.width() - 1);
                let (rs, rd) = (self.vreg(sv), self.vreg(dv));
                let hi = m & 12;
                let lo = m & 3;
                let lo_imm = match lo {
                    1 => Some(0xb1u8),
                    2 => Some(0x4eu8),
                    3 => Some(0x1bu8),
                    _ => None,
                };
                if m == 0 {
                    if dv != sv {
                        self.line(format!("vmovups {rd}, {rs}"));
                    }
                } else if hi == 0 {
                    let imm = lo_imm.unwrap();
                    self.line(format!("vshufps {rd}, {rs}, {rs}, 0x{imm:02x}"));
                } else if self.is_avx512() {
                    let hi_imm: u8 = match hi {
                        4 => 0xb1,
                        8 => 0x4e,
                        12 => 0x1b,
                        _ => unreachable!(),
                    };
                    self.line(format!("vshuff32x4 {rd}, {rs}, {rs}, 0x{hi_imm:02x}"));
                    if let Some(imm) = lo_imm {
                        self.line(format!("vshufps {rd}, {rd}, {rd}, 0x{imm:02x}"));
                    }
                } else if self.is_avx2() && hi == 4 {
                    self.line(format!("vperm2f128 {rd}, {rs}, {rs}, 0x01"));
                    if let Some(imm) = lo_imm {
                        self.line(format!("vshufps {rd}, {rd}, {rd}, 0x{imm:02x}"));
                    }
                } else {
                    unreachable!("mask {m} exceeds lane width {}", self.width());
                }
                self.store_vec_from(dst, dv);
            }
            IrOp::MaskAny(mask) => {
                let dst = res.unwrap();
                let d = self.dst_scalar_reg(dst, 0);
                let mr = self.load_mask_bitmask(mask, 0);
                self.line(format!("test {mr}, {mr}"));
                self.line("setne al");
                self.line(format!("movzx {}, al", gpr32(d)));
                self.store_scalar_from(dst, d, false);
            }
            IrOp::MaskCount(mask) => {
                let dst = res.unwrap();
                let d = self.dst_scalar_reg(dst, 0);
                let mr = self.load_mask_bitmask(mask, 0);
                self.line(format!("popcnt {}, {mr}", gpr32(d)));
                self.store_scalar_from(dst, d, false);
            }
            IrOp::MaskPrefixCount(mask) => {
                let dst = res.unwrap();
                let dv = self.dst_vec_reg(dst, 0);
                let rd = self.vreg(dv);
                let _ = self.load_mask_bitmask(mask, 0);
                self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
                let lbl = self.new_label("mpfx");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.line("xor eax, eax");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                self.line(format!("mov edx, [rbp - {SLOT_TMP0}]"));
                self.line("and edx, 1");
                self.line("add eax, edx");
                self.line(format!("mov edx, [rbp - {SLOT_TMP0}]"));
                self.line("shr edx, 1");
                self.line(format!("mov [rbp - {SLOT_TMP0}], edx"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                self.store_vec_from(dst, dv);
            }
            IrOp::Load { ptr, elem } => {
                let dst = res.unwrap();
                let mem = self.format_mem_addr(ptr, 0);
                let wide = elem.is_64bit();
                let d = self.dst_scalar_reg(dst, 0);
                match elem {
                    ScalarType::U8 | ScalarType::Bool => {
                        self.line(format!("movzx {}, byte ptr {mem}", gpr32(d)));
                    }
                    ScalarType::I8 => {
                        self.line(format!("movsx {}, byte ptr {mem}", gpr32(d)));
                    }
                    ScalarType::U16 => {
                        self.line(format!("movzx {}, word ptr {mem}", gpr32(d)));
                    }
                    ScalarType::I16 => {
                        self.line(format!("movsx {}, word ptr {mem}", gpr32(d)));
                    }
                    ScalarType::F16 => {
                        self.line(format!("movzx eax, word ptr {mem}"));
                        self.line("vmovd xmm0, eax");
                        self.line("vcvtph2ps xmm0, xmm0");
                        self.store_f32_xmm(dst, 0);
                        return Ok(());
                    }
                    ScalarType::BF16 => {
                        self.line(format!("movzx {}, word ptr {mem}", gpr32(d)));
                        self.line(format!("shl {}, 16", gpr32(d)));
                    }
                    ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => {
                        self.line(format!("mov {}, {mem}", gpr32(d)));
                    }
                    ScalarType::U64 | ScalarType::I64 => {
                        self.line(format!("mov {}, {mem}", gpr64(d)));
                    }
                }
                self.store_scalar_from(dst, d, wide);
            }
            IrOp::Store { ptr, val, elem } => {
                match elem {
                    ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => {
                        let _ = self.load_scalar_into(val, 1, false);
                        let mem = self.format_mem_addr(ptr, 0);
                        self.line(format!("mov {mem}, cl"));
                    }
                    ScalarType::U16 | ScalarType::I16 => {
                        let _ = self.load_scalar_into(val, 1, false);
                        let mem = self.format_mem_addr(ptr, 0);
                        self.line(format!("mov {mem}, cx"));
                    }
                    ScalarType::F16 => {
                        self.load_f32_xmm(val, 0);
                        self.line("vcvtps2ph xmm0, xmm0, 4");
                        self.line("vmovd ecx, xmm0");
                        let mem = self.format_mem_addr(ptr, 0);
                        self.line(format!("mov {mem}, cx"));
                    }
                    ScalarType::BF16 => {
                        let _ = self.load_scalar_into(val, 1, false);
                        self.line("mov edx, ecx");
                        self.line("shr edx, 16");
                        self.line("and edx, 1");
                        self.line("add ecx, 0x7fff");
                        self.line("add ecx, edx");
                        self.line("shr ecx, 16");
                        let mem = self.format_mem_addr(ptr, 0);
                        self.line(format!("mov {mem}, cx"));
                    }
                    ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => {
                        let vr = self.get_scalar_reg(val, 1, false);
                        let mem = self.format_mem_addr(ptr, 0);
                        self.line(format!("mov {mem}, {vr}"));
                    }
                    ScalarType::U64 | ScalarType::I64 => {
                        let vr = self.get_scalar_reg(val, 1, true);
                        let mem = self.format_mem_addr(ptr, 0);
                        self.line(format!("mov {mem}, {vr}"));
                    }
                }
            }
            IrOp::VLoad { ptr, elem } => {
                let dst = res.unwrap();
                let mem = self.format_mem_addr(ptr, 0);
                let dv = self.dst_vec_reg(dst, 1);
                let rd = self.vreg(dv);
                match elem.size_bytes() {
                    1 => {
                        let op = if elem == ScalarType::I8 {
                            "vpmovsxbd"
                        } else {
                            "vpmovzxbd"
                        };
                        self.line(format!("{op} {rd}, {mem}"));
                    }
                    2 => {
                        let rh = self.half_vreg(0);
                        let mov16 = if self.is_avx512() {
                            "vmovdqu16"
                        } else {
                            "vmovdqu"
                        };
                        self.line(format!("{mov16} {rh}, {mem}"));
                        self.emit_widen_half_x86(dv, 0, elem);
                    }
                    4 => {
                        self.line(format!("vmovups {rd}, {mem}"));
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("x86-64 vload supports 8/16/32-bit types, got '{elem}'"),
                        ));
                    }
                }
                self.store_vec_from(dst, dv);
            }
            IrOp::VLoadMasked { ptr, mask, fb, elem } => {
                self.emit_vload_masked(res.unwrap(), ptr, mask, fb, elem, sp)?;
            }
            IrOp::VStore { ptr, val, elem } => {
                let vv = self.get_vec_reg(val, 3);
                let rv = self.vreg(vv);
                match elem.size_bytes() {
                    1 => {
                        if self.is_avx512() {
                            let mem = self.format_mem_addr(ptr, 0);
                            self.line(format!("vpmovdb {mem}, {rv}"));
                        } else {
                            let mov_int = self.vmov_int();
                            self.line(format!("{mov_int} [rbp - {SLOT_GATHER_VAL}], {rv}"));
                            let _ = self.load_scalar_into(ptr, 2, true);
                            let lbl = self.new_label("bstore");
                            let w = self.width();
                            self.line("xor ecx, ecx");
                            self.raw(format!("{lbl}:"));
                            self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                            self.line("mov [rdx + rcx], al");
                            self.line("inc ecx");
                            self.line(format!("cmp ecx, {w}"));
                            self.line(format!("jl {lbl}"));
                        }
                    }
                    2 => {
                        self.emit_narrow_half_x86(0, vv, elem);
                        let rh = self.half_vreg(0);
                        let mov16 = if self.is_avx512() {
                            "vmovdqu16"
                        } else {
                            "vmovdqu"
                        };
                        let mem = self.format_mem_addr(ptr, 0);
                        self.line(format!("{mov16} {mem}, {rh}"));
                    }
                    4 => {
                        let mem = self.format_mem_addr(ptr, 0);
                        self.line(format!("vmovups {mem}, {rv}"));
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("x86-64 vstore supports 8/16/32-bit types, got '{elem}'"),
                        ));
                    }
                }
            }
            IrOp::VStoreMasked { ptr, val, mask, elem } => {
                self.emit_vstore_masked(ptr, val, mask, elem, sp)?;
            }
            IrOp::VGatherMasked { ptr, off, mask, fb, elem } => {
                self.emit_vgather_masked(res.unwrap(), ptr, off, mask, fb, elem, sp)?;
            }
            IrOp::VScatterMasked { ptr, off, val, mask, elem } => {
                self.emit_vscatter_masked(ptr, off, val, mask, elem, sp)?;
            }
            IrOp::VGatherMaskedWide { ptr, off_lo, off_hi, mask, fb, elem } => {
                self.emit_vgather_masked_wide(res.unwrap(), ptr, off_lo, off_hi, mask, fb, elem)?;
            }
            IrOp::VScatterMaskedWide { ptr, off_lo, off_hi, val, mask, elem } => {
                self.emit_vscatter_masked_wide(ptr, off_lo, off_hi, val, mask, elem)?;
            }
            IrOp::VLoad4 { ptr, elem } => {
                self.emit_vload4(ptr, None, None, None, elem);
            }
            IrOp::VLoad4Masked { ptr, mask, fb, elem } => {
                self.emit_vload4(ptr, None, Some(mask), Some(fb), elem);
            }
            IrOp::VGather4Masked { ptr, off, mask, fb, elem } => {
                self.emit_vload4(ptr, Some(off), Some(mask), Some(fb), elem);
            }
            IrOp::VStore4 { ptr, vals, elem } => {
                self.emit_vstore4(ptr, None, vals, None, elem);
            }
            IrOp::VStore4Masked { ptr, vals, mask, elem } => {
                self.emit_vstore4(ptr, None, vals, Some(mask), elem);
            }
            IrOp::VScatter4Masked { ptr, off, vals, mask, elem } => {
                self.emit_vstore4(ptr, Some(off), vals, Some(mask), elem);
            }
            IrOp::Extract { src, idx } => {
                let dst = res.unwrap();
                let ValueOrigin::Inst(siid) = self.m.values[src.0 as usize].origin else {
                    unreachable!()
                };
                match self.m.insts[siid.0 as usize].op {
                    IrOp::VLoad4 { .. }
                    | IrOp::VLoad4Masked { .. }
                    | IrOp::VGather4Masked { .. }
                    | IrOp::SVLoad4At { .. } => {
                        let bufs = [SLOT_VEC4_0, SLOT_VEC4_1, SLOT_VEC4_2, SLOT_VEC4_3];
                        let slot = bufs[idx as usize];
                        let dv = self.dst_vec_reg(dst, 0);
                        let rd = self.vreg(dv);
                        self.line(format!("vmovups {rd}, [rbp - {slot}]"));
                        self.store_vec_from(dst, dv);
                    }
                    IrOp::InlineAsm { ref inouts, .. } => {
                        // InlineAsm already wrote updated inout[idx] into its `inouts[idx]` loc;
                        // if `dst` has a different loc, copy from `inouts[idx]`.
                        let orig = inouts[idx as usize];
                        let ty = self.m.val_ty(dst);
                        if ty.is_vec() || (ty == IrType::Mask && !self.is_avx512()) {
                            let sv = self.get_vec_reg(orig, 0);
                            self.store_vec_from(dst, sv);
                        } else {
                            let wide = self.is_64bit_scalar(ty);
                            let d = self.dst_scalar_reg(dst, 0);
                            let _ = self.load_scalar_into(orig, d, wide);
                            self.store_scalar_from(dst, d, wide);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            IrOp::SLoad { buf, idx } => {
                let dst = res.unwrap();
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let d = self.dst_scalar_reg(dst, 0);
                if let Some(c) = self.const_int(idx) {
                    let off = (buf_rbp_off as i64) - c * 4;
                    self.line(format!("mov {}, [rbp - {off}]", gpr32(d)));
                } else {
                    let _ = self.load_scalar_into(idx, 1, false); // zero-extends to rcx
                    self.line(format!("mov {}, [rbp - {buf_rbp_off} + rcx*4]", gpr32(d)));
                }
                self.store_scalar_from(dst, d, false);
            }
            IrOp::SStore { buf, idx, val } => {
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let vr = self.get_scalar_reg(val, 0, false);
                if let Some(c) = self.const_int(idx) {
                    let off = (buf_rbp_off as i64) - c * 4;
                    self.line(format!("mov [rbp - {off}], {vr}"));
                } else {
                    let _ = self.load_scalar_into(idx, 1, false);
                    self.line(format!("mov [rbp - {buf_rbp_off} + rcx*4], {vr}"));
                }
            }
            IrOp::SVLoad { buf, idx } => {
                let dst = res.unwrap();
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let dv = self.dst_vec_reg(dst, 0);
                let rd = self.vreg(dv);
                if let Some(c) = self.const_int(idx) {
                    let off = (buf_rbp_off as i64) - c * 4;
                    self.line(format!("vmovups {rd}, [rbp - {off}]"));
                } else {
                    let _ = self.load_scalar_into(idx, 1, false);
                    self.line(format!("vmovups {rd}, [rbp - {buf_rbp_off} + rcx*4]"));
                }
                self.store_vec_from(dst, dv);
            }
            IrOp::SVStore { buf, idx, val } => {
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let vv = self.get_vec_reg(val, 0);
                let rv = self.vreg(vv);
                if let Some(c) = self.const_int(idx) {
                    let off = (buf_rbp_off as i64) - c * 4;
                    self.line(format!("vmovups [rbp - {off}], {rv}"));
                } else {
                    let _ = self.load_scalar_into(idx, 1, false);
                    self.line(format!("vmovups [rbp - {buf_rbp_off} + rcx*4], {rv}"));
                }
            }
            IrOp::SVLoadAt { buf, idx } => {
                let dst = res.unwrap();
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                if self.is_avx512() && sh.count <= 16 && sh.elem_ty.size_bytes() == 4 && buf_rbp_off >= 64 {
                    let iv = self.get_vec_reg(idx, 0);
                    let dv = self.dst_vec_reg(dst, 1);
                    let (ri, rd) = (self.vreg(iv), self.vreg(dv));
                    self.line(format!("vpermd {rd}, {ri}, [rbp - {buf_rbp_off}]"));
                    self.store_vec_from(dst, dv);
                } else if !self.is_avx512() && sh.count <= 8 && sh.elem_ty.size_bytes() == 4 && buf_rbp_off >= 32 {
                    let iv = self.get_vec_reg(idx, 0);
                    let dv = self.dst_vec_reg(dst, 1);
                    let (ri, rd) = (self.vreg(iv), self.vreg(dv));
                    self.line(format!("vpermd {rd}, {ri}, [rbp - {buf_rbp_off}]"));
                    self.store_vec_from(dst, dv);
                } else if !self.is_avx512() && sh.count <= 16 && sh.elem_ty.size_bytes() == 4 && buf_rbp_off >= 64 {
                    let iv = self.get_vec_reg(idx, 2);
                    let dv = self.dst_vec_reg(dst, 0);
                    let (ri, rd) = (self.vreg(iv), self.vreg(dv));
                    let (r0, r1, r2) = (self.vreg(0), self.vreg(1), self.vreg(2));
                    self.line(format!("vpermd {r0}, {ri}, [rbp - {buf_rbp_off}]"));
                    self.line(format!("vpermd {r1}, {ri}, [rbp - {}]", buf_rbp_off - 32));
                    self.line(format!("vpslld {r2}, {ri}, 28"));
                    self.line(format!("vblendvps {rd}, {r0}, {r1}, {r2}"));
                    self.store_vec_from(dst, dv);
                } else {
                    let iv = self.get_vec_reg(idx, 0);
                    let dv = self.dst_vec_reg(dst, 1);
                    let (ri, rd) = (self.vreg(iv), self.vreg(dv));
                    let mov_int = self.vmov_int();
                    self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ri}"));
                    let lbl = self.new_label("svld");
                    let w = self.width();
                    self.line("xor ecx, ecx");
                    self.raw(format!("{lbl}:"));
                    self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                    self.line(format!("mov eax, [rbp - {buf_rbp_off} + rdx*4]"));
                    self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    self.line("inc ecx");
                    self.line(format!("cmp ecx, {w}"));
                    self.line(format!("jl {lbl}"));
                    self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                    self.store_vec_from(dst, dv);
                }
            }
            IrOp::SVStoreAt { buf, idx, val } => {
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let iv = self.get_vec_reg(idx, 0);
                let vv = self.get_vec_reg(val, 1);
                let (ri, rv) = (self.vreg(iv), self.vreg(vv));
                let mov_int = self.vmov_int();
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ri}"));
                self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
                let lbl = self.new_label("svst");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                self.line(format!("mov [rbp - {buf_rbp_off} + rdx*4], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
            }
            IrOp::SVLoad4At { buf, idx } => {
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let iv = self.get_vec_reg(idx, 0);
                let ri = self.vreg(iv);
                let mov_int = self.vmov_int();
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ri}"));
                let lbl = self.new_label("svld4");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov eax, [rbp - {buf_rbp_off} + rdx*4]"));
                self.line(format!("mov [rbp - {SLOT_VEC4_0} + rcx*4], eax"));
                self.line(format!("mov eax, [rbp - {buf_rbp_off} + rdx*4 + 4]"));
                self.line(format!("mov [rbp - {SLOT_VEC4_1} + rcx*4], eax"));
                self.line(format!("mov eax, [rbp - {buf_rbp_off} + rdx*4 + 8]"));
                self.line(format!("mov [rbp - {SLOT_VEC4_2} + rcx*4], eax"));
                self.line(format!("mov eax, [rbp - {buf_rbp_off} + rdx*4 + 12]"));
                self.line(format!("mov [rbp - {SLOT_VEC4_3} + rcx*4], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
            }
            IrOp::SVStore4At { buf, idx, vals } => {
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let iv = self.get_vec_reg(idx, 0);
                let ri = self.vreg(iv);
                let mov_int = self.vmov_int();
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ri}"));
                let slots = [SLOT_VEC4_0, SLOT_VEC4_1, SLOT_VEC4_2, SLOT_VEC4_3];
                for (k, &v) in vals.iter().enumerate() {
                    let vv = self.get_vec_reg(v, 1);
                    let rv = self.vreg(vv);
                    self.line(format!("vmovups [rbp - {}], {rv}", slots[k]));
                }
                let lbl = self.new_label("svst4");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov eax, [rbp - {SLOT_VEC4_0} + rcx*4]"));
                self.line(format!("mov [rbp - {buf_rbp_off} + rdx*4], eax"));
                self.line(format!("mov eax, [rbp - {SLOT_VEC4_1} + rcx*4]"));
                self.line(format!("mov [rbp - {buf_rbp_off} + rdx*4 + 4], eax"));
                self.line(format!("mov eax, [rbp - {SLOT_VEC4_2} + rcx*4]"));
                self.line(format!("mov [rbp - {buf_rbp_off} + rdx*4 + 8], eax"));
                self.line(format!("mov eax, [rbp - {SLOT_VEC4_3} + rcx*4]"));
                self.line(format!("mov [rbp - {buf_rbp_off} + rdx*4 + 12], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
            }
            IrOp::SVAtomicAdd { buf, idx, val, mask } => {
                let dst = res.unwrap();
                let sh = &self.m.shared_bufs[buf as usize];
                let buf_rbp_off = self.lds_base_off - sh.byte_offset;
                let iv = self.get_vec_reg(idx, 0);
                let vv = self.get_vec_reg(val, 1);
                let (ri, rv) = (self.vreg(iv), self.vreg(vv));
                let mov_int = self.vmov_int();
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ri}"));
                self.line(format!("{mov_int} [rbp - {SLOT_GATHER_VAL}], {rv}"));
                let _ = self.load_mask_bitmask(mask, 0);
                self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
                let lbl = self.new_label("svatom");
                let lbl_skip = self.new_label("svatom_skip");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
                self.line("test eax, 1");
                self.line("mov edx, 0");
                self.line(format!("jz {lbl_skip}"));
                self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
                self.line(format!("mov eax, [rbp - {buf_rbp_off} + rdx*4]"));
                self.line(format!("mov [rbp - {SLOT_TMP1}], eax"));
                self.line(format!("add eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
                self.line(format!("mov [rbp - {buf_rbp_off} + rdx*4], eax"));
                self.line(format!("mov edx, [rbp - {SLOT_TMP1}]"));
                self.raw(format!("{lbl_skip}:"));
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], edx"));
                self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
                self.line("shr eax, 1");
                self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                let dv = self.dst_vec_reg(dst, 0);
                let rd = self.vreg(dv);
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
                self.store_vec_from(dst, dv);
            }
            IrOp::InlineAsm {
                input_names,
                inputs,
                inout_names,
                inouts,
                scratch_s,
                scratch_v,
                body,
            } => {
                self.emit_inline_asm(
                    &input_names,
                    &inputs,
                    &inout_names,
                    &inouts,
                    scratch_s,
                    scratch_v,
                    &body,
                    sp,
                )?;
            }
        }
        Ok(())
    }

    fn emit_scalar_f32_bin_into_xmm0(&mut self, bin_iid: InstId) {
        let IrOp::Binary { op, lhs, rhs } = self.m.insts[bin_iid.0 as usize].op else {
            unreachable!();
        };
        let insn = match op {
            BinOp::Add => "vaddss",
            BinOp::Sub => "vsubss",
            BinOp::Mul => "vmulss",
            BinOp::Div => "vdivss",
            _ => unreachable!(),
        };
        if let Some(&fl) = self.folds.folded_scalar_f32_load.get(&bin_iid) {
            let other = if fl.op_idx == 1 { lhs } else { rhs };
            self.load_f32_xmm(other, 0);
            let mem = self.format_mem_addr(fl.ptr, 0);
            self.line(format!("{insn} xmm0, xmm0, {mem}"));
        } else {
            self.load_f32_xmm(lhs, 0);
            self.load_f32_xmm(rhs, 1);
            self.line(format!("{insn} xmm0, xmm0, xmm1"));
        }
    }

    fn emit_splat_into(&mut self, dv: u16, src: ValueId, masked_k1: bool) {
        let rd = self.vreg(dv);
        let dst_tok = if masked_k1 {
            format!("{rd}{{k1}}")
        } else {
            rd.clone()
        };
        let sty = self.m.val_ty(src);
        if let Some(&ptr) = self.folds.folded_splat_load.get(&src) {
            let mem = self.format_mem_addr(ptr, 0);
            if self.is_avx512() {
                self.line(format!("vpbroadcastd {dst_tok}, {mem}"));
            } else if sty == IrType::Scalar(ScalarType::F32) {
                self.line(format!("vbroadcastss {dst_tok}, {mem}"));
            } else {
                self.line(format!("vpbroadcastd {dst_tok}, {mem}"));
            }
            return;
        }
        if let Some(&bin_iid) = self.folds.folded_splat_f32_bin.get(&src) {
            self.emit_scalar_f32_bin_into_xmm0(bin_iid);
            self.line(format!("vbroadcastss {dst_tok}, xmm0"));
            return;
        }
        if self.is_avx512() {
            if let Some(bits) = self.const_float_bits(src) {
                if !masked_k1 && bits == 0 {
                    self.emit_vbroadcast_f32(dv, 0);
                } else {
                    self.line(format!("mov eax, 0x{bits:08x}"));
                    self.line(format!("vpbroadcastd {dst_tok}, eax"));
                }
            } else if let Some(c) = self.const_int(src) {
                let bits = c as u32;
                if !masked_k1 && bits == 0 {
                    self.emit_vbroadcast_i32(dv, 0);
                } else {
                    self.line(format!("mov eax, 0x{bits:08x}"));
                    self.line(format!("vpbroadcastd {dst_tok}, eax"));
                }
            } else {
                match self.loc(src) {
                    PhysLoc::Reg(RegClass::Scalar, r) => {
                        self.line(format!("vpbroadcastd {dst_tok}, {}", gpr32(r)));
                    }
                    PhysLoc::Spill(RegClass::Scalar, s) => {
                        let off = self.scalar_spill_off(s);
                        self.line(format!("vpbroadcastd {dst_tok}, [rbp - {off}]"));
                    }
                    _ => unreachable!(),
                }
            }
            return;
        }
        debug_assert!(!masked_k1);
        if let Some(bits) = self.const_float_bits(src) {
            self.emit_vbroadcast_f32(dv, bits);
        } else if let Some(c) = self.const_int(src) {
            self.emit_vbroadcast_i32(dv, c as u32);
        } else if sty == IrType::Scalar(ScalarType::F32) {
            match self.loc(src) {
                PhysLoc::Reg(RegClass::Scalar, r) => {
                    self.line(format!("vmovd xmm0, {}", gpr32(r)));
                    self.line(format!("vbroadcastss {rd}, xmm0"));
                }
                PhysLoc::Spill(RegClass::Scalar, s) => {
                    let off = self.scalar_spill_off(s);
                    self.line(format!("vbroadcastss {rd}, [rbp - {off}]"));
                }
                _ => unreachable!(),
            }
        } else {
            match self.loc(src) {
                PhysLoc::Reg(RegClass::Scalar, r) => {
                    self.line(format!("vmovd xmm0, {}", gpr32(r)));
                    self.line(format!("vpbroadcastd {rd}, xmm0"));
                }
                PhysLoc::Spill(RegClass::Scalar, s) => {
                    let off = self.scalar_spill_off(s);
                    self.line(format!("vpbroadcastd {rd}, [rbp - {off}]"));
                }
                _ => unreachable!(),
            }
        }
    }

    /// Exact non-saturating 4-way 8-bit dot-accumulate on AVX2/Baseline (`vpmaddubsw` + `vpmaddwd`):
    /// Splits `a` into `a_lo = a & 0x7f7f7f7f` (0..127) and `a_hi = (a >> 7) & 0x01010101` (0..1),
    /// so `vpmaddubsw` max magnitude is `127 * 128 * 2 = 32,512 < 32,768` (never saturates!).
    /// For `u8 * i8`: `a = a_lo + 128 * a_hi`; for `i8 * i8`: `a = a_lo - 128 * a_hi`.
    fn emit_dot4_avx2(&mut self, dv: u16, a: ValueId, b: ValueId, acc: ValueId, signed_a: bool) {
        let av = self.get_vec_reg(a, 0);
        let bv = self.get_vec_reg(b, 1);
        let cv = self.get_vec_reg(acc, 2);
        let (rd, ra, rb, rc) = (self.vreg(dv), self.vreg(av), self.vreg(bv), self.vreg(cv));
        let (r0, r3) = (self.vreg(0), self.vreg(3));
        let mov_int = self.vmov_int();
        self.line("mov eax, 0x7f7f7f7f");
        self.line("vmovd xmm3, eax");
        self.line(format!("vpbroadcastd {r3}, xmm3"));
        self.line(format!("vpand {r3}, {ra}, {r3}"));
        self.line(format!("vpmaddubsw {r3}, {r3}, {rb}"));
        self.line(format!("vpsrld {r0}, {ra}, 7"));
        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_VAL}], {r3}"));
        self.line("mov eax, 0x01010101");
        self.line("vmovd xmm3, eax");
        self.line(format!("vpbroadcastd {r3}, xmm3"));
        self.line(format!("vpand {r0}, {r0}, {r3}"));
        self.line(format!("vpmaddubsw {r0}, {r0}, {rb}"));
        self.line("mov eax, 0x00010001");
        self.line("vmovd xmm3, eax");
        self.line(format!("vpbroadcastd {r3}, xmm3"));
        self.line(format!("vpmaddwd {r0}, {r0}, {r3}"));
        self.line(format!("vpslld {r0}, {r0}, 7"));
        self.line(format!("vpmaddwd {r3}, {r3}, [rbp - {SLOT_GATHER_VAL}]"));
        if signed_a {
            self.line(format!("vpsubd {r3}, {r3}, {r0}"));
        } else {
            self.line(format!("vpaddd {r3}, {r3}, {r0}"));
        }
        self.line(format!("vpaddd {rd}, {rc}, {r3}"));
    }

    fn emit_unary(&mut self, dst: ValueId, op: UnOp, src: ValueId) -> Result<(), LangError> {
        let ty = self.m.val_ty(dst);
        match (op, ty) {
            (UnOp::Neg, IrType::Scalar(ScalarType::F32)) => {
                let d = self.dst_scalar_reg(dst, 0);
                let _ = self.load_scalar_into(src, d, false);
                self.line(format!("xor {}, 0x80000000", gpr32(d)));
                self.store_scalar_from(dst, d, false);
            }
            (UnOp::Neg, IrType::Scalar(st)) => {
                let wide = st.is_64bit();
                let d = self.dst_scalar_reg(dst, 0);
                let reg = self.load_scalar_into(src, d, wide);
                self.line(format!("neg {reg}"));
                self.store_scalar_from(dst, d, wide);
            }
            (UnOp::Not, IrType::Scalar(ScalarType::Bool)) => {
                let d = self.dst_scalar_reg(dst, 0);
                let reg = self.load_scalar_into(src, d, false);
                self.line(format!("xor {reg}, 1"));
                self.store_scalar_from(dst, d, false);
            }
            (UnOp::Not, IrType::Scalar(st)) => {
                let wide = st.is_64bit();
                let d = self.dst_scalar_reg(dst, 0);
                let reg = self.load_scalar_into(src, d, wide);
                self.line(format!("not {reg}"));
                self.store_scalar_from(dst, d, wide);
            }
            (UnOp::Neg, IrType::Vec(ScalarType::F32)) => {
                let sv = self.get_vec_reg(src, 1);
                let dv = self.dst_vec_reg(dst, 2);
                let (rd, rs, r0) = (self.vreg(dv), self.vreg(sv), self.vreg(0));
                let xor_op = if self.is_avx512() { "vpxord" } else { "vxorps" };
                self.emit_vbroadcast_i32(0, 0x8000_0000);
                self.line(format!("{xor_op} {rd}, {rs}, {r0}"));
                self.store_vec_from(dst, dv);
            }
            (UnOp::Neg, IrType::Vec(_)) => {
                let sv = self.get_vec_reg(src, 1);
                let dv = self.dst_vec_reg(dst, 2);
                let (rd, rs, r0) = (self.vreg(dv), self.vreg(sv), self.vreg(0));
                let xor_op = if self.is_avx512() { "vpxord" } else { "vpxor" };
                self.line(format!("{xor_op} {r0}, {r0}, {r0}"));
                self.line(format!("vpsubd {rd}, {r0}, {rs}"));
                self.store_vec_from(dst, dv);
            }
            (UnOp::Not, IrType::Mask) => {
                if self.is_avx512() {
                    let d = self.dst_scalar_reg(dst, 0);
                    let reg = self.load_scalar_into(src, d, false);
                    self.line(format!("xor {reg}, 0xffff"));
                    self.store_scalar_from(dst, d, false);
                } else {
                    let sv = self.get_vec_reg(src, 1);
                    let dv = self.dst_vec_reg(dst, 2);
                    let (rd, rs, r0) = (self.vreg(dv), self.vreg(sv), self.vreg(0));
                    self.line(format!("vpcmpeqd {r0}, {r0}, {r0}"));
                    self.line(format!("vpxor {rd}, {rs}, {r0}"));
                    self.store_vec_from(dst, dv);
                }
            }
            (UnOp::Not, IrType::Vec(_)) => {
                let sv = self.get_vec_reg(src, 1);
                let dv = self.dst_vec_reg(dst, 2);
                let (rd, rs, r0) = (self.vreg(dv), self.vreg(sv), self.vreg(0));
                let xor_op = if self.is_avx512() { "vpxord" } else { "vpxor" };
                self.emit_vbroadcast_i32(0, 0xffff_ffff);
                self.line(format!("{xor_op} {rd}, {rs}, {r0}"));
                self.store_vec_from(dst, dv);
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn emit_cast(
        &mut self,
        dst: ValueId,
        src: ValueId,
        to: IrType,
        sp: crate::ast::Span,
    ) -> Result<(), LangError> {
        let from = self.m.val_ty(src);
        match (from, to) {
            (IrType::Ptr(_), IrType::Ptr(_)) => {
                let d = self.dst_scalar_reg(dst, 0);
                let _ = self.load_scalar_into(src, d, true);
                self.store_scalar_from(dst, d, true);
            }
            (IrType::Scalar(a), IrType::Scalar(b)) => {
                if a == b {
                    let wide = b.is_64bit();
                    let d = self.dst_scalar_reg(dst, 0);
                    let _ = self.load_scalar_into(src, d, wide);
                    self.store_scalar_from(dst, d, wide);
                    return Ok(());
                }
                let d = self.dst_scalar_reg(dst, 0);
                match (a, b) {
                    (ScalarType::U32, ScalarType::U64 | ScalarType::I64) => {
                        let sr = self.get_scalar_reg(src, 0, false);
                        self.line(format!("mov {}, {sr}", gpr32(d))); // zero-extends into 64-bit
                        self.store_scalar_from(dst, d, true);
                    }
                    (ScalarType::I32, ScalarType::U64 | ScalarType::I64) => {
                        let sr = self.get_scalar_reg(src, 0, false);
                        self.line(format!("movsxd {}, {sr}", gpr64(d)));
                        self.store_scalar_from(dst, d, true);
                    }
                    (ScalarType::U64 | ScalarType::I64, ScalarType::U32 | ScalarType::I32) => {
                        let sr = self.get_scalar_reg(src, 0, false);
                        if gpr32(d) != sr {
                            self.line(format!("mov {}, {sr}", gpr32(d)));
                        }
                        self.store_scalar_from(dst, d, false);
                    }
                    (ScalarType::U32, ScalarType::F32) => {
                        let _ = self.load_scalar_into(src, 0, false); // zero-extends to rax
                        self.line("vxorps xmm0, xmm0, xmm0");
                        self.line("vcvtsi2ss xmm0, xmm0, rax");
                        self.store_f32_xmm(dst, 0);
                    }
                    (ScalarType::I32, ScalarType::F32) => {
                        let sr = self.get_scalar_reg(src, 0, false);
                        self.line("vxorps xmm0, xmm0, xmm0");
                        self.line(format!("vcvtsi2ss xmm0, xmm0, {sr}"));
                        self.store_f32_xmm(dst, 0);
                    }
                    (ScalarType::F32, ScalarType::I32) => {
                        self.load_f32_xmm(src, 0);
                        self.line(format!("vcvttss2si {}, xmm0", gpr32(d)));
                        self.store_scalar_from(dst, d, false);
                    }
                    (ScalarType::F32, ScalarType::U32) => {
                        self.load_f32_xmm(src, 0);
                        self.line("vcvttss2si rax, xmm0");
                        self.store_scalar_from(dst, 0, false);
                    }
                    (x, y) if x.is_int() && y.is_int() && !x.is_64bit() && !y.is_64bit() => {
                        let _ = self.load_scalar_into(src, d, false);
                        self.store_scalar_from(dst, d, false);
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported cast {a} -> {b} on x86-64"),
                        ));
                    }
                }
            }
            (IrType::Vec(a), IrType::Vec(b)) => {
                let sv = self.get_vec_reg(src, 0);
                let dv = self.dst_vec_reg(dst, 1);
                let (rd, rs) = (self.vreg(dv), self.vreg(sv));
                match (a, b) {
                    (ScalarType::I32 | ScalarType::U32, ScalarType::F32) => {
                        self.line(format!("vcvtdq2ps {rd}, {rs}"));
                    }
                    (ScalarType::F32, ScalarType::I32 | ScalarType::U32) => {
                        self.line(format!("vcvttps2dq {rd}, {rs}"));
                    }
                    (x, y) if x.is_int() && y.is_int() && !x.is_64bit() && !y.is_64bit() => {
                        if dv != sv {
                            self.line(format!("vmovups {rd}, {rs}"));
                        }
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported vector cast vec<{a}> -> vec<{b}>"),
                        ));
                    }
                }
                self.store_vec_from(dst, dv);
            }
            _ => {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unsupported cast {from} -> {to}"),
                ));
            }
        }
        Ok(())
    }

    fn emit_binary(
        &mut self,
        iid: InstId,
        dst: ValueId,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        sp: crate::ast::Span,
    ) -> Result<(), LangError> {
        let lty = self.m.val_ty(lhs);

        // Mask logical ops
        if lty == IrType::Mask {
            if self.is_avx512() {
                let d = self.dst_scalar_reg(dst, 0);
                let lr = self.get_scalar_reg(lhs, 0, false);
                let rr = self.get_scalar_reg(rhs, 1, false);
                let dr = gpr32(d);
                let insn = match op {
                    BinOp::LogAnd => "and",
                    BinOp::LogOr => "or",
                    _ => return Err(LangError::new(sp.line, sp.col, "invalid mask operator")),
                };
                if dr == rr && dr != lr {
                    self.line(format!("{insn} {dr}, {lr}"));
                } else {
                    if dr != lr {
                        self.line(format!("mov {dr}, {lr}"));
                    }
                    self.line(format!("{insn} {dr}, {rr}"));
                }
                self.store_scalar_from(dst, d, false);
            } else {
                let lv = self.get_vec_reg(lhs, 0);
                let rv = self.get_vec_reg(rhs, 1);
                let dv = self.dst_vec_reg(dst, 2);
                let (rd, rl, rr) = (self.vreg(dv), self.vreg(lv), self.vreg(rv));
                let insn = match op {
                    BinOp::LogAnd => "vpand",
                    BinOp::LogOr => "vpor",
                    _ => return Err(LangError::new(sp.line, sp.col, "invalid mask operator")),
                };
                self.line(format!("{insn} {rd}, {rl}, {rr}"));
                self.store_vec_from(dst, dv);
            }
            return Ok(());
        }

        // Scalar ops
        if let IrType::Scalar(st) = lty {
            if st == ScalarType::F32 {
                match op {
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                        self.emit_scalar_f32_bin_into_xmm0(iid);
                        self.store_f32_xmm(dst, 0);
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        self.load_f32_xmm(lhs, 0);
                        self.load_f32_xmm(rhs, 1);
                        let d = self.dst_scalar_reg(dst, 0);
                        self.line("vucomiss xmm0, xmm1");
                        let setcc = match op {
                            BinOp::Eq => "sete",
                            BinOp::Ne => "setne",
                            BinOp::Lt => "setb",
                            BinOp::Le => "setbe",
                            BinOp::Gt => "seta",
                            BinOp::Ge => "setae",
                            _ => unreachable!(),
                        };
                        self.line(format!("{setcc} al"));
                        self.line(format!("movzx {}, al", gpr32(d)));
                        self.store_scalar_from(dst, d, false);
                    }
                    _ => unreachable!(),
                }
                return Ok(());
            }

            // Scalar integer / bool ops
            let wide = st.is_64bit();
            let signed = st.is_signed();
            let d = self.dst_scalar_reg(dst, 0);
            let dr = if wide { gpr64(d) } else { gpr32(d) };

            match op {
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    let lr = self.get_scalar_reg(lhs, 0, wide);
                    if let Some(rc) = self.const_int(rhs) {
                        if let Ok(imm) = i32::try_from(rc) {
                            self.line(format!("cmp {lr}, {imm}"));
                        } else {
                            let rr = self.load_scalar_into(rhs, 1, wide);
                            self.line(format!("cmp {lr}, {rr}"));
                        }
                    } else {
                        let rr = self.get_scalar_reg(rhs, 1, wide);
                        self.line(format!("cmp {lr}, {rr}"));
                    }
                    let setcc = match (op, signed) {
                        (BinOp::Eq, _) => "sete",
                        (BinOp::Ne, _) => "setne",
                        (BinOp::Lt, true) => "setl",
                        (BinOp::Le, true) => "setle",
                        (BinOp::Gt, true) => "setg",
                        (BinOp::Ge, true) => "setge",
                        (BinOp::Lt, false) => "setb",
                        (BinOp::Le, false) => "setbe",
                        (BinOp::Gt, false) => "seta",
                        (BinOp::Ge, false) => "setae",
                        _ => unreachable!(),
                    };
                    self.line(format!("{setcc} al"));
                    self.line(format!("movzx {}, al", gpr32(d)));
                    self.store_scalar_from(dst, d, false);
                }
                BinOp::Shl | BinOp::Shr => {
                    let insn = match (op, signed) {
                        (BinOp::Shl, _) => "shl",
                        (BinOp::Shr, true) => "sar",
                        (BinOp::Shr, false) => "shr",
                        _ => unreachable!(),
                    };
                    if let Some(sh) = self.const_int(rhs) {
                        let _ = self.load_scalar_into(lhs, d, wide);
                        self.line(format!("{insn} {dr}, {}", (sh as u32) & if wide { 63 } else { 31 }));
                    } else {
                        let _ = self.load_scalar_into(lhs, 0, wide);
                        let _ = self.load_scalar_into(rhs, 1, false);
                        let r0 = if wide { "rax" } else { "eax" };
                        self.line(format!("{insn} {r0}, cl"));
                        self.line(format!("mov {dr}, {r0}"));
                    }
                    self.store_scalar_from(dst, d, wide);
                }
                BinOp::Div => {
                    let _ = self.load_scalar_into(lhs, 0, wide);
                    let _ = self.load_scalar_into(rhs, 1, wide);
                    if signed {
                        self.line(if wide { "cqo" } else { "cdq" });
                        self.line(if wide { "idiv rcx" } else { "idiv ecx" });
                    } else {
                        self.line("xor edx, edx");
                        self.line(if wide { "div rcx" } else { "div ecx" });
                    }
                    self.store_scalar_from(dst, 0, wide);
                }
                BinOp::Mul => {
                    if let Some(rc) = self.const_int(rhs) {
                        if let Ok(imm) = i32::try_from(rc) {
                            let lr = self.get_scalar_reg(lhs, 0, wide);
                            self.line(format!("imul {dr}, {lr}, {imm}"));
                            self.store_scalar_from(dst, d, wide);
                            return Ok(());
                        }
                    }
                    let lr = self.get_scalar_reg(lhs, 0, wide);
                    let rr = self.get_scalar_reg(rhs, 1, wide);
                    if dr == rr && dr != lr {
                        self.line(format!("imul {dr}, {lr}"));
                    } else {
                        if dr != lr {
                            self.line(format!("mov {dr}, {lr}"));
                        }
                        self.line(format!("imul {dr}, {rr}"));
                    }
                    self.store_scalar_from(dst, d, wide);
                }
                BinOp::Add | BinOp::Sub | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                    let insn = match op {
                        BinOp::Add => "add",
                        BinOp::Sub => "sub",
                        BinOp::BitAnd => "and",
                        BinOp::BitOr => "or",
                        BinOp::BitXor => "xor",
                        _ => unreachable!(),
                    };
                    if let Some(rc) = self.const_int(rhs) {
                        if let Ok(imm) = i32::try_from(rc) {
                            let _ = self.load_scalar_into(lhs, d, wide);
                            self.line(format!("{insn} {dr}, {imm}"));
                            self.store_scalar_from(dst, d, wide);
                            return Ok(());
                        }
                    }
                    let lr = self.get_scalar_reg(lhs, 0, wide);
                    let rr = self.get_scalar_reg(rhs, 1, wide);
                    let is_comm = op != BinOp::Sub;
                    if dr == rr && dr != lr {
                        if is_comm {
                            self.line(format!("{insn} {dr}, {lr}"));
                        } else {
                            let t = if wide { "rdx" } else { "edx" };
                            self.line(format!("mov {t}, {rr}"));
                            self.line(format!("mov {dr}, {lr}"));
                            self.line(format!("{insn} {dr}, {t}"));
                        }
                    } else {
                        if dr != lr {
                            self.line(format!("mov {dr}, {lr}"));
                        }
                        self.line(format!("{insn} {dr}, {rr}"));
                    }
                    self.store_scalar_from(dst, d, wide);
                }
                _ => unreachable!(),
            }
            return Ok(());
        }

        // Vector ops
        let IrType::Vec(elem) = lty else {
            unreachable!()
        };

        // Vector comparisons -> Mask
        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            let lv = self.get_vec_reg(lhs, 0);
            let rv = self.get_vec_reg(rhs, 1);
            let (rl, rr) = (self.vreg(lv), self.vreg(rv));
            if self.is_avx512() {
                let d = self.dst_scalar_reg(dst, 0);
                if elem == ScalarType::F32 {
                    let pred = match op {
                        BinOp::Eq => 0,
                        BinOp::Lt => 1,
                        BinOp::Le => 2,
                        BinOp::Ne => 4,
                        BinOp::Ge => 13,
                        BinOp::Gt => 14,
                        _ => unreachable!(),
                    };
                    self.line(format!("vcmpps k1, {rl}, {rr}, {pred}"));
                } else {
                    let cmp_op = if elem.is_signed() { "vpcmpd" } else { "vpcmpud" };
                    let pred = match op {
                        BinOp::Eq => 0,
                        BinOp::Lt => 1,
                        BinOp::Le => 2,
                        BinOp::Ne => 4,
                        BinOp::Ge => 5,
                        BinOp::Gt => 6,
                        _ => unreachable!(),
                    };
                    self.line(format!("{cmp_op} k1, {rl}, {rr}, {pred}"));
                }
                self.line(format!("kmovw {}, k1", gpr32(d)));
                self.store_scalar_from(dst, d, false);
            } else {
                let dv = self.dst_vec_reg(dst, 2);
                let (rd, r0, r1, r2) = (self.vreg(dv), self.vreg(0), self.vreg(1), self.vreg(2));
                if elem == ScalarType::F32 {
                    let pred = match op {
                        BinOp::Eq => 0,
                        BinOp::Lt => 1,
                        BinOp::Le => 2,
                        BinOp::Ne => 4,
                        BinOp::Ge => 13,
                        BinOp::Gt => 14,
                        _ => unreachable!(),
                    };
                    self.line(format!("vcmpps {rd}, {rl}, {rr}, {pred}"));
                } else {
                    let (cl, cr) = if !elem.is_signed() && !matches!(op, BinOp::Eq | BinOp::Ne) {
                        self.emit_vbroadcast_i32(2, 0x8000_0000);
                        self.line(format!("vpxor {r0}, {rl}, {r2}"));
                        self.line(format!("vpxor {r1}, {rr}, {r2}"));
                        (r0, r1)
                    } else {
                        (rl, rr)
                    };
                    match op {
                        BinOp::Eq => self.line(format!("vpcmpeqd {rd}, {cl}, {cr}")),
                        BinOp::Ne => {
                            self.line(format!("vpcmpeqd {rd}, {cl}, {cr}"));
                            self.line(format!("vpcmpeqd {r2}, {r2}, {r2}"));
                            self.line(format!("vpxor {rd}, {rd}, {r2}"));
                        }
                        BinOp::Gt => self.line(format!("vpcmpgtd {rd}, {cl}, {cr}")),
                        BinOp::Lt => self.line(format!("vpcmpgtd {rd}, {cr}, {cl}")),
                        BinOp::Ge => {
                            self.line(format!("vpcmpgtd {rd}, {cr}, {cl}"));
                            self.line(format!("vpcmpeqd {r2}, {r2}, {r2}"));
                            self.line(format!("vpxor {rd}, {rd}, {r2}"));
                        }
                        BinOp::Le => {
                            self.line(format!("vpcmpgtd {rd}, {cl}, {cr}"));
                            self.line(format!("vpcmpeqd {r2}, {r2}, {r2}"));
                            self.line(format!("vpxor {rd}, {rd}, {r2}"));
                        }
                        _ => unreachable!(),
                    }
                }
                self.store_vec_from(dst, dv);
            }
            return Ok(());
        }

        // Vector arithmetic / bitwise / shifts
        let dv = self.dst_vec_reg(dst, 2);
        let rd = self.vreg(dv);

        // Folded memory operand for Vec<F32> Add/Mul
        if let Some(&bl) = self.folds.folded_bin_load.get(&iid) {
            let other = if bl.op_idx == 1 { lhs } else { rhs };
            let ov = self.get_vec_reg(other, 1);
            let ro = self.vreg(ov);
            let mem = self.format_mem_addr(bl.ptr, 0);
            let insn = if op == BinOp::Add { "vaddps" } else { "vmulps" };
            self.line(format!("{insn} {rd}, {ro}, {mem}"));
            self.store_vec_from(dst, dv);
            return Ok(());
        }

        let lv = self.get_vec_reg(lhs, 0);
        let rv = self.get_vec_reg(rhs, 1);
        let (rl, rr) = (self.vreg(lv), self.vreg(rv));
        if elem == ScalarType::F32 {
            let insn = match op {
                BinOp::Add => "vaddps",
                BinOp::Sub => "vsubps",
                BinOp::Mul => "vmulps",
                BinOp::Div => "vdivps",
                _ => unreachable!(),
            };
            self.line(format!("{insn} {rd}, {rl}, {rr}"));
        } else {
            let insn = match op {
                BinOp::Add => "vpaddd",
                BinOp::Sub => "vpsubd",
                BinOp::Mul => "vpmulld",
                BinOp::BitAnd => {
                    if self.is_avx512() {
                        "vpandd"
                    } else {
                        "vpand"
                    }
                }
                BinOp::BitOr => {
                    if self.is_avx512() {
                        "vpord"
                    } else {
                        "vpor"
                    }
                }
                BinOp::BitXor => {
                    if self.is_avx512() {
                        "vpxord"
                    } else {
                        "vpxor"
                    }
                }
                BinOp::Shl => "vpsllvd",
                BinOp::Shr => {
                    if elem.is_signed() {
                        "vpsravd"
                    } else {
                        "vpsrlvd"
                    }
                }
                _ => unreachable!(),
            };
            self.line(format!("{insn} {rd}, {rl}, {rr}"));
        }
        self.store_vec_from(dst, dv);
        Ok(())
    }

    fn emit_reduce(&mut self, dst: ValueId, op: ReduceOp, src: ValueId) {
        // Use scratch reg 2 (not 0/1) because AVX-512/AVX2 reduction writes ymm0/xmm0/xmm1!
        let sv = self.get_vec_reg(src, 2);
        let IrType::Vec(elem) = self.m.val_ty(src) else {
            unreachable!()
        };
        let rs = self.vreg(sv);
        if elem == ScalarType::F32 {
            let (comb, scomb) = match op {
                ReduceOp::Sum => ("vaddps", "vaddss"),
                ReduceOp::Max => ("vmaxps", "vmaxss"),
                ReduceOp::Min => ("vminps", "vminss"),
            };
            if self.is_avx512() {
                self.line(format!("vextractf32x8 ymm0, {rs}, 1"));
                self.line(format!("{comb} ymm0, ymm0, ymm{sv}"));
                self.line("vextractf128 xmm1, ymm0, 1");
                self.line(format!("{comb} xmm0, xmm0, xmm1"));
            } else if self.is_avx2() {
                self.line(format!("vextractf128 xmm1, {rs}, 1"));
                self.line(format!("{comb} xmm0, xmm{sv}, xmm1"));
            } else {
                self.line(format!("vmovaps xmm0, {rs}"));
            }
            self.line("vshufps xmm1, xmm0, xmm0, 0x4e");
            self.line(format!("{comb} xmm0, xmm0, xmm1"));
            self.line("vshufps xmm1, xmm0, xmm0, 0xb1");
            self.line(format!("{scomb} xmm0, xmm0, xmm1"));
            self.store_f32_xmm(dst, 0);
        } else {
            let mov_int = self.vmov_int();
            self.line(format!("{mov_int} [rbp - {SLOT_GATHER_VAL}], {rs}"));
            let lbl = self.new_label("ireduce");
            let w = self.width();
            self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL}]"));
            self.line("mov ecx, 1");
            self.raw(format!("{lbl}:"));
            self.line(format!("mov edx, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
            match op {
                ReduceOp::Sum => self.line("add eax, edx"),
                ReduceOp::Max => {
                    self.line("cmp eax, edx");
                    self.line(if elem.is_signed() {
                        "cmovl eax, edx"
                    } else {
                        "cmovb eax, edx"
                    });
                }
                ReduceOp::Min => {
                    self.line("cmp eax, edx");
                    self.line(if elem.is_signed() {
                        "cmovg eax, edx"
                    } else {
                        "cmova eax, edx"
                    });
                }
            }
            self.line("inc ecx");
            self.line(format!("cmp ecx, {w}"));
            self.line(format!("jl {lbl}"));
            self.store_scalar_from(dst, 0, false);
        }
    }

    fn emit_vload_masked(
        &mut self,
        dst: ValueId,
        ptr: ValueId,
        mask: ValueId,
        fb: ValueId,
        elem: ScalarType,
        sp: crate::ast::Span,
    ) -> Result<(), LangError> {
        let val_ty = elem.value_type();
        let dv = self.dst_vec_reg(dst, 3);
        let rd = self.vreg(dv);
        let is_zero_fb = self.const_int(fb) == Some(0) || self.const_float_bits(fb) == Some(0);

        if elem.size_bytes() == 1 {
            self.emit_broadcast_scalar_val(dv, fb, val_ty);
            self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rd}"));
            let _ = self.load_mask_bitmask(mask, 0);
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
            let _ = self.load_scalar_into(ptr, 2, true);
            let lbl = self.new_label("bloadm");
            let lbl_skip = self.new_label("bloadm_skip");
            let ext = if elem == ScalarType::I8 { "movsx" } else { "movzx" };
            let w = self.width();
            self.line("xor ecx, ecx");
            self.raw(format!("{lbl}:"));
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("test eax, 1");
            self.line(format!("jz {lbl_skip}"));
            self.line(format!("{ext} eax, byte ptr [rdx + rcx]"));
            self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            self.raw(format!("{lbl_skip}:"));
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("shr eax, 1");
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
            self.line("inc ecx");
            self.line(format!("cmp ecx, {w}"));
            self.line(format!("jl {lbl}"));
            self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
            self.store_vec_from(dst, dv);
            return Ok(());
        }

        if elem.size_bytes() != 2 && elem.size_bytes() != 4 {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!("x86-64 vload_masked supports 8/16/32-bit types, got '{elem}'"),
            ));
        }

        if self.is_avx512() {
            if elem.size_bytes() == 2 {
                let rh0 = self.half_vreg(0);
                if is_zero_fb {
                    let mr = self.get_scalar_reg(mask, 1, false);
                    self.line(format!("kmovw k1, {mr}"));
                    let mem = self.format_mem_addr(ptr, 0);
                    self.line(format!("vmovdqu16 {rh0}{{k1}}{{z}}, {mem}"));
                    self.emit_widen_half_x86(dv, 0, elem);
                } else {
                    self.emit_broadcast_scalar_val(dv, fb, val_ty);
                    let mr = self.get_scalar_reg(mask, 1, false);
                    self.line(format!("kmovw k1, {mr}"));
                    let mem = self.format_mem_addr(ptr, 0);
                    self.line(format!("vmovdqu16 {rh0}{{k1}}{{z}}, {mem}"));
                    let r1 = self.vreg(1);
                    self.emit_widen_half_x86(1, 0, elem);
                    self.line(format!("vmovups {rd}{{k1}}, {r1}"));
                }
            } else if is_zero_fb {
                let mr = self.get_scalar_reg(mask, 1, false);
                self.line(format!("kmovw k1, {mr}"));
                let mem = self.format_mem_addr(ptr, 0);
                self.line(format!("vmovups {rd}{{k1}}{{z}}, {mem}"));
            } else {
                self.emit_broadcast_scalar_val(dv, fb, val_ty);
                let mr = self.get_scalar_reg(mask, 1, false);
                self.line(format!("kmovw k1, {mr}"));
                let mem = self.format_mem_addr(ptr, 0);
                self.line(format!("vmovups {rd}{{k1}}, {mem}"));
            }
        } else {
            // AVX2 / baseline
            if elem.size_bytes() == 2 {
                self.emit_broadcast_scalar_val(dv, fb, val_ty);
                self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rd}"));
                let _ = self.load_mask_bitmask(mask, 0);
                self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
                let _ = self.load_scalar_into(ptr, 2, true);
                let lbl = self.new_label("hloadm");
                let lbl_skip = self.new_label("hloadm_skip");
                let w = self.width();
                self.line("xor ecx, ecx");
                self.raw(format!("{lbl}:"));
                self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
                self.line("test eax, 1");
                self.line(format!("jz {lbl_skip}"));
                match elem {
                    ScalarType::F16 => {
                        self.line("movzx eax, word ptr [rdx + rcx*2]");
                        self.line("vmovd xmm0, eax");
                        self.line("vcvtph2ps xmm0, xmm0");
                        self.line(format!("vmovss [rbp - {SLOT_GATHER_VAL} + rcx*4], xmm0"));
                    }
                    ScalarType::BF16 => {
                        self.line("movzx eax, word ptr [rdx + rcx*2]");
                        self.line("shl eax, 16");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::U16 => {
                        self.line("movzx eax, word ptr [rdx + rcx*2]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    ScalarType::I16 => {
                        self.line("movsx eax, word ptr [rdx + rcx*2]");
                        self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
                    }
                    _ => unreachable!(),
                }
                self.raw(format!("{lbl_skip}:"));
                self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
                self.line("shr eax, 1");
                self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
                self.line("inc ecx");
                self.line(format!("cmp ecx, {w}"));
                self.line(format!("jl {lbl}"));
                self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
            } else {
                let mv = self.get_vec_reg(mask, 1);
                let rm = self.vreg(mv);
                let mem = self.format_mem_addr(ptr, 0);
                if is_zero_fb {
                    self.line(format!("vmaskmovps {rd}, {rm}, {mem}"));
                } else {
                    let r0 = self.vreg(0);
                    let r2 = self.vreg(2);
                    self.line(format!("vmaskmovps {r0}, {rm}, {mem}"));
                    self.emit_broadcast_scalar_val(2, fb, val_ty);
                    self.line(format!("vblendvps {rd}, {r2}, {r0}, {rm}"));
                }
            }
        }
        self.store_vec_from(dst, dv);
        Ok(())
    }

    fn emit_broadcast_scalar_val(&mut self, dst_v: u16, val: ValueId, st: ScalarType) {
        if let Some(bits) = self.const_float_bits(val) {
            self.emit_vbroadcast_f32(dst_v, bits);
            return;
        }
        if let Some(c) = self.const_int(val) {
            self.emit_vbroadcast_i32(dst_v, c as u32);
            return;
        }
        let rd = self.vreg(dst_v);
        match self.loc(val) {
            PhysLoc::Reg(RegClass::Scalar, r) => {
                self.line(format!("vmovd xmm{dst_v}, {}", gpr32(r)));
                if st == ScalarType::F32 {
                    self.line(format!("vbroadcastss {rd}, xmm{dst_v}"));
                } else {
                    self.line(format!("vpbroadcastd {rd}, xmm{dst_v}"));
                }
            }
            PhysLoc::Spill(RegClass::Scalar, s) => {
                let off = self.scalar_spill_off(s);
                if st == ScalarType::F32 {
                    self.line(format!("vbroadcastss {rd}, [rbp - {off}]"));
                } else {
                    self.line(format!("vpbroadcastd {rd}, [rbp - {off}]"));
                }
            }
            _ => unreachable!(),
        }
    }

    fn emit_vstore_masked(
        &mut self,
        ptr: ValueId,
        val: ValueId,
        mask: ValueId,
        elem: ScalarType,
        sp: crate::ast::Span,
    ) -> Result<(), LangError> {
        let vv = self.get_vec_reg(val, 3);
        let rv = self.vreg(vv);

        if elem.size_bytes() == 1 {
            let mov_int = self.vmov_int();
            self.line(format!("{mov_int} [rbp - {SLOT_GATHER_VAL}], {rv}"));
            let _ = self.load_mask_bitmask(mask, 0);
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
            let _ = self.load_scalar_into(ptr, 2, true);
            let lbl = self.new_label("bstorem");
            let lbl_skip = self.new_label("bstorem_skip");
            let w = self.width();
            self.line("xor ecx, ecx");
            self.raw(format!("{lbl}:"));
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("test eax, 1");
            self.line(format!("jz {lbl_skip}"));
            self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
            self.line("mov [rdx + rcx], al");
            self.raw(format!("{lbl_skip}:"));
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("shr eax, 1");
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
            self.line("inc ecx");
            self.line(format!("cmp ecx, {w}"));
            self.line(format!("jl {lbl}"));
            return Ok(());
        }

        if elem.size_bytes() != 2 && elem.size_bytes() != 4 {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!("x86-64 vstore_masked supports 8/16/32-bit types, got '{elem}'"),
            ));
        }

        if self.is_avx512() {
            if elem.size_bytes() == 2 {
                self.emit_narrow_half_x86(0, vv, elem);
                let rh0 = self.half_vreg(0);
                let mr = self.get_scalar_reg(mask, 1, false);
                self.line(format!("kmovw k1, {mr}"));
                let mem = self.format_mem_addr(ptr, 0);
                self.line(format!("vmovdqu16 {mem}{{k1}}, {rh0}"));
            } else {
                let mr = self.get_scalar_reg(mask, 1, false);
                self.line(format!("kmovw k1, {mr}"));
                let mem = self.format_mem_addr(ptr, 0);
                self.line(format!("vmovups {mem}{{k1}}, {rv}"));
            }
        } else if elem.size_bytes() == 2 {
            self.emit_narrow_half_x86(0, vv, elem);
            let rh0 = self.half_vreg(0);
            self.line(format!("vmovdqu [rbp - {SLOT_GATHER_VAL}], {rh0}"));
            let _ = self.load_mask_bitmask(mask, 0);
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
            let _ = self.load_scalar_into(ptr, 2, true);
            let lbl = self.new_label("hstorem");
            let lbl_skip = self.new_label("hstorem_skip");
            let w = self.width();
            self.line("xor ecx, ecx");
            self.raw(format!("{lbl}:"));
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("test eax, 1");
            self.line(format!("jz {lbl_skip}"));
            self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*2]"));
            self.line("mov [rdx + rcx*2], ax");
            self.raw(format!("{lbl_skip}:"));
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("shr eax, 1");
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
            self.line("inc ecx");
            self.line(format!("cmp ecx, {w}"));
            self.line(format!("jl {lbl}"));
        } else {
            let mv = self.get_vec_reg(mask, 1);
            let rm = self.vreg(mv);
            let mem = self.format_mem_addr(ptr, 0);
            self.line(format!("vmaskmovps {mem}, {rm}, {rv}"));
        }
        Ok(())
    }

    fn emit_vgather_masked(
        &mut self,
        dst: ValueId,
        ptr: ValueId,
        off: ValueId,
        mask: ValueId,
        fb: ValueId,
        elem: ScalarType,
        sp: crate::ast::Span,
    ) -> Result<(), LangError> {
        if elem.size_bytes() > 4 {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!("x86-64 vgather_masked requires 8/16/32-bit type, got '{elem}'"),
            ));
        }
        let val_ty = elem.value_type();
        let dv = self.dst_vec_reg(dst, 2);
        let ov = self.get_vec_reg(off, 1);
        let (rd, ro) = (self.vreg(dv), self.vreg(ov));
        let mov_int = self.vmov_int();
        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ro}"));
        self.emit_broadcast_scalar_val(0, fb, val_ty);
        let r0 = self.vreg(0);
        self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {r0}"));
        let _ = self.load_mask_bitmask(mask, 0);
        self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        let _ = self.load_scalar_into(ptr, 0, true);
        self.line(format!("mov [rbp - {SLOT_TMP1}], rax"));
        let lbl = self.new_label("gather");
        let lbl_skip = self.new_label("gather_skip");
        let w = self.width();
        self.line("xor ecx, ecx");
        self.raw(format!("{lbl}:"));
        self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
        self.line("test eax, 1");
        self.line(format!("jz {lbl_skip}"));
        self.line(format!("mov rax, [rbp - {SLOT_TMP1}]"));
        self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
        match elem {
            ScalarType::U8 | ScalarType::Bool => {
                self.line("movzx eax, byte ptr [rax + rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            ScalarType::I8 => {
                self.line("movsx eax, byte ptr [rax + rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            ScalarType::F16 => {
                self.line("movzx eax, word ptr [rax + rdx]");
                self.line("vmovd xmm0, eax");
                self.line("vcvtph2ps xmm0, xmm0");
                self.line(format!("vmovss [rbp - {SLOT_GATHER_VAL} + rcx*4], xmm0"));
            }
            ScalarType::BF16 => {
                self.line("movzx eax, word ptr [rax + rdx]");
                self.line("shl eax, 16");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            ScalarType::U16 => {
                self.line("movzx eax, word ptr [rax + rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            ScalarType::I16 => {
                self.line("movsx eax, word ptr [rax + rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            _ => {
                self.line("mov eax, [rax + rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
        }
        self.raw(format!("{lbl_skip}:"));
        self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
        self.line("shr eax, 1");
        self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        self.line("inc ecx");
        self.line(format!("cmp ecx, {w}"));
        self.line(format!("jl {lbl}"));
        self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
        self.store_vec_from(dst, dv);
        Ok(())
    }

    fn emit_vscatter_masked(
        &mut self,
        ptr: ValueId,
        off: ValueId,
        val: ValueId,
        mask: ValueId,
        elem: ScalarType,
        sp: crate::ast::Span,
    ) -> Result<(), LangError> {
        if elem.size_bytes() > 4 {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!("x86-64 vscatter_masked requires 8/16/32-bit type, got '{elem}'"),
            ));
        }
        let ov = self.get_vec_reg(off, 1);
        let vv = self.get_vec_reg(val, 3);
        let (ro, rv) = (self.vreg(ov), self.vreg(vv));
        let mov_int = self.vmov_int();
        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {ro}"));
        if elem.size_bytes() == 2 {
            self.emit_narrow_half_x86(0, vv, elem);
            let rh = self.half_vreg(0);
            let mov16 = if self.is_avx512() { "vmovdqu16" } else { "vmovdqu" };
            self.line(format!("{mov16} [rbp - {SLOT_GATHER_VAL}], {rh}"));
        } else {
            self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
        }
        let _ = self.load_mask_bitmask(mask, 0);
        self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        let _ = self.load_scalar_into(ptr, 0, true);
        self.line(format!("mov [rbp - {SLOT_TMP1}], rax"));
        let lbl = self.new_label("scatter");
        let lbl_skip = self.new_label("scatter_skip");
        let w = self.width();
        self.line("xor ecx, ecx");
        self.raw(format!("{lbl}:"));
        self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
        self.line("test eax, 1");
        self.line(format!("jz {lbl_skip}"));
        self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
        self.line(format!("add rdx, [rbp - {SLOT_TMP1}]"));
        if elem.size_bytes() == 1 {
            self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
            self.line("mov [rdx], al");
        } else if elem.size_bytes() == 2 {
            self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*2]"));
            self.line("mov [rdx], ax");
        } else {
            self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
            self.line("mov [rdx], eax");
        }
        self.raw(format!("{lbl_skip}:"));
        self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
        self.line("shr eax, 1");
        self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        self.line("inc ecx");
        self.line(format!("cmp ecx, {w}"));
        self.line(format!("jl {lbl}"));
        Ok(())
    }

    fn emit_vgather_masked_wide(
        &mut self,
        dst: ValueId,
        ptr: ValueId,
        off_lo: ValueId,
        off_hi: ValueId,
        mask: ValueId,
        fb: ValueId,
        elem: ScalarType,
    ) -> Result<(), LangError> {
        let val_ty = elem.value_type();
        let dv = self.dst_vec_reg(dst, 2);
        let lov = self.get_vec_reg(off_lo, 1);
        let hiv = self.get_vec_reg(off_hi, 3);
        let (rd, rlo, rhi) = (self.vreg(dv), self.vreg(lov), self.vreg(hiv));
        let mov_int = self.vmov_int();
        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {rlo}"));
        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF_HI}], {rhi}"));
        self.emit_broadcast_scalar_val(0, fb, val_ty);
        let r0 = self.vreg(0);
        self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {r0}"));
        let _ = self.load_mask_bitmask(mask, 0);
        self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        let _ = self.load_scalar_into(ptr, 0, true);
        self.line(format!("mov [rbp - {SLOT_TMP1}], rax"));
        let lbl = self.new_label("wgather");
        let lbl_skip = self.new_label("wgather_skip");
        let w = self.width();
        self.line("xor ecx, ecx");
        self.raw(format!("{lbl}:"));
        self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
        self.line("test eax, 1");
        self.line(format!("jz {lbl_skip}"));
        self.line(format!("mov eax, [rbp - {SLOT_GATHER_OFF_HI} + rcx*4]"));
        self.line("shl rax, 32");
        self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
        self.line("or rdx, rax");
        self.line(format!("add rdx, [rbp - {SLOT_TMP1}]"));
        match elem {
            ScalarType::U8 | ScalarType::Bool => {
                self.line("movzx eax, byte ptr [rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            ScalarType::I8 => {
                self.line("movsx eax, byte ptr [rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            ScalarType::F16 => {
                self.line("movzx eax, word ptr [rdx]");
                self.line("vmovd xmm0, eax");
                self.line("vcvtph2ps xmm0, xmm0");
                self.line(format!("vmovss [rbp - {SLOT_GATHER_VAL} + rcx*4], xmm0"));
            }
            ScalarType::BF16 => {
                self.line("movzx eax, word ptr [rdx]");
                self.line("shl eax, 16");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            ScalarType::U16 => {
                self.line("movzx eax, word ptr [rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            ScalarType::I16 => {
                self.line("movsx eax, word ptr [rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
            _ => {
                self.line("mov eax, [rdx]");
                self.line(format!("mov [rbp - {SLOT_GATHER_VAL} + rcx*4], eax"));
            }
        }
        self.raw(format!("{lbl_skip}:"));
        self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
        self.line("shr eax, 1");
        self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        self.line("inc ecx");
        self.line(format!("cmp ecx, {w}"));
        self.line(format!("jl {lbl}"));
        self.line(format!("vmovups {rd}, [rbp - {SLOT_GATHER_VAL}]"));
        self.store_vec_from(dst, dv);
        Ok(())
    }

    fn emit_vscatter_masked_wide(
        &mut self,
        ptr: ValueId,
        off_lo: ValueId,
        off_hi: ValueId,
        val: ValueId,
        mask: ValueId,
        elem: ScalarType,
    ) -> Result<(), LangError> {
        let lov = self.get_vec_reg(off_lo, 1);
        let hiv = self.get_vec_reg(off_hi, 2);
        let vv = self.get_vec_reg(val, 3);
        let (rlo, rhi, rv) = (self.vreg(lov), self.vreg(hiv), self.vreg(vv));
        let mov_int = self.vmov_int();
        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF}], {rlo}"));
        self.line(format!("{mov_int} [rbp - {SLOT_GATHER_OFF_HI}], {rhi}"));
        if elem.size_bytes() == 2 {
            self.emit_narrow_half_x86(0, vv, elem);
            let rh = self.half_vreg(0);
            let mov16 = if self.is_avx512() { "vmovdqu16" } else { "vmovdqu" };
            self.line(format!("{mov16} [rbp - {SLOT_GATHER_VAL}], {rh}"));
        } else {
            self.line(format!("vmovups [rbp - {SLOT_GATHER_VAL}], {rv}"));
        }
        let _ = self.load_mask_bitmask(mask, 0);
        self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        let _ = self.load_scalar_into(ptr, 0, true);
        self.line(format!("mov [rbp - {SLOT_TMP1}], rax"));
        let lbl = self.new_label("wscatter");
        let lbl_skip = self.new_label("wscatter_skip");
        let w = self.width();
        self.line("xor ecx, ecx");
        self.raw(format!("{lbl}:"));
        self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
        self.line("test eax, 1");
        self.line(format!("jz {lbl_skip}"));
        self.line(format!("mov eax, [rbp - {SLOT_GATHER_OFF_HI} + rcx*4]"));
        self.line("shl rax, 32");
        self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
        self.line("or rdx, rax");
        self.line(format!("add rdx, [rbp - {SLOT_TMP1}]"));
        if elem.size_bytes() == 1 {
            self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
            self.line("mov [rdx], al");
        } else if elem.size_bytes() == 2 {
            self.line(format!("movzx eax, word ptr [rbp - {SLOT_GATHER_VAL} + rcx*2]"));
            self.line("mov [rdx], ax");
        } else {
            self.line(format!("mov eax, [rbp - {SLOT_GATHER_VAL} + rcx*4]"));
            self.line("mov [rdx], eax");
        }
        self.raw(format!("{lbl_skip}:"));
        self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
        self.line("shr eax, 1");
        self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        self.line("inc ecx");
        self.line(format!("cmp ecx, {w}"));
        self.line(format!("jl {lbl}"));
        Ok(())
    }

    fn emit_vload4(
        &mut self,
        ptr: ValueId,
        off: Option<ValueId>,
        mask: Option<ValueId>,
        fb: Option<ValueId>,
        elem: ScalarType,
    ) {
        let bufs = [SLOT_VEC4_0, SLOT_VEC4_1, SLOT_VEC4_2, SLOT_VEC4_3];
        if let Some(ov_id) = off {
            let ov = self.get_vec_reg(ov_id, 0);
            let ro = self.vreg(ov);
            self.line(format!("vmovups [rbp - {SLOT_GATHER_OFF}], {ro}"));
        }
        if let Some(fb_id) = fb {
            self.emit_broadcast_scalar_val(0, fb_id, elem.value_type());
            let r0 = self.vreg(0);
            for b in bufs {
                self.line(format!("vmovups [rbp - {b}], {r0}"));
            }
        }
        if let Some(m_id) = mask {
            let _ = self.load_mask_bitmask(m_id, 0);
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        }
        let _ = self.load_scalar_into(ptr, 0, true);
        self.line(format!("mov [rbp - {SLOT_TMP1}], rax"));

        let lbl = self.new_label("vld4");
        let lbl_skip = self.new_label("vld4_skip");
        let w = self.width();
        self.line("xor ecx, ecx");
        self.raw(format!("{lbl}:"));
        if mask.is_some() {
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("test eax, 1");
            self.line(format!("jz {lbl_skip}"));
        }
        if off.is_some() {
            self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
        } else {
            self.line("mov rdx, rcx");
            self.line("shl rdx, 4");
        }
        self.line(format!("add rdx, [rbp - {SLOT_TMP1}]"));
        for (k, &b) in bufs.iter().enumerate() {
            self.line(format!("mov eax, [rdx + {}]", k * 4));
            self.line(format!("mov [rbp - {b} + rcx*4], eax"));
        }
        if mask.is_some() {
            self.raw(format!("{lbl_skip}:"));
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("shr eax, 1");
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        }
        self.line("inc ecx");
        self.line(format!("cmp ecx, {w}"));
        self.line(format!("jl {lbl}"));
    }

    fn emit_vstore4(
        &mut self,
        ptr: ValueId,
        off: Option<ValueId>,
        vals: [ValueId; 4],
        mask: Option<ValueId>,
        _elem: ScalarType,
    ) {
        let bufs = [SLOT_VEC4_0, SLOT_VEC4_1, SLOT_VEC4_2, SLOT_VEC4_3];
        if let Some(ov_id) = off {
            let ov = self.get_vec_reg(ov_id, 0);
            let ro = self.vreg(ov);
            self.line(format!("vmovups [rbp - {SLOT_GATHER_OFF}], {ro}"));
        }
        for (k, &b) in bufs.iter().enumerate() {
            let vv = self.get_vec_reg(vals[k], 0);
            let rv = self.vreg(vv);
            self.line(format!("vmovups [rbp - {b}], {rv}"));
        }
        if let Some(m_id) = mask {
            let _ = self.load_mask_bitmask(m_id, 0);
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        }
        let _ = self.load_scalar_into(ptr, 0, true);
        self.line(format!("mov [rbp - {SLOT_TMP1}], rax"));

        let lbl = self.new_label("vst4");
        let lbl_skip = self.new_label("vst4_skip");
        let w = self.width();
        self.line("xor ecx, ecx");
        self.raw(format!("{lbl}:"));
        if mask.is_some() {
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("test eax, 1");
            self.line(format!("jz {lbl_skip}"));
        }
        if off.is_some() {
            self.line(format!("mov edx, [rbp - {SLOT_GATHER_OFF} + rcx*4]"));
        } else {
            self.line("mov rdx, rcx");
            self.line("shl rdx, 4");
        }
        self.line(format!("add rdx, [rbp - {SLOT_TMP1}]"));
        for (k, &b) in bufs.iter().enumerate() {
            self.line(format!("mov eax, [rbp - {b} + rcx*4]"));
            self.line(format!("mov [rdx + {}], eax", k * 4));
        }
        if mask.is_some() {
            self.raw(format!("{lbl_skip}:"));
            self.line(format!("mov eax, [rbp - {SLOT_TMP0}]"));
            self.line("shr eax, 1");
            self.line(format!("mov [rbp - {SLOT_TMP0}], eax"));
        }
        self.line("inc ecx");
        self.line(format!("cmp ecx, {w}"));
        self.line(format!("jl {lbl}"));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_inline_asm(
        &mut self,
        input_names: &[String],
        inputs: &[ValueId],
        inout_names: &[String],
        inouts: &[ValueId],
        scratch_s: u32,
        scratch_v: u32,
        raw_asm: &str,
        sp: crate::ast::Span,
    ) -> Result<(), LangError> {
        let mut placeholders: HashMap<String, String> = HashMap::new();
        let mut used_gprs: Vec<u16> = self.ra.used_scalar_regs.clone();
        let mut used_vecs: Vec<u16> = self.ra.used_vec_regs.clone();
        let max_v = if self.is_avx512() { 32u16 } else { 16u16 };

        let pick_free_gpr = |used: &mut Vec<u16>| -> Result<u16, LangError> {
            for &g in SCALAR_GPRS.iter().chain(&[0u16, 1, 2]) {
                if !used.contains(&g) {
                    used.push(g);
                    return Ok(g);
                }
            }
            Err(LangError::new(
                sp.line,
                sp.col,
                "out of GPRs in x86-64 @asm block",
            ))
        };
        let pick_free_vec = |used: &mut Vec<u16>| -> Result<u16, LangError> {
            for v in (4..max_v).chain(0..4) {
                if !used.contains(&v) {
                    used.push(v);
                    return Ok(v);
                }
            }
            Err(LangError::new(
                sp.line,
                sp.col,
                "out of vector registers in x86-64 @asm block",
            ))
        };

        let mut inout_writebacks: Vec<(ValueId, u16, bool)> = Vec::new();
        let mut temp_vec_writebacks: Vec<(ValueId, u16)> = Vec::new();

        for (nm, &val) in input_names
            .iter()
            .zip(inputs.iter())
            .chain(inout_names.iter().zip(inouts.iter()))
        {
            let is_inout = inout_names.contains(nm);
            let ty = self.m.val_ty(val);
            if ty.is_vec() {
                let v = match self.loc(val) {
                    PhysLoc::Reg(RegClass::Vec, r) => r,
                    _ => {
                        let fv = pick_free_vec(&mut used_vecs)?;
                        let _ = self.get_vec_reg(val, fv);
                        if is_inout {
                            temp_vec_writebacks.push((val, fv));
                        }
                        fv
                    }
                };
                placeholders.insert(nm.clone(), self.vreg(v));
            } else {
                let wide = self.is_64bit_scalar(ty);
                let g = match self.loc(val) {
                    PhysLoc::Reg(RegClass::Scalar, r) => r,
                    _ => {
                        let fg = pick_free_gpr(&mut used_gprs)?;
                        let _ = self.load_scalar_into(val, fg, wide);
                        if is_inout {
                            inout_writebacks.push((val, fg, wide));
                        }
                        fg
                    }
                };
                placeholders.insert(
                    nm.clone(),
                    if wide {
                        gpr64(g).to_owned()
                    } else {
                        gpr32(g).to_owned()
                    },
                );
            }
        }

        for i in 0..scratch_s {
            let g = pick_free_gpr(&mut used_gprs)?;
            placeholders.insert(format!("_s{i}"), gpr32(g).to_owned());
            placeholders.insert(format!("_s{i}_64"), gpr64(g).to_owned());
        }
        for i in 0..scratch_v {
            let v = pick_free_vec(&mut used_vecs)?;
            placeholders.insert(format!("_v{i}"), self.vreg(v));
        }

        let expanded = expand_asm_placeholders(raw_asm, &placeholders, sp)?;
        self.raw("    ; --- @asm handover ---");
        for l in expanded.lines() {
            let trimmed = l.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.ends_with(':') {
                self.raw(trimmed);
            } else {
                self.line(trimmed);
            }
        }
        self.raw("    ; --- end @asm ---");

        for (val, g, wide) in inout_writebacks {
            self.store_scalar_from(val, g, wide);
        }
        for (val, v) in temp_vec_writebacks {
            self.store_vec_from(val, v);
        }
        Ok(())
    }

    fn assemble_full(&self) -> String {
        let mut out = String::with_capacity(self.body_out.len() + 1024);
        let _ = writeln!(out, "; Generated by spasm-lang (.spcl -> SSA IR -> x86-64 .spasm)");
        let _ = writeln!(
            out,
            "; kernel {} (kernarg_size={}, W={}, gprs={}, spills={}s/{}v)",
            self.m.kernel_name,
            self.m.kernarg_size,
            self.width(),
            self.ra.used_scalar_regs.len(),
            self.ra.num_scalar_spills,
            self.ra.num_vec_spills
        );
        let _ = writeln!(out, ".arch {}\n", self.arch.model());

        let _ = writeln!(out, "    push rbp");
        let _ = writeln!(out, "    mov rbp, rsp");
        for &r in CALLEE_SAVED_GPRS {
            let _ = writeln!(out, "    push {}", gpr64(r));
        }
        let _ = writeln!(out, "    sub rsp, {}", self.frame_size);
        let _ = writeln!(out, "    mov [rbp - {SLOT_KERNARG}], rdi");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GIDX}], esi");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GIDY}], edx");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GIDZ}], ecx");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GDIMX}], r8d");
        let _ = writeln!(out, "    mov [rbp - {SLOT_GDIMY}], r9d");

        if self.uses_lane_id {
            let w = self.width();
            for lane in 0..w {
                let off = SLOT_LANE_VEC - lane * 4;
                let _ = writeln!(out, "    mov dword ptr [rbp - {off}], {lane}");
            }
        }

        for &(bits, v_idx) in &self.hoisted_const_list {
            let rv = self.vreg(v_idx);
            let _ = writeln!(out, "    mov eax, 0x{bits:08x}");
            if self.is_avx512() {
                let _ = writeln!(out, "    vpbroadcastd {rv}, eax");
            } else {
                let _ = writeln!(out, "    vmovd xmm{v_idx}, eax");
                let _ = writeln!(out, "    vbroadcastss {rv}, xmm{v_idx}");
            }
        }

        let body = peephole_x86_body(&self.body_out, self.is_avx512());
        out.push_str(&body);

        let _ = writeln!(out, ".L_epilogue:");
        if self.is_avx2() || self.is_avx512() {
            let _ = writeln!(out, "    vzeroupper");
        }
        let _ = writeln!(out, "    add rsp, {}", self.frame_size);
        for &r in CALLEE_SAVED_GPRS.iter().rev() {
            let _ = writeln!(out, "    pop {}", gpr64(r));
        }
        let _ = writeln!(out, "    pop rbp");
        let _ = writeln!(out, "    ret");
        out
    }
}

fn is_gpr32_name(s: &str) -> bool {
    matches!(
        s,
        "eax"
            | "ecx"
            | "edx"
            | "ebx"
            | "esi"
            | "edi"
            | "r8d"
            | "r9d"
            | "r10d"
            | "r11d"
            | "r12d"
            | "r13d"
            | "r14d"
            | "r15d"
    )
}

fn parse_two_op<'a>(trimmed: &'a str) -> Option<(&'a str, &'a str, &'a str)> {
    let (mnem, rest) = trimmed.split_once(' ')?;
    let (dst, src) = rest.split_once(',')?;
    Some((mnem.trim(), dst.trim(), src.trim()))
}

fn is_rbp_slot(op: &str) -> bool {
    op.starts_with("[rbp - ") && op.ends_with(']') && !op.contains('+') && !op.contains('*')
}

/// Straight-line basic-block peephole pass on emitted x86-64 assembly:
/// - Drops self-moves (`mov r, r`, `vmovups z, z`, `vmovdqu32 z, z`).
/// - Drops redundant immediate spill reloads (`mov [rbp - N], r` -> `mov r, [rbp - N]`)
///   and dead spill self-copies (`mov r, [rbp - N]` -> `mov [rbp - N], r`), including `vmovups`/`vmovss`.
/// - Forwards a just-spilled 32-bit GPR directly into AVX-512 `vpbroadcastd` (even across `kmovw`),
///   avoiding stack store-to-load forwarding stalls.
fn peephole_x86_body(body: &str, is_avx512: bool) -> String {
    let mut kept: Vec<String> = Vec::with_capacity(body.lines().count());
    let mut in_asm = false;
    // Track exact previous kept instruction for straight-line spill pairs:
    // (op_kind, reg, slot, is_store)
    let mut last_mem: Option<(&'static str, String, String, bool)> = None;
    // Track last 32-bit GPR spilled to [rbp - N] if still live across at most a `kmovw`
    let mut last_gpr32_spill: Option<(String, String)> = None; // (slot, reg32)

    for raw_line in body.lines() {
        let trimmed = raw_line.trim();
        if trimmed == "; --- @asm ---" {
            in_asm = true;
            last_mem = None;
            last_gpr32_spill = None;
            kept.push(raw_line.to_string());
            continue;
        }
        if trimmed == "; --- end @asm ---" {
            in_asm = false;
            last_mem = None;
            last_gpr32_spill = None;
            kept.push(raw_line.to_string());
            continue;
        }
        if in_asm || trimmed.is_empty() || trimmed.starts_with(';') {
            kept.push(raw_line.to_string());
            continue;
        }
        if trimmed.ends_with(':') {
            last_mem = None;
            last_gpr32_spill = None;
            kept.push(raw_line.to_string());
            continue;
        }

        if let Some((mnem, dst, src)) = parse_two_op(trimmed) {
            // 1) Self-move elimination
            if matches!(mnem, "mov" | "vmovups" | "vmovdqu32" | "vmovdqu" | "vmovss")
                && dst == src
            {
                continue;
            }

            // 2) AVX-512 spill-to-vpbroadcastd forwarding (avoids 5-cycle store-forwarding stall)
            if is_avx512 && mnem == "vpbroadcastd" && is_rbp_slot(src) {
                if let Some((ref slot, ref r32)) = last_gpr32_spill {
                    if slot == src {
                        let new_line = format!("    vpbroadcastd {dst}, {r32}");
                        kept.push(new_line);
                        last_mem = None;
                        // r32 is still unmodified, keep last_gpr32_spill valid
                        continue;
                    }
                }
            }

            // 3) Consecutive spill store/reload & reload/self-store elimination
            let mem_kind: Option<&'static str> = match mnem {
                "mov" => Some("mov"),
                "vmovups" => Some("vmovups"),
                "vmovss" => Some("vmovss"),
                _ => None,
            };
            if let Some(kind) = mem_kind {
                if is_rbp_slot(dst) && !src.starts_with('[') {
                    // Store: kind [rbp - N], reg
                    if let Some((lk, ref lr, ref ls, l_is_store)) = last_mem {
                        if lk == kind && !l_is_store && lr == src && ls == dst {
                            // Dead `load reg, [slot]` followed immediately by `store [slot], reg`
                            continue;
                        }
                    }
                    last_mem = Some((kind, src.to_string(), dst.to_string(), true));
                    last_gpr32_spill = if kind == "mov" && is_gpr32_name(src) {
                        Some((dst.to_string(), src.to_string()))
                    } else {
                        None
                    };
                    kept.push(raw_line.to_string());
                    continue;
                } else if !dst.starts_with('[') && is_rbp_slot(src) {
                    // Load: kind reg, [rbp - N]
                    if let Some((lk, ref lr, ref ls, l_is_store)) = last_mem {
                        if lk == kind && l_is_store && lr == dst && ls == src {
                            // Redundant reload immediately after `store [slot], reg`
                            continue;
                        }
                    }
                    last_mem = Some((kind, dst.to_string(), src.to_string(), false));
                    last_gpr32_spill = None;
                    kept.push(raw_line.to_string());
                    continue;
                }
            }

            // Allow `kmovw k1, ...` to preserve `last_gpr32_spill` (kmovw never modifies GPRs or memory)
            if mnem == "kmovw" {
                last_mem = None;
                kept.push(raw_line.to_string());
                continue;
            }
        }

        last_mem = None;
        last_gpr32_spill = None;
        kept.push(raw_line.to_string());
    }

    let mut out = String::with_capacity(body.len());
    for l in kept {
        out.push_str(&l);
        out.push('\n');
    }
    out
}
