//! IR-based `.spcl` -> NVIDIA Turing (`sm_75`) SASS lowering.
//!
//! Consumes the shared optimized SSA IR (`ir.rs` + `opt.rs`) and multi-width linear-scan
//! register allocator (`regalloc.rs`), emitting `.spasm` Turing `sm_75` SASS text that
//! assembles via `spasm_isa::nv::asm` with automatic stall-count, dependency-barrier,
//! basic-block instruction scheduling, and operand `.reuse` hints.
//!
//! Warp / Register conventions (Warp32, `W = 32`):
//!
//! **Uniform Datapath (`UR0..UR62`, `URZ=63`, `UP0..UP6`):**
//! - `UR0`:     `gid.x` (`S2UR UR0, SR_CTAID.X`, when used).
//! - `UR1`:     `gid.y` (`S2UR UR1, SR_CTAID.Y`, when used).
//! - `UR2`:     `gid.z` (`S2UR UR2, SR_CTAID.Z`, when used).
//! - `UR3`:     `wave_id` (`SR_TID.X >> 5`, when `num_waves > 1` and `wave_id()` is used).
//! - `UR4:UR5`: even-aligned uniform scratch pair.
//! - `UR6:UR7`: even-aligned uniform scratch pair.
//! - `UR8:UR9`: even-aligned uniform scratch pair.
//! - `UR10..UR61`: linear-scan allocated uniform registers (`RegClass::Scalar`: pointers
//!   as 2-aligned pairs, uniform integers/bools, and uniform kernel params loaded once via
//!   `ULDC.32`/`ULDC.64`). Automatically falls back to vector GPRs if a kernel spills `UR`.
//! - `UP0`, `UP1`, `UP2`: scratch uniform predicates.
//!
//! **Vector Datapath (`R0..R247`, `RZ=255`, `P0..P6`):**
//! - `R0`:     `lane_id` (`0..31`, loaded via `S2R R0, SR_LANEID` when needed).
//! - `R1`:     internal scratch GPR (`t1`).
//! - `R2:R3`:  even-aligned internal scratch 64-bit pair (`t2`, `t3`).
//! - `R4:R7`:  4-aligned internal scratch quad (`t4..t7`, `VStore4` pack & `Lut16B8`).
//! - `R8..R247`: linear-scan allocated vector GPRs (`RegClass::Vec`: per-lane values,
//!   scalar floats since Turing has no uniform FP ALU, masks, and 4-aligned `vload4` quads).
//! - `P0`, `P1`, `P2`: scratch vector predicates.

use crate::ast::{BinOp, ScalarType, Span, UnOp};
use crate::ir::*;
use crate::opt;
use crate::regalloc::{self, PhysLoc, RegAllocConfig, RegAllocResult, RegClass};
use crate::typeck::CheckedProgram;
use crate::LangError;
use spasm_isa::Arch;
use std::collections::HashMap;
use std::fmt::Write;

pub fn lower_to_nv(prog: &CheckedProgram, arch: Arch) -> Result<String, LangError> {
    let mut module = build_ir(prog, arch)?;
    opt::optimize(&mut module);
    if let Err(e) = module.verify() {
        return Err(LangError::new(
            0,
            0,
            format!("internal IR verification error: {e}"),
        ));
    }
    emit_nv_from_ir(&module)
}

/// Primary Turing register-class split: pointers and uniform integer/bool scalars go to
/// Turing's Uniform Datapath (`UR`), while scalar floats (`f32`/`f16`/`bf16`), per-lane
/// vectors, masks, and quads live in vector GPRs (`R`).
fn nv_class_of_split(ty: IrType) -> Option<RegClass> {
    match ty {
        IrType::Ptr(_) => Some(RegClass::Scalar),
        IrType::Scalar(s) => match s {
            ScalarType::F32 | ScalarType::F16 | ScalarType::BF16 => Some(RegClass::Vec),
            _ => Some(RegClass::Scalar),
        },
        IrType::Vec(_) | IrType::Mask | IrType::Quad(_) => Some(RegClass::Vec),
        IrType::Tuple | IrType::Void => None,
    }
}

/// Fallback class mapping when a kernel exceeds the 52-register `UR` pool.
fn nv_class_of_vec_only(ty: IrType) -> Option<RegClass> {
    match ty {
        IrType::Scalar(_) | IrType::Ptr(_) | IrType::Vec(_) | IrType::Mask | IrType::Quad(_) => {
            Some(RegClass::Vec)
        }
        IrType::Tuple | IrType::Void => None,
    }
}

fn nv_width_align_of(ty: IrType) -> (u16, u16) {
    match ty {
        IrType::Ptr(_) | IrType::Scalar(ScalarType::U64 | ScalarType::I64) => (2, 2),
        IrType::Quad(_) => (4, 4),
        _ => (1, 1),
    }
}

fn is_64bit_ty(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::Ptr(_) | IrType::Scalar(ScalarType::U64 | ScalarType::I64)
    )
}

#[derive(Clone, Copy)]
enum MemBase {
    UGpr(u8),
    Gpr(u8),
}

struct NvFolds {
    skip_alloc: Vec<bool>,
    /// Zero-cost aliases (`Ptr->Ptr Cast`, same-class `BitcastU32`, `BitcastF32`, `Splat`).
    folded_alias: HashMap<ValueId, ValueId>,
    /// Folded `Extract { src: quad, idx }` -> `(quad_val, lane_idx)`.
    folded_quad_extract: HashMap<ValueId, (ValueId, u8)>,
    /// Folded `PtrAdd`/`ByteOffset` with constant byte offset in `-0x7f_0000..=0x7f_0000`.
    folded_ptr: HashMap<ValueId, (ValueId, i32)>,
    /// Single-use 32-bit comparison folded directly into `Branch`, `Select`, or masked ops (`P0`).
    folded_pred_cmp: HashMap<ValueId, (BinOp, ValueId, ValueId)>,
    /// Folded `Add(base_idx, const_c)` consumed only by `SVLoadAt`/`SVStoreAt` -> `(base_idx, byte_disp)`.
    folded_smem_idx: HashMap<ValueId, (ValueId, i32)>,
    /// Single-use 32-bit vector `Mul(a, b)` folded into `Add(mul, c)` -> `IMAD R_d, R_a, R_b, R_c`.
    folded_imad: HashMap<ValueId, (ValueId, ValueId)>,
    /// Single-use 32-bit vector/mask bitwise op folded into an outer bitwise op -> 3-input `LOP3`.
    folded_lop3: HashMap<ValueId, (BinOp, ValueId, ValueId)>,
    /// Single-use 32-bit vector `Add(a, b)` folded into an outer `Add(inner, c)` -> 3-input `IADD3`.
    folded_iadd3: HashMap<ValueId, (ValueId, ValueId)>,
    /// Single-use `Neg(x)` folded into `Exp(Neg(x))` -> `FMUL -log2(e)` + `MUFU.EX2`.
    folded_exp_neg: HashMap<ValueId, ValueId>,
    /// Vector byte-permute fusion -> single `PRMT Rd, Ra, imm_sel, Rb` (None = `RZ`).
    folded_prmt: HashMap<ValueId, (ValueId, u32, Option<ValueId>)>,
}

fn analyze_nv_folds(
    m: &IrModule,
    class_of: fn(IrType) -> Option<RegClass>,
    alloc_scalar_params: bool,
) -> NvFolds {
    let n_vals = m.values.len();
    let rpo = m.rpo_blocks();
    let mut skip_alloc = vec![false; n_vals];
    let mut folded_alias: HashMap<ValueId, ValueId> = HashMap::new();
    let mut folded_quad_extract: HashMap<ValueId, (ValueId, u8)> = HashMap::new();
    let mut folded_ptr: HashMap<ValueId, (ValueId, i32)> = HashMap::new();

    let mut in_asm = vec![false; n_vals];
    let mut use_count = vec![0u32; n_vals];
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            inst.op.for_each_operand(|opv| {
                use_count[opv.0 as usize] = use_count[opv.0 as usize].saturating_add(1);
            });
            if let IrOp::InlineAsm { inputs, inouts, .. } = &inst.op {
                for &v in inputs.iter().chain(inouts.iter()) {
                    in_asm[v.0 as usize] = true;
                }
            }
        }
        b.term.for_each_operand(|opv| {
            use_count[opv.0 as usize] = use_count[opv.0 as usize].saturating_add(1);
        });
    }

    // 1) Skip allocation for constants, HW IDs, undef, unused/non-scalar params, quad extracts,
    //    and zero-cost aliases.
    //    Note: `Splat(s)` and `BitcastF32(s)` can cross `Scalar (UR) -> Vec (R)` at zero cost
    //    because Turing vector ALU instructions read `UR` directly in `src1`. Conversely,
    //    `BitcastU32(f32_scalar)` crosses `Vec (R) -> Scalar (UR)` and must NOT alias so it
    //    emits a single `R2UR` rather than repeating `R2UR` at every uniform use.
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            match inst.op {
                IrOp::Undef
                | IrOp::ConstInt(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstBool(_)
                | IrOp::Gid(_)
                | IrOp::Gdim(_)
                | IrOp::LaneId
                | IrOp::WaveId => {
                    skip_alloc[r] = true;
                }
                IrOp::Param(_) => {
                    let keep_in_ur = alloc_scalar_params
                        && use_count[r] > 0
                        && class_of(m.val_ty(res)) == Some(RegClass::Scalar);
                    if !keep_in_ur {
                        skip_alloc[r] = true;
                    }
                }
                IrOp::Extract { src, idx }
                    if matches!(m.val_ty(src), IrType::Quad(_)) && !in_asm[r] =>
                {
                    skip_alloc[r] = true;
                    folded_quad_extract.insert(res, (src, idx));
                }
                IrOp::Cast { src, to }
                    if !in_asm[r]
                        && class_of(to) == class_of(m.val_ty(src))
                        && match (m.val_ty(src), to) {
                            (IrType::Ptr(_), IrType::Ptr(_)) => true,
                            (IrType::Scalar(a), IrType::Scalar(b)) => {
                                a == b
                                    || ((a.is_int() || a == ScalarType::Bool)
                                        && (b.is_int() || b == ScalarType::Bool)
                                        && !a.is_64bit()
                                        && !b.is_64bit())
                            }
                            (IrType::Vec(a), IrType::Vec(b)) => {
                                a == b
                                    || (a.is_int()
                                        && b.is_int()
                                        && !a.is_64bit()
                                        && !b.is_64bit())
                            }
                            _ => false,
                        } =>
                {
                    skip_alloc[r] = true;
                    folded_alias.insert(res, src);
                }
                IrOp::BitcastF32(src) | IrOp::Splat(src) if !in_asm[r] => {
                    skip_alloc[r] = true;
                    folded_alias.insert(res, src);
                }
                IrOp::BitcastU32(src)
                    if !in_asm[r] && class_of(m.val_ty(res)) == class_of(m.val_ty(src)) =>
                {
                    skip_alloc[r] = true;
                    folded_alias.insert(res, src);
                }
                _ => {}
            }
        }
    }

    // 2) Fold constant pointer offsets into `LDG.E`/`STG.E` signed 24-bit byte displacements
    //    when the resulting pointer is only consumed by memory instructions.
    let mut mem_ptr_only = vec![true; n_vals];
    let mut used_as_mem_ptr = vec![false; n_vals];
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            match &inst.op {
                IrOp::Load { ptr, .. }
                | IrOp::Store { ptr, .. }
                | IrOp::VLoad { ptr, .. }
                | IrOp::VLoadMasked { ptr, .. }
                | IrOp::VStore { ptr, .. }
                | IrOp::VStoreMasked { ptr, .. }
                | IrOp::VGatherMasked { ptr, .. }
                | IrOp::VScatterMasked { ptr, .. }
                | IrOp::VGatherMaskedWide { ptr, .. }
                | IrOp::VScatterMaskedWide { ptr, .. }
                | IrOp::VLoad4 { ptr, .. }
                | IrOp::VLoad4Masked { ptr, .. }
                | IrOp::VGather4Masked { ptr, .. }
                | IrOp::VStore4 { ptr, .. }
                | IrOp::VStore4Masked { ptr, .. }
                | IrOp::VScatter4Masked { ptr, .. } => {
                    used_as_mem_ptr[ptr.0 as usize] = true;
                }
                IrOp::Cast { src, to } if to.is_ptr() && m.val_ty(*src).is_ptr() => {}
                IrOp::PtrAdd { base, idx, .. } => {
                    if !matches!(
                        m.values[idx.0 as usize].origin,
                        ValueOrigin::Inst(ci) if matches!(m.insts[ci.0 as usize].op, IrOp::ConstInt(_))
                    ) {
                        mem_ptr_only[base.0 as usize] = false;
                    }
                }
                IrOp::ByteOffset { base, off } => {
                    if !matches!(
                        m.values[off.0 as usize].origin,
                        ValueOrigin::Inst(ci) if matches!(m.insts[ci.0 as usize].op, IrOp::ConstInt(_))
                    ) {
                        mem_ptr_only[base.0 as usize] = false;
                    }
                }
                other => {
                    other.for_each_operand(|opv| {
                        if m.val_ty(opv).is_ptr() {
                            mem_ptr_only[opv.0 as usize] = false;
                        }
                    });
                }
            }
        }
        b.term.for_each_operand(|opv| {
            if m.val_ty(opv).is_ptr() {
                mem_ptr_only[opv.0 as usize] = false;
            }
        });
    }

    let mut prop = true;
    while prop {
        prop = false;
        for &bb in &rpo {
            for &iid in &m.blocks[bb.0 as usize].insts {
                let inst = &m.insts[iid.0 as usize];
                let Some(res) = inst.result else { continue };
                let r = res.0 as usize;
                let base_opt = match inst.op {
                    IrOp::Cast { src, to } if to.is_ptr() && m.val_ty(src).is_ptr() => Some(src),
                    IrOp::PtrAdd { base, .. } | IrOp::ByteOffset { base, .. } => Some(base),
                    _ => None,
                };
                if let Some(base) = base_opt {
                    let bi = base.0 as usize;
                    if !mem_ptr_only[r] && mem_ptr_only[bi] {
                        mem_ptr_only[bi] = false;
                        prop = true;
                    }
                    if used_as_mem_ptr[r] && !used_as_mem_ptr[bi] {
                        used_as_mem_ptr[bi] = true;
                        prop = true;
                    }
                }
            }
        }
    }

    let get_const_int = |v: ValueId| -> Option<i64> {
        if let ValueOrigin::Inst(iid) = m.values[v.0 as usize].origin {
            if let IrOp::ConstInt(k) = m.insts[iid.0 as usize].op {
                return Some(k);
            }
        }
        None
    };

    const MAX_DISP: i64 = 0x7f_0000;
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            if !mem_ptr_only[r] || !used_as_mem_ptr[r] || in_asm[r] {
                continue;
            }
            let cand = match inst.op {
                IrOp::PtrAdd {
                    base,
                    idx,
                    elem_bytes,
                } => get_const_int(idx).and_then(|k| {
                    let b = (k as i128).checked_mul(elem_bytes as i128)?;
                    if (-MAX_DISP as i128..=MAX_DISP as i128).contains(&b) {
                        Some((base, b as i32))
                    } else {
                        None
                    }
                }),
                IrOp::ByteOffset { base, off } => get_const_int(off).and_then(|b| {
                    if (-MAX_DISP..=MAX_DISP).contains(&b) {
                        Some((base, b as i32))
                    } else {
                        None
                    }
                }),
                _ => None,
            };
            if let Some((mut base, mut disp)) = cand {
                loop {
                    if let Some(&a) = folded_alias.get(&base) {
                        base = a;
                    } else if let Some(&(b2, d2)) = folded_ptr.get(&base) {
                        if let Some(sum) = (disp as i64).checked_add(d2 as i64) {
                            if (-MAX_DISP..=MAX_DISP).contains(&sum) {
                                base = b2;
                                disp = sum as i32;
                                continue;
                            }
                        }
                        break;
                    } else {
                        break;
                    }
                }
                skip_alloc[r] = true;
                folded_ptr.insert(res, (base, disp));
            }
        }
    }

    // 3) Fold single-use 32-bit comparisons directly into predicate consumers (`Branch`,
    //    vector `Select`, masked memory ops, and mask reductions) so they emit `ISETP`/`FSETP P0`
    //    directly without materializing a 0/1 register via `SEL _, RZ, 1, !P0` + `ISETP.NE`.
    let mut pred_only = vec![true; n_vals];
    let mut used_as_pred = vec![false; n_vals];
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            match &inst.op {
                IrOp::Select { cond, t, f } => {
                    let is_vec_dst = inst
                        .result
                        .is_some_and(|r| class_of(m.val_ty(r)) == Some(RegClass::Vec));
                    if is_vec_dst {
                        used_as_pred[cond.0 as usize] = true;
                    } else {
                        pred_only[cond.0 as usize] = false;
                    }
                    pred_only[t.0 as usize] = false;
                    pred_only[f.0 as usize] = false;
                }
                IrOp::VLoadMasked { ptr, mask, fb, .. }
                | IrOp::VLoad4Masked { ptr, mask, fb, .. } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[ptr.0 as usize] = false;
                    pred_only[fb.0 as usize] = false;
                }
                IrOp::VGatherMasked {
                    ptr, off, mask, fb, ..
                }
                | IrOp::VGather4Masked {
                    ptr, off, mask, fb, ..
                } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[ptr.0 as usize] = false;
                    pred_only[off.0 as usize] = false;
                    pred_only[fb.0 as usize] = false;
                }
                IrOp::VGatherMaskedWide {
                    ptr,
                    off_lo,
                    off_hi,
                    mask,
                    fb,
                    ..
                } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[ptr.0 as usize] = false;
                    pred_only[off_lo.0 as usize] = false;
                    pred_only[off_hi.0 as usize] = false;
                    pred_only[fb.0 as usize] = false;
                }
                IrOp::VStoreMasked { ptr, val, mask, .. } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[ptr.0 as usize] = false;
                    pred_only[val.0 as usize] = false;
                }
                IrOp::VScatterMasked {
                    ptr,
                    off,
                    val,
                    mask,
                    ..
                } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[ptr.0 as usize] = false;
                    pred_only[off.0 as usize] = false;
                    pred_only[val.0 as usize] = false;
                }
                IrOp::VScatterMaskedWide {
                    ptr,
                    off_lo,
                    off_hi,
                    val,
                    mask,
                    ..
                } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[ptr.0 as usize] = false;
                    pred_only[off_lo.0 as usize] = false;
                    pred_only[off_hi.0 as usize] = false;
                    pred_only[val.0 as usize] = false;
                }
                IrOp::VStore4Masked {
                    ptr, vals, mask, ..
                } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[ptr.0 as usize] = false;
                    for &v in vals {
                        pred_only[v.0 as usize] = false;
                    }
                }
                IrOp::VScatter4Masked {
                    ptr,
                    off,
                    vals,
                    mask,
                    ..
                } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[ptr.0 as usize] = false;
                    pred_only[off.0 as usize] = false;
                    for &v in vals {
                        pred_only[v.0 as usize] = false;
                    }
                }
                IrOp::SVAtomicAdd {
                    idx, val, mask, ..
                } => {
                    used_as_pred[mask.0 as usize] = true;
                    pred_only[idx.0 as usize] = false;
                    pred_only[val.0 as usize] = false;
                }
                IrOp::MaskAny(mask) | IrOp::MaskCount(mask) | IrOp::MaskPrefixCount(mask) => {
                    used_as_pred[mask.0 as usize] = true;
                }
                other => {
                    other.for_each_operand(|opv| {
                        pred_only[opv.0 as usize] = false;
                    });
                }
            }
        }
        match &b.term {
            Terminator::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                used_as_pred[cond.0 as usize] = true;
                for &v in then_args.iter().chain(else_args.iter()) {
                    pred_only[v.0 as usize] = false;
                }
            }
            other => {
                other.for_each_operand(|opv| {
                    pred_only[opv.0 as usize] = false;
                });
            }
        }
    }

    let mut folded_pred_cmp: HashMap<ValueId, (BinOp, ValueId, ValueId)> = HashMap::new();
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            if use_count[r] != 1 || !pred_only[r] || !used_as_pred[r] || in_asm[r] || skip_alloc[r]
            {
                continue;
            }
            if let IrOp::Binary { op, lhs, rhs } = inst.op {
                let is_cmp = matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                );
                let lty = m.val_ty(lhs);
                if is_cmp && !is_64bit_ty(lty) && matches!(lty, IrType::Scalar(_) | IrType::Vec(_))
                {
                    skip_alloc[r] = true;
                    folded_pred_cmp.insert(res, (op, lhs, rhs));
                }
            }
        }
    }

    // 4) Fold `Add(base_idx, const_c)` consumed exclusively by `SVLoadAt`/`SVStoreAt` directly
    //    into the `LDS`/`STS` immediate byte displacement `[R_base.X4 + (base_off + c*4)]`.
    let mut smem_idx_only = vec![true; n_vals];
    let mut used_as_smem_idx = vec![false; n_vals];
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            match &inst.op {
                IrOp::SVLoadAt { idx, .. } | IrOp::SVLoad4At { idx, .. } => {
                    used_as_smem_idx[idx.0 as usize] = true;
                }
                IrOp::SVStoreAt { idx, val, .. } => {
                    used_as_smem_idx[idx.0 as usize] = true;
                    smem_idx_only[val.0 as usize] = false;
                }
                IrOp::SVStore4At { idx, vals, .. } => {
                    used_as_smem_idx[idx.0 as usize] = true;
                    for &v in vals {
                        smem_idx_only[v.0 as usize] = false;
                    }
                }
                other => {
                    other.for_each_operand(|opv| {
                        smem_idx_only[opv.0 as usize] = false;
                    });
                }
            }
        }
        b.term.for_each_operand(|opv| {
            smem_idx_only[opv.0 as usize] = false;
        });
    }
    let get_const_int_peel = |mut v: ValueId| -> Option<i64> {
        while let Some(&a) = folded_alias.get(&v) {
            v = a;
        }
        get_const_int(v)
    };
    let mut folded_smem_idx: HashMap<ValueId, (ValueId, i32)> = HashMap::new();
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            if !smem_idx_only[r] || !used_as_smem_idx[r] || in_asm[r] || skip_alloc[r] {
                continue;
            }
            if let IrOp::Binary {
                op: BinOp::Add,
                lhs,
                rhs,
            } = inst.op
            {
                let cand = if let Some(k) = get_const_int_peel(rhs) {
                    Some((lhs, k))
                } else {
                    get_const_int_peel(lhs).map(|k| (rhs, k))
                };
                if let Some((base, k)) = cand {
                    if let Some(disp) = (k as i128).checked_mul(4) {
                        if (-MAX_DISP as i128..=MAX_DISP as i128).contains(&disp) {
                            skip_alloc[r] = true;
                            folded_smem_idx.insert(res, (base, disp as i32));
                        }
                    }
                }
            }
        }
    }

    // 5) Fold single-use 32-bit vector `Mul(a, b)` into `Add(mul, c)` -> single `IMAD`,
    //    and single-use 32-bit vector `Add(a, b)` into `Add(add, c)` -> single 3-input `IADD3`.
    let mut folded_imad: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    let mut folded_iadd3: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    let mut has_fused_add = vec![false; n_vals];
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            if skip_alloc[r] || in_asm[r] {
                continue;
            }
            if let IrOp::Binary {
                op: BinOp::Add,
                lhs,
                rhs,
            } = inst.op
            {
                if !matches!(m.val_ty(res), IrType::Vec(ScalarType::I32 | ScalarType::U32)) {
                    continue;
                }
                let mut fused_mul = false;
                for cand in [lhs, rhs] {
                    let ci = cand.0 as usize;
                    if use_count[ci] == 1 && !in_asm[ci] && !skip_alloc[ci] {
                        if let ValueOrigin::Inst(miid) = m.values[ci].origin {
                            if let IrOp::Binary {
                                op: BinOp::Mul,
                                lhs: ml,
                                rhs: mr,
                            } = m.insts[miid.0 as usize].op
                            {
                                if matches!(
                                    m.val_ty(cand),
                                    IrType::Vec(ScalarType::I32 | ScalarType::U32)
                                ) {
                                    skip_alloc[ci] = true;
                                    has_fused_add[r] = true;
                                    folded_imad.insert(cand, (ml, mr));
                                    fused_mul = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if !fused_mul {
                    for cand in [lhs, rhs] {
                        let ci = cand.0 as usize;
                        if use_count[ci] == 1
                            && !in_asm[ci]
                            && !skip_alloc[ci]
                            && !has_fused_add[ci]
                        {
                            if let ValueOrigin::Inst(aiid) = m.values[ci].origin {
                                if let IrOp::Binary {
                                    op: BinOp::Add,
                                    lhs: al,
                                    rhs: ar,
                                } = m.insts[aiid.0 as usize].op
                                {
                                    if matches!(
                                        m.val_ty(cand),
                                        IrType::Vec(ScalarType::I32 | ScalarType::U32)
                                    ) {
                                        skip_alloc[ci] = true;
                                        has_fused_add[r] = true;
                                        folded_iadd3.insert(cand, (al, ar));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 5b) Fuse 32-bit vector byte-permute idioms into single `PRMT` instructions:
    //   - `(a >> 16) | (b << 16)` (u32)           -> `PRMT Rd, Ra, 0x5432, Rb`
    //   - `u16_val | (b << 16)` (u32)             -> `PRMT Rd, Ra, 0x5410, Rb`
    //   - `(x >> 8|16|24) & 0xff` (u32/i32)       -> `PRMT Rd, Rx, 0x777{1|2|3}, RZ`
    let mut folded_prmt: HashMap<ValueId, (ValueId, u32, Option<ValueId>)> = HashMap::new();
    let is_u16_zero_hi = |v: ValueId| -> bool {
        let mut cur = v;
        loop {
            if matches!(m.val_ty(cur), IrType::Vec(ScalarType::U16 | ScalarType::U8)) {
                return true;
            }
            if let Some(&src) = folded_alias.get(&cur) {
                cur = src;
                continue;
            }
            if let ValueOrigin::Inst(ii) = m.values[cur.0 as usize].origin {
                if let IrOp::Binary {
                    op: BinOp::BitAnd,
                    lhs,
                    rhs,
                } = m.insts[ii.0 as usize].op
                {
                    if get_const_int_peel(lhs) == Some(0xffff)
                        || get_const_int_peel(rhs) == Some(0xffff)
                    {
                        return true;
                    }
                }
            }
            return false;
        }
    };
    let match_const_shift =
        |v: ValueId, want_op: BinOp, want_sh: i64, skip: &[bool]| -> Option<ValueId> {
            let vi = v.0 as usize;
            if use_count[vi] != 1 || in_asm[vi] || skip[vi] {
                return None;
            }
            if let ValueOrigin::Inst(siid) = m.values[vi].origin {
                if let IrOp::Binary { op, lhs, rhs } = m.insts[siid.0 as usize].op {
                    if op == want_op && get_const_int_peel(rhs) == Some(want_sh) {
                        return Some(lhs);
                    }
                }
            }
            None
        };
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            if skip_alloc[r] || in_asm[r] {
                continue;
            }
            if let IrOp::Binary { op, lhs, rhs } = inst.op {
                if op == BinOp::BitOr && matches!(m.val_ty(res), IrType::Vec(ScalarType::U32)) {
                    let matched =
                        if let (Some(a), Some(b)) = (
                            match_const_shift(lhs, BinOp::Shr, 16, &skip_alloc),
                            match_const_shift(rhs, BinOp::Shl, 16, &skip_alloc),
                        ) {
                            if matches!(m.val_ty(a), IrType::Vec(ScalarType::U32)) {
                                skip_alloc[lhs.0 as usize] = true;
                                skip_alloc[rhs.0 as usize] = true;
                                Some((a, 0x5432u32, Some(b)))
                            } else {
                                None
                            }
                        } else if let (Some(a), Some(b)) = (
                            match_const_shift(rhs, BinOp::Shr, 16, &skip_alloc),
                            match_const_shift(lhs, BinOp::Shl, 16, &skip_alloc),
                        ) {
                            if matches!(m.val_ty(a), IrType::Vec(ScalarType::U32)) {
                                skip_alloc[lhs.0 as usize] = true;
                                skip_alloc[rhs.0 as usize] = true;
                                Some((a, 0x5432u32, Some(b)))
                            } else {
                                None
                            }
                        } else if let Some(b) = match_const_shift(rhs, BinOp::Shl, 16, &skip_alloc) {
                            if is_u16_zero_hi(lhs) {
                                skip_alloc[rhs.0 as usize] = true;
                                Some((lhs, 0x5410u32, Some(b)))
                            } else {
                                None
                            }
                        } else if let Some(b) = match_const_shift(lhs, BinOp::Shl, 16, &skip_alloc) {
                            if is_u16_zero_hi(rhs) {
                                skip_alloc[lhs.0 as usize] = true;
                                Some((rhs, 0x5410u32, Some(b)))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    if let Some(p) = matched {
                        folded_prmt.insert(res, p);
                        continue;
                    }
                }
                if op == BinOp::BitAnd
                    && matches!(m.val_ty(res), IrType::Vec(ScalarType::U32 | ScalarType::I32))
                {
                    let inner_opt = if get_const_int_peel(rhs) == Some(0xff) {
                        Some(lhs)
                    } else if get_const_int_peel(lhs) == Some(0xff) {
                        Some(rhs)
                    } else {
                        None
                    };
                    if let Some(inner) = inner_opt {
                        for (sh, sel) in [(8i64, 0x7771u32), (16, 0x7772), (24, 0x7773)] {
                            if let Some(x) = match_const_shift(inner, BinOp::Shr, sh, &skip_alloc) {
                                skip_alloc[inner.0 as usize] = true;
                                folded_prmt.insert(res, (x, sel, None));
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    // 6) Fold single-use 32-bit vector/mask bitwise op into an outer bitwise op -> single 3-input `LOP3`.
    let is_bit_op = |op: BinOp| {
        matches!(
            op,
            BinOp::BitAnd | BinOp::LogAnd | BinOp::BitOr | BinOp::LogOr | BinOp::BitXor
        )
    };
    let is_vec_bit_ty = |ty: IrType| {
        matches!(
            ty,
            IrType::Vec(ScalarType::I32 | ScalarType::U32 | ScalarType::Bool) | IrType::Mask
        )
    };
    let mut folded_lop3: HashMap<ValueId, (BinOp, ValueId, ValueId)> = HashMap::new();
    let mut has_fused_lop3 = vec![false; n_vals];
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            if skip_alloc[r] || in_asm[r] || !is_vec_bit_ty(m.val_ty(res)) || folded_prmt.contains_key(&res) {
                continue;
            }
            if let IrOp::Binary { op, lhs, rhs } = inst.op {
                if !is_bit_op(op) {
                    continue;
                }
                for cand in [lhs, rhs] {
                    let ci = cand.0 as usize;
                    if use_count[ci] == 1
                        && !in_asm[ci]
                        && !skip_alloc[ci]
                        && !has_fused_lop3[ci]
                        && is_vec_bit_ty(m.val_ty(cand))
                    {
                        if let ValueOrigin::Inst(liid) = m.values[ci].origin {
                            if let IrOp::Binary {
                                op: inner_op,
                                lhs: a,
                                rhs: b,
                            } = m.insts[liid.0 as usize].op
                            {
                                if is_bit_op(inner_op) {
                                    skip_alloc[ci] = true;
                                    has_fused_lop3[r] = true;
                                    folded_lop3.insert(cand, (inner_op, a, b));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 7) Fold single-use `Neg(x)` into `Exp(Neg(x))` -> `FMUL -log2(e)` + `MUFU.EX2`.
    let mut folded_exp_neg: HashMap<ValueId, ValueId> = HashMap::new();
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            if let (Some(res), &IrOp::UnaryMath { op: MathOp::Exp, src }) = (inst.result, &inst.op)
            {
                let si = src.0 as usize;
                if use_count[si] == 1 && !in_asm[si] && !skip_alloc[si] {
                    if let ValueOrigin::Inst(niid) = m.values[si].origin {
                        if let IrOp::Unary {
                            op: UnOp::Neg,
                            src: inner,
                        } = m.insts[niid.0 as usize].op
                        {
                            skip_alloc[si] = true;
                            folded_exp_neg.insert(res, inner);
                        }
                    }
                }
            }
        }
    }

    NvFolds {
        skip_alloc,
        folded_alias,
        folded_quad_extract,
        folded_ptr,
        folded_pred_cmp,
        folded_smem_idx,
        folded_imad,
        folded_lop3,
        folded_iadd3,
        folded_exp_neg,
        folded_prmt,
    }
}

fn emit_nv_from_ir(m: &IrModule) -> Result<String, LangError> {
    let rpo = m.rpo_blocks();

    let mut uses_gid = [false; 3];
    let mut uses_wave_id = false;
    let mut uses_lane_id = false;

    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            match m.insts[iid.0 as usize].op {
                IrOp::Gid(c) if (c as usize) < 3 => uses_gid[c as usize] = true,
                IrOp::WaveId => uses_wave_id = true,
                IrOp::LaneId
                | IrOp::MaskPrefixCount(_)
                | IrOp::Store { .. }
                | IrOp::SStore { .. }
                | IrOp::VLoad { .. }
                | IrOp::VLoadMasked { .. }
                | IrOp::VStore { .. }
                | IrOp::VStoreMasked { .. }
                | IrOp::VLoad4 { .. }
                | IrOp::VLoad4Masked { .. }
                | IrOp::VStore4 { .. }
                | IrOp::VStore4Masked { .. }
                | IrOp::SVLoad { .. }
                | IrOp::SVStore { .. } => uses_lane_id = true,
                IrOp::Gdim(_) => {
                    return Err(LangError::new(
                        m.insts[iid.0 as usize].span.line,
                        m.insts[iid.0 as usize].span.col,
                        "`gdim.x`/`gdim.y` is not passed in hardware registers on SM75; pass grid dimensions as kernel parameters",
                    ));
                }
                _ => {}
            }
        }
    }

    // Allocatable register pools:
    // - Uniform GPRs: UR10..UR61 (52 regs; leaves UR0..UR3 HW IDs and UR4..UR9 scratch pairs).
    // - Vector GPRs:  R8..R247 (240 regs; leaves R0 lane_id, R1..R7 scratch, respects 255 ceiling).
    let ugpr_pool: Vec<u16> = (10u16..62u16).collect();
    let gpr_pool: Vec<u16> = (8u16..248u16).collect();

    // Try split allocation with cached UR params first; fall back to uncached UR params, and
    // finally to unified vector GPR allocation if a kernel exceeds the 52-register UR pool.
    let (folds, ra, use_ur_mode) = {
        let f1 = analyze_nv_folds(m, nv_class_of_split, true);
        let cfg1 = RegAllocConfig {
            scalar_regs: &ugpr_pool,
            vec_regs: &gpr_pool,
            mask_regs: &[],
            class_of: nv_class_of_split,
            width_align_of: nv_width_align_of,
            vec_lru_bucket: Some((8, 2)),
        };
        let ra1 = regalloc::allocate(m, &cfg1, &f1.skip_alloc);
        if ra1.num_scalar_spills == 0 {
            (f1, ra1, true)
        } else {
            let f2 = analyze_nv_folds(m, nv_class_of_split, false);
            let ra2 = regalloc::allocate(m, &cfg1, &f2.skip_alloc);
            if ra2.num_scalar_spills == 0 {
                (f2, ra2, true)
            } else {
                let f3 = analyze_nv_folds(m, nv_class_of_vec_only, false);
                let cfg3 = RegAllocConfig {
                    scalar_regs: &[],
                    vec_regs: &gpr_pool,
                    mask_regs: &[],
                    class_of: nv_class_of_vec_only,
                    width_align_of: nv_width_align_of,
                    vec_lru_bucket: Some((8, 2)),
                };
                let ra3 = regalloc::allocate(m, &cfg3, &f3.skip_alloc);
                (f3, ra3, false)
            }
        }
    };

    if ra.num_vec_spills > 0 {
        return Err(LangError::new(
            0,
            0,
            format!(
                "kernel '{}' exceeded SM75 GPR budget ({} spills needed); reduce live registers or unroll factor",
                m.kernel_name, ra.num_vec_spills
            ),
        ));
    }

    let mut emitter = NvEmitter {
        m,
        ra,
        folds,
        use_ur_mode,
        uses_lane_id,
        out: String::with_capacity(4096),
        next_lbl: 0,
        asm_inout_locs: HashMap::new(),
        p0_cache: None,
        carry_up: 0,
    };

    emitter.raw(format!("; compiled from .spcl kernel `{}`", m.kernel_name));
    emitter.raw(".arch sm75");
    if m.lds_bytes > 0 {
        emitter.raw(format!(".lds {}", m.lds_bytes));
    }
    if m.kernarg_size > 0 {
        emitter.raw(format!(".kernarg {}", m.kernarg_size));
    }

    // Prologue: load requested hardware IDs into fixed registers (R0 for lane_id, UR0..UR3 for
    // uniform block/warp IDs).
    if uses_lane_id {
        emitter.line("S2R R0, SR_LANEID");
    }
    if uses_gid[0] {
        emitter.line("S2UR UR0, SR_CTAID.X");
    }
    if uses_gid[1] {
        emitter.line("S2UR UR1, SR_CTAID.Y");
    }
    if uses_gid[2] {
        emitter.line("S2UR UR2, SR_CTAID.Z");
    }
    if m.num_waves > 1 && uses_wave_id {
        emitter.line("S2R R1, SR_TID.X");
        emitter.line("SHF.R.U32.W R1, R1, 5, RZ");
        emitter.line("R2UR UR3, R1");
    }

    let order = emitter.ra.rpo.clone();
    for (idx, &bb) in order.iter().enumerate() {
        let next_bb = order.get(idx + 1).copied();
        if bb != m.entry {
            emitter.raw(format!("{}:", NvEmitter::bb_label(bb)));
        }
        let inst_ids = m.blocks[bb.0 as usize].insts.clone();
        for iid in inst_ids {
            let inst = m.insts[iid.0 as usize].clone();
            if let Some(r) = inst.result {
                if emitter.folds.skip_alloc[r.0 as usize] && !inst.op.is_side_effecting() {
                    continue;
                }
            }
            emitter.emit_inst(inst)?;
        }
        let term = m.blocks[bb.0 as usize].term.clone();
        emitter.emit_terminator(term, next_bb)?;
    }

    Ok(emitter.out)
}

struct NvEmitter<'a> {
    m: &'a IrModule,
    ra: RegAllocResult,
    folds: NvFolds,
    use_ur_mode: bool,
    uses_lane_id: bool,
    out: String,
    next_lbl: u32,
    asm_inout_locs: HashMap<(ValueId, u8), (bool, u8)>, // (is_64, base_gpr)
    /// Within a basic block, tracks if `P0` already holds `(v != 0)` so consecutive
    /// `SEL`/`@P0 LDG`/`@P0 STG` ops sharing the same mask skip redundant `ISETP.NE`.
    p0_cache: Option<ValueId>,
    /// Cycles 64-bit uniform carry predicates across `UP3..UP6` so independent 64-bit
    /// pointer increments (`UIADD3`/`UIADD3.X`) schedule in parallel without UP0 stalls.
    carry_up: u8,
}

impl<'a> NvEmitter<'a> {
    fn next_carry_up(&mut self) -> u8 {
        let p = 3 + (self.carry_up & 3);
        self.carry_up = self.carry_up.wrapping_add(1);
        p
    }
    fn raw(&mut self, s: impl AsRef<str>) {
        self.p0_cache = None;
        let _ = writeln!(self.out, "{}", s.as_ref());
    }

    fn line(&mut self, s: impl AsRef<str>) {
        let s = s.as_ref();
        if s.contains(" P0,") || s.contains("BRA ") || s == "EXIT" {
            self.p0_cache = None;
        }
        let _ = writeln!(self.out, "    {s}");
    }

    fn bb_label(bb: BlockId) -> String {
        format!("L_bb_{}", bb.0)
    }

    fn fresh_label(&mut self, pfx: &str) -> String {
        let id = self.next_lbl;
        self.next_lbl += 1;
        format!("L_{pfx}_{id}")
    }

    fn resolve_alias(&self, mut v: ValueId) -> ValueId {
        while let Some(&src) = self.folds.folded_alias.get(&v) {
            v = src;
        }
        v
    }

    fn const_int(&self, v: ValueId) -> Option<i64> {
        let v = self.resolve_alias(v);
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if let IrOp::ConstInt(k) = self.m.insts[iid.0 as usize].op {
                return Some(k);
            }
        }
        None
    }

    fn is_zero_const(&self, v: ValueId) -> bool {
        let v = self.resolve_alias(v);
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            match self.m.insts[iid.0 as usize].op {
                IrOp::ConstInt(0) | IrOp::ConstFloat(0) | IrOp::ConstBool(false) => return true,
                _ => {}
            }
        }
        false
    }

    fn is_scalar_loc(&self, v: ValueId) -> bool {
        matches!(self.ra.locs[v.0 as usize], PhysLoc::Reg(RegClass::Scalar, _))
    }

    fn is_vec_gpr_loc(&self, v: ValueId) -> bool {
        let v = self.resolve_alias(v);
        self.folds.folded_quad_extract.contains_key(&v)
            || matches!(self.ra.locs[v.0 as usize], PhysLoc::Reg(RegClass::Vec, _))
            || matches!(
                self.m.values[v.0 as usize].origin,
                ValueOrigin::Inst(iid) if matches!(self.m.insts[iid.0 as usize].op, IrOp::LaneId)
            )
    }

    fn dst_r32(&self, v: ValueId) -> u8 {
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Vec, r) => r as u8,
            other => panic!("expected 32-bit GPR for v{}, got {other:?}", v.0),
        }
    }

    fn dst_r64(&self, v: ValueId) -> u8 {
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Vec, r) => {
                debug_assert!(r % 2 == 0, "64-bit GPR pair R{r} must be even-aligned");
                r as u8
            }
            other => panic!("expected 64-bit GPR pair for v{}, got {other:?}", v.0),
        }
    }

    fn dst_quad(&self, v: ValueId) -> u8 {
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Vec, r) => {
                debug_assert!(r % 4 == 0, "128-bit GPR quad R{r} must be 4-aligned");
                r as u8
            }
            other => panic!("expected 128-bit GPR quad for v{}, got {other:?}", v.0),
        }
    }

    fn dst_ur32(&self, v: ValueId) -> u8 {
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Scalar, u) => u as u8,
            other => panic!("expected 32-bit UGPR for v{}, got {other:?}", v.0),
        }
    }

    fn dst_ur64(&self, v: ValueId) -> u8 {
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Scalar, u) => {
                debug_assert!(u % 2 == 0, "64-bit UGPR pair UR{u} must be even-aligned");
                u as u8
            }
            other => panic!("expected 64-bit UGPR pair for v{}, got {other:?}", v.0),
        }
    }

    fn fmt_reg(r: u8) -> String {
        if r == 255 {
            "RZ".to_owned()
        } else {
            format!("R{r}")
        }
    }

    fn fmt_ureg(u: u8) -> String {
        if u == 63 {
            "URZ".to_owned()
        } else {
            format!("UR{u}")
        }
    }

    /// Return a 32-bit vector ALU `src1` operand token (`R<n>`, `RZ`, `UR<n>`, `URZ`,
    /// `c[0][off]`, or `0x...`).
    fn alu_src32(&mut self, v: ValueId) -> String {
        let v = self.resolve_alias(v);
        if let Some(&(q, idx)) = self.folds.folded_quad_extract.get(&v) {
            let base = self.dst_quad(q);
            return format!("R{}", base + idx);
        }
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Vec, r) => return format!("R{r}"),
            PhysLoc::Reg(RegClass::Scalar, u) => return format!("UR{u}"),
            _ => {}
        }
        match self.m.values[v.0 as usize].origin {
            ValueOrigin::Inst(iid) => match self.m.insts[iid.0 as usize].op {
                IrOp::Undef => "RZ".to_owned(),
                IrOp::ConstInt(k) => {
                    let u = k as u32;
                    if u == 0 {
                        "RZ".to_owned()
                    } else {
                        format!("0x{u:x}")
                    }
                }
                IrOp::ConstFloat(bits) => {
                    if bits == 0 {
                        "RZ".to_owned()
                    } else {
                        format!("0x{bits:x}")
                    }
                }
                IrOp::ConstBool(b) => {
                    if b {
                        "1".to_owned()
                    } else {
                        "RZ".to_owned()
                    }
                }
                IrOp::Param(idx) => {
                    let off = self.m.params[idx as usize].offset;
                    format!("c[0][0x{off:x}]")
                }
                IrOp::LaneId => "R0".to_owned(),
                IrOp::WaveId => {
                    if self.m.num_waves > 1 {
                        "UR3".to_owned()
                    } else {
                        "RZ".to_owned()
                    }
                }
                IrOp::Gid(0) => "UR0".to_owned(),
                IrOp::Gid(1) => "UR1".to_owned(),
                IrOp::Gid(2) => "UR2".to_owned(),
                ref op => panic!("unexpected unallocated 32-bit value v{} ({op:?})", v.0),
            },
            ValueOrigin::BlockParam { .. } => {
                panic!("block param v{} missing register allocation", v.0)
            }
        }
    }

    /// Return a 32-bit uniform ALU `src1` operand token (`UR<n>`, `URZ`, or `0x...`),
    /// materializing `Param` via `ULDC.32` or vector GPR via `R2UR` into `scratch_u` if needed.
    fn ualu_src32(&mut self, v: ValueId, scratch_u: u8) -> String {
        let v = self.resolve_alias(v);
        if let Some(&(q, idx)) = self.folds.folded_quad_extract.get(&v) {
            let r = self.dst_quad(q) + idx;
            self.line(format!("R2UR UR{scratch_u}, R{r}"));
            return format!("UR{scratch_u}");
        }
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Scalar, u) => return format!("UR{u}"),
            PhysLoc::Reg(RegClass::Vec, r) => {
                self.line(format!("R2UR UR{scratch_u}, R{r}"));
                return format!("UR{scratch_u}");
            }
            _ => {}
        }
        match self.m.values[v.0 as usize].origin {
            ValueOrigin::Inst(iid) => match self.m.insts[iid.0 as usize].op {
                IrOp::Undef => "URZ".to_owned(),
                IrOp::ConstInt(k) => fmt_uimm(k as u32),
                IrOp::ConstFloat(bits) => fmt_uimm(bits),
                IrOp::ConstBool(b) => {
                    if b {
                        "1".to_owned()
                    } else {
                        "URZ".to_owned()
                    }
                }
                IrOp::Param(idx) => {
                    let off = self.m.params[idx as usize].offset;
                    self.line(format!("ULDC.32 UR{scratch_u}, c[0][0x{off:x}]"));
                    format!("UR{scratch_u}")
                }
                IrOp::Gid(0) => "UR0".to_owned(),
                IrOp::Gid(1) => "UR1".to_owned(),
                IrOp::Gid(2) => "UR2".to_owned(),
                IrOp::WaveId => {
                    if self.m.num_waves > 1 {
                        "UR3".to_owned()
                    } else {
                        "URZ".to_owned()
                    }
                }
                IrOp::LaneId => {
                    self.line(format!("R2UR UR{scratch_u}, R0"));
                    format!("UR{scratch_u}")
                }
                ref op => panic!("unexpected unallocated 32-bit uniform value v{} ({op:?})", v.0),
            },
            ValueOrigin::BlockParam { .. } => {
                panic!("block param v{} missing uniform register allocation", v.0)
            }
        }
    }

    /// Materialize a 32-bit value into a vector GPR (`R0..R247` or `RZ` = 255), using `scratch`
    /// if needed.
    fn get_r32(&mut self, v: ValueId, scratch: u8) -> u8 {
        let v = self.resolve_alias(v);
        if let Some(&(q, idx)) = self.folds.folded_quad_extract.get(&v) {
            return self.dst_quad(q) + idx;
        }
        if let PhysLoc::Reg(RegClass::Vec, r) = self.ra.locs[v.0 as usize] {
            return r as u8;
        }
        let tok = self.alu_src32(v);
        if tok == "RZ" {
            return 255;
        }
        if let Some(rest) = tok.strip_prefix('R') {
            if let Ok(r) = rest.parse::<u8>() {
                return r;
            }
        }
        self.line(format!("MOV R{scratch}, {tok}"));
        scratch
    }

    /// Materialize a 32-bit value into a uniform GPR (`UR0..UR61` or `URZ` = 63), using
    /// `scratch_u` if needed.
    fn get_ur32(&mut self, v: ValueId, scratch_u: u8) -> u8 {
        let tok = self.ualu_src32(v, scratch_u);
        if tok == "URZ" {
            return 63;
        }
        if let Some(rest) = tok.strip_prefix("UR") {
            if let Ok(u) = rest.parse::<u8>() {
                return u;
            }
        }
        self.line(format!("UMOV UR{scratch_u}, {tok}"));
        scratch_u
    }

    /// Materialize a 64-bit value into an even-aligned vector GPR pair, using `scratch_even`
    /// (`scratch_even` and `scratch_even + 1`) if not already in a GPR pair.
    fn get_r64(&mut self, v: ValueId, scratch_even: u8) -> u8 {
        debug_assert!(scratch_even % 2 == 0);
        let v = self.resolve_alias(v);
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Vec, r) => {
                debug_assert!(r % 2 == 0);
                return r as u8;
            }
            PhysLoc::Reg(RegClass::Scalar, u) => {
                debug_assert!(u % 2 == 0);
                self.line(format!("MOV R{scratch_even}, UR{u}"));
                self.line(format!("MOV R{}, UR{}", scratch_even + 1, u + 1));
                return scratch_even;
            }
            _ => {}
        }
        match self.m.values[v.0 as usize].origin {
            ValueOrigin::Inst(iid) => match self.m.insts[iid.0 as usize].op {
                IrOp::Undef => {
                    self.line(format!("MOV R{scratch_even}, RZ"));
                    self.line(format!("MOV R{}, RZ", scratch_even + 1));
                    scratch_even
                }
                IrOp::ConstInt(k) => {
                    let lo = k as u32;
                    let hi = ((k as u64) >> 32) as u32;
                    self.line(format!("MOV R{scratch_even}, {}", fmt_imm(lo)));
                    self.line(format!("MOV R{}, {}", scratch_even + 1, fmt_imm(hi)));
                    scratch_even
                }
                IrOp::Param(idx) => {
                    let off = self.m.params[idx as usize].offset;
                    self.line(format!("MOV R{scratch_even}, c[0][0x{off:x}]"));
                    self.line(format!("MOV R{}, c[0][0x{:x}]", scratch_even + 1, off + 4));
                    scratch_even
                }
                ref op => panic!("unexpected unallocated 64-bit value v{} ({op:?})", v.0),
            },
            ValueOrigin::BlockParam { .. } => {
                panic!("64-bit block param v{} missing register allocation", v.0)
            }
        }
    }

    /// Materialize a 64-bit value into an even-aligned uniform GPR pair (`UR`), using
    /// `scratch_u_even` if not already in a UGPR pair.
    fn get_ur64(&mut self, v: ValueId, scratch_u_even: u8) -> u8 {
        debug_assert!(scratch_u_even % 2 == 0);
        let v = self.resolve_alias(v);
        match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Scalar, u) => {
                debug_assert!(u % 2 == 0);
                return u as u8;
            }
            PhysLoc::Reg(RegClass::Vec, r) => {
                debug_assert!(r % 2 == 0);
                self.line(format!("R2UR UR{scratch_u_even}, R{r}"));
                self.line(format!("R2UR UR{}, R{}", scratch_u_even + 1, r + 1));
                return scratch_u_even;
            }
            _ => {}
        }
        match self.m.values[v.0 as usize].origin {
            ValueOrigin::Inst(iid) => match self.m.insts[iid.0 as usize].op {
                IrOp::Undef => {
                    self.line(format!("UMOV UR{scratch_u_even}, URZ"));
                    self.line(format!("UMOV UR{}, URZ", scratch_u_even + 1));
                    scratch_u_even
                }
                IrOp::ConstInt(k) => {
                    let lo = k as u32;
                    let hi = ((k as u64) >> 32) as u32;
                    self.line(format!("UMOV UR{scratch_u_even}, {}", fmt_uimm(lo)));
                    self.line(format!("UMOV UR{}, {}", scratch_u_even + 1, fmt_uimm(hi)));
                    scratch_u_even
                }
                IrOp::Param(idx) => {
                    let off = self.m.params[idx as usize].offset;
                    self.line(format!("ULDC.64 UR{scratch_u_even}, c[0][0x{off:x}]"));
                    scratch_u_even
                }
                ref op => panic!("unexpected unallocated 64-bit uniform value v{} ({op:?})", v.0),
            },
            ValueOrigin::BlockParam { .. } => {
                panic!("64-bit block param v{} missing uniform register allocation", v.0)
            }
        }
    }

    /// Resolve a memory pointer into `(MemBase, signed_byte_disp)`. Prefers `UR` base pairs
    /// so Turing's native `[UR.64 + R_off + imm24]` addressing eliminates 64-bit `IMAD.WIDE`.
    fn get_mem_ptr(&mut self, ptr: ValueId, scratch_u_even: u8, scratch_r_even: u8) -> (MemBase, i32) {
        let ptr = self.resolve_alias(ptr);
        let (base, disp) = if let Some(&(b, d)) = self.folds.folded_ptr.get(&ptr) {
            (self.resolve_alias(b), d)
        } else {
            (ptr, 0)
        };
        match self.ra.locs[base.0 as usize] {
            PhysLoc::Reg(RegClass::Scalar, u) => (MemBase::UGpr(u as u8), disp),
            PhysLoc::Reg(RegClass::Vec, r) => (MemBase::Gpr(r as u8), disp),
            _ => {
                if self.use_ur_mode {
                    let u = self.get_ur64(base, scratch_u_even);
                    (MemBase::UGpr(u), disp)
                } else {
                    let r = self.get_r64(base, scratch_r_even);
                    (MemBase::Gpr(r), disp)
                }
            }
        }
    }

    fn fmt_mem64_r(addr_reg: u8, off: i32) -> String {
        if off > 0 {
            format!("[R{addr_reg}.64 + 0x{off:x}]")
        } else if off < 0 {
            format!("[R{addr_reg}.64 - 0x{:x}]", (-off) as u32)
        } else {
            format!("[R{addr_reg}.64]")
        }
    }

    fn fmt_mem64_u(uaddr_reg: u8, r_off: Option<u8>, off: i32) -> String {
        let mut s = format!("[UR{uaddr_reg}.64");
        if let Some(ro) = r_off {
            if ro != 255 {
                let _ = write!(s, " + R{ro}");
            }
        }
        if off > 0 {
            let _ = write!(s, " + 0x{off:x}");
        } else if off < 0 {
            let _ = write!(s, " - 0x{:x}", (-off) as u32);
        }
        s.push(']');
        s
    }

    /// Build a global memory operand for `base + lane_id * stride + off`.
    /// When `base` is a `UR` pair, uses Turing's native `[UR.64 + R_off + off]` with either
    /// zero instructions (`stride == 1`) or a single 32-bit `SHF.L` (`stride in {2,4,16}`)
    /// into `R1`. Falls back to `IMAD.WIDE.U32 R2, ...` if `base` is in vector GPRs.
    fn emit_lane_mem_addr(&mut self, base: MemBase, stride: u32, off: i32) -> String {
        match base {
            MemBase::UGpr(u) => {
                let ro = match stride {
                    1 => 0u8, // R0 = lane_id directly!
                    2 => {
                        self.line("SHF.L.U32.W R1, R0, 1, RZ");
                        1
                    }
                    4 => {
                        self.line("SHF.L.U32.W R1, R0, 2, RZ");
                        1
                    }
                    16 => {
                        self.line("SHF.L.U32.W R1, R0, 4, RZ");
                        1
                    }
                    _ => {
                        self.line(format!("IMAD R1, R0, {stride}, RZ"));
                        1
                    }
                };
                Self::fmt_mem64_u(u, Some(ro), off)
            }
            MemBase::Gpr(p) => {
                self.line(format!("IMAD.WIDE.U32 R2, R0, {stride}, R{p}"));
                Self::fmt_mem64_r(2, off)
            }
        }
    }

    /// Build a global memory operand for `base + zero_ext(v_off) + off`.
    /// If `avoid_dst` is `Some((dst_base, dst_cnt))` and `v_off` lives in a GPR inside that
    /// destination range, copies `v_off` to scratch `R1` first so fallback initialization
    /// (`MOV R{d}, fb`) cannot clobber the address offset before `@P0 LDG` executes.
    fn emit_indexed_mem_addr(
        &mut self,
        base: MemBase,
        v_off: ValueId,
        off: i32,
        avoid_dst: Option<(u8, u8)>,
    ) -> String {
        let mut vo = self.get_r32(v_off, 1);
        if let Some((db, dc)) = avoid_dst {
            if vo < 255 && vo >= db && vo < db.saturating_add(dc) {
                self.line(format!("MOV R1, R{vo}"));
                vo = 1;
            }
        }
        match base {
            MemBase::UGpr(u) => Self::fmt_mem64_u(u, Some(vo), off),
            MemBase::Gpr(p) => {
                self.line(format!(
                    "IMAD.WIDE.U32 R2, {}, 1, R{p}",
                    Self::fmt_reg(vo)
                ));
                Self::fmt_mem64_r(2, off)
            }
        }
    }

    fn fmt_mem32(addr_reg: u8, off: u32) -> String {
        if off > 0 {
            format!("[{} + 0x{off:x}]", Self::fmt_reg(addr_reg))
        } else {
            format!("[{}]", Self::fmt_reg(addr_reg))
        }
    }

    fn fmt_smem_x4(u_byte_off: Option<u8>, r_idx: Option<u8>, base_off: u32) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(u) = u_byte_off {
            if u != 63 {
                parts.push(format!("UR{u}"));
            }
        }
        if let Some(r) = r_idx {
            if r != 255 {
                parts.push(format!("R{r}.X4"));
            }
        }
        if base_off > 0 || parts.is_empty() {
            if parts.is_empty() {
                parts.push("RZ".to_owned());
            }
            if base_off > 0 {
                parts.push(format!("0x{base_off:x}"));
            }
        }
        format!("[{}]", parts.join(" + "))
    }

    /// Build a shared-memory operand for `base_off + idx * 4` (uniform `SLoad`/`SStore`).
    fn emit_shared_scalar_addr(&mut self, base_off: u32, idx: ValueId) -> String {
        if let Some(k) = self.const_int(idx) {
            let off = base_off.wrapping_add((k as u32).wrapping_mul(4));
            return Self::fmt_mem32(255, off);
        }
        let ridx = self.resolve_alias(idx);
        if self.is_scalar_loc(ridx) || (self.use_ur_mode && !self.is_vec_gpr_loc(ridx)) {
            let ui = self.get_ur32(idx, 4);
            if ui == 63 {
                Self::fmt_mem32(255, base_off)
            } else {
                self.line(format!("USHF.L.U32.W UR4, UR{ui}, 2, URZ"));
                Self::fmt_smem_x4(Some(4), None, base_off)
            }
        } else {
            let ri = self.get_r32(idx, 1);
            Self::fmt_smem_x4(None, Some(ri), base_off)
        }
    }

    /// Build a shared-memory operand for `base_off + (idx + lane_id) * 4` (`SVLoad`/`SVStore`).
    fn emit_shared_vec_addr(&mut self, base_off: u32, idx: ValueId) -> String {
        if let Some(k) = self.const_int(idx) {
            let off = base_off.wrapping_add((k as u32).wrapping_mul(4));
            return Self::fmt_smem_x4(None, Some(0), off);
        }
        let ridx = self.resolve_alias(idx);
        if self.is_scalar_loc(ridx) || (self.use_ur_mode && !self.is_vec_gpr_loc(ridx)) {
            let ui = self.get_ur32(idx, 4);
            if ui == 63 {
                Self::fmt_smem_x4(None, Some(0), base_off)
            } else {
                self.line(format!("USHF.L.U32.W UR4, UR{ui}, 2, URZ"));
                Self::fmt_smem_x4(Some(4), Some(0), base_off)
            }
        } else {
            let itok = self.alu_src32(idx);
            self.line(format!("IADD3 R1, R0, {itok}, RZ"));
            Self::fmt_smem_x4(None, Some(1), base_off)
        }
    }

    /// Convert an `f32` register to `f16` or `bf16` (in low 16 bits of `scratch`), or pass through.
    fn emit_narrow_half(&mut self, src: u8, elem: ScalarType, scratch: u8) -> u8 {
        match elem {
            ScalarType::F16 => {
                self.line(format!("F2F.F16.F32.RN R{scratch}, {}", Self::fmt_reg(src)));
                scratch
            }
            ScalarType::BF16 => {
                // IEEE RNE f32 -> bf16: ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
                let s = Self::fmt_reg(src);
                self.line(format!("SHF.R.U32.W R{scratch}, {s}, 16, RZ"));
                self.line(format!("LOP3 R{scratch}, R{scratch}, 1, RZ, 0xc0"));
                self.line(format!("IADD3 R{scratch}, {s}, 0x7fff, R{scratch}"));
                self.line(format!("SHF.R.U32.W R{scratch}, R{scratch}, 16, RZ"));
                scratch
            }
            _ => src,
        }
    }

    /// Widen a loaded `f16` or `bf16` register in place to `f32`, then apply non-zero fallback
    /// `fb_tok` for masked-off lanes using `P0` (which holds `mask != 0`).
    fn emit_widen_half(&mut self, dst: u8, elem: ScalarType, masked_fb_tok: Option<String>) {
        match elem {
            ScalarType::F16 => {
                self.line(format!("F2F.F32.F16.RN R{dst}, R{dst}"));
            }
            ScalarType::BF16 => {
                self.line(format!("SHF.L.U32.W R{dst}, R{dst}, 16, RZ"));
            }
            _ => return,
        }
        if let Some(fb_tok) = masked_fb_tok {
            self.line(format!("SEL R{dst}, R{dst}, {fb_tok}, P0"));
        }
    }

    /// Resolve a non-zero half-type fallback operand before `R{dst}` is overwritten by the load,
    /// saving it into `R6` if it aliases `R{dst}`.
    fn prepare_half_fb(&mut self, dst: u8, elem: ScalarType, fb: ValueId) -> Option<String> {
        if !elem.is_half() || self.is_zero_const(fb) {
            return None;
        }
        let fb_tok = self.alu_src32(fb);
        if fb_tok == format!("R{dst}") {
            self.line(format!("MOV R6, R{dst}"));
            Some("R6".to_owned())
        } else {
            Some(fb_tok)
        }
    }

    /// Pack 4 values into a 4-aligned quad (either reusing them directly if already contiguous
    /// and 4-aligned, or copying into `R4..R7`).
    fn pack_quad_vals(&mut self, vals: [ValueId; 4]) -> u8 {
        let mut regs = [None; 4];
        for (i, &v) in vals.iter().enumerate() {
            let rv = self.resolve_alias(v);
            if let Some(&(q, idx)) = self.folds.folded_quad_extract.get(&rv) {
                regs[i] = Some(self.dst_quad(q) + idx);
            } else if let PhysLoc::Reg(RegClass::Vec, r) = self.ra.locs[rv.0 as usize] {
                regs[i] = Some(r as u8);
            }
        }
        if let [Some(r0), Some(r1), Some(r2), Some(r3)] = regs {
            if r0 % 4 == 0 && r1 == r0 + 1 && r2 == r0 + 2 && r3 == r0 + 3 {
                return r0;
            }
        }
        for (i, &v) in vals.iter().enumerate() {
            let tok = self.alu_src32(v);
            self.line(format!("MOV R{}, {tok}", 4 + i as u8));
        }
        4
    }

    fn emit_slot_move(&mut self, dst: u16, src: u16) {
        if dst == src {
            return;
        }
        match (dst >= 256, src >= 256) {
            (false, false) => self.line(format!("MOV R{dst}, R{src}")),
            (true, true) => self.line(format!("UMOV UR{}, UR{}", dst - 256, src - 256)),
            (false, true) => self.line(format!("MOV R{dst}, UR{}", src - 256)),
            (true, false) => self.line(format!("R2UR UR{}, R{src}", dst - 256)),
        }
    }

    fn emit_edge_copies(&mut self, target: BlockId, args: &[ValueId]) {
        let params = self.m.blocks[target.0 as usize].params.clone();
        debug_assert_eq!(params.len(), args.len());
        // Unified register-slot parallel copy list: 0..255 = GPR R<n>, 256..319 = UGPR UR<n>.
        // Solving both files together guarantees cross-class copies (`UR -> R` from folded
        // `Splat`/`BitcastF32` or `R -> UR`) are ordered before their source register is
        // overwritten by another edge copy.
        let mut reg_copies: Vec<(u16, u16)> = Vec::new();
        let mut imm_copies: Vec<(ValueId, ValueId)> = Vec::new();

        let loc_slot = |loc: PhysLoc| -> Option<u16> {
            match loc {
                PhysLoc::Reg(RegClass::Vec, r) => Some(r),
                PhysLoc::Reg(RegClass::Scalar, u) => Some(256 + u),
                _ => None,
            }
        };

        for (&param, &arg) in params.iter().zip(args.iter()) {
            let ty = self.m.val_ty(param);
            if self.folds.skip_alloc[param.0 as usize] {
                continue;
            }
            let Some(dst_base) = loc_slot(self.ra.locs[param.0 as usize]) else {
                continue;
            };
            let rarg = self.resolve_alias(arg);
            if is_64bit_ty(ty) {
                if let Some(src_base) = loc_slot(self.ra.locs[rarg.0 as usize]) {
                    reg_copies.push((dst_base, src_base));
                    reg_copies.push((dst_base + 1, src_base + 1));
                } else {
                    imm_copies.push((param, rarg));
                }
            } else if matches!(ty, IrType::Quad(_)) {
                if let Some(src_base) = loc_slot(self.ra.locs[rarg.0 as usize]) {
                    for k in 0..4u16 {
                        reg_copies.push((dst_base + k, src_base + k));
                    }
                } else {
                    imm_copies.push((param, rarg));
                }
            } else if let Some(&(q, idx)) = self.folds.folded_quad_extract.get(&rarg) {
                reg_copies.push((dst_base, (self.dst_quad(q) + idx) as u16));
            } else if let Some(src_base) = loc_slot(self.ra.locs[rarg.0 as usize]) {
                reg_copies.push((dst_base, src_base));
            } else {
                imm_copies.push((param, rarg));
            }
        }

        // Resolve parallel copies across unified `R` + `UR` slots using `R1` (slot 1) as scratch.
        let mut pending: Vec<(u16, u16)> = reg_copies
            .into_iter()
            .filter(|&(d, s)| d != s)
            .collect();
        while !pending.is_empty() {
            if let Some(pos) = pending
                .iter()
                .position(|&(d, _)| !pending.iter().any(|&(_, s)| s == d))
            {
                let (d, s) = pending.swap_remove(pos);
                self.emit_slot_move(d, s);
            } else {
                // Break cycle using scratch `UR4` (260) if source is a UGPR, else `R1` (1).
                let (d, s) = pending[0];
                let scratch: u16 = if s >= 256 { 256 + 4 } else { 1 };
                self.emit_slot_move(scratch, s);
                for pair in &mut pending {
                    if pair.1 == s {
                        pair.1 = scratch;
                    }
                }
                let _ = d;
            }
        }

        // Materialize constants, HW IDs, and unallocated params after all register copies.
        for (param, arg) in imm_copies {
            let ty = self.m.val_ty(param);
            match self.ra.locs[param.0 as usize] {
                PhysLoc::Reg(RegClass::Scalar, dst_u) => {
                    let dst_u = dst_u as u8;
                    if is_64bit_ty(ty) {
                        let src_u = self.get_ur64(arg, dst_u);
                        if src_u != dst_u {
                            self.line(format!("UMOV UR{dst_u}, UR{src_u}"));
                            self.line(format!("UMOV UR{}, UR{}", dst_u + 1, src_u + 1));
                        }
                    } else {
                        let tok = self.ualu_src32(arg, dst_u);
                        if tok != format!("UR{dst_u}") {
                            self.line(format!("UMOV UR{dst_u}, {tok}"));
                        }
                    }
                }
                PhysLoc::Reg(RegClass::Vec, dst_r) => {
                    let dst_r = dst_r as u8;
                    if is_64bit_ty(ty) {
                        let src_p = self.get_r64(arg, dst_r);
                        if src_p != dst_r {
                            self.line(format!("MOV R{dst_r}, R{src_p}"));
                            self.line(format!("MOV R{}, R{}", dst_r + 1, src_p + 1));
                        }
                    } else {
                        let tok = self.alu_src32(arg);
                        if tok != format!("R{dst_r}") {
                            self.line(format!("MOV R{dst_r}, {tok}"));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Emit `P0 = (cond != 0)` using zero extra `MOV` whether `cond` is in `R` or `UR`.
    fn is_always_true_mask(&self, mut v: ValueId) -> bool {
        while let Some(&a) = self.folds.folded_alias.get(&v) {
            v = a;
        }
        let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin else {
            return false;
        };
        match self.m.insts[iid.0 as usize].op {
            IrOp::ConstBool(true) => true,
            IrOp::ConstInt(k) if k != 0 => true,
            IrOp::Binary {
                op: BinOp::Lt,
                lhs,
                rhs,
            } => {
                let mut l = lhs;
                while let Some(&a) = self.folds.folded_alias.get(&l) {
                    l = a;
                }
                let mut r = rhs;
                while let Some(&a) = self.folds.folded_alias.get(&r) {
                    r = a;
                }
                let l_is_lane = matches!(
                    self.m.values[l.0 as usize].origin,
                    ValueOrigin::Inst(li) if matches!(self.m.insts[li.0 as usize].op, IrOp::LaneId)
                );
                let r_ge_32 = matches!(
                    self.m.values[r.0 as usize].origin,
                    ValueOrigin::Inst(ri) if matches!(self.m.insts[ri.0 as usize].op, IrOp::ConstInt(k) if k >= 32)
                );
                l_is_lane && r_ge_32
            }
            _ => false,
        }
    }

    /// Emit `P0 = (cond != 0)` (or folded 32-bit comparison) directly into `P0`.
    /// Only uses scratch `R1` and sets `P0`.
    fn emit_cond_to_p0(&mut self, cond: ValueId) {
        if let Some(&(op, lhs, rhs)) = self.folds.folded_pred_cmp.get(&cond) {
            let lty = self.m.val_ty(lhs);
            let elem = match lty {
                IrType::Scalar(s) | IrType::Vec(s) => s,
                _ => unreachable!(),
            };
            // Swap operands if `lhs` is non-GPR and `rhs` is a GPR so we avoid a `MOV`.
            let (op, lhs, rhs) = if !self.is_vec_gpr_loc(lhs) && self.is_vec_gpr_loc(rhs) {
                let flipped = match op {
                    BinOp::Eq => BinOp::Eq,
                    BinOp::Ne => BinOp::Ne,
                    BinOp::Lt => BinOp::Gt,
                    BinOp::Le => BinOp::Ge,
                    BinOp::Gt => BinOp::Lt,
                    BinOp::Ge => BinOp::Le,
                    _ => unreachable!(),
                };
                (flipped, rhs, lhs)
            } else {
                (op, lhs, rhs)
            };
            let rl = self.get_r32(lhs, 1);
            let rt = self.alu_src32(rhs);
            let lr = Self::fmt_reg(rl);
            if elem == ScalarType::F32 {
                let cc = match op {
                    BinOp::Eq => "EQ",
                    BinOp::Ne => "NEU",
                    BinOp::Lt => "LT",
                    BinOp::Le => "LE",
                    BinOp::Gt => "GT",
                    BinOp::Ge => "GE",
                    _ => unreachable!(),
                };
                self.line(format!("FSETP.{cc}.AND P0, PT, {lr}, {rt}, PT"));
            } else {
                let cc = match op {
                    BinOp::Eq => "EQ",
                    BinOp::Ne => "NE",
                    BinOp::Lt => "LT",
                    BinOp::Le => "LE",
                    BinOp::Gt => "GT",
                    BinOp::Ge => "GE",
                    _ => unreachable!(),
                };
                let suf = if elem.is_signed() { "S32" } else { "U32" };
                self.line(format!("ISETP.{cc}.{suf}.AND P0, PT, {lr}, {rt}, PT"));
            }
            return;
        }
        let rc = self.resolve_alias(cond);
        if self.p0_cache == Some(rc) {
            return;
        }
        if self.is_vec_gpr_loc(rc) {
            let r = self.get_r32(cond, 1);
            self.line(format!(
                "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                Self::fmt_reg(r)
            ));
        } else {
            // `ISETP` reads `UR`, `c[0][off]`, or `imm32` directly in `src1` (form 6/5/4).
            let tok = self.alu_src32(cond);
            self.line(format!("ISETP.NE.U32.AND P0, PT, RZ, {tok}, PT"));
        }
        self.p0_cache = Some(rc);
    }

    fn emit_terminator(
        &mut self,
        term: Terminator,
        next_bb: Option<BlockId>,
    ) -> Result<(), LangError> {
        match term {
            Terminator::Return => {
                self.line("EXIT");
            }
            Terminator::Jump { target, args } => {
                self.emit_edge_copies(target, &args);
                if Some(target) != next_bb {
                    self.line(format!("BRA {}", Self::bb_label(target)));
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                self.emit_cond_to_p0(cond);
                if then_args.is_empty() && else_args.is_empty() {
                    if Some(else_bb) == next_bb {
                        self.line(format!("@P0 BRA {}", Self::bb_label(then_bb)));
                    } else if Some(then_bb) == next_bb {
                        self.line(format!("@!P0 BRA {}", Self::bb_label(else_bb)));
                    } else {
                        self.line(format!("@P0 BRA {}", Self::bb_label(then_bb)));
                        self.line(format!("BRA {}", Self::bb_label(else_bb)));
                    }
                } else {
                    let lbl_else = self.fresh_label("else_edge");
                    self.line(format!("@!P0 BRA {lbl_else}"));
                    self.emit_edge_copies(then_bb, &then_args);
                    self.line(format!("BRA {}", Self::bb_label(then_bb)));
                    self.raw(format!("{lbl_else}:"));
                    self.emit_edge_copies(else_bb, &else_args);
                    if Some(else_bb) != next_bb {
                        self.line(format!("BRA {}", Self::bb_label(else_bb)));
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_inst(&mut self, inst: Inst) -> Result<(), LangError> {
        let sp = inst.span;
        let res = inst.result;
        match inst.op {
            IrOp::Undef
            | IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::Gid(_)
            | IrOp::Gdim(_)
            | IrOp::LaneId
            | IrOp::WaveId => {}

            IrOp::Param(idx) => {
                if let Some(dst) = res {
                    if let PhysLoc::Reg(RegClass::Scalar, u) = self.ra.locs[dst.0 as usize] {
                        let off = self.m.params[idx as usize].offset;
                        if is_64bit_ty(self.m.val_ty(dst)) {
                            self.line(format!("ULDC.64 UR{u}, c[0][0x{off:x}]"));
                        } else {
                            self.line(format!("ULDC.32 UR{u}, c[0][0x{off:x}]"));
                        }
                    }
                }
            }

            IrOp::Copy(src) | IrOp::BitcastU32(src) | IrOp::BitcastF32(src) | IrOp::Splat(src) => {
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                if self.is_scalar_loc(dst) {
                    if is_64bit_ty(ty) {
                        let d = self.dst_ur64(dst);
                        let s = self.get_ur64(src, d);
                        if s != d {
                            self.line(format!("UMOV UR{d}, UR{s}"));
                            self.line(format!("UMOV UR{}, UR{}", d + 1, s + 1));
                        }
                    } else {
                        let d = self.dst_ur32(dst);
                        let tok = self.ualu_src32(src, d);
                        if tok != format!("UR{d}") {
                            self.line(format!("UMOV UR{d}, {tok}"));
                        }
                    }
                } else if is_64bit_ty(ty) {
                    let d = self.dst_r64(dst);
                    let s = self.get_r64(src, d);
                    if s != d {
                        self.line(format!("MOV R{d}, R{s}"));
                        self.line(format!("MOV R{}, R{}", d + 1, s + 1));
                    }
                } else {
                    let d = self.dst_r32(dst);
                    let tok = self.alu_src32(src);
                    if tok != format!("R{d}") {
                        self.line(format!("MOV R{d}, {tok}"));
                    }
                }
            }

            IrOp::Unary { op, src } => {
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                if self.is_scalar_loc(dst) {
                    let d = self.dst_ur32(dst);
                    let us = self.get_ur32(src, 4);
                    let sur = Self::fmt_ureg(us);
                    match (op, ty) {
                        (UnOp::Neg, IrType::Scalar(ScalarType::I32)) => {
                            self.line(format!("UIADD3 UR{d}, URZ, -{sur}, URZ"));
                        }
                        (UnOp::Not, IrType::Scalar(ScalarType::Bool)) => {
                            self.line(format!("ULOP3 UR{d}, {sur}, 1, URZ, 0x3c"));
                        }
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("unsupported uniform unary op {op:?} for {ty} on SM75"),
                            ));
                        }
                    }
                } else {
                    let d = self.dst_r32(dst);
                    let rs = self.get_r32(src, 1);
                    let sr = Self::fmt_reg(rs);
                    match (op, ty) {
                        (
                            UnOp::Neg,
                            IrType::Scalar(ScalarType::F32) | IrType::Vec(ScalarType::F32),
                        ) => {
                            self.line(format!("LOP3 R{d}, {sr}, 0x80000000, RZ, 0x3c"));
                        }
                        (
                            UnOp::Neg,
                            IrType::Scalar(ScalarType::I32) | IrType::Vec(ScalarType::I32),
                        ) => {
                            self.line(format!("IADD3 R{d}, RZ, -{sr}, RZ"));
                        }
                        (UnOp::Not, IrType::Scalar(ScalarType::Bool) | IrType::Mask) => {
                            self.line(format!("LOP3 R{d}, {sr}, 1, RZ, 0x3c"));
                        }
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("unsupported unary op {op:?} for {ty} on SM75"),
                            ));
                        }
                    }
                }
            }

            IrOp::Cast { src, to } => {
                let dst = res.unwrap();
                self.emit_cast(dst, src, to, sp)?;
            }

            IrOp::PtrAdd {
                base,
                idx,
                elem_bytes,
            } => {
                let dst = res.unwrap();
                self.emit_ptr_add(dst, base, idx, elem_bytes)?;
            }

            IrOp::ByteOffset { base, off } => {
                let dst = res.unwrap();
                self.emit_ptr_add(dst, base, off, 1)?;
            }

            IrOp::Binary { op, lhs, rhs } => {
                let dst = res.unwrap();
                self.emit_binary(dst, op, lhs, rhs, sp)?;
            }

            IrOp::Select { cond, t, f } => {
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                if self.is_scalar_loc(dst) {
                    let uc = self.get_ur32(cond, 4);
                    self.line(format!(
                        "UISETP.NE.U32.AND UP0, UPT, {}, URZ, UPT",
                        Self::fmt_ureg(uc)
                    ));
                    if is_64bit_ty(ty) {
                        let ut = self.get_ur64(t, 4);
                        let uf = self.get_ur64(f, 6);
                        let d = self.dst_ur64(dst);
                        if d == ut || d == uf {
                            self.line(format!("USEL UR8, UR{ut}, UR{uf}, UP0"));
                            self.line(format!("USEL UR9, UR{}, UR{}, UP0", ut + 1, uf + 1));
                            self.line(format!("UMOV UR{d}, UR8"));
                            self.line(format!("UMOV UR{}, UR9", d + 1));
                        } else {
                            self.line(format!("USEL UR{d}, UR{ut}, UR{uf}, UP0"));
                            self.line(format!(
                                "USEL UR{}, UR{}, UR{}, UP0",
                                d + 1,
                                ut + 1,
                                uf + 1
                            ));
                        }
                    } else {
                        let d = self.dst_ur32(dst);
                        let tr = self.resolve_alias(t);
                        let fr = self.resolve_alias(f);
                        if !self.is_scalar_loc(tr) && self.is_scalar_loc(fr) {
                            let uf = self.get_ur32(f, 4);
                            let tt = self.ualu_src32(t, 5);
                            self.line(format!("USEL UR{d}, {}, {tt}, !UP0", Self::fmt_ureg(uf)));
                        } else {
                            let ut = self.get_ur32(t, 4);
                            let ft = self.ualu_src32(f, 5);
                            self.line(format!("USEL UR{d}, {}, {ft}, UP0", Self::fmt_ureg(ut)));
                        }
                    }
                } else {
                    self.emit_cond_to_p0(cond);
                    if is_64bit_ty(ty) {
                        let rt = self.get_r64(t, 2);
                        let rf = self.get_r64(f, 4);
                        let d = self.dst_r64(dst);
                        if d == rt || d == rf {
                            self.line(format!("SEL R6, R{rt}, R{rf}, P0"));
                            self.line(format!("SEL R7, R{}, R{}, P0", rt + 1, rf + 1));
                            self.line(format!("MOV R{d}, R6"));
                            self.line(format!("MOV R{}, R7", d + 1));
                        } else {
                            self.line(format!("SEL R{d}, R{rt}, R{rf}, P0"));
                            self.line(format!("SEL R{}, R{}, R{}, P0", d + 1, rt + 1, rf + 1));
                        }
                    } else {
                        let d = self.dst_r32(dst);
                        if !self.is_vec_gpr_loc(t) && self.is_vec_gpr_loc(f) {
                            let rf = self.get_r32(f, 1);
                            let tt = self.alu_src32(t);
                            self.line(format!("SEL R{d}, {}, {tt}, !P0", Self::fmt_reg(rf)));
                        } else {
                            let rt = self.get_r32(t, 1);
                            let ft = self.alu_src32(f);
                            self.line(format!("SEL R{d}, {}, {ft}, P0", Self::fmt_reg(rt)));
                        }
                    }
                }
            }

            IrOp::Fma { a, b, c } => {
                let dst = res.unwrap();
                // Commute `a * b` if `a` is non-GPR and `b` is already a GPR to save a `MOV`.
                let (a, b) = if !self.is_vec_gpr_loc(a) && self.is_vec_gpr_loc(b) {
                    (b, a)
                } else {
                    (a, b)
                };
                let ra = self.get_r32(a, 1);
                let rb = self.alu_src32(b);
                let rc = self.get_r32(c, 2);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "FFMA R{d}, {}, {rb}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rc)
                ));
            }

            IrOp::Dot4U8I8 { a, b, acc } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 1);
                // SM75 IDP4A accepts GPR, UGPR, or CBuf in src1, but NOT an immediate literal.
                let rb_tok = self.alu_src32(b);
                let rb = if rb_tok.starts_with('R')
                    || rb_tok.starts_with("UR")
                    || rb_tok.starts_with("c[")
                {
                    rb_tok
                } else {
                    let r = self.get_r32(b, 2);
                    Self::fmt_reg(r)
                };
                let rc = self.get_r32(acc, 3);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "IDP4A.U8.S8 R{d}, {}, {rb}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rc)
                ));
            }

            IrOp::Dot4I8I8 { a, b, acc } => {
                let dst = res.unwrap();
                let (a, b) = if !self.is_vec_gpr_loc(a) && self.is_vec_gpr_loc(b) {
                    (b, a)
                } else {
                    (a, b)
                };
                let ra = self.get_r32(a, 1);
                let rb_tok = self.alu_src32(b);
                let rb = if rb_tok.starts_with('R')
                    || rb_tok.starts_with("UR")
                    || rb_tok.starts_with("c[")
                {
                    rb_tok
                } else {
                    let r = self.get_r32(b, 2);
                    Self::fmt_reg(r)
                };
                let rc = self.get_r32(acc, 3);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "IDP4A.S8.S8 R{d}, {}, {rb}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rc)
                ));
            }

            IrOp::PackF16x2 { lo, hi } => {
                let dst = res.unwrap();
                let rlo = self.get_r32(lo, 1);
                self.line(format!("F2F.F16.F32.RN R1, {}", Self::fmt_reg(rlo)));
                let rhi = self.get_r32(hi, 2);
                self.line(format!("F2F.F16.F32.RN R2, {}", Self::fmt_reg(rhi)));
                let d = self.dst_r32(dst);
                self.line(format!("PRMT R{d}, R1, 0x5410, R2"));
            }

            IrOp::SplatF16x2(x) => {
                let dst = res.unwrap();
                let rx = self.get_r32(x, 1);
                self.line(format!("F2F.F16.F32.RN R1, {}", Self::fmt_reg(rx)));
                let d = self.dst_r32(dst);
                self.line(format!("PRMT R{d}, R1, 0x1010, R1"));
            }

            IrOp::UnpackF16x2Lo(x) => {
                let dst = res.unwrap();
                let rx = self.get_r32(x, 1);
                let d = self.dst_r32(dst);
                self.line(format!("F2F.F32.F16.RN R{d}, {}", Self::fmt_reg(rx)));
            }

            IrOp::UnpackF16x2Hi(x) => {
                let dst = res.unwrap();
                let rx = self.get_r32(x, 1);
                self.line(format!("SHF.R.U32.W R1, {}, 16, RZ", Self::fmt_reg(rx)));
                let d = self.dst_r32(dst);
                self.line(format!("F2F.F32.F16.RN R{d}, R1"));
            }

            IrOp::HFma2 { a, b, c, swizzle } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 1);
                let rb = self.get_r32(b, 2);
                let rc = self.get_r32(c, 3);
                let d = self.dst_r32(dst);
                let swz = match swizzle {
                    1 => ".H0_H0",
                    2 => ".H1_H1",
                    _ => "",
                };
                self.line(format!(
                    "HFMA2 R{d}, {}{swz}, {}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rb),
                    Self::fmt_reg(rc)
                ));
            }

            IrOp::HMul2 { a, b } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 1);
                let rb = self.get_r32(b, 2);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "HMUL2 R{d}, {}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rb)
                ));
            }

            IrOp::HAdd2 { a, b } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 1);
                let rb = self.get_r32(b, 2);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "HADD2 R{d}, {}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rb)
                ));
            }

            IrOp::Lut16B8 { lut, idx } => {
                let dst = res.unwrap();
                let rl = self.get_r32(lut, 1);
                let d = self.dst_r32(dst);
                // Broadcast the 16-byte LUT from lanes 0..3 into scratch quad R4..R7.
                self.line(format!("SHFL.IDX R4, {}, 0, 0x1f", Self::fmt_reg(rl)));
                self.line(format!("SHFL.IDX R5, {}, 1, 0x1f", Self::fmt_reg(rl)));
                self.line(format!("SHFL.IDX R6, {}, 2, 0x1f", Self::fmt_reg(rl)));
                self.line(format!("SHFL.IDX R7, {}, 3, 0x1f", Self::fmt_reg(rl)));
                // R1 is now free; materialize `idx` into R1 if needed.
                let ri = self.get_r32(idx, 1);
                let ir = Self::fmt_reg(ri);
                // Pack 4 low-3-bit byte indices into 16-bit PRMT selector in R2 (temp R3).
                self.line(format!("LOP3 R2, {ir}, 0x7, RZ, 0xc0"));
                self.line(format!("SHF.R.U32.W R3, {ir}, 4, RZ"));
                self.line("LOP3 R3, R3, 0x70, RZ, 0xc0");
                self.line("LOP3 R2, R2, R3, RZ, 0xfc");
                self.line(format!("SHF.R.U32.W R3, {ir}, 8, RZ"));
                self.line("LOP3 R3, R3, 0x700, RZ, 0xc0");
                self.line("LOP3 R2, R2, R3, RZ, 0xfc");
                self.line(format!("SHF.R.U32.W R3, {ir}, 12, RZ"));
                self.line("LOP3 R3, R3, 0x7000, RZ, 0xc0");
                self.line("LOP3 R2, R2, R3, RZ, 0xfc");
                // Permute low 8 bytes (R4..R5 -> R4) and high 8 bytes (R6..R7 -> R6).
                self.line("PRMT R4, R4, R2, R5");
                self.line("PRMT R6, R6, R2, R7");
                // Build per-byte select mask from bit 3 of each index byte in R3.
                self.line(format!("LOP3 R3, {ir}, 0x08080808, RZ, 0xc0"));
                self.line("SHF.R.U32.W R3, R3, 3, RZ");
                self.line("IMAD R3, R3, 0xff, RZ");
                // Blend: (R3 & R6) | (~R3 & R4) => LOP3 LUT 0xCA
                self.line(format!("LOP3 R{d}, R3, R6, R4, 0xca"));
            }

            IrOp::VPerm { src, idx } => {
                let dst = res.unwrap();
                let rs = self.get_r32(src, 1);
                let ri = self.get_r32(idx, 2);
                let d = self.dst_r32(dst);
                self.line(format!("LOP3 R3, {}, 0x1f, RZ, 0xc0", Self::fmt_reg(ri)));
                self.line(format!("SHFL.IDX R{d}, {}, R3, 0x1f", Self::fmt_reg(rs)));
            }

            IrOp::Min { a, b } | IrOp::Max { a, b } => {
                let is_max = matches!(inst.op, IrOp::Max { .. });
                let dst = res.unwrap();
                let elem = match self.m.val_ty(dst) {
                    IrType::Scalar(s) | IrType::Vec(s) => s,
                    _ => unreachable!(),
                };
                if self.is_scalar_loc(dst) {
                    let ua = self.get_ur32(a, 4);
                    let bt = self.ualu_src32(b, 5);
                    let d = self.dst_ur32(dst);
                    let cc = if is_max { "GT" } else { "LT" };
                    let suf = match elem {
                        ScalarType::I32 => "S32",
                        ScalarType::U32 => "U32",
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("unsupported uniform min/max type {elem} on SM75"),
                            ));
                        }
                    };
                    let ar = Self::fmt_ureg(ua);
                    self.line(format!("UISETP.{cc}.{suf}.AND UP0, UPT, {ar}, {bt}, UPT"));
                    self.line(format!("USEL UR{d}, {ar}, {bt}, UP0"));
                } else {
                    let (a, b) = if !self.is_vec_gpr_loc(a) && self.is_vec_gpr_loc(b) {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    let ra = self.get_r32(a, 1);
                    let bt = self.alu_src32(b);
                    let d = self.dst_r32(dst);
                    let pred = if is_max { "!PT" } else { "PT" };
                    match elem {
                        ScalarType::F32 => {
                            self.line(format!("FMNMX R{d}, {}, {bt}, {pred}", Self::fmt_reg(ra)));
                        }
                        ScalarType::I32 => {
                            self.line(format!(
                                "IMNMX.S32 R{d}, {}, {bt}, {pred}",
                                Self::fmt_reg(ra)
                            ));
                        }
                        ScalarType::U32 => {
                            self.line(format!(
                                "IMNMX.U32 R{d}, {}, {bt}, {pred}",
                                Self::fmt_reg(ra)
                            ));
                        }
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("unsupported min/max type {elem} on SM75"),
                            ));
                        }
                    }
                }
            }

            IrOp::MulWide { a, b } => {
                let dst = res.unwrap();
                if self.is_scalar_loc(dst) {
                    let ua = self.get_ur32(a, 4);
                    let bt = self.ualu_src32(b, 5);
                    let d = self.dst_ur64(dst);
                    self.line(format!(
                        "UIMAD.WIDE.U32 UR{d}, {}, {bt}, URZ",
                        Self::fmt_ureg(ua)
                    ));
                } else {
                    let (a, b) = if !self.is_vec_gpr_loc(a) && self.is_vec_gpr_loc(b) {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    let ra = self.get_r32(a, 1);
                    let bt = self.alu_src32(b);
                    let d = self.dst_r64(dst);
                    self.line(format!(
                        "IMAD.WIDE.U32 R{d}, {}, {bt}, RZ",
                        Self::fmt_reg(ra)
                    ));
                }
            }

            IrOp::MulHi { a, b } => {
                let dst = res.unwrap();
                if self.is_scalar_loc(dst) {
                    let ua = self.get_ur32(a, 4);
                    let bt = self.ualu_src32(b, 5);
                    let d = self.dst_ur32(dst);
                    self.line(format!(
                        "UIMAD.WIDE.U32 UR4, {}, {bt}, URZ",
                        Self::fmt_ureg(ua)
                    ));
                    self.line(format!("UMOV UR{d}, UR5"));
                } else {
                    let (a, b) = if !self.is_vec_gpr_loc(a) && self.is_vec_gpr_loc(b) {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    let ra = self.get_r32(a, 1);
                    let bt = self.alu_src32(b);
                    let d = self.dst_r32(dst);
                    self.line(format!("IMAD.WIDE.U32 R2, {}, {bt}, RZ", Self::fmt_reg(ra)));
                    self.line(format!("MOV R{d}, R3"));
                }
            }

            IrOp::IsNull(ptr) => {
                let dst = res.unwrap();
                if self.is_scalar_loc(dst) {
                    let up = self.get_ur64(ptr, 4);
                    let d = self.dst_ur32(dst);
                    self.line(format!("ULOP3 UR4, UR{up}, UR{}, URZ, 0xfc", up + 1));
                    self.line("UISETP.EQ.U32.AND UP0, UPT, UR4, URZ, UPT");
                    self.line(format!("USEL UR{d}, URZ, 1, !UP0"));
                } else {
                    let p = self.get_r64(ptr, 2);
                    let d = self.dst_r32(dst);
                    self.line(format!("LOP3 R1, R{p}, R{}, RZ, 0xfc", p + 1));
                    self.line("ISETP.EQ.U32.AND P0, PT, R1, RZ, PT");
                    self.line(format!("SEL R{d}, RZ, 1, !P0"));
                }
            }

            IrOp::UnaryMath { op, src } => {
                let dst = res.unwrap();
                let d = self.dst_r32(dst);
                match op {
                    MathOp::Sqrt => {
                        let st = self.alu_src32(src);
                        self.line(format!("MUFU.SQRT R{d}, {st}"));
                    }
                    MathOp::Rsqrt => {
                        let st = self.alu_src32(src);
                        self.line(format!("MUFU.RSQ R{d}, {st}"));
                    }
                    MathOp::Rcp => {
                        let st = self.alu_src32(src);
                        self.line(format!("MUFU.RCP R{d}, {st}"));
                    }
                    MathOp::Abs => {
                        let rs = self.get_r32(src, 1);
                        self.line(format!(
                            "LOP3 R{d}, {}, 0x7fffffff, RZ, 0xc0",
                            Self::fmt_reg(rs)
                        ));
                    }
                    MathOp::Exp2 => {
                        let st = self.alu_src32(src);
                        self.line(format!("MUFU.EX2 R{d}, {st}"));
                    }
                    MathOp::Exp => {
                        // exp(x) = exp2(x * log2(e)); folded exp(-x) = exp2(x * -log2(e))
                        if let Some(&inner) = self.folds.folded_exp_neg.get(&dst) {
                            let rs = self.get_r32(inner, 1);
                            self.line(format!("FMUL R1, {}, 0xbfb8aa3b", Self::fmt_reg(rs)));
                            self.line(format!("MUFU.EX2 R{d}, R1"));
                        } else {
                            let rs = self.get_r32(src, 1);
                            self.line(format!("FMUL R1, {}, 0x3fb8aa3b", Self::fmt_reg(rs)));
                            self.line(format!("MUFU.EX2 R{d}, R1"));
                        }
                    }
                    MathOp::Log2 => {
                        let st = self.alu_src32(src);
                        self.line(format!("MUFU.LG2 R{d}, {st}"));
                    }
                    MathOp::Tanh => {
                        let st = self.alu_src32(src);
                        self.line(format!("MUFU.TANH R{d}, {st}"));
                    }
                    MathOp::Sin => {
                        // Cody-Waite range reduction into [-0.5, 0.5] turns before MUFU.SIN.
                        let rs = self.get_r32(src, 1);
                        let sr = Self::fmt_reg(rs);
                        self.line(format!("FMUL R2, {sr}, 0x3e22f983"));
                        self.line("FRND.F32.RN R2, R2");
                        self.line(format!("FFMA R1, R2, 0xc0c90fdb, {sr}"));
                        self.line("FFMA R1, R2, 0x343bbd2e, R1");
                        self.line("FMUL R1, R1, 0x3e22f983");
                        self.line(format!("MUFU.SIN R{d}, R1"));
                    }
                    MathOp::Cos => {
                        let rs = self.get_r32(src, 1);
                        let sr = Self::fmt_reg(rs);
                        self.line(format!("FMUL R2, {sr}, 0x3e22f983"));
                        self.line("FRND.F32.RN R2, R2");
                        self.line(format!("FFMA R1, R2, 0xc0c90fdb, {sr}"));
                        self.line("FFMA R1, R2, 0x343bbd2e, R1");
                        self.line("FMUL R1, R1, 0x3e22f983");
                        self.line(format!("MUFU.COS R{d}, R1"));
                    }
                    MathOp::Floor => {
                        let st = self.alu_src32(src);
                        self.line(format!("FRND.F32.RM R{d}, {st}"));
                    }
                    MathOp::Ceil => {
                        let st = self.alu_src32(src);
                        self.line(format!("FRND.F32.RP R{d}, {st}"));
                    }
                    MathOp::Trunc => {
                        let st = self.alu_src32(src);
                        self.line(format!("FRND.F32.RZ R{d}, {st}"));
                    }
                }
            }

            IrOp::Reduce { op, src } => {
                let dst = res.unwrap();
                let IrType::Vec(elem) = self.m.val_ty(src) else {
                    unreachable!()
                };
                let rs = self.get_r32(src, 1);
                let dst_is_scalar = self.is_scalar_loc(dst);
                let final_r = if dst_is_scalar { 1 } else { self.dst_r32(dst) };
                if rs != 1 {
                    self.line(format!("MOV R1, {}", Self::fmt_reg(rs)));
                }
                for &lane_xor in &[16u32, 8, 4, 2, 1] {
                    self.line(format!("SHFL.BFLY R2, R1, {lane_xor}, 0x1f"));
                    let out_r = if lane_xor == 1 { final_r } else { 1 };
                    match (op, elem) {
                        (ReduceOp::Sum, ScalarType::F32) => {
                            self.line(format!("FADD R{out_r}, R1, R2"));
                        }
                        (ReduceOp::Sum, _) => {
                            self.line(format!("IADD3 R{out_r}, R1, R2, RZ"));
                        }
                        (ReduceOp::Max, ScalarType::F32) => {
                            self.line(format!("FMNMX R{out_r}, R1, R2, !PT"));
                        }
                        (ReduceOp::Min, ScalarType::F32) => {
                            self.line(format!("FMNMX R{out_r}, R1, R2, PT"));
                        }
                        (ReduceOp::Max, ScalarType::I32) => {
                            self.line(format!("IMNMX.S32 R{out_r}, R1, R2, !PT"));
                        }
                        (ReduceOp::Min, ScalarType::I32) => {
                            self.line(format!("IMNMX.S32 R{out_r}, R1, R2, PT"));
                        }
                        (ReduceOp::Max, ScalarType::U32) => {
                            self.line(format!("IMNMX.U32 R{out_r}, R1, R2, !PT"));
                        }
                        (ReduceOp::Min, ScalarType::U32) => {
                            self.line(format!("IMNMX.U32 R{out_r}, R1, R2, PT"));
                        }
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("unsupported reduce {op:?} on {elem} for SM75"),
                            ));
                        }
                    }
                }
                if dst_is_scalar {
                    let ud = self.dst_ur32(dst);
                    self.line(format!("R2UR UR{ud}, R{final_r}"));
                }
            }

            IrOp::WaveShuffleXor { src, mask } => {
                let dst = res.unwrap();
                let rs = self.get_r32(src, 1);
                let d = self.dst_r32(dst);
                if mask == 0 {
                    if d != rs {
                        self.line(format!("MOV R{d}, {}", Self::fmt_reg(rs)));
                    }
                } else {
                    self.line(format!(
                        "SHFL.BFLY R{d}, {}, {}, 0x1f",
                        Self::fmt_reg(rs),
                        mask & 31
                    ));
                }
            }

            IrOp::MaskAny(mask) => {
                let dst = res.unwrap();
                self.emit_cond_to_p0(mask);
                if self.is_scalar_loc(dst) {
                    let d = self.dst_ur32(dst);
                    self.line("UVOTE.ANY UR4, PT, P0");
                    self.line("UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT");
                    self.line(format!("USEL UR{d}, URZ, 1, !UP0"));
                } else {
                    let d = self.dst_r32(dst);
                    self.line("VOTE.ANY RZ, P1, P0");
                    self.line(format!("SEL R{d}, RZ, 1, !P1"));
                }
            }

            IrOp::MaskCount(mask) => {
                let dst = res.unwrap();
                self.emit_cond_to_p0(mask);
                if self.is_scalar_loc(dst) {
                    let d = self.dst_ur32(dst);
                    self.line("UVOTE.ANY UR4, PT, P0");
                    self.line(format!("UPOPC UR{d}, UR4"));
                } else {
                    let d = self.dst_r32(dst);
                    self.line("VOTE.ANY R1, PT, P0");
                    self.line(format!("POPC R{d}, R1"));
                }
            }

            IrOp::MaskPrefixCount(mask) => {
                let dst = res.unwrap();
                self.emit_cond_to_p0(mask);
                let d = self.dst_r32(dst);
                self.line("UVOTE.ANY UR4, PT, P0");
                // lanemask_lt = ((1 << lane_id) - 1) via single-cycle clamp BMSK(pos=0, width=lane_id).
                self.line("BMSK R2, RZ, R0");
                self.line("LOP3 R1, R2, UR4, RZ, 0xc0");
                self.line(format!("POPC R{d}, R1"));
            }

            // ---- Global memory (L1-cached weak LDG.E/STG.E + native [UR.64 + R_off + off]) ----
            IrOp::Load { ptr, elem } => {
                let dst = res.unwrap();
                let (base, off) = self.get_mem_ptr(ptr, 4, 2);
                let mem = match base {
                    MemBase::UGpr(u) => Self::fmt_mem64_u(u, None, off),
                    MemBase::Gpr(p) => Self::fmt_mem64_r(p, off),
                };
                let suf = ldg_suffix(elem);
                if self.is_scalar_loc(dst) {
                    if elem.is_64bit() {
                        let d = self.dst_ur64(dst);
                        self.line(format!("LDG.E.{suf} R2, {mem}"));
                        self.line(format!("R2UR UR{d}, R2"));
                        self.line(format!("R2UR UR{}, R3", d + 1));
                    } else {
                        let d = self.dst_ur32(dst);
                        self.line(format!("LDG.E.{suf} R1, {mem}"));
                        self.line(format!("R2UR UR{d}, R1"));
                    }
                } else if elem.is_64bit() {
                    let d = self.dst_r64(dst);
                    self.line(format!("LDG.E.{suf} R{d}, {mem}"));
                } else {
                    let d = self.dst_r32(dst);
                    self.line(format!("LDG.E.{suf} R{d}, {mem}"));
                    self.emit_widen_half(d, elem, None);
                }
            }

            IrOp::Store { ptr, val, elem } => {
                let (base, off) = self.get_mem_ptr(ptr, 4, 2);
                let mem = match base {
                    MemBase::UGpr(u) => Self::fmt_mem64_u(u, None, off),
                    MemBase::Gpr(p) => Self::fmt_mem64_r(p, off),
                };
                let suf = stg_suffix(elem);
                self.line("ISETP.EQ.U32.AND P0, PT, R0, RZ, PT");
                if elem.is_64bit() {
                    let sv = self.get_r64(val, 4);
                    self.line(format!("@P0 STG.E.{suf} {mem}, R{sv}"));
                } else {
                    let sv = self.get_r32(val, 4);
                    let sv = self.emit_narrow_half(sv, elem, 1);
                    self.line(format!("@P0 STG.E.{suf} {mem}, {}", Self::fmt_reg(sv)));
                }
            }

            IrOp::VLoad { ptr, elem } => {
                let dst = res.unwrap();
                let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                let mem = self.emit_lane_mem_addr(base, elem.size_bytes(), off);
                let d = self.dst_r32(dst);
                let suf = ldg_suffix(elem);
                self.line(format!("LDG.E.{suf} R{d}, {mem}"));
                self.emit_widen_half(d, elem, None);
            }

            IrOp::VLoadMasked {
                ptr,
                mask,
                fb,
                elem,
            } => {
                let dst = res.unwrap();
                let d = self.dst_r32(dst);
                let suf = ldg_suffix(elem);
                if self.is_always_true_mask(mask) {
                    let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                    let mem = self.emit_lane_mem_addr(base, elem.size_bytes(), off);
                    self.line(format!("LDG.E.{suf} R{d}, {mem}"));
                    self.emit_widen_half(d, elem, None);
                } else {
                    self.emit_cond_to_p0(mask);
                    let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                    let mem = self.emit_lane_mem_addr(base, elem.size_bytes(), off);
                    let half_fb = self.prepare_half_fb(d, elem, fb);
                    if elem.is_half() {
                        self.line(format!("MOV R{d}, RZ"));
                    } else {
                        let fb_tok = self.alu_src32(fb);
                        self.line(format!("MOV R{d}, {fb_tok}"));
                    }
                    self.line(format!("@P0 LDG.E.{suf} R{d}, {mem}"));
                    self.emit_widen_half(d, elem, half_fb);
                }
            }

            IrOp::VGatherMasked {
                ptr,
                off: v_off,
                mask,
                fb,
                elem,
            } => {
                let dst = res.unwrap();
                let d = self.dst_r32(dst);
                let suf = ldg_suffix(elem);
                if self.is_always_true_mask(mask) {
                    let (base, imm_off) = self.get_mem_ptr(ptr, 4, 4);
                    let mem = self.emit_indexed_mem_addr(base, v_off, imm_off, None);
                    self.line(format!("LDG.E.{suf} R{d}, {mem}"));
                    self.emit_widen_half(d, elem, None);
                } else {
                    self.emit_cond_to_p0(mask);
                    let (base, imm_off) = self.get_mem_ptr(ptr, 4, 4);
                    let mem = self.emit_indexed_mem_addr(base, v_off, imm_off, Some((d, 1)));
                    let half_fb = self.prepare_half_fb(d, elem, fb);
                    if elem.is_half() {
                        self.line(format!("MOV R{d}, RZ"));
                    } else {
                        let fb_tok = self.alu_src32(fb);
                        self.line(format!("MOV R{d}, {fb_tok}"));
                    }
                    self.line(format!("@P0 LDG.E.{suf} R{d}, {mem}"));
                    self.emit_widen_half(d, elem, half_fb);
                }
            }

            IrOp::VGatherMaskedWide {
                ptr,
                off_lo,
                off_hi,
                mask,
                fb,
                elem,
            } => {
                let dst = res.unwrap();
                self.emit_cond_to_p0(mask);
                let (base, imm_off) = self.get_mem_ptr(ptr, 4, 4);
                let vlo = self.get_r32(off_lo, 1);
                let vhi = self.get_r32(off_hi, 6);
                match base {
                    MemBase::UGpr(u) => {
                        self.line(format!(
                            "IADD3 R2, P1, {}, UR{u}, RZ",
                            Self::fmt_reg(vlo)
                        ));
                        self.line(format!(
                            "IADD3.X R3, {}, UR{}, RZ, P1",
                            Self::fmt_reg(vhi),
                            u + 1
                        ));
                    }
                    MemBase::Gpr(p) => {
                        self.line(format!("IADD3 R2, P1, R{p}, {}, RZ", Self::fmt_reg(vlo)));
                        self.line(format!(
                            "IADD3.X R3, R{}, {}, RZ, P1",
                            p + 1,
                            Self::fmt_reg(vhi)
                        ));
                    }
                }
                let d = self.dst_r32(dst);
                let half_fb = self.prepare_half_fb(d, elem, fb);
                if elem.is_half() {
                    self.line(format!("MOV R{d}, RZ"));
                } else {
                    let fb_tok = self.alu_src32(fb);
                    self.line(format!("MOV R{d}, {fb_tok}"));
                }
                let suf = ldg_suffix(elem);
                self.line(format!(
                    "@P0 LDG.E.{suf} R{d}, {}",
                    Self::fmt_mem64_r(2, imm_off)
                ));
                self.emit_widen_half(d, elem, half_fb);
            }

            IrOp::VStore { ptr, val, elem } => {
                let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                let mem = self.emit_lane_mem_addr(base, elem.size_bytes(), off);
                let vv = self.get_r32(val, 4);
                let sv = self.emit_narrow_half(vv, elem, 5);
                let suf = stg_suffix(elem);
                self.line(format!("STG.E.{suf} {mem}, {}", Self::fmt_reg(sv)));
            }

            IrOp::VStoreMasked {
                ptr,
                val,
                mask,
                elem,
            } => {
                self.emit_cond_to_p0(mask);
                let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                let mem = self.emit_lane_mem_addr(base, elem.size_bytes(), off);
                let vv = self.get_r32(val, 4);
                let sv = self.emit_narrow_half(vv, elem, 5);
                let suf = stg_suffix(elem);
                self.line(format!("@P0 STG.E.{suf} {mem}, {}", Self::fmt_reg(sv)));
            }

            IrOp::VScatterMasked {
                ptr,
                off: v_off,
                val,
                mask,
                elem,
            } => {
                self.emit_cond_to_p0(mask);
                let (base, imm_off) = self.get_mem_ptr(ptr, 4, 4);
                let mem = self.emit_indexed_mem_addr(base, v_off, imm_off, None);
                let vv = self.get_r32(val, 4);
                let sv = self.emit_narrow_half(vv, elem, 5);
                let suf = stg_suffix(elem);
                self.line(format!("@P0 STG.E.{suf} {mem}, {}", Self::fmt_reg(sv)));
            }

            IrOp::VScatterMaskedWide {
                ptr,
                off_lo,
                off_hi,
                val,
                mask,
                elem,
            } => {
                self.emit_cond_to_p0(mask);
                let (base, imm_off) = self.get_mem_ptr(ptr, 4, 4);
                let vlo = self.get_r32(off_lo, 1);
                let vhi = self.get_r32(off_hi, 6);
                match base {
                    MemBase::UGpr(u) => {
                        self.line(format!(
                            "IADD3 R2, P1, {}, UR{u}, RZ",
                            Self::fmt_reg(vlo)
                        ));
                        self.line(format!(
                            "IADD3.X R3, {}, UR{}, RZ, P1",
                            Self::fmt_reg(vhi),
                            u + 1
                        ));
                    }
                    MemBase::Gpr(p) => {
                        self.line(format!("IADD3 R2, P1, R{p}, {}, RZ", Self::fmt_reg(vlo)));
                        self.line(format!(
                            "IADD3.X R3, R{}, {}, RZ, P1",
                            p + 1,
                            Self::fmt_reg(vhi)
                        ));
                    }
                }
                let vv = self.get_r32(val, 4);
                let sv = self.emit_narrow_half(vv, elem, 5);
                let suf = stg_suffix(elem);
                self.line(format!(
                    "@P0 STG.E.{suf} {}, {}",
                    Self::fmt_mem64_r(2, imm_off),
                    Self::fmt_reg(sv)
                ));
            }

            IrOp::VLoad4 { ptr, .. } => {
                let dst = res.unwrap();
                let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                let mem = self.emit_lane_mem_addr(base, 16, off);
                let base_q = self.dst_quad(dst);
                self.line(format!("LDG.E.128 R{base_q}, {mem}"));
            }

            IrOp::VLoad4Masked { ptr, mask, fb, .. } => {
                let dst = res.unwrap();
                let base_q = self.dst_quad(dst);
                if self.is_always_true_mask(mask) {
                    let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                    let mem = self.emit_lane_mem_addr(base, 16, off);
                    self.line(format!("LDG.E.128 R{base_q}, {mem}"));
                } else {
                    self.emit_cond_to_p0(mask);
                    let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                    let mem = self.emit_lane_mem_addr(base, 16, off);
                    let fb_tok = self.alu_src32(fb);
                    for k in 0..4u8 {
                        self.line(format!("MOV R{}, {fb_tok}", base_q + k));
                    }
                    self.line(format!("@P0 LDG.E.128 R{base_q}, {mem}"));
                }
            }

            IrOp::VGather4Masked {
                ptr,
                off: v_off,
                mask,
                fb,
                ..
            } => {
                let dst = res.unwrap();
                let base_q = self.dst_quad(dst);
                if self.is_always_true_mask(mask) {
                    let (base, imm_off) = self.get_mem_ptr(ptr, 4, 4);
                    let mem = self.emit_indexed_mem_addr(base, v_off, imm_off, None);
                    self.line(format!("LDG.E.128 R{base_q}, {mem}"));
                } else {
                    self.emit_cond_to_p0(mask);
                    let (base, imm_off) = self.get_mem_ptr(ptr, 4, 4);
                    let mem = self.emit_indexed_mem_addr(base, v_off, imm_off, Some((base_q, 4)));
                    let fb_tok = self.alu_src32(fb);
                    for k in 0..4u8 {
                        self.line(format!("MOV R{}, {fb_tok}", base_q + k));
                    }
                    self.line(format!("@P0 LDG.E.128 R{base_q}, {mem}"));
                }
            }

            IrOp::VStore4 { ptr, vals, .. } => {
                let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                let mem = self.emit_lane_mem_addr(base, 16, off);
                let base_q = self.pack_quad_vals(vals);
                self.line(format!("STG.E.128 {mem}, R{base_q}"));
            }

            IrOp::VStore4Masked {
                ptr, vals, mask, ..
            } => {
                self.emit_cond_to_p0(mask);
                let (base, off) = self.get_mem_ptr(ptr, 4, 4);
                let mem = self.emit_lane_mem_addr(base, 16, off);
                let base_q = self.pack_quad_vals(vals);
                self.line(format!("@P0 STG.E.128 {mem}, R{base_q}"));
            }

            IrOp::VScatter4Masked {
                ptr,
                off: v_off,
                vals,
                mask,
                ..
            } => {
                self.emit_cond_to_p0(mask);
                let (base, imm_off) = self.get_mem_ptr(ptr, 4, 4);
                let mem = self.emit_indexed_mem_addr(base, v_off, imm_off, None);
                let base_q = self.pack_quad_vals(vals);
                self.line(format!("@P0 STG.E.128 {mem}, R{base_q}"));
            }

            IrOp::Extract { src, idx } => {
                let dst = res.unwrap();
                match self.m.val_ty(src) {
                    IrType::Quad(_) => {
                        let sv = self.dst_quad(src) + idx;
                        let d = self.dst_r32(dst);
                        if d != sv {
                            self.line(format!("MOV R{d}, R{sv}"));
                        }
                    }
                    IrType::Tuple => {
                        if let Some(&(is_64, src_r)) = self.asm_inout_locs.get(&(src, idx)) {
                            if self.is_scalar_loc(dst) {
                                if is_64 {
                                    let d = self.dst_ur64(dst);
                                    self.line(format!("R2UR UR{d}, R{src_r}"));
                                    self.line(format!("R2UR UR{}, R{}", d + 1, src_r + 1));
                                } else {
                                    let d = self.dst_ur32(dst);
                                    self.line(format!("R2UR UR{d}, R{src_r}"));
                                }
                            } else if is_64 {
                                let d = self.dst_r64(dst);
                                if d != src_r {
                                    self.line(format!("MOV R{d}, R{src_r}"));
                                    self.line(format!("MOV R{}, R{}", d + 1, src_r + 1));
                                }
                            } else {
                                let d = self.dst_r32(dst);
                                if d != src_r {
                                    self.line(format!("MOV R{d}, R{src_r}"));
                                }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }

            // ---- Shared memory (native Turing [UR + R.X4 + off]) ----
            IrOp::SLoad { buf, idx } => {
                let dst = res.unwrap();
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let mem = self.emit_shared_scalar_addr(base_off, idx);
                if self.is_scalar_loc(dst) {
                    let ud = self.dst_ur32(dst);
                    self.line(format!("LDS R1, {mem}"));
                    self.line(format!("R2UR UR{ud}, R1"));
                } else {
                    let d = self.dst_r32(dst);
                    self.line(format!("LDS R{d}, {mem}"));
                }
            }

            IrOp::SStore { buf, idx, val } => {
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let rv = self.get_r32(val, 2);
                let mem = self.emit_shared_scalar_addr(base_off, idx);
                self.line("ISETP.EQ.U32.AND P0, PT, R0, RZ, PT");
                self.line(format!("@P0 STS {mem}, {}", Self::fmt_reg(rv)));
            }

            IrOp::SVLoad { buf, idx } => {
                let dst = res.unwrap();
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let mem = self.emit_shared_vec_addr(base_off, idx);
                let d = self.dst_r32(dst);
                self.line(format!("LDS R{d}, {mem}"));
            }

            IrOp::SVStore { buf, idx, val } => {
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let rv = self.get_r32(val, 2);
                let mem = self.emit_shared_vec_addr(base_off, idx);
                self.line(format!("STS {mem}, {}", Self::fmt_reg(rv)));
            }

            IrOp::SVLoadAt { buf, idx } => {
                let dst = res.unwrap();
                let mut base_off = self.m.shared_bufs[buf as usize].byte_offset as i32;
                let real_idx = if let Some(&(b, disp)) = self.folds.folded_smem_idx.get(&idx) {
                    base_off += disp;
                    b
                } else {
                    idx
                };
                let ri = self.get_r32(real_idx, 1);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "LDS R{d}, {}",
                    Self::fmt_smem_x4(None, Some(ri), base_off as u32)
                ));
            }

            IrOp::SVStoreAt { buf, idx, val } => {
                let mut base_off = self.m.shared_bufs[buf as usize].byte_offset as i32;
                let real_idx = if let Some(&(b, disp)) = self.folds.folded_smem_idx.get(&idx) {
                    base_off += disp;
                    b
                } else {
                    idx
                };
                let ri = self.get_r32(real_idx, 1);
                let rv = self.get_r32(val, 2);
                self.line(format!(
                    "STS {}, {}",
                    Self::fmt_smem_x4(None, Some(ri), base_off as u32),
                    Self::fmt_reg(rv)
                ));
            }

            IrOp::SVLoad4At { buf, idx } => {
                let dst = res.unwrap();
                let mut base_off = self.m.shared_bufs[buf as usize].byte_offset as i32;
                let real_idx = if let Some(&(b, disp)) = self.folds.folded_smem_idx.get(&idx) {
                    base_off += disp;
                    b
                } else {
                    idx
                };
                let ri = self.get_r32(real_idx, 1);
                let base_q = self.dst_quad(dst);
                self.line(format!(
                    "LDS.128 R{base_q}, {}",
                    Self::fmt_smem_x4(None, Some(ri), base_off as u32)
                ));
            }

            IrOp::SVStore4At { buf, idx, vals } => {
                let mut base_off = self.m.shared_bufs[buf as usize].byte_offset as i32;
                let real_idx = if let Some(&(b, disp)) = self.folds.folded_smem_idx.get(&idx) {
                    base_off += disp;
                    b
                } else {
                    idx
                };
                let ri = self.get_r32(real_idx, 1);
                let base_q = self.pack_quad_vals(vals);
                self.line(format!(
                    "STS.128 {}, R{base_q}",
                    Self::fmt_smem_x4(None, Some(ri), base_off as u32)
                ));
            }

            IrOp::SVAtomicAdd {
                buf,
                idx,
                val,
                mask,
            } => {
                let dst = res.unwrap();
                let sb = &self.m.shared_bufs[buf as usize];
                let base_off = sb.byte_offset;
                let aty = match sb.elem_ty {
                    ScalarType::F32 => "F32",
                    ScalarType::I32 => "S32",
                    _ => "U32",
                };
                self.emit_cond_to_p0(mask);
                let ri = self.get_r32(idx, 1);
                let rv = self.get_r32(val, 2);
                let d = self.dst_r32(dst);
                self.line(format!("SHF.L.U32.W R1, {}, 2, RZ", Self::fmt_reg(ri)));
                let rv_safe = if rv == d {
                    self.line(format!("MOV R2, {}", Self::fmt_reg(rv)));
                    2
                } else {
                    rv
                };
                self.line(format!("MOV R{d}, RZ"));
                self.line(format!(
                    "@P0 ATOMS.ADD.{aty} R{d}, {}, {}",
                    Self::fmt_mem32(1, base_off),
                    Self::fmt_reg(rv_safe)
                ));
            }

            IrOp::Barrier => {
                self.line("BAR.SYNC 0");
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
                    res,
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

    fn emit_cast(
        &mut self,
        dst: ValueId,
        src: ValueId,
        to: IrType,
        sp: Span,
    ) -> Result<(), LangError> {
        let src_ty = self.m.val_ty(src);
        let dst_is_scalar = self.is_scalar_loc(dst);

        match (src_ty, to) {
            (IrType::Ptr(_), IrType::Ptr(_)) => {
                if dst_is_scalar {
                    let d = self.dst_ur64(dst);
                    let s = self.get_ur64(src, d);
                    if s != d {
                        self.line(format!("UMOV UR{d}, UR{s}"));
                        self.line(format!("UMOV UR{}, UR{}", d + 1, s + 1));
                    }
                } else {
                    let d = self.dst_r64(dst);
                    let s = self.get_r64(src, d);
                    if s != d {
                        self.line(format!("MOV R{d}, R{s}"));
                        self.line(format!("MOV R{}, R{}", d + 1, s + 1));
                    }
                }
                Ok(())
            }
            (IrType::Scalar(src_st), IrType::Scalar(dst_st)) => {
                if src_st == dst_st {
                    if dst_is_scalar {
                        if dst_st.is_64bit() {
                            let d = self.dst_ur64(dst);
                            let s = self.get_ur64(src, d);
                            if s != d {
                                self.line(format!("UMOV UR{d}, UR{s}"));
                                self.line(format!("UMOV UR{}, UR{}", d + 1, s + 1));
                            }
                        } else {
                            let d = self.dst_ur32(dst);
                            let tok = self.ualu_src32(src, d);
                            if tok != format!("UR{d}") {
                                self.line(format!("UMOV UR{d}, {tok}"));
                            }
                        }
                    } else if dst_st.is_64bit() {
                        let d = self.dst_r64(dst);
                        let s = self.get_r64(src, d);
                        if s != d {
                            self.line(format!("MOV R{d}, R{s}"));
                            self.line(format!("MOV R{}, R{}", d + 1, s + 1));
                        }
                    } else {
                        let d = self.dst_r32(dst);
                        let tok = self.alu_src32(src);
                        if tok != format!("R{d}") {
                            self.line(format!("MOV R{d}, {tok}"));
                        }
                    }
                    return Ok(());
                }
                match (src_st, dst_st) {
                    (
                        ScalarType::U32 | ScalarType::U16 | ScalarType::U8 | ScalarType::Bool,
                        ScalarType::U64 | ScalarType::I64,
                    ) => {
                        if dst_is_scalar {
                            let s = self.get_ur32(src, 4);
                            let d = self.dst_ur64(dst);
                            if s == d + 1 {
                                self.line(format!("UMOV UR{d}, UR{s}"));
                                self.line(format!("UMOV UR{}, URZ", d + 1));
                            } else {
                                self.line(format!("UMOV UR{}, URZ", d + 1));
                                if s != d {
                                    self.line(format!("UMOV UR{d}, {}", Self::fmt_ureg(s)));
                                }
                            }
                        } else {
                            let s = self.get_r32(src, 1);
                            let d = self.dst_r64(dst);
                            if s == d + 1 {
                                self.line(format!("MOV R{d}, R{s}"));
                                self.line(format!("MOV R{}, RZ", d + 1));
                            } else {
                                self.line(format!("MOV R{}, RZ", d + 1));
                                if s != d {
                                    self.line(format!("MOV R{d}, {}", Self::fmt_reg(s)));
                                }
                            }
                        }
                    }
                    (
                        ScalarType::I32 | ScalarType::I16 | ScalarType::I8,
                        ScalarType::U64 | ScalarType::I64,
                    ) => {
                        if dst_is_scalar {
                            let s = self.get_ur32(src, 4);
                            let d = self.dst_ur64(dst);
                            if s == d + 1 {
                                self.line(format!("UMOV UR{d}, UR{s}"));
                                self.line(format!("USHF.R.S32.W.HI UR{}, URZ, 31, UR{d}", d + 1));
                            } else {
                                self.line(format!(
                                    "USHF.R.S32.W.HI UR{}, URZ, 31, {}",
                                    d + 1,
                                    Self::fmt_ureg(s)
                                ));
                                if s != d {
                                    self.line(format!("UMOV UR{d}, {}", Self::fmt_ureg(s)));
                                }
                            }
                        } else {
                            let s = self.get_r32(src, 1);
                            let d = self.dst_r64(dst);
                            if s == d + 1 {
                                self.line(format!("MOV R{d}, R{s}"));
                                self.line(format!("SHF.R.S32.W.HI R{}, RZ, 31, R{d}", d + 1));
                            } else {
                                self.line(format!(
                                    "SHF.R.S32.W.HI R{}, RZ, 31, {}",
                                    d + 1,
                                    Self::fmt_reg(s)
                                ));
                                if s != d {
                                    self.line(format!("MOV R{d}, {}", Self::fmt_reg(s)));
                                }
                            }
                        }
                    }
                    (ScalarType::U64 | ScalarType::I64, dst_s)
                        if !dst_s.is_64bit() && dst_s.is_int() =>
                    {
                        if dst_is_scalar {
                            let s = self.get_ur64(src, 4);
                            let d = self.dst_ur32(dst);
                            if d != s {
                                self.line(format!("UMOV UR{d}, UR{s}"));
                            }
                        } else {
                            let s = self.get_r64(src, 2);
                            let d = self.dst_r32(dst);
                            if d != s {
                                self.line(format!("MOV R{d}, R{s}"));
                            }
                        }
                    }
                    (src_s, ScalarType::F32) if src_s.is_int() && !src_s.is_64bit() => {
                        // Reads `UR`, `R`, `c[0][off]`, or `imm32` directly in `src1`!
                        let tok = self.alu_src32(src);
                        let d = self.dst_r32(dst);
                        let isuf = if src_s.is_signed() { "S32" } else { "U32" };
                        self.line(format!("I2F.F32.{isuf}.RN R{d}, {tok}"));
                    }
                    (ScalarType::F32, dst_s) if dst_s.is_int() && !dst_s.is_64bit() => {
                        let tok = self.alu_src32(src);
                        let isuf = if dst_s.is_signed() { "S32" } else { "U32" };
                        if dst_is_scalar {
                            let ud = self.dst_ur32(dst);
                            self.line(format!("F2I.{isuf}.F32.RZ R1, {tok}"));
                            self.line(format!("R2UR UR{ud}, R1"));
                        } else {
                            let d = self.dst_r32(dst);
                            self.line(format!("F2I.{isuf}.F32.RZ R{d}, {tok}"));
                        }
                    }
                    (a, b)
                        if (a.is_int() || a == ScalarType::Bool)
                            && (b.is_int() || b == ScalarType::Bool)
                            && !a.is_64bit()
                            && !b.is_64bit() =>
                    {
                        if dst_is_scalar {
                            let d = self.dst_ur32(dst);
                            let tok = self.ualu_src32(src, d);
                            if tok != format!("UR{d}") {
                                self.line(format!("UMOV UR{d}, {tok}"));
                            }
                        } else {
                            let d = self.dst_r32(dst);
                            let tok = self.alu_src32(src);
                            if tok != format!("R{d}") {
                                self.line(format!("MOV R{d}, {tok}"));
                            }
                        }
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported scalar cast {src_st} -> {dst_st} on SM75"),
                        ));
                    }
                }
                Ok(())
            }
            (IrType::Vec(src_st), IrType::Vec(dst_st)) => {
                let tok = self.alu_src32(src);
                let d = self.dst_r32(dst);
                if src_st == dst_st {
                    if tok != format!("R{d}") {
                        self.line(format!("MOV R{d}, {tok}"));
                    }
                    return Ok(());
                }
                match (src_st, dst_st) {
                    (src_s, ScalarType::F32) if src_s.is_int() && !src_s.is_64bit() => {
                        let isuf = if src_s.is_signed() { "S32" } else { "U32" };
                        self.line(format!("I2F.F32.{isuf}.RN R{d}, {tok}"));
                    }
                    (ScalarType::F32, dst_s) if dst_s.is_int() && !dst_s.is_64bit() => {
                        let isuf = if dst_s.is_signed() { "S32" } else { "U32" };
                        self.line(format!("F2I.{isuf}.F32.RZ R{d}, {tok}"));
                    }
                    (a, b) if a.is_int() && b.is_int() && !a.is_64bit() && !b.is_64bit() => {
                        if tok != format!("R{d}") {
                            self.line(format!("MOV R{d}, {tok}"));
                        }
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported vector cast vec<{src_st}> -> vec<{dst_st}> on SM75"),
                        ));
                    }
                }
                Ok(())
            }
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("cannot cast {src_ty} to {to} on SM75"),
            )),
        }
    }

    fn emit_ptr_add(
        &mut self,
        dst: ValueId,
        base: ValueId,
        idx: ValueId,
        elem_bytes: u32,
    ) -> Result<(), LangError> {
        if self.is_scalar_loc(dst) {
            let b = self.get_ur64(base, 4);
            let d = self.dst_ur64(dst);

            if let Some(k) = self.const_int(idx) {
                let bytes = ((k as i128) * (elem_bytes as i128)) as u64;
                let lo = bytes as u32;
                let hi = (bytes >> 32) as u32;
                let up = self.next_carry_up();
                // Even-aligned pairs: `d == b` is safe in-place because lo writes `d` and hi
                // only reads `b+1` (`d+1`).
                self.line(format!("UIADD3 UR{d}, UP{up}, UR{b}, {}, URZ", fmt_uimm(lo)));
                self.line(format!(
                    "UIADD3.X UR{}, UR{}, {}, URZ, UP{up}",
                    d + 1,
                    b + 1,
                    fmt_uimm(hi)
                ));
                return Ok(());
            }

            let IrType::Scalar(ist) = self.m.val_ty(idx) else {
                unreachable!()
            };
            if ist.is_64bit() {
                let ui = self.get_ur64(idx, 6);
                let up = self.next_carry_up();
                match elem_bytes {
                    1 => {
                        self.line(format!("UIADD3 UR{d}, UP{up}, UR{b}, UR{ui}, URZ"));
                        self.line(format!(
                            "UIADD3.X UR{}, UR{}, UR{}, URZ, UP{up}",
                            d + 1,
                            b + 1,
                            ui + 1
                        ));
                    }
                    2 | 4 | 8 => {
                        let sh = elem_bytes.trailing_zeros();
                        if d == ui {
                            self.line(format!("ULEA UR8, UP{up}, UR{ui}, UR{b}, {sh}"));
                            self.line(format!(
                                "ULEA.HI.X UR9, UR{ui}, UR{}, UR{}, {sh}, UP{up}",
                                b + 1,
                                ui + 1
                            ));
                            self.line(format!("UMOV UR{d}, UR8"));
                            self.line(format!("UMOV UR{}, UR9", d + 1));
                        } else {
                            self.line(format!("ULEA UR{d}, UP{up}, UR{ui}, UR{b}, {sh}"));
                            self.line(format!(
                                "ULEA.HI.X UR{}, UR{ui}, UR{}, UR{}, {sh}, UP{up}",
                                d + 1,
                                b + 1,
                                ui + 1
                            ));
                        }
                    }
                    _ => unreachable!(),
                }
            } else {
                let ui = self.get_ur32(idx, 6);
                let suf = if ist.is_signed() { "S32" } else { "U32" };
                self.line(format!(
                    "UIMAD.WIDE.{suf} UR{d}, {}, {elem_bytes}, UR{b}",
                    Self::fmt_ureg(ui)
                ));
            }
            return Ok(());
        }

        // Vector GPR fallback path
        let b = self.get_r64(base, 2);
        let d = self.dst_r64(dst);

        if let Some(k) = self.const_int(idx) {
            let bytes = ((k as i128) * (elem_bytes as i128)) as u64;
            let lo = bytes as u32;
            let hi = (bytes >> 32) as u32;
            self.line(format!("IADD3 R{d}, P0, R{b}, {}, RZ", fmt_imm(lo)));
            self.line(format!(
                "IADD3.X R{}, R{}, {}, RZ, P0",
                d + 1,
                b + 1,
                fmt_imm(hi)
            ));
            return Ok(());
        }

        let IrType::Scalar(ist) = self.m.val_ty(idx) else {
            unreachable!()
        };
        if ist.is_64bit() {
            let ri = self.get_r64(idx, 4);
            match elem_bytes {
                1 => {
                    self.line(format!("IADD3 R{d}, P0, R{b}, R{ri}, RZ"));
                    self.line(format!(
                        "IADD3.X R{}, R{}, R{}, RZ, P0",
                        d + 1,
                        b + 1,
                        ri + 1
                    ));
                }
                2 | 4 | 8 => {
                    let sh = elem_bytes.trailing_zeros();
                    if d == ri {
                        self.line(format!("LEA R6, P0, R{ri}, R{b}, {sh}"));
                        self.line(format!(
                            "LEA.HI.X R7, R{ri}, R{}, R{}, {sh}, P0",
                            b + 1,
                            ri + 1
                        ));
                        self.line(format!("MOV R{d}, R6"));
                        self.line(format!("MOV R{}, R7", d + 1));
                    } else {
                        self.line(format!("LEA R{d}, P0, R{ri}, R{b}, {sh}"));
                        self.line(format!(
                            "LEA.HI.X R{}, R{ri}, R{}, R{}, {sh}, P0",
                            d + 1,
                            b + 1,
                            ri + 1
                        ));
                    }
                }
                _ => unreachable!(),
            }
        } else {
            let ri = self.get_r32(idx, 1);
            let suf = if ist.is_signed() { "S32" } else { "U32" };
            self.line(format!(
                "IMAD.WIDE.{suf} R{d}, {}, {elem_bytes}, R{b}",
                Self::fmt_reg(ri)
            ));
        }
        Ok(())
    }

    fn emit_binary(
        &mut self,
        dst: ValueId,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        sp: Span,
    ) -> Result<(), LangError> {
        let lty = self.m.val_ty(lhs);
        let dst_is_scalar = self.is_scalar_loc(dst);

        // Fused 3-input `LOP3` for vector/mask bitwise ops: `(a op1 b) op2 c`
        let is_bit_op = matches!(
            op,
            BinOp::BitAnd | BinOp::LogAnd | BinOp::BitOr | BinOp::LogOr | BinOp::BitXor
        );
        if is_bit_op && !dst_is_scalar {
            let lop3_triple = if let Some(&(op1, a, b)) = self.folds.folded_lop3.get(&lhs) {
                Some((op1, a, b, rhs))
            } else {
                self.folds
                    .folded_lop3
                    .get(&rhs)
                    .map(|&(op1, a, b)| (op1, a, b, lhs))
            };
            if let Some((op1, a, b, c)) = lop3_triple {
                let eval_lut = |bop: BinOp, x: u8, y: u8| -> u8 {
                    match bop {
                        BinOp::BitAnd | BinOp::LogAnd => x & y,
                        BinOp::BitOr | BinOp::LogOr => x | y,
                        BinOp::BitXor => x ^ y,
                        _ => unreachable!(),
                    }
                };
                // Place any non-GPR operand (imm32 / UR / cbuf) in `src1` (0xCC) to avoid a MOV.
                let (r0_v, s1_v, r2_v, lut) = if !self.is_vec_gpr_loc(b) {
                    (a, b, c, eval_lut(op, eval_lut(op1, 0xF0, 0xCC), 0xAA))
                } else if !self.is_vec_gpr_loc(a) {
                    (b, a, c, eval_lut(op, eval_lut(op1, 0xF0, 0xCC), 0xAA))
                } else if !self.is_vec_gpr_loc(c) {
                    (a, c, b, eval_lut(op, eval_lut(op1, 0xF0, 0xAA), 0xCC))
                } else {
                    (a, b, c, eval_lut(op, eval_lut(op1, 0xF0, 0xCC), 0xAA))
                };
                let r0 = self.get_r32(r0_v, 1);
                let s1 = self.alu_src32(s1_v);
                let r2 = self.get_r32(r2_v, 2);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "LOP3 R{d}, {}, {s1}, {}, 0x{lut:02x}",
                    Self::fmt_reg(r0),
                    Self::fmt_reg(r2)
                ));
                return Ok(());
            }
        }

        // Mask bitwise ops (0/1 per lane)
        if lty == IrType::Mask {
            let (lhs, rhs) = if !self.is_vec_gpr_loc(lhs) && self.is_vec_gpr_loc(rhs) {
                (rhs, lhs)
            } else {
                (lhs, rhs)
            };
            let rl = self.get_r32(lhs, 1);
            let rt = self.alu_src32(rhs);
            let d = self.dst_r32(dst);
            let lut = match op {
                BinOp::BitAnd | BinOp::LogAnd => "0xc0",
                BinOp::BitOr | BinOp::LogOr => "0xfc",
                BinOp::BitXor => "0x3c",
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported mask binary op {op:?} on SM75"),
                    ));
                }
            };
            self.line(format!("LOP3 R{d}, {}, {rt}, RZ, {lut}", Self::fmt_reg(rl)));
            return Ok(());
        }

        // 64-bit scalar integer / pointer ops
        if is_64bit_ty(lty) {
            if dst_is_scalar {
                return self.emit_binary_u64(dst, op, lhs, rhs, lty, sp);
            } else {
                return self.emit_binary_r64(dst, op, lhs, rhs, lty, sp);
            }
        }

        // 32-bit Scalar or Vec ops
        let elem = match lty {
            IrType::Scalar(s) | IrType::Vec(s) => s,
            _ => {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unsupported binary type {lty} on SM75"),
                ));
            }
        };

        // Uniform 32-bit integer/bool ops (all on UDP!)
        if dst_is_scalar && elem != ScalarType::F32 {
            let ul = self.get_ur32(lhs, 4);
            let rt = self.ualu_src32(rhs, 5);
            let d = self.dst_ur32(dst);
            let lr = Self::fmt_ureg(ul);

            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                let cc = match op {
                    BinOp::Eq => "EQ",
                    BinOp::Ne => "NE",
                    BinOp::Lt => "LT",
                    BinOp::Le => "LE",
                    BinOp::Gt => "GT",
                    BinOp::Ge => "GE",
                    _ => unreachable!(),
                };
                let suf = if elem.is_signed() { "S32" } else { "U32" };
                self.line(format!("UISETP.{cc}.{suf}.AND UP0, UPT, {lr}, {rt}, UPT"));
                self.line(format!("USEL UR{d}, URZ, 1, !UP0"));
                return Ok(());
            }

            match op {
                BinOp::Add => self.line(format!("UIADD3 UR{d}, {lr}, {rt}, URZ")),
                BinOp::Sub => {
                    let ur = self.get_ur32(rhs, 5);
                    self.line(format!(
                        "UIADD3 UR{d}, {lr}, -{}, URZ",
                        Self::fmt_ureg(ur)
                    ));
                }
                BinOp::Mul => self.line(format!("UIMAD UR{d}, {lr}, {rt}, URZ")),
                BinOp::BitAnd | BinOp::LogAnd => {
                    self.line(format!("ULOP3 UR{d}, {lr}, {rt}, URZ, 0xc0"))
                }
                BinOp::BitOr | BinOp::LogOr => {
                    self.line(format!("ULOP3 UR{d}, {lr}, {rt}, URZ, 0xfc"))
                }
                BinOp::BitXor => self.line(format!("ULOP3 UR{d}, {lr}, {rt}, URZ, 0x3c")),
                BinOp::Shl => self.line(format!("USHF.L.U32.W UR{d}, {lr}, {rt}, URZ")),
                BinOp::Shr => {
                    if elem.is_signed() {
                        self.line(format!("USHF.R.S32.W.HI UR{d}, URZ, {rt}, {lr}"));
                    } else {
                        self.line(format!("USHF.R.U32.W UR{d}, {lr}, {rt}, URZ"));
                    }
                }
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported uniform 32-bit integer op {op:?} on SM75"),
                    ));
                }
            }
            return Ok(());
        }

        // Fused integer IMAD (`Add(Mul(a, b), c)`) and 3-input IADD3 (`Add(Add(a, b), c)`)
        // Fused byte-permute (`PRMT`) patterns (e.g. `(a >> 16) | (b << 16)`, `u16 | (b << 16)`,
        // `(x >> 8|16|24) & 0xff`).
        if let Some(&(a, sel, b_opt)) = self.folds.folded_prmt.get(&dst) {
            let ra = self.get_r32(a, 1);
            let rb = match b_opt {
                Some(b) => self.get_r32(b, 2),
                None => 255,
            };
            let d = self.dst_r32(dst);
            self.line(format!(
                "PRMT R{d}, {}, 0x{sel:x}, {}",
                Self::fmt_reg(ra),
                Self::fmt_reg(rb)
            ));
            return Ok(());
        }

        if op == BinOp::Add && matches!(self.m.val_ty(dst), IrType::Vec(ScalarType::I32 | ScalarType::U32)) {
            let imad_pair = if let Some(&(ml, mr)) = self.folds.folded_imad.get(&lhs) {
                Some((ml, mr, rhs))
            } else {
                self.folds.folded_imad.get(&rhs).map(|&(ml, mr)| (ml, mr, lhs))
            };
            if let Some((ml, mr, addend)) = imad_pair {
                let (ml, mr) = if !self.is_vec_gpr_loc(ml) && self.is_vec_gpr_loc(mr) {
                    (mr, ml)
                } else {
                    (ml, mr)
                };
                let rml = self.get_r32(ml, 1);
                let rmt = self.alu_src32(mr);
                let rc = self.get_r32(addend, 2);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "IMAD R{d}, {}, {rmt}, {}",
                    Self::fmt_reg(rml),
                    Self::fmt_reg(rc)
                ));
                return Ok(());
            }
            let iadd3_triple = if let Some(&(al, ar)) = self.folds.folded_iadd3.get(&lhs) {
                Some((al, ar, rhs))
            } else {
                self.folds.folded_iadd3.get(&rhs).map(|&(al, ar)| (al, ar, lhs))
            };
            if let Some((a, b, c)) = iadd3_triple {
                let (r0_v, s1_v, r2_v) = if !self.is_vec_gpr_loc(b) {
                    (a, b, c)
                } else if !self.is_vec_gpr_loc(a) {
                    (b, a, c)
                } else if !self.is_vec_gpr_loc(c) {
                    (a, c, b)
                } else {
                    (a, b, c)
                };
                let r0 = self.get_r32(r0_v, 1);
                let s1 = self.alu_src32(s1_v);
                let r2 = self.get_r32(r2_v, 2);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "IADD3 R{d}, {}, {s1}, {}",
                    Self::fmt_reg(r0),
                    Self::fmt_reg(r2)
                ));
                return Ok(());
            }
        }

        // Vector / FP32 ops (commute lhs/rhs for commutative ops when lhs is non-GPR and rhs is GPR)
        let is_comm = matches!(
            op,
            BinOp::Add
                | BinOp::Mul
                | BinOp::BitAnd
                | BinOp::LogAnd
                | BinOp::BitOr
                | BinOp::LogOr
                | BinOp::BitXor
                | BinOp::Eq
                | BinOp::Ne
        );
        let (lhs, rhs) = if is_comm && !self.is_vec_gpr_loc(lhs) && self.is_vec_gpr_loc(rhs) {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };

        let rl = self.get_r32(lhs, 1);
        let rt = self.alu_src32(rhs);
        let lr = Self::fmt_reg(rl);

        // Comparisons -> 0/1 (GPR for Vec/Mask/fallback, or R2UR into UR for Scalar(F32) cmp!)
        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            if elem == ScalarType::F32 {
                let cc = match op {
                    BinOp::Eq => "EQ",
                    BinOp::Ne => "NEU",
                    BinOp::Lt => "LT",
                    BinOp::Le => "LE",
                    BinOp::Gt => "GT",
                    BinOp::Ge => "GE",
                    _ => unreachable!(),
                };
                self.line(format!("FSETP.{cc}.AND P0, PT, {lr}, {rt}, PT"));
            } else {
                let cc = match op {
                    BinOp::Eq => "EQ",
                    BinOp::Ne => "NE",
                    BinOp::Lt => "LT",
                    BinOp::Le => "LE",
                    BinOp::Gt => "GT",
                    BinOp::Ge => "GE",
                    _ => unreachable!(),
                };
                let suf = if elem.is_signed() { "S32" } else { "U32" };
                self.line(format!("ISETP.{cc}.{suf}.AND P0, PT, {lr}, {rt}, PT"));
            }
            if dst_is_scalar {
                let ud = self.dst_ur32(dst);
                self.line("SEL R1, RZ, 1, !P0");
                self.line(format!("R2UR UR{ud}, R1"));
            } else {
                let d = self.dst_r32(dst);
                self.line(format!("SEL R{d}, RZ, 1, !P0"));
                self.p0_cache = Some(dst);
            }
            return Ok(());
        }

        let d = self.dst_r32(dst);

        // F32 arithmetic
        if elem == ScalarType::F32 {
            match op {
                BinOp::Add => self.line(format!("FADD R{d}, {lr}, {rt}")),
                BinOp::Sub => {
                    if rt.starts_with('R') || rt.starts_with("UR") || rt.starts_with("c[") {
                        self.line(format!("FADD R{d}, {lr}, -{rt}"));
                    } else {
                        let rr = self.get_r32(rhs, 2);
                        self.line(format!("FADD R{d}, {lr}, -{}", Self::fmt_reg(rr)));
                    }
                }
                BinOp::Mul => self.line(format!("FMUL R{d}, {lr}, {rt}")),
                BinOp::Div => {
                    self.line(format!("MUFU.RCP R2, {rt}"));
                    self.line(format!("FMUL R{d}, {lr}, R2"));
                }
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported f32 op {op:?} on SM75"),
                    ));
                }
            }
            return Ok(());
        }

        // 32-bit vector integer / bool ops
        match op {
            BinOp::Add => self.line(format!("IADD3 R{d}, {lr}, {rt}, RZ")),
            BinOp::Sub => {
                if rt.starts_with('R') || rt.starts_with("UR") || rt.starts_with("c[") {
                    self.line(format!("IADD3 R{d}, {lr}, -{rt}, RZ"));
                } else {
                    let rr = self.get_r32(rhs, 2);
                    self.line(format!("IADD3 R{d}, {lr}, -{}, RZ", Self::fmt_reg(rr)));
                }
            }
            BinOp::Mul => self.line(format!("IMAD R{d}, {lr}, {rt}, RZ")),
            BinOp::BitAnd | BinOp::LogAnd => self.line(format!("LOP3 R{d}, {lr}, {rt}, RZ, 0xc0")),
            BinOp::BitOr | BinOp::LogOr => self.line(format!("LOP3 R{d}, {lr}, {rt}, RZ, 0xfc")),
            BinOp::BitXor => self.line(format!("LOP3 R{d}, {lr}, {rt}, RZ, 0x3c")),
            BinOp::Shl => self.line(format!("SHF.L.U32.W R{d}, {lr}, {rt}, RZ")),
            BinOp::Shr => {
                if elem.is_signed() {
                    self.line(format!("SHF.R.S32.W.HI R{d}, RZ, {rt}, {lr}"));
                } else {
                    self.line(format!("SHF.R.U32.W R{d}, {lr}, {rt}, RZ"));
                }
            }
            _ => {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unsupported 32-bit integer op {op:?} on SM75"),
                ));
            }
        }
        Ok(())
    }

    fn emit_binary_u64(
        &mut self,
        dst: ValueId,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        lty: IrType,
        sp: Span,
    ) -> Result<(), LangError> {
        let ul = self.get_ur64(lhs, 4);
        let ur = self.get_ur64(rhs, 6);
        let signed = matches!(lty, IrType::Scalar(ScalarType::I64));

        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            let d = self.dst_ur32(dst);
            match op {
                BinOp::Eq | BinOp::Ne => {
                    self.line(format!("ULOP3 UR8, UR{ul}, UR{ur}, URZ, 0x3c"));
                    self.line(format!(
                        "ULOP3 UR9, UR{}, UR{}, URZ, 0x3c",
                        ul + 1,
                        ur + 1
                    ));
                    self.line("ULOP3 UR8, UR8, UR9, URZ, 0xfc");
                    let cc = if op == BinOp::Eq { "EQ" } else { "NE" };
                    self.line(format!("UISETP.{cc}.U32.AND UP0, UPT, UR8, URZ, UPT"));
                    self.line(format!("USEL UR{d}, URZ, 1, !UP0"));
                }
                _ => {
                    let suf = if signed { "S32" } else { "U32" };
                    let (hi_strict, lo_cc) = match op {
                        BinOp::Lt => ("LT", "LT"),
                        BinOp::Le => ("LT", "LE"),
                        BinOp::Gt => ("GT", "GT"),
                        BinOp::Ge => ("GT", "GE"),
                        _ => unreachable!(),
                    };
                    self.line(format!(
                        "UISETP.{hi_strict}.{suf}.AND UP0, UPT, UR{}, UR{}, UPT",
                        ul + 1,
                        ur + 1
                    ));
                    self.line(format!(
                        "UISETP.EQ.U32.AND UP1, UPT, UR{}, UR{}, UPT",
                        ul + 1,
                        ur + 1
                    ));
                    self.line(format!(
                        "UISETP.{lo_cc}.U32.AND UP2, UPT, UR{ul}, UR{ur}, UPT"
                    ));
                    self.line("USEL UR8, URZ, 1, !UP2");
                    self.line("USEL UR9, URZ, 1, !UP0");
                    self.line(format!("USEL UR{d}, UR8, UR9, UP1"));
                }
            }
            return Ok(());
        }

        let d = self.dst_ur64(dst);
        match op {
            BinOp::Add => {
                let up = self.next_carry_up();
                self.line(format!("UIADD3 UR{d}, UP{up}, UR{ul}, UR{ur}, URZ"));
                self.line(format!(
                    "UIADD3.X UR{}, UR{}, UR{}, URZ, UP{up}",
                    d + 1,
                    ul + 1,
                    ur + 1
                ));
            }
            BinOp::Sub => {
                let up = self.next_carry_up();
                self.line(format!("ULOP3 UR8, UR{ur}, URZ, URZ, 0x0f"));
                self.line(format!("UIADD3 UR{d}, UP{up}, UR{ul}, 1, UR8"));
                self.line(format!("ULOP3 UR9, UR{}, URZ, URZ, 0x0f", ur + 1));
                self.line(format!(
                    "UIADD3.X UR{}, UR{}, UR9, URZ, UP{up}",
                    d + 1,
                    ul + 1
                ));
            }
            BinOp::Mul => {
                self.line(format!("UIMAD.WIDE.U32 UR8, UR{ul}, UR{ur}, URZ"));
                self.line(format!("UIMAD UR9, UR{ul}, UR{}, UR9", ur + 1));
                self.line(format!("UIMAD UR9, UR{}, UR{ur}, UR9", ul + 1));
                self.line(format!("UMOV UR{d}, UR8"));
                self.line(format!("UMOV UR{}, UR9", d + 1));
            }
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                let lut = match op {
                    BinOp::BitAnd => "0xc0",
                    BinOp::BitOr => "0xfc",
                    BinOp::BitXor => "0x3c",
                    _ => unreachable!(),
                };
                self.line(format!("ULOP3 UR{d}, UR{ul}, UR{ur}, URZ, {lut}"));
                self.line(format!(
                    "ULOP3 UR{}, UR{}, UR{}, URZ, {lut}",
                    d + 1,
                    ul + 1,
                    ur + 1
                ));
            }
            BinOp::Shl => {
                self.line(format!("USHF.L.U64.W.HI UR9, UR{ul}, UR{ur}, UR{}", ul + 1));
                self.line(format!("USHF.L.U64.W UR8, UR{ul}, UR{ur}, URZ"));
                self.line(format!("UISETP.GE.U32.AND UP0, UPT, UR{ur}, 32, UPT"));
                self.line("USEL UR9, UR8, UR9, UP0");
                self.line("USEL UR8, URZ, UR8, UP0");
                self.line(format!("UMOV UR{d}, UR8"));
                self.line(format!("UMOV UR{}, UR9", d + 1));
            }
            BinOp::Shr => {
                let s64 = if signed { "S64" } else { "U64" };
                self.line(format!("USHF.R.{s64}.W UR8, UR{ul}, UR{ur}, UR{}", ul + 1));
                if signed {
                    self.line(format!("USHF.R.S32.W.HI UR9, URZ, UR{ur}, UR{}", ul + 1));
                    self.line(format!("USHF.R.S32.W.HI UR4, URZ, 31, UR{}", ul + 1));
                    self.line(format!("UISETP.GE.U32.AND UP0, UPT, UR{ur}, 32, UPT"));
                    self.line("USEL UR8, UR9, UR8, UP0");
                    self.line("USEL UR9, UR4, UR9, UP0");
                } else {
                    self.line(format!("USHF.R.U32.W UR9, UR{}, UR{ur}, URZ", ul + 1));
                    self.line(format!("UISETP.GE.U32.AND UP0, UPT, UR{ur}, 32, UPT"));
                    self.line("USEL UR8, UR9, UR8, UP0");
                    self.line("USEL UR9, URZ, UR9, UP0");
                }
                self.line(format!("UMOV UR{d}, UR8"));
                self.line(format!("UMOV UR{}, UR9", d + 1));
            }
            _ => {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unsupported uniform 64-bit op {op:?} on SM75"),
                ));
            }
        }
        Ok(())
    }

    fn emit_binary_r64(
        &mut self,
        dst: ValueId,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        lty: IrType,
        sp: Span,
    ) -> Result<(), LangError> {
        let rl = self.get_r64(lhs, 2);
        let rr = self.get_r64(rhs, 4);
        let signed = matches!(lty, IrType::Scalar(ScalarType::I64));

        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            let d = self.dst_r32(dst);
            match op {
                BinOp::Eq | BinOp::Ne => {
                    self.line(format!("LOP3 R1, R{rl}, R{rr}, RZ, 0x3c"));
                    self.line(format!("LOP3 R6, R{}, R{}, RZ, 0x3c", rl + 1, rr + 1));
                    self.line("LOP3 R1, R1, R6, RZ, 0xfc");
                    let cc = if op == BinOp::Eq { "EQ" } else { "NE" };
                    self.line(format!("ISETP.{cc}.U32.AND P0, PT, R1, RZ, PT"));
                    self.line(format!("SEL R{d}, RZ, 1, !P0"));
                }
                _ => {
                    let suf = if signed { "S32" } else { "U32" };
                    let (hi_strict, lo_cc) = match op {
                        BinOp::Lt => ("LT", "LT"),
                        BinOp::Le => ("LT", "LE"),
                        BinOp::Gt => ("GT", "GT"),
                        BinOp::Ge => ("GT", "GE"),
                        _ => unreachable!(),
                    };
                    self.line(format!(
                        "ISETP.{hi_strict}.{suf}.AND P0, PT, R{}, R{}, PT",
                        rl + 1,
                        rr + 1
                    ));
                    self.line(format!(
                        "ISETP.EQ.U32.AND P1, PT, R{}, R{}, PT",
                        rl + 1,
                        rr + 1
                    ));
                    self.line(format!(
                        "ISETP.{lo_cc}.U32.AND P2, PT, R{rl}, R{rr}, PT"
                    ));
                    self.line("SEL R1, RZ, 1, !P2");
                    self.line("SEL R6, RZ, 1, !P0");
                    self.line(format!("SEL R{d}, R1, R6, P1"));
                }
            }
            return Ok(());
        }

        let d = self.dst_r64(dst);
        match op {
            BinOp::Add => {
                self.line(format!("IADD3 R{d}, P0, R{rl}, R{rr}, RZ"));
                self.line(format!(
                    "IADD3.X R{}, R{}, R{}, RZ, P0",
                    d + 1,
                    rl + 1,
                    rr + 1
                ));
            }
            BinOp::Sub => {
                self.line(format!("LOP3 R1, R{rr}, RZ, RZ, 0x0f"));
                self.line(format!("IADD3 R{d}, P0, R{rl}, 1, R1"));
                self.line(format!("LOP3 R1, R{}, RZ, RZ, 0x0f", rr + 1));
                self.line(format!(
                    "IADD3.X R{}, R{}, R1, RZ, P0",
                    d + 1,
                    rl + 1
                ));
            }
            BinOp::Mul => {
                self.line(format!("IMAD.WIDE.U32 R6, R{rl}, R{rr}, RZ"));
                self.line(format!("IMAD R7, R{rl}, R{}, R7", rr + 1));
                self.line(format!("IMAD R7, R{}, R{rr}, R7", rl + 1));
                self.line(format!("MOV R{d}, R6"));
                self.line(format!("MOV R{}, R7", d + 1));
            }
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                let lut = match op {
                    BinOp::BitAnd => "0xc0",
                    BinOp::BitOr => "0xfc",
                    BinOp::BitXor => "0x3c",
                    _ => unreachable!(),
                };
                self.line(format!("LOP3 R{d}, R{rl}, R{rr}, RZ, {lut}"));
                self.line(format!(
                    "LOP3 R{}, R{}, R{}, RZ, {lut}",
                    d + 1,
                    rl + 1,
                    rr + 1
                ));
            }
            BinOp::Shl => {
                self.line(format!("SHF.L.U64.W.HI R7, R{rl}, R{rr}, R{}", rl + 1));
                self.line(format!("SHF.L.U64.W R6, R{rl}, R{rr}, RZ"));
                self.line(format!("ISETP.GE.U32.AND P0, PT, R{rr}, 32, PT"));
                self.line("SEL R7, R6, R7, P0");
                self.line("SEL R6, RZ, R6, P0");
                self.line(format!("MOV R{d}, R6"));
                self.line(format!("MOV R{}, R7", d + 1));
            }
            BinOp::Shr => {
                let s64 = if signed { "S64" } else { "U64" };
                self.line(format!("SHF.R.{s64}.W R6, R{rl}, R{rr}, R{}", rl + 1));
                if signed {
                    self.line(format!("SHF.R.S32.W.HI R7, RZ, R{rr}, R{}", rl + 1));
                    self.line(format!("SHF.R.S32.W.HI R1, RZ, 31, R{}", rl + 1));
                    self.line(format!("ISETP.GE.U32.AND P0, PT, R{rr}, 32, PT"));
                    self.line("SEL R6, R7, R6, P0");
                    self.line("SEL R7, R1, R7, P0");
                } else {
                    self.line(format!("SHF.R.U32.W R7, R{}, R{rr}, RZ", rl + 1));
                    self.line(format!("ISETP.GE.U32.AND P0, PT, R{rr}, 32, PT"));
                    self.line("SEL R6, R7, R6, P0");
                    self.line("SEL R7, RZ, R7, P0");
                }
                self.line(format!("MOV R{d}, R6"));
                self.line(format!("MOV R{}, R7", d + 1));
            }
            _ => {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unsupported 64-bit op {op:?} on SM75"),
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_inline_asm(
        &mut self,
        res: Option<ValueId>,
        input_names: &[String],
        inputs: &[ValueId],
        inout_names: &[String],
        inouts: &[ValueId],
        scratch_s: u32,
        scratch_v: u32,
        raw_asm: &str,
        sp: Span,
    ) -> Result<(), LangError> {
        let mut busy = [false; 248];
        if self.uses_lane_id {
            busy[0] = true;
        }
        for &r in &self.ra.used_vec_regs {
            if (r as usize) < busy.len() {
                busy[r as usize] = true;
            }
        }
        let pick_r32 = |busy: &mut [bool; 248]| -> Result<u8, LangError> {
            for r in 1u8..248 {
                if !busy[r as usize] {
                    busy[r as usize] = true;
                    return Ok(r);
                }
            }
            Err(LangError::new(
                sp.line,
                sp.col,
                "out of GPRs in SM75 @asm block",
            ))
        };
        let pick_r64 = |busy: &mut [bool; 248]| -> Result<u8, LangError> {
            for r in (2u8..248).step_by(2) {
                if !busy[r as usize] && !busy[(r + 1) as usize] {
                    busy[r as usize] = true;
                    busy[(r + 1) as usize] = true;
                    return Ok(r);
                }
            }
            Err(LangError::new(
                sp.line,
                sp.col,
                "out of 64-bit GPR pairs in SM75 @asm block",
            ))
        };

        let mut subs: Vec<(String, String)> = Vec::new();
        // Inputs
        for (name, &val) in input_names.iter().zip(inputs.iter()) {
            let ty = self.m.val_ty(val);
            if is_64bit_ty(ty) {
                let r = if let PhysLoc::Reg(RegClass::Vec, reg) = self.ra.locs[val.0 as usize] {
                    reg as u8
                } else {
                    let tmp = pick_r64(&mut busy)?;
                    self.get_r64(val, tmp)
                };
                subs.push((format!("$({name})"), format!("R{r}")));
                subs.push((format!("$({name}.lo)"), format!("R{r}")));
                subs.push((format!("$({name}.hi)"), format!("R{}", r + 1)));
            } else {
                let r = if let PhysLoc::Reg(RegClass::Vec, reg) = self.ra.locs[val.0 as usize] {
                    reg as u8
                } else {
                    let tmp = pick_r32(&mut busy)?;
                    self.get_r32(val, tmp)
                };
                subs.push((format!("$({name})"), Self::fmt_reg(r)));
            }
        }
        // Inouts
        let tuple_val = res;
        for (i, (name, &val)) in inout_names.iter().zip(inouts.iter()).enumerate() {
            let ty = self.m.val_ty(val);
            if is_64bit_ty(ty) {
                let r = pick_r64(&mut busy)?;
                let src_r = self.get_r64(val, r);
                if src_r != r {
                    self.line(format!("MOV R{r}, R{src_r}"));
                    self.line(format!("MOV R{}, R{}", r + 1, src_r + 1));
                }
                if let Some(tv) = tuple_val {
                    self.asm_inout_locs.insert((tv, i as u8), (true, r));
                }
                subs.push((format!("$({name})"), format!("R{r}")));
                subs.push((format!("$({name}.lo)"), format!("R{r}")));
                subs.push((format!("$({name}.hi)"), format!("R{}", r + 1)));
            } else {
                let r = pick_r32(&mut busy)?;
                let src_r = self.get_r32(val, r);
                if src_r != r {
                    self.line(format!("MOV R{r}, {}", Self::fmt_reg(src_r)));
                }
                if let Some(tv) = tuple_val {
                    self.asm_inout_locs.insert((tv, i as u8), (false, r));
                }
                subs.push((format!("$({name})"), format!("R{r}")));
            }
        }
        // Scratch registers: expose both `$(sN)` and `$(vN)` as free GPRs
        for i in 0..scratch_s {
            let r = pick_r32(&mut busy)?;
            subs.push((format!("$(s{i})"), format!("R{r}")));
        }
        for i in 0..scratch_v {
            let r = pick_r32(&mut busy)?;
            subs.push((format!("$(v{i})"), format!("R{r}")));
        }

        let mut expanded = raw_asm.to_owned();
        for (pat, rep) in &subs {
            expanded = expanded.replace(pat, rep);
        }
        for line in expanded.lines() {
            let t = line.trim();
            if !t.is_empty() {
                self.line(t);
            }
        }
        Ok(())
    }
}

fn fmt_imm(u: u32) -> String {
    if u == 0 {
        "RZ".to_owned()
    } else {
        format!("0x{u:x}")
    }
}

fn fmt_uimm(u: u32) -> String {
    if u == 0 {
        "URZ".to_owned()
    } else {
        format!("0x{u:x}")
    }
}

fn ldg_suffix(elem: ScalarType) -> &'static str {
    match elem {
        ScalarType::U8 | ScalarType::Bool => "U8",
        ScalarType::I8 => "S8",
        ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "U16",
        ScalarType::I16 => "S16",
        ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => "32",
        ScalarType::U64 | ScalarType::I64 => "64",
    }
}

fn stg_suffix(elem: ScalarType) -> &'static str {
    match elem {
        ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => "U8",
        ScalarType::U16 | ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => "U16",
        ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => "32",
        ScalarType::U64 | ScalarType::I64 => "64",
    }
}
