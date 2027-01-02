//! IR-based `.spcl` -> AMD RDNA 3.5 (`gfx1150`..`gfx1153`) & RDNA 4 (`gfx1200`..`gfx1201`) lowering.
//!
//! Consumes the shared optimized SSA IR (`ir.rs` + `opt.rs`) and multi-width linear-scan
//! register allocator (`regalloc.rs`), emitting:
//! - Coalesced kernarg preloads (`s_load_b512`/`b256`/`b128`/`b64`/`b32`)
//! - Real SGPR (32-bit + even-aligned 64-bit pairs) & VGPR (32-bit + 128-bit quads) live-range reuse
//! - Zero-copy `Quad`/`Extract`, `Ptr->Ptr Cast`, `Bitcast`, and `Splat` SGPR-`src0` folding
//! - Immediate `offset:N` addressing folding (`0..=4095` VMEM, `0..=0x7ffff` SMEM K$)
//! - Fused `s_cmp_*` + `s_cbranch_scc0/1` branches and inline `-16..=64` / float constants
//! - Read-only scalar K$ loads via shared `opt::PtrAliasInfo`
//! - Deferred `vmcnt`/`loadcnt`, `lgkmcnt`/`kmcnt`, `dscnt`, deferred `f16`/`bf16` widening,
//!   and per-pointer-root `vscnt`/`storecnt`
//! - Cycle-free 32/64-bit SGPR & VGPR parallel copies on block edges
//!
//! Register conventions (Wave32):
//! - `s[0:1]`: kernarg pointer (preserved for the entire kernel).
//! - `s2..s7`: reserved internal scratch SGPRs (`s[2:3]`, `s[4:5]`, `s[6:7]` even-aligned).
//! - `v0`:     hardware `lane_id` (0..31, preserved for the entire kernel).
//! - `v1`:     precomputed `lane_id * 4` byte offset (preserved).
//! - `v2`:     precomputed `lane_id * 16` byte offset (when kernel uses `vload4`/`vstore4`).
//! - `v3`:     reserved internal scratch VGPR.
//! - `v4..v7`: 4 contiguous reserved scratch VGPRs (`v[4:5]`, `v[6:7]`, `v[4:7]`).
//! - `s8..s103`: fixed prologue SGPRs (gid, wave_id, coalesced kernargs) + linear-scan SGPRs.
//! - `v8..v254`: linear-scan VGPRs (single VGPRs and contiguous 4-VGPR quads).

use crate::ast::{BinOp, ConstVal, ScalarType, Span, UnOp};
use crate::ir::*;
use crate::opt::{self, PtrAliasInfo};
use crate::regalloc::{self, CopyOp, PhysLoc, RegAllocConfig, RegAllocResult, RegClass};
use crate::typeck::CheckedProgram;
use crate::LangError;
use spasm_isa::Arch;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

pub fn lower_to_rdna(prog: &CheckedProgram, arch: Arch) -> Result<String, LangError> {
    let mut module = build_ir(prog, arch)?;
    opt::optimize(&mut module);
    if let Err(e) = module.verify() {
        return Err(LangError::new(
            0,
            0,
            format!("internal IR verification error: {e}"),
        ));
    }
    emit_rdna_from_ir(&module, prog)
}

fn rdna_class_of(ty: IrType) -> Option<RegClass> {
    match ty {
        IrType::Scalar(_) | IrType::Ptr(_) | IrType::Mask => Some(RegClass::Scalar),
        IrType::Vec(_) | IrType::Quad(_) => Some(RegClass::Vec),
        IrType::Tuple | IrType::Void => None,
    }
}

fn rdna_width_align_of(ty: IrType) -> (u16, u16) {
    match ty {
        IrType::Ptr(_) | IrType::Scalar(ScalarType::U64 | ScalarType::I64) => (2, 2),
        IrType::Quad(_) => (4, 1),
        _ => (1, 1),
    }
}

fn gcn5_width_align_of(ty: IrType) -> (u16, u16) {
    match ty {
        IrType::Ptr(_) | IrType::Scalar(ScalarType::U64 | ScalarType::I64) | IrType::Mask => {
            (2, 2)
        }
        IrType::Quad(_) => (4, 1),
        _ => (1, 1),
    }
}

fn is_64bit_scalar_ty(ty: IrType, is_gcn5: bool) -> bool {
    matches!(
        ty,
        IrType::Ptr(_) | IrType::Scalar(ScalarType::U64 | ScalarType::I64)
    ) || (is_gcn5 && ty == IrType::Mask)
}

#[derive(Debug, Clone, Copy)]
enum ParamLoc {
    Unused,
    Sgpr32(u8),
    Sgpr64(u8),
    Kernarg(u32),
}

struct RdnaFolds {
    skip_alloc: Vec<bool>,
    /// Folded `PtrAdd`/`ByteOffset` with constant byte offset `0..=max_off` -> `(base, byte_disp)`.
    folded_ptr: HashMap<ValueId, (ValueId, u32)>,
    /// Folded LDS `SVLoadAt`/`SVStoreAt`/`SVLoad4At`/`SVStore4At` index `base + splat(c)` -> `(base, byte_disp)`.
    folded_lds_idx: HashMap<ValueId, (ValueId, u32)>,
    /// Folded zero-cost alias (`Ptr->Ptr Cast`, zero/sign-extended load widen `Cast`, `BitcastU32`, `BitcastF32`) -> `src`.
    folded_alias: HashMap<ValueId, ValueId>,
    /// Folded `Splat(scalar)` used directly as RDNA VOP `src0`.
    folded_splat: HashMap<ValueId, ValueId>,
    /// Folded `Extract { src: quad, idx }` -> `(quad_val, lane_idx)`.
    folded_quad_extract: HashMap<ValueId, (ValueId, u8)>,
    /// Folded `Branch` condition value per block.
    fused_branch_cond: Vec<Option<ValueId>>,
    /// Folded `Unary(Neg, x)` consumed exclusively by `UnaryMath(Exp, neg_x)`.
    folded_exp_neg: HashMap<ValueId, ValueId>,
}

fn analyze_rdna_folds(m: &IrModule, ptr_alias: &PtrAliasInfo) -> RdnaFolds {
    let n_vals = m.values.len();
    let n_blocks = m.blocks.len();
    let rpo = m.rpo_blocks();

    let mut skip_alloc = vec![false; n_vals];
    let mut folded_ptr: HashMap<ValueId, (ValueId, u32)> = HashMap::new();
    let mut folded_lds_idx: HashMap<ValueId, (ValueId, u32)> = HashMap::new();
    let mut folded_alias: HashMap<ValueId, ValueId> = HashMap::new();
    let mut folded_splat: HashMap<ValueId, ValueId> = HashMap::new();
    let mut folded_quad_extract: HashMap<ValueId, (ValueId, u8)> = HashMap::new();
    let mut fused_branch_cond: Vec<Option<ValueId>> = vec![None; n_blocks];
    let mut folded_exp_neg: HashMap<ValueId, ValueId> = HashMap::new();

    // Count uses and defining block for each value.
    let mut use_count = vec![0u32; n_vals];
    let mut def_bb: Vec<Option<BlockId>> = vec![None; n_vals];
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &p in &b.params {
            def_bb[p.0 as usize] = Some(bb);
        }
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            if let Some(res) = inst.result {
                def_bb[res.0 as usize] = Some(bb);
            }
            inst.op.for_each_operand(|v| {
                use_count[v.0 as usize] += 1;
            });
        }
        b.term.for_each_operand(|v| {
            use_count[v.0 as usize] += 1;
        });
    }

    // Track which values are used in InlineAsm inputs/inouts (never fold into non-register form)
    let mut in_asm = vec![false; n_vals];
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            if let IrOp::InlineAsm { inputs, inouts, .. } = &m.insts[iid.0 as usize].op {
                for &v in inputs.iter().chain(inouts.iter()) {
                    in_asm[v.0 as usize] = true;
                }
            }
        }
    }

    // Check whether entry has any store (for K$ offset limit)
    let mut any_store_in_kernel = false;
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            if matches!(
                m.insts[iid.0 as usize].op,
                IrOp::Store { .. }
                    | IrOp::VStore { .. }
                    | IrOp::VStoreMasked { .. }
                    | IrOp::VScatterMasked { .. }
                    | IrOp::VScatterMaskedWide { .. }
                    | IrOp::VStore4 { .. }
                    | IrOp::VStore4Masked { .. }
                    | IrOp::VScatter4Masked { .. }
                    | IrOp::InlineAsm { .. }
            ) {
                any_store_in_kernel = true;
                break;
            }
        }
    }

    // 1) Always skip allocation for constants, hardware registers, params, undef, and quad extracts
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            match inst.op {
                IrOp::Undef
                | IrOp::ConstInt(_)
                | IrOp::ConstFloat(_)
                | IrOp::ConstBool(_)
                | IrOp::Param(_)
                | IrOp::Gid(_)
                | IrOp::Gdim(_)
                | IrOp::LaneId
                | IrOp::WaveId => {
                    skip_alloc[res.0 as usize] = true;
                }
                IrOp::Extract { src, idx } if matches!(m.val_ty(src), IrType::Quad(_)) => {
                    if !in_asm[res.0 as usize] {
                        skip_alloc[res.0 as usize] = true;
                        folded_quad_extract.insert(res, (src, idx));
                    }
                }
                IrOp::Cast { src, to } if !in_asm[res.0 as usize] => {
                    let src_ty = m.val_ty(src);
                    let is_hw_ext_load = |v: ValueId| -> Option<ScalarType> {
                        if let ValueOrigin::Inst(siid) = m.values[v.0 as usize].origin {
                            match m.insts[siid.0 as usize].op {
                                IrOp::Load { elem, .. }
                                | IrOp::VLoad { elem, .. }
                                | IrOp::VLoadMasked { elem, .. }
                                | IrOp::VGatherMasked { elem, .. } => Some(elem),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    };
                    let zero_cost = (to.is_ptr() && src_ty.is_ptr())
                        || matches!(
                            (src_ty, to),
                            (IrType::Vec(ScalarType::U32), IrType::Vec(ScalarType::I32))
                                | (IrType::Vec(ScalarType::I32), IrType::Vec(ScalarType::U32))
                                | (
                                    IrType::Scalar(ScalarType::U32),
                                    IrType::Scalar(ScalarType::I32)
                                )
                                | (
                                    IrType::Scalar(ScalarType::I32),
                                    IrType::Scalar(ScalarType::U32)
                                )
                        )
                        || match (src_ty, to, is_hw_ext_load(src)) {
                            (
                                IrType::Vec(ScalarType::U8 | ScalarType::U16),
                                IrType::Vec(ScalarType::U32 | ScalarType::I32),
                                Some(ScalarType::U8 | ScalarType::U16),
                            )
                            | (
                                IrType::Scalar(ScalarType::U8 | ScalarType::U16),
                                IrType::Scalar(ScalarType::U32 | ScalarType::I32),
                                Some(ScalarType::U8 | ScalarType::U16),
                            )
                            | (
                                IrType::Vec(ScalarType::I8 | ScalarType::I16),
                                IrType::Vec(ScalarType::I32),
                                Some(ScalarType::I8 | ScalarType::I16),
                            )
                            | (
                                IrType::Scalar(ScalarType::I8 | ScalarType::I16),
                                IrType::Scalar(ScalarType::I32),
                                Some(ScalarType::I8 | ScalarType::I16),
                            ) => true,
                            _ => false,
                        };
                    if zero_cost {
                        skip_alloc[res.0 as usize] = true;
                        folded_alias.insert(res, src);
                    }
                }
                IrOp::BitcastU32(src) | IrOp::BitcastF32(src) if !in_asm[res.0 as usize] => {
                    skip_alloc[res.0 as usize] = true;
                    folded_alias.insert(res, src);
                }
                _ => {}
            }
        }
    }

    // 2) Pointer immediate `offset:N` folding.
    // Compute max allowed immediate byte offset per pointer value across all its uses:
    //   0x7ffff if only used by read-only K$ Load (32/64-bit),
    //   4095 if used by VMEM global_load/global_store,
    //   0 if used by non-mem ops (edges, IsNull, InlineAsm, VGatherMaskedWide, etc.).
    let mut max_ptr_off = vec![0x7ffffu32; n_vals];
    let mut used_as_mem_ptr = vec![false; n_vals];
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            match &inst.op {
                IrOp::Load { ptr, elem: _ } => {
                    used_as_mem_ptr[ptr.0 as usize] = true;
                    let is_kcache = ptr_alias.is_readonly_ptr(*ptr) || !any_store_in_kernel;
                    let lim = if is_kcache { 0x7ffff } else { 4095 };
                    max_ptr_off[ptr.0 as usize] = max_ptr_off[ptr.0 as usize].min(lim);
                }
                IrOp::Store { ptr, .. }
                | IrOp::VLoad { ptr, .. }
                | IrOp::VLoadMasked { ptr, .. }
                | IrOp::VStore { ptr, .. }
                | IrOp::VStoreMasked { ptr, .. }
                | IrOp::VGatherMasked { ptr, .. }
                | IrOp::VScatterMasked { ptr, .. }
                | IrOp::VLoad4 { ptr, .. }
                | IrOp::VLoad4Masked { ptr, .. }
                | IrOp::VGather4Masked { ptr, .. }
                | IrOp::VStore4 { ptr, .. }
                | IrOp::VStore4Masked { ptr, .. }
                | IrOp::VScatter4Masked { ptr, .. } => {
                    used_as_mem_ptr[ptr.0 as usize] = true;
                    max_ptr_off[ptr.0 as usize] = max_ptr_off[ptr.0 as usize].min(4095);
                }
                IrOp::Cast { src, to } if to.is_ptr() && m.val_ty(*src).is_ptr() => {}
                IrOp::PtrAdd { base, idx, .. } => {
                    if !matches!(
                        m.values[idx.0 as usize].origin,
                        ValueOrigin::Inst(ci) if matches!(m.insts[ci.0 as usize].op, IrOp::ConstInt(_))
                    ) {
                        max_ptr_off[base.0 as usize] = 0;
                    }
                }
                IrOp::ByteOffset { base, off } => {
                    if !matches!(
                        m.values[off.0 as usize].origin,
                        ValueOrigin::Inst(ci) if matches!(m.insts[ci.0 as usize].op, IrOp::ConstInt(_))
                    ) {
                        max_ptr_off[base.0 as usize] = 0;
                    }
                }
                other => {
                    other.for_each_operand(|opv| {
                        if m.val_ty(opv).is_ptr() {
                            max_ptr_off[opv.0 as usize] = 0;
                        }
                    });
                }
            }
        }
        b.term.for_each_operand(|opv| {
            if m.val_ty(opv).is_ptr() {
                max_ptr_off[opv.0 as usize] = 0;
            }
        });
    }
    // Propagate constraints backward through Cast / PtrAdd / ByteOffset chains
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
                    if max_ptr_off[r] < max_ptr_off[bi] {
                        max_ptr_off[bi] = max_ptr_off[r];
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

    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            if max_ptr_off[r] == 0 || !used_as_mem_ptr[r] || in_asm[r] {
                continue;
            }
            let cand = match inst.op {
                IrOp::PtrAdd {
                    base,
                    idx,
                    elem_bytes,
                } => get_const_int(idx).and_then(|k| {
                    let b = (k as i128).checked_mul(elem_bytes as i128)?;
                    if b >= 0 && b <= max_ptr_off[r] as i128 {
                        Some((base, b as u32))
                    } else {
                        None
                    }
                }),
                IrOp::ByteOffset { base, off } => get_const_int(off).and_then(|b| {
                    if b >= 0 && b <= max_ptr_off[r] as i64 {
                        Some((base, b as u32))
                    } else {
                        None
                    }
                }),
                _ => None,
            };
            if let Some((mut base, mut disp)) = cand {
                // Chase through folded ptr aliases/offsets if total disp stays within limit
                loop {
                    if let Some(&a) = folded_alias.get(&base) {
                        base = a;
                    } else if let Some(&(b2, d2)) = folded_ptr.get(&base) {
                        if let Some(sum) = disp.checked_add(d2) {
                            if sum <= max_ptr_off[r] {
                                base = b2;
                                disp = sum;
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

    // 2b) LDS `SVLoadAt`/`SVStoreAt`/`SVLoad4At`/`SVStore4At` constant index offset folding
    // (`idx = base + splat(c)` -> fold `c * 4` into `ds_read/ds_write offset:N`, up to 65535 B).
    let get_splat_const_int = |v: ValueId| -> Option<i64> {
        if let ValueOrigin::Inst(iid) = m.values[v.0 as usize].origin {
            if let IrOp::Splat(s) = m.insts[iid.0 as usize].op {
                return get_const_int(s);
            }
        }
        None
    };
    let mut max_lds_off = vec![65535u32; n_vals];
    let mut used_as_lds_idx = vec![false; n_vals];
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            match &inst.op {
                IrOp::SVLoadAt { buf, idx } | IrOp::SVLoad4At { buf, idx } => {
                    let base_off = m.shared_bufs[*buf as usize].byte_offset;
                    used_as_lds_idx[idx.0 as usize] = true;
                    max_lds_off[idx.0 as usize] =
                        max_lds_off[idx.0 as usize].min(65535u32.saturating_sub(base_off));
                }
                IrOp::SVStoreAt { buf, idx, val } => {
                    let base_off = m.shared_bufs[*buf as usize].byte_offset;
                    used_as_lds_idx[idx.0 as usize] = true;
                    max_lds_off[idx.0 as usize] =
                        max_lds_off[idx.0 as usize].min(65535u32.saturating_sub(base_off));
                    max_lds_off[val.0 as usize] = 0;
                }
                IrOp::SVStore4At { buf, idx, vals } => {
                    let base_off = m.shared_bufs[*buf as usize].byte_offset;
                    used_as_lds_idx[idx.0 as usize] = true;
                    max_lds_off[idx.0 as usize] =
                        max_lds_off[idx.0 as usize].min(65535u32.saturating_sub(base_off));
                    for v in vals {
                        max_lds_off[v.0 as usize] = 0;
                    }
                }
                IrOp::Binary {
                    op: BinOp::Add,
                    lhs,
                    rhs,
                } if matches!(m.val_ty(*lhs), IrType::Vec(ScalarType::U32 | ScalarType::I32)) => {
                    if get_splat_const_int(*rhs).is_none() && get_splat_const_int(*lhs).is_none() {
                        max_lds_off[lhs.0 as usize] = 0;
                        max_lds_off[rhs.0 as usize] = 0;
                    }
                }
                other => {
                    other.for_each_operand(|opv| {
                        max_lds_off[opv.0 as usize] = 0;
                    });
                }
            }
        }
        b.term.for_each_operand(|opv| {
            max_lds_off[opv.0 as usize] = 0;
        });
    }
    let mut lds_prop = true;
    while lds_prop {
        lds_prop = false;
        for &bb in &rpo {
            for &iid in &m.blocks[bb.0 as usize].insts {
                let inst = &m.insts[iid.0 as usize];
                let Some(res) = inst.result else { continue };
                let r = res.0 as usize;
                if let IrOp::Binary {
                    op: BinOp::Add,
                    lhs,
                    rhs,
                } = inst.op
                {
                    if matches!(m.val_ty(lhs), IrType::Vec(ScalarType::U32 | ScalarType::I32)) {
                        let base_opt = if get_splat_const_int(rhs).is_some() {
                            Some(lhs)
                        } else if get_splat_const_int(lhs).is_some() {
                            Some(rhs)
                        } else {
                            None
                        };
                        if let Some(base) = base_opt {
                            let bi = base.0 as usize;
                            if max_lds_off[r] < max_lds_off[bi] {
                                max_lds_off[bi] = max_lds_off[r];
                                lds_prop = true;
                            }
                            if used_as_lds_idx[r] && !used_as_lds_idx[bi] {
                                used_as_lds_idx[bi] = true;
                                lds_prop = true;
                            }
                        }
                    }
                }
            }
        }
    }
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            let Some(res) = inst.result else { continue };
            let r = res.0 as usize;
            if max_lds_off[r] == 0 || !used_as_lds_idx[r] || in_asm[r] || skip_alloc[r] {
                continue;
            }
            if let IrOp::Binary {
                op: BinOp::Add,
                lhs,
                rhs,
            } = inst.op
            {
                if matches!(m.val_ty(lhs), IrType::Vec(ScalarType::U32 | ScalarType::I32)) {
                    let cand = if let Some(k) = get_splat_const_int(rhs) {
                        Some((lhs, k))
                    } else if let Some(k) = get_splat_const_int(lhs) {
                        Some((rhs, k))
                    } else {
                        None
                    };
                    if let Some((mut base, k)) = cand {
                        let Some(b) = (k as i128).checked_mul(4) else {
                            continue;
                        };
                        if b < 0 || b > max_lds_off[r] as i128 {
                            continue;
                        }
                        let mut disp = b as u32;
                        loop {
                            if let Some(&a) = folded_alias.get(&base) {
                                base = a;
                            } else if let Some(&(b2, d2)) = folded_lds_idx.get(&base) {
                                if let Some(sum) = disp.checked_add(d2) {
                                    if sum <= max_lds_off[r] {
                                        base = b2;
                                        disp = sum;
                                        continue;
                                    }
                                }
                                break;
                            } else {
                                break;
                            }
                        }
                        skip_alloc[r] = true;
                        folded_lds_idx.insert(res, (base, disp));
                    }
                }
            }
        }
    }

    // 3) Direct SGPR `src0` folding for `IrOp::Splat(scalar)`.
    // Only fold a Splat when EVERY use is in an RDNA VOP instruction that accepts an SGPR/literal
    // operand without violating VOP3's 1-constant-bus-operand limit.
    let mut splat_ok = vec![false; n_vals];
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            if let (Some(res), IrOp::Splat(_)) = (inst.result, &inst.op) {
                if !in_asm[res.0 as usize] && use_count[res.0 as usize] > 0 {
                    splat_ok[res.0 as usize] = true;
                }
            }
        }
    }
    let is_splat_cand = |v: ValueId, ok: &[bool]| -> bool { ok[v.0 as usize] };
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            match inst.op {
                IrOp::Binary { op, lhs, rhs } => {
                    let l_sp = is_splat_cand(lhs, &splat_ok);
                    let r_sp = is_splat_cand(rhs, &splat_ok);
                    let can_fold_pair = match op {
                        BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Eq
                        | BinOp::Ne
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge => !(l_sp && r_sp),
                        BinOp::Shl | BinOp::Shr => !l_sp,
                        _ => false,
                    };
                    if !can_fold_pair {
                        splat_ok[lhs.0 as usize] = false;
                        splat_ok[rhs.0 as usize] = false;
                    }
                }
                IrOp::Min { a, b } | IrOp::Max { a, b } => {
                    if is_splat_cand(a, &splat_ok) && is_splat_cand(b, &splat_ok) {
                        splat_ok[a.0 as usize] = false;
                        splat_ok[b.0 as usize] = false;
                    }
                }
                IrOp::Fma { a, b, c } => {
                    let cnt = (is_splat_cand(a, &splat_ok) as u32)
                        + (is_splat_cand(b, &splat_ok) as u32)
                        + (is_splat_cand(c, &splat_ok) as u32);
                    if cnt > 1 {
                        splat_ok[a.0 as usize] = false;
                        splat_ok[b.0 as usize] = false;
                        splat_ok[c.0 as usize] = false;
                    }
                }
                ref other => {
                    other.for_each_operand(|v| {
                        splat_ok[v.0 as usize] = false;
                    });
                }
            }
        }
        b.term.for_each_operand(|v| {
            splat_ok[v.0 as usize] = false;
        });
    }
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            if let (Some(res), &IrOp::Splat(s)) = (inst.result, &inst.op) {
                if splat_ok[res.0 as usize] {
                    skip_alloc[res.0 as usize] = true;
                    folded_splat.insert(res, s);
                }
            }
        }
    }

    // 4) Fold `exp(-x)` (`UnaryMath(Exp, Unary(Neg, x))`) when `Unary(Neg, x)` is single-use in same block.
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            let inst = &m.insts[iid.0 as usize];
            if let (Some(res), &IrOp::UnaryMath { op: MathOp::Exp, src }) = (inst.result, &inst.op) {
                if use_count[src.0 as usize] == 1 && def_bb[src.0 as usize] == Some(bb) {
                    if let ValueOrigin::Inst(niid) = m.values[src.0 as usize].origin {
                        if let IrOp::Unary {
                            op: UnOp::Neg,
                            src: inner,
                        } = m.insts[niid.0 as usize].op
                        {
                            if !in_asm[src.0 as usize] {
                                skip_alloc[src.0 as usize] = true;
                                folded_exp_neg.insert(res, inner);
                            }
                        }
                    }
                }
            }
        }
    }

    // 5) Fused compare-branch at block terminators (eliminates `s_cselect_b32`).
    for &bb in &rpo {
        let Terminator::Branch { cond, .. } = m.blocks[bb.0 as usize].term else {
            continue;
        };
        if use_count[cond.0 as usize] != 1
            || def_bb[cond.0 as usize] != Some(bb)
            || in_asm[cond.0 as usize]
            || skip_alloc[cond.0 as usize]
        {
            continue;
        }
        let ValueOrigin::Inst(ciid) = m.values[cond.0 as usize].origin else {
            continue;
        };
        let can_fuse = match m.insts[ciid.0 as usize].op {
            IrOp::Binary { op, lhs, .. }
                if matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                ) =>
            {
                matches!(m.val_ty(lhs), IrType::Scalar(_))
            }
            IrOp::IsNull(_) | IrOp::MaskAny(_) | IrOp::Unary { op: UnOp::Not, .. } => true,
            _ => false,
        };
        if can_fuse {
            skip_alloc[cond.0 as usize] = true;
            fused_branch_cond[bb.0 as usize] = Some(cond);
        }
    }

    RdnaFolds {
        skip_alloc,
        folded_ptr,
        folded_lds_idx,
        folded_alias,
        folded_splat,
        folded_quad_extract,
        fused_branch_cond,
        folded_exp_neg,
    }
}

struct RdnaIrLower<'a> {
    m: &'a IrModule,
    prog: &'a CheckedProgram,
    arch: Arch,
    ptr_alias: PtrAliasInfo,
    folds: RdnaFolds,
    ra: RegAllocResult,
    param_locs: Vec<ParamLoc>,
    s_gidx: Option<u8>,
    s_gidy: Option<u8>,
    s_gidz: Option<u8>,
    s_wave_id: Option<u8>,
    uses_b128_lane_off: bool,
    out: String,
    next_label: u32,
    // Deferred load/store wait tracking (reset at every block boundary / barrier / asm)
    pending_vloads: [bool; 256],
    pending_half_widens: [Option<ScalarType>; 256],
    any_pending_vloads: bool,
    pending_ds: [bool; 256],
    any_pending_ds: bool,
    pending_sloads: [bool; 128],
    any_pending_sloads: bool,
    any_pending_vstores: bool,
    pending_store_roots: HashSet<u32>,
    pending_store_unknown: bool,
    has_issued_store: bool,
    /// Scratch `v3` currently holds `v{vi} << 2` for consecutive LDS `SVLoadAt`/`SVStoreAt` ops.
    cached_v3_shl2: Option<u8>,
    // Map `(inline_asm_tuple_val, inout_idx)` -> physical reg written by @asm
    asm_inout_locs: HashMap<(ValueId, u8), (bool, bool, u8)>, // (is_vec, is_64, reg)
}

fn emit_rdna_from_ir(m: &IrModule, prog: &CheckedProgram) -> Result<String, LangError> {
    let arch = m.arch;
    let ptr_alias = PtrAliasInfo::analyze(m);
    let folds = analyze_rdna_folds(m, &ptr_alias);
    let rpo = m.rpo_blocks();

    // Scan IR for actually-used hardware IDs, params, and b128 lane offsets
    let mut uses_gid = [false; 3];
    let mut uses_wave_id = false;
    let mut uses_b128_lane_off = false;
    let mut used_params = vec![false; m.params.len()];

    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            match m.insts[iid.0 as usize].op {
                IrOp::Gid(c) if (c as usize) < 3 => uses_gid[c as usize] = true,
                IrOp::WaveId => uses_wave_id = true,
                IrOp::Param(idx) if (idx as usize) < used_params.len() => {
                    used_params[idx as usize] = true;
                }
                IrOp::VLoad4 { .. }
                | IrOp::VLoad4Masked { .. }
                | IrOp::VStore4 { .. }
                | IrOp::VStore4Masked { .. } => {
                    uses_b128_lane_off = true;
                }
                IrOp::Gdim(_) => {
                    return Err(LangError::new(
                        m.insts[iid.0 as usize].span.line,
                        m.insts[iid.0 as usize].span.col,
                        "`gdim.x`/`gdim.y` is not passed in hardware SGPRs on RDNA; pass grid dimensions as kernel parameters",
                    ));
                }
                _ => {}
            }
        }
    }

    // Reserve fixed prologue SGPRs starting at s8 (s[0:1] = kernarg ptr, s2..s7 = scratch)
    let mut next_fixed_s: u8 = 8;
    let s_wave_id = if m.num_waves > 1 && uses_wave_id {
        let r = next_fixed_s;
        next_fixed_s += 1;
        Some(r)
    } else {
        None
    };
    let s_gidx = if uses_gid[0] {
        let r = next_fixed_s;
        next_fixed_s += 1;
        Some(r)
    } else {
        None
    };
    let s_gidy = if uses_gid[1] {
        let r = next_fixed_s;
        next_fixed_s += 1;
        Some(r)
    } else {
        None
    };
    let s_gidz = if uses_gid[2] {
        let r = next_fixed_s;
        next_fixed_s += 1;
        Some(r)
    } else {
        None
    };

    // Coalesced kernarg preloading into a 4-SGPR-aligned block.
    // Adaptively step down preload budget if a large kernel needs more SGPRs for loop values.
    let used_kernarg_bytes = m
        .params
        .iter()
        .enumerate()
        .filter(|&(i, _)| used_params[i])
        .map(|(_, p)| (p.offset + p.size + 3) & !3)
        .max()
        .unwrap_or(0);
    let total_dwords = (used_kernarg_bytes / 4) as u8;
    let initial_preload = if total_dwords > 24 { 16 } else { total_dwords };
    let mut budgets: Vec<u8> = vec![initial_preload];
    for b in [16u8, 8, 0] {
        if b < initial_preload && !budgets.contains(&b) {
            budgets.push(b);
        }
    }

    let is_gcn5 = arch.is_gcn5();
    let max_s: u8 = if is_gcn5 { 101 } else { 103 };
    let mut chosen: Option<(
        Option<u8>,
        u8,
        Vec<ParamLoc>,
        Vec<(u8, u8, u32, ScalarType)>,
        RegAllocResult,
    )> = None;
    let mut last_scalar_spills = 0u32;

    for &preload_dwords in &budgets {
        let preload_bytes = (preload_dwords as u32) * 4;
        let mut cur_fixed_s = next_fixed_s;
        let mut param_locs = vec![ParamLoc::Unused; m.params.len()];
        let mut sub32_fixups: Vec<(u8, u8, u32, ScalarType)> = Vec::new();
        let ka_base_s = if preload_dwords > 0 {
            let base = (cur_fixed_s + 3) & !3;
            if (base as u32) + (preload_dwords as u32) > max_s as u32 {
                continue;
            }
            cur_fixed_s = base + preload_dwords;
            let mut overflow = false;
            for (i, p) in m.params.iter().enumerate() {
                if !used_params[i] {
                    continue;
                }
                if p.offset + p.size > preload_bytes {
                    param_locs[i] = ParamLoc::Kernarg(p.offset);
                    continue;
                }
                let src_r = base + (p.offset / 4) as u8;
                if p.size == 8 {
                    param_locs[i] = ParamLoc::Sgpr64(src_r);
                } else if p.size == 4 {
                    param_locs[i] = ParamLoc::Sgpr32(src_r);
                } else {
                    let dst_r = cur_fixed_s;
                    if dst_r > max_s {
                        overflow = true;
                        break;
                    }
                    cur_fixed_s += 1;
                    param_locs[i] = ParamLoc::Sgpr32(dst_r);
                    if let crate::ast::Type::Scalar(st) = p.ty {
                        sub32_fixups.push((dst_r, src_r, (p.offset & 3) * 8, st));
                    }
                }
            }
            if overflow {
                continue;
            }
            Some(base)
        } else {
            for (i, p) in m.params.iter().enumerate() {
                if used_params[i] {
                    param_locs[i] = ParamLoc::Kernarg(p.offset);
                }
            }
            None
        };

        let scalar_regs: Vec<u16> = (cur_fixed_s as u16..=max_s as u16).collect();
        let vec_regs: Vec<u16> = (8u16..=254).collect();
        let cfg = RegAllocConfig {
            scalar_regs: &scalar_regs,
            vec_regs: &vec_regs,
            mask_regs: &[],
            class_of: rdna_class_of,
            width_align_of: if is_gcn5 {
                gcn5_width_align_of
            } else {
                rdna_width_align_of
            },
            vec_lru_bucket: None,
        };
        let ra = regalloc::allocate(m, &cfg, &folds.skip_alloc);
        last_scalar_spills = ra.num_scalar_spills;
        if ra.num_scalar_spills == 0 {
            chosen = Some((ka_base_s, preload_dwords, param_locs, sub32_fixups, ra));
            break;
        }
    }

    let Some((ka_base_s, preload_dwords, param_locs, sub32_fixups, ra)) = chosen else {
        return Err(LangError::new(
            0,
            0,
            format!(
                "RDNA SGPR limit exceeded ({last_scalar_spills} scalar spills needed in '{}')",
                m.kernel_name
            ),
        ));
    };
    if ra.num_vec_spills > 0 {
        return Err(LangError::new(
            0,
            0,
            format!(
                "RDNA VGPR limit exceeded ({} vector spills needed in '{}')",
                ra.num_vec_spills, m.kernel_name
            ),
        ));
    }

    let mut ctx = RdnaIrLower {
        m,
        prog,
        arch,
        ptr_alias,
        folds,
        ra,
        param_locs,
        s_gidx,
        s_gidy,
        s_gidz,
        s_wave_id,
        uses_b128_lane_off,
        out: String::with_capacity(4096),
        next_label: 0,
        pending_vloads: [false; 256],
        pending_half_widens: [None; 256],
        any_pending_vloads: false,
        pending_ds: [false; 256],
        any_pending_ds: false,
        pending_sloads: [false; 128],
        any_pending_sloads: false,
        any_pending_vstores: false,
        pending_store_roots: HashSet::new(),
        pending_store_unknown: false,
        has_issued_store: false,
        cached_v3_shl2: None,
        asm_inout_locs: HashMap::new(),
    };

    ctx.emit_prologue(ka_base_s, preload_dwords, &sub32_fixups);
    ctx.emit_blocks()?;
    Ok(ctx.out)
}

impl<'a> RdnaIrLower<'a> {
    fn is_rdna4(&self) -> bool {
        self.arch.is_rdna4()
    }

    fn is_gcn5(&self) -> bool {
        self.arch.is_gcn5()
    }

    fn lane_width(&self) -> u32 {
        match self.prog.consts.get("W") {
            Some((_, ConstVal::Int(w))) => *w as u32,
            _ => if self.is_gcn5() { 64 } else { 32 },
        }
    }

    fn s_load_op(&self, dwords: u8) -> &'static str {
        if self.is_gcn5() {
            match dwords {
                1 => "s_load_dword",
                2 => "s_load_dwordx2",
                4 => "s_load_dwordx4",
                8 => "s_load_dwordx8",
                16 => "s_load_dwordx16",
                _ => unreachable!(),
            }
        } else {
            match dwords {
                1 => "s_load_b32",
                2 => "s_load_b64",
                4 => "s_load_b128",
                8 => "s_load_b256",
                16 => "s_load_b512",
                _ => unreachable!(),
            }
        }
    }

    fn ds_read_op(&self, bytes: u8) -> &'static str {
        match (self.is_gcn5(), bytes) {
            (true, 4) => "ds_read_b32",
            (true, 16) => "ds_read_b128",
            (false, 4) => "ds_load_b32",
            (false, 16) => "ds_load_b128",
            _ => unreachable!(),
        }
    }

    fn ds_write_op(&self, bytes: u8) -> &'static str {
        match (self.is_gcn5(), bytes) {
            (true, 4) => "ds_write_b32",
            (true, 16) => "ds_write_b128",
            (false, 4) => "ds_store_b32",
            (false, 16) => "ds_store_b128",
            _ => unreachable!(),
        }
    }

    fn v_add_u32_op(&self) -> &'static str {
        if self.is_gcn5() {
            "v_add_u32"
        } else {
            "v_add_nc_u32"
        }
    }

    fn v_sub_u32_op(&self) -> &'static str {
        if self.is_gcn5() {
            "v_sub_u32"
        } else {
            "v_sub_nc_u32"
        }
    }

    fn v_subrev_u32_op(&self) -> &'static str {
        if self.is_gcn5() {
            "v_subrev_u32"
        } else {
            "v_subrev_nc_u32"
        }
    }

    fn v_cvt_pkrtz_op(&self) -> &'static str {
        if self.is_gcn5() {
            "v_cvt_pkrtz_f16_f32"
        } else {
            "v_cvt_pk_rtz_f16_f32"
        }
    }

    fn global_load_b128_op(&self) -> &'static str {
        if self.is_gcn5() {
            "global_load_dwordx4"
        } else {
            "global_load_b128"
        }
    }

    fn global_store_b128_op(&self) -> &'static str {
        if self.is_gcn5() {
            "global_store_dwordx4"
        } else {
            "global_store_b128"
        }
    }

    fn global_load_scalar_op(&self, elem: ScalarType) -> &'static str {
        if self.is_gcn5() {
            match elem {
                ScalarType::U8 | ScalarType::Bool => "global_load_ubyte",
                ScalarType::I8 => "global_load_sbyte",
                ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "global_load_ushort",
                ScalarType::I16 => "global_load_sshort",
                ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => "global_load_dword",
                ScalarType::U64 | ScalarType::I64 => "global_load_dwordx2",
            }
        } else {
            match elem {
                ScalarType::U8 | ScalarType::Bool => "global_load_u8",
                ScalarType::I8 => "global_load_i8",
                ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "global_load_u16",
                ScalarType::I16 => "global_load_i16",
                ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => "global_load_b32",
                ScalarType::U64 | ScalarType::I64 => "global_load_b64",
            }
        }
    }

    fn global_store_scalar_op(&self, elem: ScalarType) -> &'static str {
        if self.is_gcn5() {
            match elem {
                ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => "global_store_byte",
                ScalarType::U16 | ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => {
                    "global_store_short"
                }
                ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => "global_store_dword",
                ScalarType::U64 | ScalarType::I64 => "global_store_dwordx2",
            }
        } else {
            match elem {
                ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => "global_store_b8",
                ScalarType::U16 | ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => {
                    "global_store_b16"
                }
                ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => "global_store_b32",
                ScalarType::U64 | ScalarType::I64 => "global_store_b64",
            }
        }
    }

    /// Materialize a wave mask into an SGPR (RDNA Wave32) or even-aligned SGPR pair (GCN5 Wave64).
    /// `scratch_even` MUST be even (e.g. `6` -> `s[6:7]`) so it never conflicts with `s[2:3]` (exec) or `s[4:5]` (ptr).
    fn get_mask_tok(&mut self, mask: ValueId, scratch_even: u8) -> String {
        if self.is_gcn5() {
            let r = self.get_s64(mask, scratch_even);
            format!("s[{}:{}]", r, r + 1)
        } else {
            let r = self.get_s32(mask, scratch_even);
            format!("s{r}")
        }
    }

    fn emit_save_exec_and_mask(&mut self, mask_tok: &str) {
        if self.is_gcn5() {
            self.line(format!("s_and_saveexec_b64 s[2:3], {mask_tok}"));
        } else {
            self.line(format!("s_and_saveexec_b32 s2, {mask_tok}"));
        }
    }

    fn emit_restore_exec(&mut self) {
        if self.is_gcn5() {
            self.line("s_mov_b64 exec, s[2:3]");
        } else {
            self.line("s_mov_b32 exec_lo, s2");
        }
    }

    fn emit_save_exec_lane0(&mut self) {
        if self.is_gcn5() {
            self.line("s_mov_b64 s[2:3], exec");
            self.line("s_mov_b64 exec, 1");
        } else {
            self.line("s_mov_b32 s2, exec_lo");
            self.line("s_mov_b32 exec_lo, 1");
        }
    }

    fn line(&mut self, s: impl AsRef<str>) {
        let text = s.as_ref();
        if let Some(src_vi) = self.cached_v3_shl2 {
            let trimmed = text.trim();
            let mut parts = trimmed.split_whitespace();
            let mnem = parts.next().unwrap_or("");
            let is_safe_no_vwrite = mnem.starts_with("ds_write")
                || mnem.starts_with("ds_store")
                || mnem.starts_with("global_store")
                || mnem.starts_with("flat_store")
                || mnem.starts_with("buffer_store")
                || mnem.starts_with("v_cmp")
                || mnem.starts_with("v_readfirstlane")
                || mnem.starts_with("v_readlane")
                || (mnem.starts_with("s_")
                    && !mnem.starts_with("s_branch")
                    && !mnem.starts_with("s_cbranch")
                    && !mnem.starts_with("s_barrier")
                    && !mnem.starts_with("s_endpgm")
                    && !mnem.starts_with("s_setpc")
                    && !mnem.starts_with("s_swappc"));
            if !is_safe_no_vwrite {
                let writes_v = mnem.starts_with("v_")
                    || mnem.starts_with("global_load")
                    || mnem.starts_with("flat_load")
                    || mnem.starts_with("buffer_load")
                    || mnem.starts_with("ds_read")
                    || mnem.starts_with("ds_load")
                    || mnem.starts_with("ds_add_rtn")
                    || mnem.starts_with("ds_swizzle")
                    || mnem.starts_with("ds_bpermute")
                    || mnem.starts_with("ds_permute");
                let mut clobbers = !writes_v;
                if writes_v {
                    let dst = parts.next().unwrap_or("").trim_end_matches(',');
                    if let Some(rest) = dst.strip_prefix("v[") {
                        if let Some((lo_s, hi_s)) = rest.strip_suffix(']').and_then(|r| r.split_once(':')) {
                            if let (Ok(lo), Ok(hi)) = (lo_s.parse::<u8>(), hi_s.parse::<u8>()) {
                                clobbers = (lo <= 3 && 3 <= hi) || (lo <= src_vi && src_vi <= hi);
                            } else {
                                clobbers = true;
                            }
                        } else {
                            clobbers = true;
                        }
                    } else if let Some(n_s) = dst.strip_prefix('v') {
                        if let Ok(n) = n_s.parse::<u8>() {
                            clobbers = n == 3 || n == src_vi;
                        } else {
                            clobbers = true;
                        }
                    } else {
                        clobbers = true;
                    }
                }
                if clobbers {
                    self.cached_v3_shl2 = None;
                }
            }
        }
        self.out.push_str("    ");
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn raw(&mut self, s: impl AsRef<str>) {
        self.cached_v3_shl2 = None;
        self.out.push_str(s.as_ref());
        self.out.push('\n');
    }

    fn emit_lds_vaddr_v3(&mut self, vi: u8) {
        if vi != 3 && self.cached_v3_shl2 == Some(vi) {
            return;
        }
        self.line(format!("v_lshlrev_b32 v3, 2, v{vi}"));
        self.cached_v3_shl2 = if vi != 3 { Some(vi) } else { None };
    }

    fn new_label(&mut self, prefix: &str) -> String {
        let id = self.next_label;
        self.next_label += 1;
        format!(".L_{prefix}_{id}")
    }

    fn bb_label(bb: BlockId) -> String {
        format!(".L_bb_{}", bb.0)
    }

    fn s_add_op(&self) -> &'static str {
        if self.is_rdna4() {
            "s_add_co_u32"
        } else {
            "s_add_u32"
        }
    }

    fn s_addc_op(&self) -> &'static str {
        if self.is_rdna4() {
            "s_add_co_ci_u32"
        } else {
            "s_addc_u32"
        }
    }

    fn s_sub_op(&self) -> &'static str {
        if self.is_rdna4() {
            "s_sub_co_u32"
        } else {
            "s_sub_u32"
        }
    }

    fn s_subb_op(&self) -> &'static str {
        if self.is_rdna4() {
            "s_sub_co_ci_u32"
        } else {
            "s_subb_u32"
        }
    }

    fn v_max_f32_op(&self) -> &'static str {
        if self.is_rdna4() {
            "v_max_num_f32"
        } else {
            "v_max_f32"
        }
    }

    fn v_min_f32_op(&self) -> &'static str {
        if self.is_rdna4() {
            "v_min_num_f32"
        } else {
            "v_min_f32"
        }
    }

    // ---- Deferred wait tracking ----

    fn emit_wait_km(&mut self) {
        if self.is_rdna4() {
            self.line("s_wait_kmcnt 0");
        } else {
            self.line("s_waitcnt lgkmcnt(0)");
        }
        self.pending_sloads = [false; 128];
        self.any_pending_sloads = false;
    }

    fn emit_wait_load(&mut self) {
        if self.is_rdna4() {
            self.line("s_wait_loadcnt 0");
        } else {
            self.line("s_waitcnt vmcnt(0)");
        }
        self.pending_vloads = [false; 256];
        self.any_pending_vloads = false;
        let widens = self.pending_half_widens;
        self.pending_half_widens = [None; 256];
        for (v, opt) in widens.iter().enumerate() {
            if let Some(elem) = opt {
                match elem {
                    ScalarType::F16 => self.line(format!("v_cvt_f32_f16 v{v}, v{v}")),
                    ScalarType::BF16 => self.line(format!("v_lshlrev_b32 v{v}, 16, v{v}")),
                    _ => {}
                }
            }
        }
    }

    fn emit_wait_ds(&mut self) {
        if self.is_rdna4() {
            self.line("s_wait_dscnt 0");
        } else {
            self.line("s_waitcnt lgkmcnt(0)");
        }
        self.pending_ds = [false; 256];
        self.any_pending_ds = false;
    }

    fn emit_wait_store(&mut self) {
        if self.is_rdna4() {
            self.line("s_wait_storecnt 0");
        } else if self.is_gcn5() {
            self.line("s_waitcnt vmcnt(0)");
        } else {
            self.line("s_waitcnt_vscnt null, 0");
        }
        self.any_pending_vstores = false;
        self.pending_store_roots.clear();
        self.pending_store_unknown = false;
    }

    fn mark_pending_vload(&mut self, v: u8) {
        self.pending_vloads[v as usize] = true;
        self.any_pending_vloads = true;
    }

    fn mark_pending_ds(&mut self, v: u8) {
        self.pending_ds[v as usize] = true;
        self.any_pending_ds = true;
    }

    fn mark_pending_sload(&mut self, s: u8) {
        self.pending_sloads[s as usize] = true;
        self.any_pending_sloads = true;
    }

    fn wait_if_pending_v(&mut self, v: u8) {
        if self.pending_vloads[v as usize] {
            self.emit_wait_load();
        }
        if self.pending_ds[v as usize] {
            self.emit_wait_ds();
        }
    }

    fn wait_if_pending_s(&mut self, s: u8) {
        if self.pending_sloads[s as usize] {
            self.emit_wait_km();
        }
    }

    fn wait_if_pending_s64(&mut self, s: u8) {
        if self.pending_sloads[s as usize] || self.pending_sloads[(s + 1) as usize] {
            self.emit_wait_km();
        }
    }

    fn wait_all_pending_loads(&mut self) {
        if self.any_pending_vloads {
            self.emit_wait_load();
        }
        if self.any_pending_ds {
            self.emit_wait_ds();
        }
        if self.any_pending_sloads {
            self.emit_wait_km();
        }
    }

    fn wait_all_pending_ds(&mut self) {
        if self.any_pending_ds {
            self.emit_wait_ds();
        }
    }

    fn wait_pending_vstores(&mut self) {
        if self.any_pending_vstores {
            self.emit_wait_store();
        }
    }

    fn mark_pending_vstore(&mut self, ptr: ValueId) {
        self.any_pending_vstores = true;
        self.has_issued_store = true;
        let roots = &self.ptr_alias.roots[ptr.0 as usize];
        if roots.is_empty() {
            self.pending_store_unknown = true;
        } else {
            for &r in roots {
                self.pending_store_roots.insert(r);
            }
        }
    }

    fn wait_vstores_for_ptr(&mut self, ptr: ValueId) {
        if !self.any_pending_vstores {
            return;
        }
        let roots = &self.ptr_alias.roots[ptr.0 as usize];
        let alias = self.pending_store_unknown
            || roots.is_empty()
            || roots.iter().any(|r| self.pending_store_roots.contains(r));
        if alias {
            self.emit_wait_store();
        }
    }

    fn emit_barrier(&mut self) {
        self.wait_all_pending_loads();
        self.wait_pending_vstores();
        self.emit_wait_ds();
        if self.is_rdna4() {
            self.line("s_barrier_signal -1");
            self.line("s_barrier_wait -1");
        } else {
            self.line("s_barrier");
        }
    }

    // ---- Value / alias / constant inspection helpers ----

    fn resolve_alias(&self, mut v: ValueId) -> ValueId {
        while let Some(&src) = self.folds.folded_alias.get(&v) {
            v = src;
        }
        v
    }

    fn const_int(&self, v: ValueId) -> Option<i64> {
        let v = self.resolve_alias(v);
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            match self.m.insts[iid.0 as usize].op {
                IrOp::ConstInt(k) => return Some(k),
                IrOp::ConstBool(b) => return Some(if b { 1 } else { 0 }),
                IrOp::ConstFloat(bits) => return Some(bits as u32 as i64),
                _ => {}
            }
        }
        None
    }

    fn const_u32_bits(&self, v: ValueId) -> Option<u32> {
        let v = self.resolve_alias(v);
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            match self.m.insts[iid.0 as usize].op {
                IrOp::ConstInt(k) => return Some(k as u32),
                IrOp::ConstFloat(bits) => return Some(bits),
                IrOp::ConstBool(b) => return Some(if b { 1 } else { 0 }),
                IrOp::WaveId if self.s_wave_id.is_none() => return Some(0),
                _ => {}
            }
        }
        None
    }

    fn const_u64_bits(&self, v: ValueId) -> Option<u64> {
        let v = self.resolve_alias(v);
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if let IrOp::ConstInt(k) = self.m.insts[iid.0 as usize].op {
                return Some(k as u64);
            }
        }
        None
    }

    fn is_zero_const(&self, v: ValueId) -> bool {
        self.const_u32_bits(v) == Some(0)
    }

    /// Return true if `mask` is statically guaranteed to be true for all active lanes in the wave
    /// (`0..W-1`), e.g. `lane_id() < splat(W)` or `splat(true)`.
    fn is_all_true_mask(&self, mask: ValueId) -> bool {
        let m = self.resolve_alias(mask);
        let w = if self.is_gcn5() { 64i64 } else { 32i64 };
        let ValueOrigin::Inst(iid) = self.m.values[m.0 as usize].origin else {
            return false;
        };
        let vec_const_i64 = |v: ValueId| -> Option<i64> {
            let rv = self.resolve_alias(v);
            if let ValueOrigin::Inst(ciid) = self.m.values[rv.0 as usize].origin {
                if let IrOp::Splat(s) = self.m.insts[ciid.0 as usize].op {
                    return self.const_int(s);
                }
            }
            None
        };
        let is_lane_id = |v: ValueId| -> bool {
            let rv = self.resolve_alias(v);
            matches!(
                self.m.values[rv.0 as usize].origin,
                ValueOrigin::Inst(liid) if matches!(self.m.insts[liid.0 as usize].op, IrOp::LaneId)
            )
        };
        match self.m.insts[iid.0 as usize].op {
            IrOp::ConstBool(true) => true,
            IrOp::Splat(s) => self.const_int(s) == Some(1),
            IrOp::Binary { op, lhs, rhs } => {
                let is_signed = matches!(self.m.val_ty(lhs), IrType::Vec(ScalarType::I32));
                let bound_ok = |k: i64, min_k: i64| -> bool {
                    if is_signed {
                        k >= min_k && k <= i32::MAX as i64
                    } else {
                        (k as u32) as i64 >= min_k
                    }
                };
                match op {
                    BinOp::Lt if is_lane_id(lhs) => {
                        vec_const_i64(rhs).is_some_and(|k| bound_ok(k, w))
                    }
                    BinOp::Le if is_lane_id(lhs) => {
                        vec_const_i64(rhs).is_some_and(|k| bound_ok(k, w - 1))
                    }
                    BinOp::Gt if is_lane_id(rhs) => {
                        vec_const_i64(lhs).is_some_and(|k| bound_ok(k, w))
                    }
                    BinOp::Ge if is_lane_id(rhs) => {
                        vec_const_i64(lhs).is_some_and(|k| bound_ok(k, w - 1))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Return RDNA inline constant token (does not consume the literal slot) if representable.
    fn try_inline_lit(&self, v: ValueId) -> Option<String> {
        let orig_ty = self.m.val_ty(v);
        let rv = self.resolve_alias(v);
        if let ValueOrigin::Inst(iid) = self.m.values[rv.0 as usize].origin {
            match self.m.insts[iid.0 as usize].op {
                IrOp::ConstInt(k) if (-16..=64).contains(&k) => return Some(k.to_string()),
                IrOp::ConstBool(b) => return Some(if b { "1" } else { "0" }.to_owned()),
                IrOp::ConstFloat(bits) => {
                    if let Some(tok) = rdna_inline_f32_bits(bits) {
                        return Some(tok.to_owned());
                    }
                    if !matches!(orig_ty, IrType::Scalar(ScalarType::F32) | IrType::Vec(ScalarType::F32)) {
                        let signed = bits as i32 as i64;
                        if (-16..=64).contains(&signed) {
                            return Some(signed.to_string());
                        }
                    }
                }
                IrOp::WaveId if self.s_wave_id.is_none() => return Some("0".to_owned()),
                _ => {}
            }
        }
        None
    }

    /// Direct fixed/allocated SGPR for a 32-bit scalar/mask value (None if const/kernarg/undef).
    fn fixed_s32(&self, v: ValueId) -> Option<u8> {
        let v = self.resolve_alias(v);
        if let PhysLoc::Reg(RegClass::Scalar, r) = self.ra.locs[v.0 as usize] {
            return Some(r as u8);
        }
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            match self.m.insts[iid.0 as usize].op {
                IrOp::Gid(0) => return self.s_gidx,
                IrOp::Gid(1) => return self.s_gidy,
                IrOp::Gid(2) => return self.s_gidz,
                IrOp::WaveId => return self.s_wave_id,
                IrOp::Param(idx) => {
                    if let ParamLoc::Sgpr32(r) = self.param_locs[idx as usize] {
                        return Some(r);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Direct fixed/allocated even-aligned SGPR pair for a 64-bit scalar/ptr value.
    fn fixed_s64(&self, v: ValueId) -> Option<u8> {
        let v = self.resolve_alias(v);
        if let PhysLoc::Reg(RegClass::Scalar, r) = self.ra.locs[v.0 as usize] {
            return Some(r as u8);
        }
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if let IrOp::Param(idx) = self.m.insts[iid.0 as usize].op {
                if let ParamLoc::Sgpr64(r) = self.param_locs[idx as usize] {
                    return Some(r);
                }
            }
        }
        None
    }

    /// Direct fixed/allocated VGPR for a vector value (resolving `LaneId`, `QuadExtract`, and aliases).
    fn fixed_v32(&self, v: ValueId) -> Option<u8> {
        let v = self.resolve_alias(v);
        if let Some(&(quad, idx)) = self.folds.folded_quad_extract.get(&v) {
            if let PhysLoc::Reg(RegClass::Vec, base) = self.ra.locs[quad.0 as usize] {
                return Some(base as u8 + idx);
            }
        }
        if let PhysLoc::Reg(RegClass::Vec, r) = self.ra.locs[v.0 as usize] {
            return Some(r as u8);
        }
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if matches!(self.m.insts[iid.0 as usize].op, IrOp::LaneId) {
                return Some(0);
            }
        }
        None
    }

    fn dst_s32(&mut self, v: ValueId) -> u8 {
        let r = match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Scalar, r) => r as u8,
            other => panic!("expected allocated s32 for v{}, got {other:?}", v.0),
        };
        self.wait_if_pending_s(r);
        r
    }

    fn dst_s64(&mut self, v: ValueId) -> u8 {
        let r = match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Scalar, r) => r as u8,
            other => panic!("expected allocated s64 for v{}, got {other:?}", v.0),
        };
        self.wait_if_pending_s64(r);
        r
    }

    fn dst_v32(&mut self, v: ValueId) -> u8 {
        let r = match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Vec, r) => r as u8,
            other => panic!("expected allocated v32 for v{}, got {other:?}", v.0),
        };
        self.wait_if_pending_v(r);
        r
    }

    fn dst_quad(&mut self, v: ValueId) -> u8 {
        let r = match self.ra.locs[v.0 as usize] {
            PhysLoc::Reg(RegClass::Vec, r) => r as u8,
            other => panic!("expected allocated quad for v{}, got {other:?}", v.0),
        };
        for k in 0..4u8 {
            self.wait_if_pending_v(r + k);
        }
        r
    }

    /// Ensure 32-bit scalar/mask `v` is in an SGPR (waiting if pending), materializing
    /// constants or on-demand kernargs into `scratch_s`.
    fn get_s32(&mut self, v: ValueId, scratch_s: u8) -> u8 {
        let v = self.resolve_alias(v);
        if let Some(r) = self.fixed_s32(v) {
            self.wait_if_pending_s(r);
            return r;
        }
        if let Some(lit) = self.try_inline_lit(v) {
            self.line(format!("s_mov_b32 s{scratch_s}, {lit}"));
            return scratch_s;
        }
        if let Some(bits) = self.const_u32_bits(v) {
            self.line(format!("s_mov_b32 s{scratch_s}, 0x{bits:x}"));
            return scratch_s;
        }
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            match self.m.insts[iid.0 as usize].op {
                IrOp::Param(idx) => {
                    if let ParamLoc::Kernarg(off) = self.param_locs[idx as usize] {
                        let aligned = off & !3;
                        let sop = self.s_load_op(1);
                        self.line(format!(
                            "{sop} s{scratch_s}, s[0:1], 0x{aligned:x}"
                        ));
                        self.emit_wait_km();
                        let shift = (off & 3) * 8;
                        if shift > 0 {
                            self.line(format!("s_lshr_b32 s{scratch_s}, s{scratch_s}, {shift}"));
                        }
                        if let crate::ast::Type::Scalar(st) = self.m.params[idx as usize].ty {
                            match st {
                                ScalarType::U8 | ScalarType::Bool => {
                                    self.line(format!("s_and_b32 s{scratch_s}, s{scratch_s}, 0xff"));
                                }
                                ScalarType::I8 => {
                                    self.line(format!("s_sext_i32_i8 s{scratch_s}, s{scratch_s}"));
                                }
                                ScalarType::U16 => {
                                    self.line(format!(
                                        "s_and_b32 s{scratch_s}, s{scratch_s}, 0xffff"
                                    ));
                                }
                                ScalarType::I16 => {
                                    self.line(format!("s_sext_i32_i16 s{scratch_s}, s{scratch_s}"));
                                }
                                _ => {}
                            }
                        }
                        return scratch_s;
                    }
                }
                IrOp::Undef => {
                    self.line(format!("s_mov_b32 s{scratch_s}, 0"));
                    return scratch_s;
                }
                _ => {}
            }
        }
        panic!("cannot materialize s32 for v{} ({:?})", v.0, self.m.values[v.0 as usize].origin);
    }

    /// Format a 32-bit scalar operand for SOP2/SOPC/VOP2/VOP3:
    /// returns inline constant, `sN`, or `0x...` literal (when `allow_lit32`), else loads into `scratch_s`.
    fn scalar_op_tok(&mut self, v: ValueId, scratch_s: u8, allow_lit32: bool) -> String {
        let v = self.resolve_alias(v);
        if let Some(lit) = self.try_inline_lit(v) {
            return lit;
        }
        if allow_lit32 {
            if let Some(bits) = self.const_u32_bits(v) {
                return format!("0x{bits:x}");
            }
        }
        let r = self.get_s32(v, scratch_s);
        format!("s{r}")
    }

    /// Ensure 64-bit scalar/ptr `v` is in an even-aligned SGPR pair (waiting if pending),
    /// materializing constants or on-demand kernargs into `scratch_s64`.
    fn get_s64(&mut self, v: ValueId, scratch_s64: u8) -> u8 {
        debug_assert!(scratch_s64.is_multiple_of(2));
        let v = self.resolve_alias(v);
        if let Some(r) = self.fixed_s64(v) {
            self.wait_if_pending_s64(r);
            return r;
        }
        if let Some(bits) = self.const_u64_bits(v) {
            let lo = bits as u32;
            let hi = (bits >> 32) as u32;
            self.emit_s_mov_u32(scratch_s64, lo);
            self.emit_s_mov_u32(scratch_s64 + 1, hi);
            return scratch_s64;
        }
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            match self.m.insts[iid.0 as usize].op {
                IrOp::Param(idx) => {
                    if let ParamLoc::Kernarg(off) = self.param_locs[idx as usize] {
                        let sop = self.s_load_op(2);
                        self.line(format!(
                            "{sop} s[{}:{}], s[0:1], 0x{off:x}",
                            scratch_s64,
                            scratch_s64 + 1
                        ));
                        self.emit_wait_km();
                        return scratch_s64;
                    }
                }
                IrOp::ConstBool(b) => {
                    if b && self.is_gcn5() {
                        self.line(format!(
                            "s_mov_b64 s[{}:{}], exec",
                            scratch_s64,
                            scratch_s64 + 1
                        ));
                    } else {
                        self.line(format!("s_mov_b32 s{scratch_s64}, {}", u32::from(b)));
                        self.line(format!("s_mov_b32 s{}, 0", scratch_s64 + 1));
                    }
                    return scratch_s64;
                }
                IrOp::Undef => {
                    self.line(format!("s_mov_b32 s{scratch_s64}, 0"));
                    self.line(format!("s_mov_b32 s{}, 0", scratch_s64 + 1));
                    return scratch_s64;
                }
                _ => {}
            }
        }
        panic!("cannot materialize s64 for v{} ({:?})", v.0, self.m.values[v.0 as usize].origin);
    }

    /// Resolve a memory pointer `ptr` into `(base_s64, immediate_byte_offset)`.
    fn get_mem_ptr(&mut self, ptr: ValueId, scratch_s64: u8) -> (u8, u32) {
        let p = self.resolve_alias(ptr);
        if let Some(&(base, disp)) = self.folds.folded_ptr.get(&p) {
            let b = self.get_s64(base, scratch_s64);
            (b, disp)
        } else {
            let b = self.get_s64(p, scratch_s64);
            (b, 0)
        }
    }

    fn get_lds_idx(&self, idx: ValueId) -> (ValueId, u32) {
        let v = self.resolve_alias(idx);
        if let Some(&(base, disp)) = self.folds.folded_lds_idx.get(&v) {
            (base, disp)
        } else {
            (v, 0)
        }
    }

    /// Ensure vector `v` is in a VGPR (waiting if pending), materializing folded splats or undef into `scratch_v`.
    fn get_v32(&mut self, v: ValueId, scratch_v: u8) -> u8 {
        let v = self.resolve_alias(v);
        if let Some(&s) = self.folds.folded_splat.get(&v) {
            let tok = self.scalar_op_tok(s, 2, true);
            self.line(format!("v_mov_b32 v{scratch_v}, {tok}"));
            return scratch_v;
        }
        if let Some(r) = self.fixed_v32(v) {
            self.wait_if_pending_v(r);
            return r;
        }
        if let ValueOrigin::Inst(iid) = self.m.values[v.0 as usize].origin {
            if matches!(self.m.insts[iid.0 as usize].op, IrOp::Undef) {
                self.line(format!("v_mov_b32 v{scratch_v}, 0"));
                return scratch_v;
            }
        }
        panic!("cannot materialize v32 for v{} ({:?})", v.0, self.m.values[v.0 as usize].origin);
    }

    fn emit_s_mov_u32(&mut self, dst: u8, val: u32) {
        let signed = val as i32;
        if (-16..=64).contains(&signed) {
            self.line(format!("s_mov_b32 s{dst}, {signed}"));
        } else {
            self.line(format!("s_mov_b32 s{dst}, 0x{val:x}"));
        }
    }

    fn lane_byte_offset_v(&mut self, elem: ScalarType) -> u8 {
        match elem.size_bytes() {
            1 => 0,
            2 => {
                self.line("v_lshlrev_b32 v3, 1, v0");
                3
            }
            4 => 1, // precomputed `v1 = v0 << 2` in prologue
            8 => {
                self.line("v_lshlrev_b32 v3, 3, v0");
                3
            }
            _ => unreachable!(),
        }
    }

    fn emit_narrow_half_vec(&mut self, v_src: u8, elem: ScalarType, scratch_v: u8) -> u8 {
        match elem {
            ScalarType::F16 => {
                self.line(format!("v_cvt_f16_f32 v{scratch_v}, v{v_src}"));
                scratch_v
            }
            ScalarType::BF16 => {
                // IEEE RNE f32 -> bf16: ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
                let vadd = self.v_add_u32_op();
                self.line(format!("v_lshrrev_b32 v{scratch_v}, 16, v{v_src}"));
                self.line(format!("v_and_b32 v{scratch_v}, 1, v{scratch_v}"));
                self.line(format!("{vadd} v{scratch_v}, v{v_src}, v{scratch_v}"));
                self.line(format!("{vadd} v{scratch_v}, 0x7fff, v{scratch_v}"));
                self.line(format!("v_lshrrev_b32 v{scratch_v}, 16, v{scratch_v}"));
                scratch_v
            }
            _ => v_src,
        }
    }

    fn emit_widen_half_vec(
        &mut self,
        v: u8,
        elem: ScalarType,
        mask_and_fb: Option<(&str, ValueId)>,
    ) {
        if !elem.is_half() {
            return;
        }
        self.wait_if_pending_v(v);
        match elem {
            ScalarType::F16 => self.line(format!("v_cvt_f32_f16 v{v}, v{v}")),
            ScalarType::BF16 => self.line(format!("v_lshlrev_b32 v{v}, 16, v{v}")),
            _ => unreachable!(),
        }
        if let Some((sm_tok, fb)) = mask_and_fb {
            if !self.is_zero_const(fb) {
                let fb_tok = self.scalar_op_tok(fb, 2, true);
                self.line(format!("v_mov_b32 v4, {fb_tok}"));
                self.line(format!("v_cndmask_b32_e64 v{v}, v4, v{v}, {sm_tok}"));
            }
        }
    }

    fn emit_unary_f32_vec(&mut self, op: MathOp, v_dst: u8, v_src: u8) {
        match op {
            MathOp::Sqrt => self.line(format!("v_sqrt_f32 v{v_dst}, v{v_src}")),
            MathOp::Rsqrt => self.line(format!("v_rsq_f32 v{v_dst}, v{v_src}")),
            MathOp::Rcp => self.line(format!("v_rcp_f32 v{v_dst}, v{v_src}")),
            MathOp::Abs => self.line(format!("v_and_b32 v{v_dst}, 0x7fffffff, v{v_src}")),
            MathOp::Exp2 => self.line(format!("v_exp_f32 v{v_dst}, v{v_src}")),
            MathOp::Exp => {
                self.line(format!("v_mul_f32 v3, 0x3fb8aa3b, v{v_src}"));
                self.line(format!("v_exp_f32 v{v_dst}, v3"));
            }
            MathOp::Log2 => self.line(format!("v_log_f32 v{v_dst}, v{v_src}")),
            MathOp::Tanh => {
                let min_op = self.v_min_f32_op();
                let max_op = self.v_max_f32_op();
                self.line(format!("{min_op} v3, 0x41200000, v{v_src}"));
                self.line(format!("{max_op} v3, 0xc1200000, v3"));
                self.line("v_mul_f32 v3, 0x4038aa3b, v3");
                self.line("v_exp_f32 v3, v3");
                self.line("v_add_f32 v4, 0xbf800000, v3");
                self.line("v_add_f32 v3, 0x3f800000, v3");
                self.line("v_rcp_f32 v3, v3");
                self.line(format!("v_mul_f32 v{v_dst}, v4, v3"));
            }
            MathOp::Sin => {
                self.line(format!("v_mul_f32 v3, 0x3e22f983, v{v_src}"));
                self.line(format!("v_sin_f32 v{v_dst}, v3"));
            }
            MathOp::Cos => {
                self.line(format!("v_mul_f32 v3, 0x3e22f983, v{v_src}"));
                self.line(format!("v_cos_f32 v{v_dst}, v3"));
            }
            MathOp::Floor => self.line(format!("v_floor_f32 v{v_dst}, v{v_src}")),
            MathOp::Ceil => self.line(format!("v_ceil_f32 v{v_dst}, v{v_src}")),
            MathOp::Trunc => self.line(format!("v_trunc_f32 v{v_dst}, v{v_src}")),
        }
    }

    // ---- Prologue ----

    fn emit_prologue(
        &mut self,
        ka_base_s: Option<u8>,
        preload_dwords: u8,
        sub32_fixups: &[(u8, u8, u32, ScalarType)],
    ) {
        let w = self.lane_width();
        let _ = writeln!(
            self.out,
            "; Generated by spasm-lang (.spcl -> SSA IR -> .spasm)\n\
             ; kernel {} (kernarg_size={}, W={w}, NUM_WAVES={}, lds_bytes={})\n\
             .arch {}",
            self.m.kernel_name,
            self.m.kernarg_size,
            self.m.num_waves,
            self.m.lds_bytes,
            self.arch.model()
        );
        if self.m.wg_dims > 1 {
            let _ = writeln!(self.out, ".wg_dims {}", self.m.wg_dims);
        }
        if self.m.lds_bytes > 0 {
            let _ = writeln!(self.out, ".lds {}", self.m.lds_bytes);
        }
        self.out.push('\n');

        // 0) Multi-wave workgroups: extract wave_id and mask v0 = lane_id (0..W-1)
        if self.m.num_waves > 1 {
            let (sh, mask) = if self.is_gcn5() { (6, 63) } else { (5, 31) };
            if let Some(sw) = self.s_wave_id {
                self.line(format!("v_lshrrev_b32 v3, {sh}, v0"));
                self.line(format!("v_readfirstlane_b32 s{sw}, v3"));
            }
            self.line(format!("v_and_b32 v0, {mask}, v0"));
        }

        // 1) Save hardware workgroup IDs BEFORE any s_load / scratch clobber!
        if self.is_rdna4() {
            if let Some(gx) = self.s_gidx {
                self.line(format!("s_mov_b32 s{gx}, ttmp9"));
            }
            if let Some(gy) = self.s_gidy {
                self.line(format!("s_and_b32 s{gy}, ttmp7, 0xffff"));
            }
            if let Some(gz) = self.s_gidz {
                self.line(format!("s_lshr_b32 s{gz}, ttmp7, 16"));
            }
        } else {
            if let Some(gx) = self.s_gidx {
                self.line(format!("s_mov_b32 s{gx}, s2"));
            }
            if let Some(gy) = self.s_gidy {
                self.line(format!("s_mov_b32 s{gy}, s3"));
            }
            if let Some(gz) = self.s_gidz {
                self.line(format!("s_mov_b32 s{gz}, s4"));
            }
        }

        // 2) Coalesced kernarg loads from s[0:1]
        if let Some(base_s) = ka_base_s {
            let mut dw = 0u8;
            while dw < preload_dwords {
                let rem = preload_dwords - dw;
                let r = base_s + dw;
                let off = (dw as u32) * 4;
                if rem >= 16 && r.is_multiple_of(4) {
                    let op = self.s_load_op(16);
                    self.line(format!("{op} s[{}:{}], s[0:1], 0x{off:x}", r, r + 15));
                    dw += 16;
                } else if rem >= 8 && r.is_multiple_of(4) {
                    let op = self.s_load_op(8);
                    self.line(format!("{op} s[{}:{}], s[0:1], 0x{off:x}", r, r + 7));
                    dw += 8;
                } else if rem >= 4 && r.is_multiple_of(4) {
                    let op = self.s_load_op(4);
                    self.line(format!("{op} s[{}:{}], s[0:1], 0x{off:x}", r, r + 3));
                    dw += 4;
                } else if rem >= 2 && r.is_multiple_of(2) {
                    let op = self.s_load_op(2);
                    self.line(format!("{op} s[{}:{}], s[0:1], 0x{off:x}", r, r + 1));
                    dw += 2;
                } else {
                    let op = self.s_load_op(1);
                    self.line(format!("{op} s{r}, s[0:1], 0x{off:x}"));
                    dw += 1;
                }
            }
        }

        // Precompute `v1 = lane_id * 4` (and `v2 = lane_id * 16` when b128 is used) in the
        // latency shadow of kernarg s_loads!
        self.line("v_lshlrev_b32 v1, 2, v0");
        if self.uses_b128_lane_off {
            self.line("v_lshlrev_b32 v2, 4, v0");
        }

        if preload_dwords > 0 {
            self.emit_wait_km();
        }
        for &(dst, src, shift, st) in sub32_fixups {
            if shift > 0 {
                self.line(format!("s_lshr_b32 s{dst}, s{src}, {shift}"));
            } else {
                self.line(format!("s_mov_b32 s{dst}, s{src}"));
            }
            match st {
                ScalarType::U8 | ScalarType::Bool => {
                    self.line(format!("s_and_b32 s{dst}, s{dst}, 0xff"));
                }
                ScalarType::I8 => {
                    self.line(format!("s_sext_i32_i8 s{dst}, s{dst}"));
                }
                ScalarType::U16 => {
                    self.line(format!("s_and_b32 s{dst}, s{dst}, 0xffff"));
                }
                ScalarType::I16 => {
                    self.line(format!("s_sext_i32_i16 s{dst}, s{dst}"));
                }
                _ => {}
            }
        }
    }

    // ---- Basic blocks & terminators ----

    fn emit_blocks(&mut self) -> Result<(), LangError> {
        let rpo = self.ra.rpo.clone();
        for (ri, &bb) in rpo.iter().enumerate() {
            let next_bb = rpo.get(ri + 1).copied();
            if ri > 0 {
                self.raw(format!("{}:", Self::bb_label(bb)));
            }
            let insts = self.m.blocks[bb.0 as usize].insts.clone();
            for iid in insts {
                let inst = self.m.insts[iid.0 as usize].clone();
                if let Some(res) = inst.result {
                    if self.folds.skip_alloc[res.0 as usize] {
                        continue;
                    }
                }
                self.emit_inst(bb, inst)?;
            }
            // Wait all pending loads before branching/jumping across blocks
            self.wait_all_pending_loads();
            let term = self.m.blocks[bb.0 as usize].term.clone();
            self.emit_terminator(bb, &term, next_bb)?;
        }
        Ok(())
    }

    fn emit_edge_copies(&mut self, target: BlockId, args: &[ValueId]) {
        let params = &self.m.blocks[target.0 as usize].params;
        if params.is_empty() {
            return;
        }
        let mut s_reg_copies: Vec<(u8, u8)> = Vec::new();
        let mut s_imm_inits: Vec<(u8, ValueId, bool)> = Vec::new(); // (dst_s, src_val, is_64)
        let mut v_reg_copies: Vec<(u8, u8)> = Vec::new();
        let mut v_other_inits: Vec<(u8, ValueId)> = Vec::new();

        for (&p, &arg) in params.iter().zip(args.iter()) {
            let p_loc = self.ra.locs[p.0 as usize];
            let p_ty = self.m.val_ty(p);
            match p_loc {
                PhysLoc::Reg(RegClass::Scalar, pd) => {
                    let pd = pd as u8;
                    if is_64bit_scalar_ty(p_ty, self.is_gcn5()) {
                        if let Some(ps) = self.fixed_s64(arg) {
                            if ps != pd {
                                s_reg_copies.push((pd, ps));
                                s_reg_copies.push((pd + 1, ps + 1));
                            }
                        } else {
                            s_imm_inits.push((pd, arg, true));
                        }
                    } else if let Some(ps) = self.fixed_s32(arg) {
                        if ps != pd {
                            s_reg_copies.push((pd, ps));
                        }
                    } else {
                        s_imm_inits.push((pd, arg, false));
                    }
                }
                PhysLoc::Reg(RegClass::Vec, pd) => {
                    let pd = pd as u8;
                    if let Some(ps) = self.fixed_v32(arg) {
                        if ps != pd {
                            v_reg_copies.push((pd, ps));
                        }
                    } else {
                        v_other_inits.push((pd, arg));
                    }
                }
                PhysLoc::None => {}
                PhysLoc::Reg(RegClass::Mask, _) | PhysLoc::Spill(_, _) => {
                    unreachable!("RDNA uses Scalar class for masks and does not spill")
                }
            }
        }

        // Resolve SGPR parallel copies (32-bit decomposed so 32-bit/64-bit overlaps are cycle-safe!)
        if !s_reg_copies.is_empty() {
            let ops = regalloc::resolve_parallel_copies(&s_reg_copies);
            let mut i = 0;
            while i < ops.len() {
                // Coalesce adjacent even-aligned (d, s), (d+1, s+1) moves back into `s_mov_b64`!
                if i + 1 < ops.len() {
                    if let (
                        CopyOp::Move { dst: d0, src: s0 },
                        CopyOp::Move { dst: d1, src: s1 },
                    ) = (ops[i], ops[i + 1])
                    {
                        if d0.is_multiple_of(2)
                            && s0.is_multiple_of(2)
                            && d1 == d0 + 1
                            && s1 == s0 + 1
                        {
                            self.line(format!("s_mov_b64 s[{d0}:{d1}], s[{s0}:{s1}]"));
                            i += 2;
                            continue;
                        }
                    }
                }
                match ops[i] {
                    CopyOp::Move { dst, src } => {
                        self.line(format!("s_mov_b32 s{dst}, s{src}"));
                    }
                    CopyOp::SaveToScratch { src } => {
                        self.line(format!("s_mov_b32 s2, s{src}"));
                    }
                    CopyOp::LoadFromScratch { dst } => {
                        self.line(format!("s_mov_b32 s{dst}, s2"));
                    }
                }
                i += 1;
            }
        }
        // Materialize SGPR constant / kernarg args AFTER register-to-register copies
        for (pd, arg, is_64) in s_imm_inits {
            if is_64 {
                let r = self.get_s64(arg, pd);
                if r != pd {
                    self.line(format!("s_mov_b64 s[{}:{}], s[{}:{}]", pd, pd + 1, r, r + 1));
                }
            } else {
                let tok = self.scalar_op_tok(arg, pd, true);
                if tok != format!("s{pd}") {
                    self.line(format!("s_mov_b32 s{pd}, {tok}"));
                }
            }
        }

        // Resolve VGPR parallel copies
        if !v_reg_copies.is_empty() {
            for op in regalloc::resolve_parallel_copies(&v_reg_copies) {
                match op {
                    CopyOp::Move { dst, src } => {
                        self.line(format!("v_mov_b32 v{dst}, v{src}"));
                    }
                    CopyOp::SaveToScratch { src } => {
                        self.line(format!("v_mov_b32 v3, v{src}"));
                    }
                    CopyOp::LoadFromScratch { dst } => {
                        self.line(format!("v_mov_b32 v{dst}, v3"));
                    }
                }
            }
        }
        for (pd, arg) in v_other_inits {
            let _ = self.get_v32(arg, pd);
        }
    }

    fn edge_needs_copies(&self, target: BlockId, args: &[ValueId]) -> bool {
        let params = &self.m.blocks[target.0 as usize].params;
        for (&p, &arg) in params.iter().zip(args.iter()) {
            let p_loc = self.ra.locs[p.0 as usize];
            let p_ty = self.m.val_ty(p);
            match p_loc {
                PhysLoc::Reg(RegClass::Scalar, pd) => {
                    let pd = pd as u8;
                    if is_64bit_scalar_ty(p_ty, self.is_gcn5()) {
                        if self.fixed_s64(arg) != Some(pd) {
                            return true;
                        }
                    } else if self.fixed_s32(arg) != Some(pd) {
                        return true;
                    }
                }
                PhysLoc::Reg(RegClass::Vec, pd) => {
                    if self.fixed_v32(arg) != Some(pd as u8) {
                        return true;
                    }
                }
                PhysLoc::None => {}
                PhysLoc::Reg(RegClass::Mask, _) | PhysLoc::Spill(_, _) => unreachable!(),
            }
        }
        false
    }

    fn emit_cond_cbranch(&mut self, bb: BlockId, cond: ValueId, branch_on: bool, target: &str) {
        if self.folds.fused_branch_cond[bb.0 as usize] == Some(cond) {
            self.emit_fused_cond_cbranch(cond, branch_on, target);
            return;
        }
        let s = self.get_s32(cond, 2);
        self.line(format!("s_cmp_eq_u32 s{s}, 0"));
        let br = if branch_on {
            "s_cbranch_scc0"
        } else {
            "s_cbranch_scc1"
        };
        self.line(format!("{br} {target}"));
    }

    fn emit_fused_cond_cbranch(&mut self, cond: ValueId, branch_on: bool, target: &str) {
        let ValueOrigin::Inst(ciid) = self.m.values[cond.0 as usize].origin else {
            unreachable!()
        };
        match self.m.insts[ciid.0 as usize].op.clone() {
            IrOp::Unary {
                op: UnOp::Not,
                src,
            } => {
                let s = self.get_s32(src, 2);
                self.line(format!("s_cmp_eq_u32 s{s}, 0"));
                let br = if !branch_on {
                    "s_cbranch_scc0"
                } else {
                    "s_cbranch_scc1"
                };
                self.line(format!("{br} {target}"));
            }
            IrOp::IsNull(ptr) => {
                let p = self.get_s64(ptr, 4);
                self.line(format!("s_or_b32 s2, s{p}, s{}", p + 1));
                self.line("s_cmp_eq_u32 s2, 0");
                let br = if branch_on {
                    "s_cbranch_scc1"
                } else {
                    "s_cbranch_scc0"
                };
                self.line(format!("{br} {target}"));
            }
            IrOp::MaskAny(mask) => {
                if self.is_gcn5() {
                    let m = self.get_s64(mask, 4);
                    self.line(format!("s_and_b64 s[2:3], s[{}:{}], exec", m, m + 1));
                } else {
                    let m = self.get_s32(mask, 2);
                    self.line(format!("s_cmp_lg_u32 s{m}, 0"));
                }
                let br = if branch_on {
                    "s_cbranch_scc1"
                } else {
                    "s_cbranch_scc0"
                };
                self.line(format!("{br} {target}"));
            }
            IrOp::Binary { op, lhs, rhs } => {
                let IrType::Scalar(st) = self.m.val_ty(lhs) else {
                    unreachable!()
                };
                if st.is_64bit() {
                    let l = self.get_s64(lhs, 4);
                    let r = self.get_s64(rhs, 6);
                    let cop = if op == BinOp::Eq {
                        "s_cmp_eq_u64"
                    } else {
                        "s_cmp_lg_u64"
                    };
                    self.line(format!("{cop} s[{}:{}], s[{}:{}]", l, l + 1, r, r + 1));
                    let br = if branch_on {
                        "s_cbranch_scc1"
                    } else {
                        "s_cbranch_scc0"
                    };
                    self.line(format!("{br} {target}"));
                } else if st == ScalarType::F32 {
                    let lt = self.scalar_op_tok(lhs, 2, true);
                    let rt = self.scalar_op_tok(rhs, 3, true);
                    let cc = match op {
                        BinOp::Eq => "eq",
                        BinOp::Ne => "neq",
                        BinOp::Lt => "lt",
                        BinOp::Le => "le",
                        BinOp::Gt => "gt",
                        BinOp::Ge => "ge",
                        _ => unreachable!(),
                    };
                    self.line(format!("v_mov_b32 v3, {lt}"));
                    self.line(format!("v_mov_b32 v4, {rt}"));
                    if self.is_gcn5() {
                        self.line(format!("v_cmp_{cc}_f32_e64 s[2:3], v3, v4"));
                    } else {
                        self.line(format!("v_cmp_{cc}_f32_e64 s2, v3, v4"));
                    }
                    self.line("s_and_b32 s2, s2, 1");
                    self.line("s_cmp_eq_u32 s2, 0");
                    let br = if branch_on {
                        "s_cbranch_scc0"
                    } else {
                        "s_cbranch_scc1"
                    };
                    self.line(format!("{br} {target}"));
                } else {
                    let l = self.get_s32(lhs, 2);
                    let rtok = self.scalar_op_tok(rhs, 3, true);
                    let cc = match op {
                        BinOp::Eq => "eq",
                        BinOp::Ne => "lg",
                        BinOp::Lt => "lt",
                        BinOp::Le => "le",
                        BinOp::Gt => "gt",
                        BinOp::Ge => "ge",
                        _ => unreachable!(),
                    };
                    let suf = if st.is_signed() { "i32" } else { "u32" };
                    self.line(format!("s_cmp_{cc}_{suf} s{l}, {rtok}"));
                    let br = if branch_on {
                        "s_cbranch_scc1"
                    } else {
                        "s_cbranch_scc0"
                    };
                    self.line(format!("{br} {target}"));
                }
            }
            _ => unreachable!(),
        }
    }

    fn emit_terminator(
        &mut self,
        bb: BlockId,
        term: &Terminator,
        next_bb: Option<BlockId>,
    ) -> Result<(), LangError> {
        match term {
            Terminator::Return => {
                self.wait_pending_vstores();
                self.line("s_endpgm");
            }
            Terminator::Jump { target, args } => {
                self.emit_edge_copies(*target, args);
                if Some(*target) != next_bb {
                    self.line(format!("s_branch {}", Self::bb_label(*target)));
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let then_needs = self.edge_needs_copies(*then_bb, then_args);
                let else_needs = self.edge_needs_copies(*else_bb, else_args);
                if Some(*else_bb) == next_bb && !then_needs {
                    self.emit_cond_cbranch(bb, *cond, true, &Self::bb_label(*then_bb));
                    self.emit_edge_copies(*else_bb, else_args);
                } else if Some(*then_bb) == next_bb && !else_needs {
                    self.emit_cond_cbranch(bb, *cond, false, &Self::bb_label(*else_bb));
                    self.emit_edge_copies(*then_bb, then_args);
                } else if !else_needs {
                    self.emit_cond_cbranch(bb, *cond, false, &Self::bb_label(*else_bb));
                    self.emit_edge_copies(*then_bb, then_args);
                    if Some(*then_bb) != next_bb {
                        self.line(format!("s_branch {}", Self::bb_label(*then_bb)));
                    }
                } else if !then_needs {
                    self.emit_cond_cbranch(bb, *cond, true, &Self::bb_label(*then_bb));
                    self.emit_edge_copies(*else_bb, else_args);
                    if Some(*else_bb) != next_bb {
                        self.line(format!("s_branch {}", Self::bb_label(*else_bb)));
                    }
                } else {
                    let lbl_else_edge = self.new_label("else_edge");
                    self.emit_cond_cbranch(bb, *cond, false, &lbl_else_edge);
                    self.emit_edge_copies(*then_bb, then_args);
                    self.line(format!("s_branch {}", Self::bb_label(*then_bb)));
                    self.raw(format!("{lbl_else_edge}:"));
                    self.emit_edge_copies(*else_bb, else_args);
                    if Some(*else_bb) != next_bb {
                        self.line(format!("s_branch {}", Self::bb_label(*else_bb)));
                    }
                }
            }
        }
        Ok(())
    }

    // ---- Instruction emission ----

    fn emit_inst(&mut self, bb: BlockId, inst: Inst) -> Result<(), LangError> {
        let sp = inst.span;
        let res = inst.result;
        match inst.op {
            IrOp::Undef
            | IrOp::ConstInt(_)
            | IrOp::ConstFloat(_)
            | IrOp::ConstBool(_)
            | IrOp::Param(_)
            | IrOp::Gid(_)
            | IrOp::Gdim(_)
            | IrOp::LaneId
            | IrOp::WaveId => {}

            IrOp::Copy(src) => {
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                if ty.is_vec() {
                    let d = self.dst_v32(dst);
                    let s = self.get_v32(src, d);
                    if s != d {
                        self.line(format!("v_mov_b32 v{d}, v{s}"));
                    }
                } else if is_64bit_scalar_ty(ty, self.is_gcn5()) {
                    let d = self.dst_s64(dst);
                    let s = self.get_s64(src, d);
                    if s != d {
                        self.line(format!("s_mov_b64 s[{}:{}], s[{}:{}]", d, d + 1, s, s + 1));
                    }
                } else {
                    let d = self.dst_s32(dst);
                    let tok = self.scalar_op_tok(src, d, true);
                    if tok != format!("s{d}") {
                        self.line(format!("s_mov_b32 s{d}, {tok}"));
                    }
                }
            }

            IrOp::Splat(src) => {
                let dst = res.unwrap();
                let d = self.dst_v32(dst);
                let tok = self.scalar_op_tok(src, 2, true);
                self.line(format!("v_mov_b32 v{d}, {tok}"));
            }

            IrOp::Unary { op, src } => {
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                match (op, ty) {
                    (UnOp::Neg, IrType::Scalar(ScalarType::F32)) => {
                        let s = self.get_s32(src, 2);
                        let d = self.dst_s32(dst);
                        self.line(format!("s_xor_b32 s{d}, s{s}, 0x80000000"));
                    }
                    (UnOp::Neg, IrType::Scalar(ScalarType::I32)) => {
                        let s = self.get_s32(src, 2);
                        let d = self.dst_s32(dst);
                        let sub_op = self.s_sub_op();
                        self.line(format!("{sub_op} s{d}, 0, s{s}"));
                    }
                    (UnOp::Neg, IrType::Vec(ScalarType::F32)) => {
                        let sv = self.get_v32(src, 3);
                        let d = self.dst_v32(dst);
                        self.line(format!("v_xor_b32 v{d}, 0x80000000, v{sv}"));
                    }
                    (UnOp::Neg, IrType::Vec(ScalarType::I32)) => {
                        let sv = self.get_v32(src, 3);
                        let d = self.dst_v32(dst);
                        let vsub = self.v_sub_u32_op();
                        self.line(format!("{vsub} v{d}, 0, v{sv}"));
                    }
                    (UnOp::Not, IrType::Scalar(ScalarType::Bool)) => {
                        let s = self.get_s32(src, 2);
                        let d = self.dst_s32(dst);
                        self.line(format!("s_xor_b32 s{d}, s{s}, 1"));
                    }
                    (UnOp::Not, IrType::Mask) => {
                        if self.is_gcn5() {
                            let s = self.get_s64(src, 4);
                            let d = self.dst_s64(dst);
                            self.line(format!(
                                "s_andn2_b64 s[{}:{}], exec, s[{}:{}]",
                                d,
                                d + 1,
                                s,
                                s + 1
                            ));
                        } else {
                            let s = self.get_s32(src, 2);
                            let d = self.dst_s32(dst);
                            self.line(format!("s_not_b32 s{d}, s{s}"));
                        }
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported unary op {op:?} for {ty} on RDNA"),
                        ));
                    }
                }
            }

            IrOp::Cast { src, to } => {
                let dst = res.unwrap();
                self.emit_cast(dst, src, to, sp)?;
            }

            IrOp::BitcastU32(src) | IrOp::BitcastF32(src) => {
                let dst = res.unwrap();
                if self.m.val_ty(dst).is_vec() {
                    let d = self.dst_v32(dst);
                    let sv = self.get_v32(src, d);
                    if sv != d {
                        self.line(format!("v_mov_b32 v{d}, v{sv}"));
                    }
                } else {
                    let d = self.dst_s32(dst);
                    let tok = self.scalar_op_tok(src, d, true);
                    if tok != format!("s{d}") {
                        self.line(format!("s_mov_b32 s{d}, {tok}"));
                    }
                }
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

            IrOp::Fma { a, b, c } => {
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                match ty {
                    IrType::Vec(ScalarType::F32) => {
                        // At most ONE operand may be a folded splat (using SGPR / inline const).
                        let ops = [a, b, c];
                        let mut toks = [String::new(), String::new(), String::new()];
                        for (i, &ov) in ops.iter().enumerate() {
                            let rv = self.resolve_alias(ov);
                            if let Some(&s) = self.folds.folded_splat.get(&rv) {
                                // VOP3: inline constant or SGPR (materialize non-inline literal into s2)
                                toks[i] = self.scalar_op_tok(s, 2, false);
                            } else {
                                let v = self.get_v32(rv, 3 + i as u8);
                                toks[i] = format!("v{v}");
                            }
                        }
                        let d = self.dst_v32(dst);
                        self.line(format!("v_fma_f32 v{d}, {}, {}, {}", toks[0], toks[1], toks[2]));
                    }
                    IrType::Scalar(ScalarType::F32) => {
                        let at = self.scalar_op_tok(a, 2, true);
                        let bt = self.scalar_op_tok(b, 3, true);
                        let ct = self.scalar_op_tok(c, 4, true);
                        self.line(format!("v_mov_b32 v3, {at}"));
                        self.line(format!("v_mov_b32 v4, {bt}"));
                        self.line(format!("v_mov_b32 v5, {ct}"));
                        self.line("v_fma_f32 v3, v3, v4, v5");
                        let d = self.dst_s32(dst);
                        self.line(format!("v_readfirstlane_b32 s{d}, v3"));
                    }
                    _ => unreachable!(),
                }
            }

            IrOp::Dot4U8I8 { a, b, acc } => {
                let dst = res.unwrap();
                let va = self.get_v32(a, 3);
                let vb = self.get_v32(b, 4);
                let vc = self.get_v32(acc, 5);
                let d = self.dst_v32(dst);
                if self.is_gcn5() {
                    let acc_v = if d != va && d != vb { d } else { 5 };
                    for (k, bit) in [0u32, 8, 16, 24].iter().enumerate() {
                        let prev = if k == 0 { vc } else { acc_v };
                        self.line(format!("v_bfe_u32 v6, v{va}, {bit}, 8"));
                        self.line(format!("v_bfe_i32 v7, v{vb}, {bit}, 8"));
                        self.line(format!("v_mad_i32_i24 v{acc_v}, v6, v7, v{prev}"));
                    }
                    if acc_v != d {
                        self.line(format!("v_mov_b32 v{d}, v{acc_v}"));
                    }
                } else {
                    self.line(format!(
                        "v_dot4_i32_iu8 v{d}, v{va}, v{vb}, v{vc} neg_lo:[0,1,0]"
                    ));
                }
            }
            IrOp::Dot4I8I8 { a, b, acc } => {
                let dst = res.unwrap();
                let va = self.get_v32(a, 3);
                let vb = self.get_v32(b, 4);
                let vc = self.get_v32(acc, 5);
                let d = self.dst_v32(dst);
                if self.is_gcn5() {
                    let acc_v = if d != va && d != vb { d } else { 5 };
                    for (k, bit) in [0u32, 8, 16, 24].iter().enumerate() {
                        let prev = if k == 0 { vc } else { acc_v };
                        self.line(format!("v_bfe_i32 v6, v{va}, {bit}, 8"));
                        self.line(format!("v_bfe_i32 v7, v{vb}, {bit}, 8"));
                        self.line(format!("v_mad_i32_i24 v{acc_v}, v6, v7, v{prev}"));
                    }
                    if acc_v != d {
                        self.line(format!("v_mov_b32 v{d}, v{acc_v}"));
                    }
                } else {
                    self.line(format!("v_dot4_i32_i8 v{d}, v{va}, v{vb}, v{vc}"));
                }
            }
            IrOp::PackF16x2 { lo, hi } => {
                let dst = res.unwrap();
                let vlo = self.get_v32(lo, 3);
                let vhi = self.get_v32(hi, 4);
                let d = self.dst_v32(dst);
                let op = self.v_cvt_pkrtz_op();
                self.line(format!("{op} v{d}, v{vlo}, v{vhi}"));
            }
            IrOp::SplatF16x2(x) => {
                let dst = res.unwrap();
                let vx = self.get_v32(x, 3);
                let d = self.dst_v32(dst);
                let op = self.v_cvt_pkrtz_op();
                self.line(format!("{op} v{d}, v{vx}, v{vx}"));
            }
            IrOp::UnpackF16x2Lo(x) => {
                let dst = res.unwrap();
                let vx = self.get_v32(x, 3);
                let d = self.dst_v32(dst);
                self.line(format!("v_cvt_f32_f16 v{d}, v{vx}"));
            }
            IrOp::UnpackF16x2Hi(x) => {
                let dst = res.unwrap();
                let vx = self.get_v32(x, 3);
                let d = self.dst_v32(dst);
                self.line(format!("v_lshrrev_b32 v3, 16, v{vx}"));
                self.line(format!("v_cvt_f32_f16 v{d}, v3"));
            }
            IrOp::HFma2 { a, b, c, swizzle } => {
                let dst = res.unwrap();
                let va = self.get_v32(a, 3);
                let vb = self.get_v32(b, 4);
                let vc = self.get_v32(c, 5);
                let d = self.dst_v32(dst);
                match swizzle {
                    1 => self.line(format!(
                        "v_pk_fma_f16 v{d}, v{va}, v{vb}, v{vc} op_sel:[0,0,0] op_sel_hi:[0,1,1]"
                    )),
                    2 => self.line(format!(
                        "v_pk_fma_f16 v{d}, v{va}, v{vb}, v{vc} op_sel:[1,0,0] op_sel_hi:[1,1,1]"
                    )),
                    _ => self.line(format!("v_pk_fma_f16 v{d}, v{va}, v{vb}, v{vc}")),
                }
            }
            IrOp::HMul2 { a, b } => {
                let dst = res.unwrap();
                let va = self.get_v32(a, 3);
                let vb = self.get_v32(b, 4);
                let d = self.dst_v32(dst);
                self.line(format!("v_pk_mul_f16 v{d}, v{va}, v{vb}"));
            }
            IrOp::HAdd2 { a, b } => {
                let dst = res.unwrap();
                let va = self.get_v32(a, 3);
                let vb = self.get_v32(b, 4);
                let d = self.dst_v32(dst);
                self.line(format!("v_pk_add_f16 v{d}, v{va}, v{vb}"));
            }
            IrOp::Lut16B8 { lut, idx } => {
                let dst = res.unwrap();
                let vl = self.get_v32(lut, 3);
                let vi = self.get_v32(idx, 4);
                let d = self.dst_v32(dst);
                self.line(format!("v_readlane_b32 s2, v{vl}, 0"));
                self.line(format!("v_readlane_b32 s3, v{vl}, 1"));
                self.line(format!("v_readlane_b32 s4, v{vl}, 2"));
                self.line(format!("v_readlane_b32 s5, v{vl}, 3"));
                if vi != 3 {
                    self.line(format!("v_mov_b32 v3, v{vi}"));
                }
                self.line("v_and_b32 v6, 0x07070707, v3");
                self.line("v_mov_b32 v4, s2");
                self.line("v_perm_b32 v5, s3, v4, v6");
                self.line("v_mov_b32 v4, s4");
                self.line("v_perm_b32 v4, s5, v4, v6");
                self.line("v_and_b32 v6, 0x08080808, v3");
                self.line("v_lshrrev_b32 v6, 3, v6");
                self.line("v_lshlrev_b32 v7, 7, v6");
                let vsub = self.v_sub_u32_op();
                self.line(format!("{vsub} v6, v7, v6"));
                self.line("v_or_b32 v6, v6, v7");
                self.line(format!("v_bfi_b32 v{d}, v6, v4, v5"));
            }
            IrOp::VPerm { src, idx } => {
                let dst = res.unwrap();
                let vs = self.get_v32(src, 3);
                let vi = self.get_v32(idx, 4);
                let d = self.dst_v32(dst);
                self.line(format!("v_lshlrev_b32 v5, 2, v{vi}"));
                self.line(format!("ds_bpermute_b32 v{d}, v5, v{vs}"));
                self.emit_wait_ds();
            }
            IrOp::Min { a, b } | IrOp::Max { a, b } => {
                let is_max = matches!(inst.op, IrOp::Max { .. });
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                match ty {
                    IrType::Vec(elem) => {
                        let op = match (is_max, elem) {
                            (true, ScalarType::F32) => self.v_max_f32_op(),
                            (false, ScalarType::F32) => self.v_min_f32_op(),
                            (true, ScalarType::I32) => "v_max_i32",
                            (false, ScalarType::I32) => "v_min_i32",
                            (true, _) => "v_max_u32",
                            (false, _) => "v_min_u32",
                        };
                        let ra = self.resolve_alias(a);
                        let rb = self.resolve_alias(b);
                        let a_sp = self.folds.folded_splat.get(&ra).copied();
                        let b_sp = self.folds.folded_splat.get(&rb).copied();
                        // Put SGPR/inline const in src0 (min/max are commutative)
                        let (src0, src1) = if let Some(s) = a_sp {
                            let s0 = self.scalar_op_tok(s, 2, false);
                            let v1 = self.get_v32(rb, 3);
                            (s0, format!("v{v1}"))
                        } else if let Some(s) = b_sp {
                            let s0 = self.scalar_op_tok(s, 2, false);
                            let v1 = self.get_v32(ra, 3);
                            (s0, format!("v{v1}"))
                        } else {
                            let v0 = self.get_v32(ra, 3);
                            let v1 = self.get_v32(rb, 4);
                            (format!("v{v0}"), format!("v{v1}"))
                        };
                        let d = self.dst_v32(dst);
                        self.line(format!("{op} v{d}, {src0}, {src1}"));
                    }
                    IrType::Scalar(ScalarType::F32) => {
                        let op = if is_max {
                            self.v_max_f32_op()
                        } else {
                            self.v_min_f32_op()
                        };
                        let at = self.scalar_op_tok(a, 2, true);
                        let bt = self.scalar_op_tok(b, 3, true);
                        self.line(format!("v_mov_b32 v3, {at}"));
                        self.line(format!("v_mov_b32 v4, {bt}"));
                        self.line(format!("{op} v3, v3, v4"));
                        let d = self.dst_s32(dst);
                        self.line(format!("v_readfirstlane_b32 s{d}, v3"));
                    }
                    IrType::Scalar(elem) => {
                        let op = match (is_max, elem.is_signed()) {
                            (true, true) => "s_max_i32",
                            (false, true) => "s_min_i32",
                            (true, false) => "s_max_u32",
                            (false, false) => "s_min_u32",
                        };
                        let sa = self.get_s32(a, 2);
                        let sb = self.scalar_op_tok(b, 3, true);
                        let d = self.dst_s32(dst);
                        self.line(format!("{op} s{d}, s{sa}, {sb}"));
                    }
                    _ => unreachable!(),
                }
            }

            IrOp::MulWide { a, b } => {
                let dst = res.unwrap();
                let sa = self.get_s32(a, 2);
                let sb = self.get_s32(b, 3);
                let d = self.dst_s64(dst);
                if sa == d || sa == d + 1 || sb == d || sb == d + 1 {
                    self.line(format!("s_mul_i32 s4, s{sa}, s{sb}"));
                    self.line(format!("s_mul_hi_u32 s5, s{sa}, s{sb}"));
                    self.line(format!("s_mov_b64 s[{}:{}], s[4:5]", d, d + 1));
                } else {
                    self.line(format!("s_mul_i32 s{d}, s{sa}, s{sb}"));
                    self.line(format!("s_mul_hi_u32 s{}, s{sa}, s{sb}", d + 1));
                }
            }

            IrOp::MulHi { a, b } => {
                let dst = res.unwrap();
                match self.m.val_ty(dst) {
                    IrType::Scalar(ScalarType::U32) => {
                        let sa = self.get_s32(a, 2);
                        let sb = self.scalar_op_tok(b, 3, true);
                        let d = self.dst_s32(dst);
                        self.line(format!("s_mul_hi_u32 s{d}, s{sa}, {sb}"));
                    }
                    IrType::Vec(ScalarType::U32) => {
                        let va = self.get_v32(a, 3);
                        let vb = self.get_v32(b, 4);
                        let d = self.dst_v32(dst);
                        self.line(format!("v_mul_hi_u32 v{d}, v{va}, v{vb}"));
                    }
                    _ => unreachable!(),
                }
            }

            IrOp::IsNull(ptr) => {
                let dst = res.unwrap();
                let p = self.get_s64(ptr, 4);
                let d = self.dst_s32(dst);
                self.line(format!("s_or_b32 s2, s{p}, s{}", p + 1));
                self.line("s_cmp_eq_u32 s2, 0");
                self.line(format!("s_cselect_b32 s{d}, 1, 0"));
            }

            IrOp::Select { cond, t, f } => {
                let dst = res.unwrap();
                let sm_tok = self.get_mask_tok(cond, 6);
                let vt = self.get_v32(t, 3);
                let vf = self.get_v32(f, 4);
                let d = self.dst_v32(dst);
                // AMD v_cndmask_b32 vdst, src0(false), src1(true), ssrc2(mask)
                self.line(format!("v_cndmask_b32_e64 v{d}, v{vf}, v{vt}, {sm_tok}"));
            }

            IrOp::UnaryMath { op, src } => {
                let dst = res.unwrap();
                if let Some(&inner) = self.folds.folded_exp_neg.get(&dst) {
                    match self.m.val_ty(dst) {
                        IrType::Vec(ScalarType::F32) => {
                            let v = self.get_v32(inner, 3);
                            let d = self.dst_v32(dst);
                            self.line(format!("v_mul_f32 v3, 0xbfb8aa3b, v{v}"));
                            self.line(format!("v_exp_f32 v{d}, v3"));
                        }
                        IrType::Scalar(ScalarType::F32) => {
                            let st = self.scalar_op_tok(inner, 2, true);
                            self.line(format!("v_mov_b32 v3, {st}"));
                            self.line("v_mul_f32 v3, 0xbfb8aa3b, v3");
                            self.line("v_exp_f32 v3, v3");
                            let d = self.dst_s32(dst);
                            self.line(format!("v_readfirstlane_b32 s{d}, v3"));
                        }
                        _ => unreachable!(),
                    }
                } else {
                    match self.m.val_ty(dst) {
                        IrType::Vec(ScalarType::F32) => {
                            let v = self.get_v32(src, 3);
                            let d = self.dst_v32(dst);
                            self.emit_unary_f32_vec(op, d, v);
                        }
                        IrType::Scalar(ScalarType::F32) => {
                            let st = self.scalar_op_tok(src, 2, true);
                            self.line(format!("v_mov_b32 v5, {st}"));
                            self.emit_unary_f32_vec(op, 5, 5);
                            let d = self.dst_s32(dst);
                            self.line(format!("v_readfirstlane_b32 s{d}, v5"));
                        }
                        _ => unreachable!(),
                    }
                }
            }

            IrOp::Reduce { op, src } => {
                let dst = res.unwrap();
                let IrType::Vec(elem) = self.m.val_ty(src) else {
                    unreachable!()
                };
                let sv = self.get_v32(src, 3);
                let comb = match (op, elem) {
                    (ReduceOp::Sum, ScalarType::F32) => "v_add_f32",
                    (ReduceOp::Max, ScalarType::F32) => self.v_max_f32_op(),
                    (ReduceOp::Min, ScalarType::F32) => self.v_min_f32_op(),
                    (ReduceOp::Sum, _) => self.v_add_u32_op(),
                    (ReduceOp::Max, ScalarType::I32) => "v_max_i32",
                    (ReduceOp::Min, ScalarType::I32) => "v_min_i32",
                    (ReduceOp::Max, ScalarType::U32) => "v_max_u32",
                    (ReduceOp::Min, ScalarType::U32) => "v_min_u32",
                    _ => unreachable!(),
                };
                self.line(format!("v_mov_b32 v3, v{sv}"));
                if self.is_gcn5() {
                    // GFX9 DPP RAW hazard: 2 wait states (s_nop 1) between VALU write and DPP read.
                    self.line("s_nop 1");
                    self.line(format!("{comb}_dpp v3, v3, v3 quad_perm:[1,0,3,2]"));
                    self.line("s_nop 1");
                    self.line(format!("{comb}_dpp v3, v3, v3 quad_perm:[2,3,0,1]"));
                    self.line("s_nop 1");
                    self.line(format!("{comb}_dpp v3, v3, v3 row_shr:4 row_mask:0xf bank_mask:0xe"));
                    self.line("s_nop 1");
                    self.line(format!("{comb}_dpp v3, v3, v3 row_shr:8 row_mask:0xf bank_mask:0xc"));
                    self.line("s_nop 1");
                    self.line(format!("{comb}_dpp v3, v3, v3 row_bcast:15 row_mask:0xa bank_mask:0xf"));
                    let d = self.dst_s32(dst);
                    if self.lane_width() == 32 {
                        self.line(format!("v_readlane_b32 s{d}, v3, 31"));
                    } else {
                        self.line("s_nop 1");
                        self.line(format!(
                            "{comb}_dpp v3, v3, v3 row_bcast:31 row_mask:0xc bank_mask:0xf"
                        ));
                        self.line(format!("v_readlane_b32 s{d}, v3, 63"));
                    }
                } else {
                    self.line(format!("{comb}_dpp v3, v3, v3 quad_perm:[1,0,3,2]"));
                    self.line(format!("{comb}_dpp v3, v3, v3 quad_perm:[2,3,0,1]"));
                    self.line(format!("{comb}_dpp v3, v3, v3 row_xmask:4"));
                    self.line(format!("{comb}_dpp v3, v3, v3 row_xmask:8"));
                    self.line("s_mov_b32 s2, 0x76543210");
                    self.line("s_mov_b32 s3, 0xfedcba98");
                    self.line("v_permlanex16_b32 v4, v3, s2, s3");
                    self.line(format!("{comb} v3, v3, v4"));
                    let d = self.dst_s32(dst);
                    self.line(format!("v_readfirstlane_b32 s{d}, v3"));
                }
            }

            IrOp::WaveShuffleXor { src, mask } => {
                let dst = res.unwrap();
                let sv = self.get_v32(src, 3);
                let d = self.dst_v32(dst);
                let target_v = if d == sv && mask != 0 { 3 } else { d };
                if self.is_gcn5() {
                    match mask {
                        0 => {
                            if d != sv {
                                self.line(format!("v_mov_b32 v{d}, v{sv}"));
                            }
                        }
                        1 => {
                            self.line("s_nop 1");
                            self.line(format!(
                                "v_mov_b32_dpp v{target_v}, v{sv} quad_perm:[1,0,3,2]"
                            ));
                        }
                        2 => {
                            self.line("s_nop 1");
                            self.line(format!(
                                "v_mov_b32_dpp v{target_v}, v{sv} quad_perm:[2,3,0,1]"
                            ));
                        }
                        m => {
                            self.line(format!("v_xor_b32 v4, {m}, v0"));
                            self.line("v_lshlrev_b32 v4, 2, v4");
                            self.line(format!("ds_bpermute_b32 v{target_v}, v4, v{sv}"));
                            self.emit_wait_ds();
                        }
                    }
                } else {
                    match mask {
                        0 => {
                            if d != sv {
                                self.line(format!("v_mov_b32 v{d}, v{sv}"));
                            }
                        }
                        1 => self.line(format!(
                            "v_mov_b32_dpp v{target_v}, v{sv} quad_perm:[1,0,3,2]"
                        )),
                        2 => self.line(format!(
                            "v_mov_b32_dpp v{target_v}, v{sv} quad_perm:[2,3,0,1]"
                        )),
                        4 => self.line(format!("v_mov_b32_dpp v{target_v}, v{sv} row_xmask:4")),
                        8 => self.line(format!("v_mov_b32_dpp v{target_v}, v{sv} row_xmask:8")),
                        16 => {
                            self.line("s_mov_b32 s2, 0x76543210");
                            self.line("s_mov_b32 s3, 0xfedcba98");
                            self.line(format!("v_permlanex16_b32 v{target_v}, v{sv}, s2, s3"));
                        }
                        m => {
                            let off = ((m & 31) << 10) | 0x1f;
                            self.line(format!(
                                "ds_swizzle_b32 v{target_v}, v{sv} offset:0x{off:04x}"
                            ));
                            self.emit_wait_ds();
                        }
                    }
                }
                if target_v != d {
                    self.line(format!("v_mov_b32 v{d}, v{target_v}"));
                }
            }

            IrOp::MaskAny(mask) => {
                let dst = res.unwrap();
                if self.is_gcn5() {
                    let sm = self.get_s64(mask, 4);
                    let d = self.dst_s32(dst);
                    self.line(format!("s_and_b64 s[2:3], s[{}:{}], exec", sm, sm + 1));
                    self.line(format!("s_cselect_b32 s{d}, 1, 0"));
                } else {
                    let sm = self.get_s32(mask, 2);
                    let d = self.dst_s32(dst);
                    self.line(format!("s_cmp_lg_u32 s{sm}, 0"));
                    self.line(format!("s_cselect_b32 s{d}, 1, 0"));
                }
            }

            IrOp::MaskCount(mask) => {
                let dst = res.unwrap();
                if self.is_gcn5() {
                    let sm = self.get_s64(mask, 4);
                    let d = self.dst_s32(dst);
                    self.line(format!("s_and_b64 s[2:3], s[{}:{}], exec", sm, sm + 1));
                    self.line(format!("s_bcnt1_i32_b64 s{d}, s[2:3]"));
                } else {
                    let sm = self.get_s32(mask, 2);
                    let d = self.dst_s32(dst);
                    self.line(format!("s_bcnt1_i32_b32 s{d}, s{sm}"));
                }
            }

            IrOp::MaskPrefixCount(mask) => {
                let dst = res.unwrap();
                if self.is_gcn5() {
                    let sm = self.get_s64(mask, 4);
                    let d = self.dst_v32(dst);
                    self.line(format!("v_mbcnt_lo_u32_b32 v3, s{sm}, 0"));
                    self.line(format!("v_mbcnt_hi_u32_b32 v{d}, s{}, v3", sm + 1));
                } else {
                    let sm = self.get_s32(mask, 2);
                    let d = self.dst_v32(dst);
                    self.line("v_mov_b32 v3, 0");
                    self.line(format!("v_mbcnt_lo_u32_b32 v{d}, s{sm}, v3"));
                }
            }

            // ---- Global memory ----
            IrOp::Load { ptr, elem } => {
                let dst = res.unwrap();
                self.wait_vstores_for_ptr(ptr);
                let can_kcache = self.ptr_alias.is_readonly_ptr(ptr)
                    || (bb == self.m.entry && !self.has_issued_store);
                let (p, off) = self.get_mem_ptr(ptr, 4);
                if can_kcache {
                    if elem.is_64bit() {
                        let d = self.dst_s64(dst);
                        let sop = self.s_load_op(2);
                        self.line(format!(
                            "{sop} s[{}:{}], s[{}:{}], 0x{off:x}",
                            d,
                            d + 1,
                            p,
                            p + 1
                        ));
                        self.mark_pending_sload(d);
                        self.mark_pending_sload(d + 1);
                    } else if matches!(elem, ScalarType::U32 | ScalarType::I32 | ScalarType::F32) {
                        let d = self.dst_s32(dst);
                        let sop = self.s_load_op(1);
                        self.line(format!("{sop} s{d}, s[{}:{}], 0x{off:x}", p, p + 1));
                        self.mark_pending_sload(d);
                    } else {
                        // Sub-32-bit read-only scalar load via K$ (`s_load_dword` + byte/half extract):
                        // avoids vector L1 traffic, `v_readfirstlane_b32`, and draining pending `vmcnt`.
                        // SMEM ignores bits [1:0] of base and offset separately, so add non-dword offsets first.
                        let sop = self.s_load_op(1);
                        if (off & 3) != 0 {
                            let add_op = self.s_add_op();
                            let addc_op = self.s_addc_op();
                            self.line(format!("{add_op} s4, s{p}, 0x{off:x}"));
                            self.line(format!("{addc_op} s5, s{}, 0", p + 1));
                            self.line("s_and_b32 s6, s4, 3");
                            self.line("s_lshl_b32 s6, s6, 3");
                            self.line(format!("{sop} s7, s[4:5], 0x0"));
                        } else {
                            self.line(format!("s_and_b32 s6, s{p}, 3"));
                            self.line("s_lshl_b32 s6, s6, 3");
                            self.line(format!("{sop} s7, s[{}:{}], 0x{off:x}", p, p + 1));
                        }
                        self.emit_wait_km();
                        self.line("s_lshr_b32 s7, s7, s6");
                        let d = self.dst_s32(dst);
                        match elem {
                            ScalarType::U8 => self.line(format!("s_and_b32 s{d}, s7, 0xff")),
                            ScalarType::I8 => self.line(format!("s_sext_i32_i8 s{d}, s7")),
                            ScalarType::U16 => self.line(format!("s_and_b32 s{d}, s7, 0xffff")),
                            ScalarType::I16 => self.line(format!("s_sext_i32_i16 s{d}, s7")),
                            ScalarType::F16 => {
                                self.line("v_cvt_f32_f16 v3, s7");
                                self.line(format!("v_readfirstlane_b32 s{d}, v3"));
                            }
                            ScalarType::BF16 => self.line(format!("s_lshl_b32 s{d}, s7, 16")),
                            _ => unreachable!(),
                        }
                    }
                } else {
                    let (p, off) = if off > 4095 {
                        let add_op = self.s_add_op();
                        let addc_op = self.s_addc_op();
                        self.line(format!("{add_op} s4, s{p}, 0x{off:x}"));
                        self.line(format!("{addc_op} s5, s{}, 0", p + 1));
                        (4, 0)
                    } else {
                        (p, off)
                    };
                    self.line("v_mov_b32 v3, 0");
                    let load_op = self.global_load_scalar_op(elem);
                    let off_s = if off > 0 {
                        format!(" offset:{off}")
                    } else {
                        String::new()
                    };
                    if elem.is_64bit() {
                        self.line(format!("{load_op} v[4:5], v3, s[{}:{}]{off_s}", p, p + 1));
                        self.emit_wait_load();
                        let d = self.dst_s64(dst);
                        self.line(format!("v_readfirstlane_b32 s{d}, v4"));
                        self.line(format!("v_readfirstlane_b32 s{}, v5", d + 1));
                    } else {
                        self.line(format!("{load_op} v4, v3, s[{}:{}]{off_s}", p, p + 1));
                        self.emit_wait_load();
                        if elem == ScalarType::F16 {
                            self.line("v_cvt_f32_f16 v4, v4");
                        } else if elem == ScalarType::BF16 {
                            self.line("v_lshlrev_b32 v4, 16, v4");
                        }
                        let d = self.dst_s32(dst);
                        self.line(format!("v_readfirstlane_b32 s{d}, v4"));
                    }
                }
            }

            IrOp::Store { ptr, val, elem } => {
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let store_op = self.global_store_scalar_op(elem);
                let off_s = if off > 0 {
                    format!(" offset:{off}")
                } else {
                    String::new()
                };
                self.line("v_mov_b32 v3, 0");
                if elem.is_64bit() {
                    let sv = self.get_s64(val, 6);
                    self.line(format!("v_mov_b32 v4, s{sv}"));
                    self.line(format!("v_mov_b32 v5, s{}", sv + 1));
                    self.emit_save_exec_lane0();
                    self.line(format!("{store_op} v3, v[4:5], s[{}:{}]{off_s}", p, p + 1));
                    self.emit_restore_exec();
                } else {
                    let vt = self.scalar_op_tok(val, 3, true);
                    self.line(format!("v_mov_b32 v5, {vt}"));
                    let sv = self.emit_narrow_half_vec(5, elem, 4);
                    self.emit_save_exec_lane0();
                    self.line(format!("{store_op} v3, v{sv}, s[{}:{}]{off_s}", p, p + 1));
                    self.emit_restore_exec();
                }
                self.mark_pending_vstore(ptr);
            }

            IrOp::VLoad { ptr, elem } => {
                let dst = res.unwrap();
                self.wait_vstores_for_ptr(ptr);
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let d = self.dst_v32(dst);
                let voff = self.lane_byte_offset_v(elem);
                let load_op = global_load_op(self.is_gcn5(), elem, sp)?;
                if off > 0 {
                    self.line(format!("{load_op} v{d}, v{voff}, s[{}:{}] offset:{off}", p, p + 1));
                } else {
                    self.line(format!("{load_op} v{d}, v{voff}, s[{}:{}]", p, p + 1));
                }
                self.mark_pending_vload(d);
                if elem.is_half() {
                    self.pending_half_widens[d as usize] = Some(elem);
                }
            }

            IrOp::VLoadMasked {
                ptr,
                mask,
                fb,
                elem,
            } => {
                let dst = res.unwrap();
                self.wait_vstores_for_ptr(ptr);
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let d = self.dst_v32(dst);
                if !all_true {
                    if elem.is_half() {
                        self.line(format!("v_mov_b32 v{d}, 0"));
                    } else {
                        let fb_tok = self.scalar_op_tok(fb, 2, true);
                        self.line(format!("v_mov_b32 v{d}, {fb_tok}"));
                    }
                }
                let voff = self.lane_byte_offset_v(elem);
                let load_op = global_load_op(self.is_gcn5(), elem, sp)?;
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                if off > 0 {
                    self.line(format!("{load_op} v{d}, v{voff}, s[{}:{}] offset:{off}", p, p + 1));
                } else {
                    self.line(format!("{load_op} v{d}, v{voff}, s[{}:{}]", p, p + 1));
                }
                if !all_true {
                    self.emit_restore_exec();
                }
                self.mark_pending_vload(d);
                if elem.is_half() {
                    if all_true || self.is_zero_const(fb) {
                        self.pending_half_widens[d as usize] = Some(elem);
                    } else {
                        self.emit_widen_half_vec(d, elem, Some((&sm_tok, fb)));
                    }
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
                self.wait_vstores_for_ptr(ptr);
                let (p, imm_off) = self.get_mem_ptr(ptr, 4);
                let mut vo = self.get_v32(v_off, 3);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let d = self.dst_v32(dst);
                if !all_true {
                    if vo == d {
                        self.line(format!("v_mov_b32 v3, v{vo}"));
                        vo = 3;
                    }
                    if elem.is_half() {
                        self.line(format!("v_mov_b32 v{d}, 0"));
                    } else {
                        let fb_tok = self.scalar_op_tok(fb, 2, true);
                        self.line(format!("v_mov_b32 v{d}, {fb_tok}"));
                    }
                }
                let load_op = global_load_op(self.is_gcn5(), elem, sp)?;
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                if imm_off > 0 {
                    self.line(format!(
                        "{load_op} v{d}, v{vo}, s[{}:{}] offset:{imm_off}",
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!("{load_op} v{d}, v{vo}, s[{}:{}]", p, p + 1));
                }
                if !all_true {
                    self.emit_restore_exec();
                }
                self.mark_pending_vload(d);
                if elem.is_half() {
                    if all_true || self.is_zero_const(fb) {
                        self.pending_half_widens[d as usize] = Some(elem);
                    } else {
                        self.emit_widen_half_vec(d, elem, Some((&sm_tok, fb)));
                    }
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
                self.wait_vstores_for_ptr(ptr);
                let (p, imm_off) = self.get_mem_ptr(ptr, 4);
                let vlo = self.get_v32(off_lo, 3);
                let vhi = self.get_v32(off_hi, 6);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                // Compute 64-bit lane addresses into v[4:5] BEFORE touching dst v{d}
                if self.is_gcn5() {
                    // GFX9 has a single VALU scalar constant bus: `v_addc_co_u32` reads `vcc`
                    // as carry-in, so `s{p+1}` cannot also be read directly as src0.
                    self.line(format!("v_mov_b32 v5, s{}", p + 1));
                    self.line(format!("v_add_co_u32 v4, vcc, s{p}, v{vlo}"));
                    self.line(format!("v_addc_co_u32 v5, vcc, v5, v{vhi}, vcc"));
                } else {
                    self.line(format!("v_add_co_u32 v4, vcc_lo, s{p}, v{vlo}"));
                    self.line(format!(
                        "v_add_co_ci_u32 v5, vcc_lo, s{}, v{vhi}, vcc_lo",
                        p + 1
                    ));
                }
                let d = self.dst_v32(dst);
                if !all_true {
                    if elem.is_half() {
                        self.line(format!("v_mov_b32 v{d}, 0"));
                    } else {
                        let fb_tok = self.scalar_op_tok(fb, 2, true);
                        self.line(format!("v_mov_b32 v{d}, {fb_tok}"));
                    }
                }
                let load_op = global_load_op(self.is_gcn5(), elem, sp)?;
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                if imm_off > 0 {
                    self.line(format!("{load_op} v{d}, v[4:5], off offset:{imm_off}"));
                } else {
                    self.line(format!("{load_op} v{d}, v[4:5], off"));
                }
                if !all_true {
                    self.emit_restore_exec();
                }
                self.mark_pending_vload(d);
                if elem.is_half() {
                    if all_true || self.is_zero_const(fb) {
                        self.pending_half_widens[d as usize] = Some(elem);
                    } else {
                        self.emit_widen_half_vec(d, elem, Some((&sm_tok, fb)));
                    }
                }
            }

            IrOp::VStore { ptr, val, elem } => {
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let vv = self.get_v32(val, 4);
                let sv = self.emit_narrow_half_vec(vv, elem, 4);
                let voff = self.lane_byte_offset_v(elem);
                let store_op = global_store_op(self.is_gcn5(), elem, sp)?;
                if off > 0 {
                    self.line(format!(
                        "{store_op} v{voff}, v{sv}, s[{}:{}] offset:{off}",
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!("{store_op} v{voff}, v{sv}, s[{}:{}]", p, p + 1));
                }
                self.mark_pending_vstore(ptr);
            }

            IrOp::VStoreMasked {
                ptr,
                val,
                mask,
                elem,
            } => {
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let vv = self.get_v32(val, 4);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let sv = self.emit_narrow_half_vec(vv, elem, 4);
                let voff = self.lane_byte_offset_v(elem);
                let store_op = global_store_op(self.is_gcn5(), elem, sp)?;
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                if off > 0 {
                    self.line(format!(
                        "{store_op} v{voff}, v{sv}, s[{}:{}] offset:{off}",
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!("{store_op} v{voff}, v{sv}, s[{}:{}]", p, p + 1));
                }
                if !all_true {
                    self.emit_restore_exec();
                }
                self.mark_pending_vstore(ptr);
            }

            IrOp::VScatterMasked {
                ptr,
                off: v_off,
                val,
                mask,
                elem,
            } => {
                let (p, imm_off) = self.get_mem_ptr(ptr, 4);
                let vo = self.get_v32(v_off, 3);
                let vv = self.get_v32(val, 4);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let sv = self.emit_narrow_half_vec(vv, elem, 4);
                let store_op = global_store_op(self.is_gcn5(), elem, sp)?;
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                if imm_off > 0 {
                    self.line(format!(
                        "{store_op} v{vo}, v{sv}, s[{}:{}] offset:{imm_off}",
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!("{store_op} v{vo}, v{sv}, s[{}:{}]", p, p + 1));
                }
                if !all_true {
                    self.emit_restore_exec();
                }
                self.mark_pending_vstore(ptr);
            }

            IrOp::VScatterMaskedWide {
                ptr,
                off_lo,
                off_hi,
                val,
                mask,
                elem,
            } => {
                let (p, imm_off) = self.get_mem_ptr(ptr, 4);
                let vlo = self.get_v32(off_lo, 3);
                let vhi = self.get_v32(off_hi, 6);
                let vv = self.get_v32(val, 7);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let sv = self.emit_narrow_half_vec(vv, elem, 7);
                if self.is_gcn5() {
                    // GFX9 has a single VALU scalar constant bus: `v_addc_co_u32` reads `vcc`
                    // as carry-in, so `s{p+1}` cannot also be read directly as src0.
                    self.line(format!("v_mov_b32 v5, s{}", p + 1));
                    self.line(format!("v_add_co_u32 v4, vcc, s{p}, v{vlo}"));
                    self.line(format!("v_addc_co_u32 v5, vcc, v5, v{vhi}, vcc"));
                } else {
                    self.line(format!("v_add_co_u32 v4, vcc_lo, s{p}, v{vlo}"));
                    self.line(format!(
                        "v_add_co_ci_u32 v5, vcc_lo, s{}, v{vhi}, vcc_lo",
                        p + 1
                    ));
                }
                let store_op = global_store_op(self.is_gcn5(), elem, sp)?;
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                if imm_off > 0 {
                    self.line(format!("{store_op} v[4:5], v{sv}, off offset:{imm_off}"));
                } else {
                    self.line(format!("{store_op} v[4:5], v{sv}, off"));
                }
                if !all_true {
                    self.emit_restore_exec();
                }
                self.mark_pending_vstore(ptr);
            }

            IrOp::VLoad4 { ptr, .. } => {
                let dst = res.unwrap();
                self.wait_vstores_for_ptr(ptr);
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let base_v = self.dst_quad(dst);
                let load_op = self.global_load_b128_op();
                if off > 0 {
                    self.line(format!(
                        "{load_op} v[{}:{}], v2, s[{}:{}] offset:{off}",
                        base_v,
                        base_v + 3,
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!(
                        "{load_op} v[{}:{}], v2, s[{}:{}]",
                        base_v,
                        base_v + 3,
                        p,
                        p + 1
                    ));
                }
                for k in 0..4u8 {
                    self.mark_pending_vload(base_v + k);
                }
            }

            IrOp::VLoad4Masked { ptr, mask, fb, .. } => {
                let dst = res.unwrap();
                self.wait_vstores_for_ptr(ptr);
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let base_v = self.dst_quad(dst);
                if !all_true {
                    let fb_tok = self.scalar_op_tok(fb, 2, true);
                    for k in 0..4u8 {
                        self.line(format!("v_mov_b32 v{}, {fb_tok}", base_v + k));
                    }
                }
                let load_op = self.global_load_b128_op();
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                if off > 0 {
                    self.line(format!(
                        "{load_op} v[{}:{}], v2, s[{}:{}] offset:{off}",
                        base_v,
                        base_v + 3,
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!(
                        "{load_op} v[{}:{}], v2, s[{}:{}]",
                        base_v,
                        base_v + 3,
                        p,
                        p + 1
                    ));
                }
                if !all_true {
                    self.emit_restore_exec();
                }
                for k in 0..4u8 {
                    self.mark_pending_vload(base_v + k);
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
                self.wait_vstores_for_ptr(ptr);
                let (p, imm_off) = self.get_mem_ptr(ptr, 4);
                let mut vo = self.get_v32(v_off, 3);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let base_v = self.dst_quad(dst);
                if vo >= base_v && vo <= base_v + 3 {
                    self.line(format!("v_mov_b32 v3, v{vo}"));
                    vo = 3;
                }
                if !all_true {
                    let fb_tok = self.scalar_op_tok(fb, 2, true);
                    for k in 0..4u8 {
                        self.line(format!("v_mov_b32 v{}, {fb_tok}", base_v + k));
                    }
                }
                let load_op = self.global_load_b128_op();
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                if imm_off > 0 {
                    self.line(format!(
                        "{load_op} v[{}:{}], v{vo}, s[{}:{}] offset:{imm_off}",
                        base_v,
                        base_v + 3,
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!(
                        "{load_op} v[{}:{}], v{vo}, s[{}:{}]",
                        base_v,
                        base_v + 3,
                        p,
                        p + 1
                    ));
                }
                if !all_true {
                    self.emit_restore_exec();
                }
                for k in 0..4u8 {
                    self.mark_pending_vload(base_v + k);
                }
            }

            IrOp::VStore4 { ptr, vals, .. } => {
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let base_v = self.pack_quad_vals(vals);
                let off_s = if off > 0 {
                    format!(" offset:{off}")
                } else {
                    String::new()
                };
                let store_op = self.global_store_b128_op();
                self.line(format!(
                    "{store_op} v2, v[{}:{}], s[{}:{}]{off_s}",
                    base_v,
                    base_v + 3,
                    p,
                    p + 1
                ));
                self.mark_pending_vstore(ptr);
            }

            IrOp::VStore4Masked {
                ptr, vals, mask, ..
            } => {
                let (p, off) = self.get_mem_ptr(ptr, 4);
                let base_v = self.pack_quad_vals(vals);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let off_s = if off > 0 {
                    format!(" offset:{off}")
                } else {
                    String::new()
                };
                let store_op = self.global_store_b128_op();
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                self.line(format!(
                    "{store_op} v2, v[{}:{}], s[{}:{}]{off_s}",
                    base_v,
                    base_v + 3,
                    p,
                    p + 1
                ));
                if !all_true {
                    self.emit_restore_exec();
                }
                self.mark_pending_vstore(ptr);
            }

            IrOp::VScatter4Masked {
                ptr,
                off: v_off,
                vals,
                mask,
                ..
            } => {
                let (p, imm_off) = self.get_mem_ptr(ptr, 4);
                let vo = self.get_v32(v_off, 3);
                let base_v = self.pack_quad_vals(vals);
                let all_true = self.is_all_true_mask(mask);
                let sm_tok = if all_true {
                    String::new()
                } else {
                    self.get_mask_tok(mask, 6)
                };
                let off_s = if imm_off > 0 {
                    format!(" offset:{imm_off}")
                } else {
                    String::new()
                };
                let store_op = self.global_store_b128_op();
                if !all_true {
                    self.emit_save_exec_and_mask(&sm_tok);
                }
                self.line(format!(
                    "{store_op} v{vo}, v[{}:{}], s[{}:{}]{off_s}",
                    base_v,
                    base_v + 3,
                    p,
                    p + 1
                ));
                if !all_true {
                    self.emit_restore_exec();
                }
                self.mark_pending_vstore(ptr);
            }

            IrOp::Extract { src, idx } => {
                let dst = res.unwrap();
                match self.m.val_ty(src) {
                    IrType::Quad(_) => {
                        let PhysLoc::Reg(RegClass::Vec, base) = self.ra.locs[src.0 as usize] else {
                            unreachable!()
                        };
                        let sv = base as u8 + idx;
                        self.wait_if_pending_v(sv);
                        let d = self.dst_v32(dst);
                        if d != sv {
                            self.line(format!("v_mov_b32 v{d}, v{sv}"));
                        }
                    }
                    IrType::Tuple => {
                        if let Some(&(is_vec, is_64, src_r)) = self.asm_inout_locs.get(&(src, idx))
                        {
                            if is_vec {
                                let d = self.dst_v32(dst);
                                if d != src_r {
                                    self.line(format!("v_mov_b32 v{d}, v{src_r}"));
                                }
                            } else if is_64 {
                                let d = self.dst_s64(dst);
                                if d != src_r {
                                    self.line(format!(
                                        "s_mov_b64 s[{}:{}], s[{}:{}]",
                                        d,
                                        d + 1,
                                        src_r,
                                        src_r + 1
                                    ));
                                }
                            } else {
                                let d = self.dst_s32(dst);
                                if d != src_r {
                                    self.line(format!("s_mov_b32 s{d}, s{src_r}"));
                                }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }

            // ---- Shared memory (LDS) ----
            IrOp::SLoad { buf, idx } => {
                let dst = res.unwrap();
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let itok = self.scalar_op_tok(idx, 2, true);
                let ds_rd = self.ds_read_op(4);
                self.line(format!("v_mov_b32 v3, {itok}"));
                self.line("v_lshlrev_b32 v3, 2, v3");
                if base_off > 0 {
                    self.line(format!("{ds_rd} v4, v3 offset:{base_off}"));
                } else {
                    self.line(format!("{ds_rd} v4, v3"));
                }
                self.emit_wait_ds();
                let d = self.dst_s32(dst);
                self.line(format!("v_readfirstlane_b32 s{d}, v4"));
            }

            IrOp::SStore { buf, idx, val } => {
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let itok = self.scalar_op_tok(idx, 2, true);
                let vtok = self.scalar_op_tok(val, 3, true);
                let ds_wr = self.ds_write_op(4);
                self.wait_all_pending_ds();
                self.line(format!("v_mov_b32 v3, {itok}"));
                self.line("v_lshlrev_b32 v3, 2, v3");
                self.line(format!("v_mov_b32 v4, {vtok}"));
                self.emit_save_exec_lane0();
                if base_off > 0 {
                    self.line(format!("{ds_wr} v3, v4 offset:{base_off}"));
                } else {
                    self.line(format!("{ds_wr} v3, v4"));
                }
                self.emit_restore_exec();
            }

            IrOp::SVLoad { buf, idx } => {
                let dst = res.unwrap();
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let itok = self.scalar_op_tok(idx, 2, true);
                let d = self.dst_v32(dst);
                let vadd = self.v_add_u32_op();
                let ds_rd = self.ds_read_op(4);
                self.line(format!("{vadd} v3, {itok}, v0"));
                self.line("v_lshlrev_b32 v3, 2, v3");
                if base_off > 0 {
                    self.line(format!("{ds_rd} v{d}, v3 offset:{base_off}"));
                } else {
                    self.line(format!("{ds_rd} v{d}, v3"));
                }
                self.mark_pending_ds(d);
            }

            IrOp::SVStore { buf, idx, val } => {
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let itok = self.scalar_op_tok(idx, 2, true);
                let vv = self.get_v32(val, 4);
                let vadd = self.v_add_u32_op();
                let ds_wr = self.ds_write_op(4);
                self.wait_all_pending_ds();
                self.line(format!("{vadd} v3, {itok}, v0"));
                self.line("v_lshlrev_b32 v3, 2, v3");
                if base_off > 0 {
                    self.line(format!("{ds_wr} v3, v{vv} offset:{base_off}"));
                } else {
                    self.line(format!("{ds_wr} v3, v{vv}"));
                }
            }

            IrOp::SVLoadAt { buf, idx } => {
                let dst = res.unwrap();
                let (idx_base, extra_off) = self.get_lds_idx(idx);
                let total_off = self.m.shared_bufs[buf as usize].byte_offset + extra_off;
                let vi = self.get_v32(idx_base, 3);
                let d = self.dst_v32(dst);
                let ds_rd = self.ds_read_op(4);
                self.emit_lds_vaddr_v3(vi);
                if total_off > 0 {
                    self.line(format!("{ds_rd} v{d}, v3 offset:{total_off}"));
                } else {
                    self.line(format!("{ds_rd} v{d}, v3"));
                }
                self.mark_pending_ds(d);
            }

            IrOp::SVStoreAt { buf, idx, val } => {
                let (idx_base, extra_off) = self.get_lds_idx(idx);
                let total_off = self.m.shared_bufs[buf as usize].byte_offset + extra_off;
                let vi = self.get_v32(idx_base, 3);
                let vv = self.get_v32(val, 4);
                let ds_wr = self.ds_write_op(4);
                self.wait_all_pending_ds();
                self.emit_lds_vaddr_v3(vi);
                if total_off > 0 {
                    self.line(format!("{ds_wr} v3, v{vv} offset:{total_off}"));
                } else {
                    self.line(format!("{ds_wr} v3, v{vv}"));
                }
            }

            IrOp::SVLoad4At { buf, idx } => {
                let dst = res.unwrap();
                let (idx_base, extra_off) = self.get_lds_idx(idx);
                let total_off = self.m.shared_bufs[buf as usize].byte_offset + extra_off;
                let vi = self.get_v32(idx_base, 3);
                let base_v = self.dst_quad(dst);
                let ds_rd = self.ds_read_op(16);
                self.emit_lds_vaddr_v3(vi);
                if total_off > 0 {
                    self.line(format!(
                        "{ds_rd} v[{}:{}], v3 offset:{total_off}",
                        base_v,
                        base_v + 3
                    ));
                } else {
                    self.line(format!("{ds_rd} v[{}:{}], v3", base_v, base_v + 3));
                }
                for k in 0..4u8 {
                    self.mark_pending_ds(base_v + k);
                }
            }

            IrOp::SVStore4At { buf, idx, vals } => {
                let (idx_base, extra_off) = self.get_lds_idx(idx);
                let total_off = self.m.shared_bufs[buf as usize].byte_offset + extra_off;
                let base_v = self.pack_quad_vals(vals);
                let vi = self.get_v32(idx_base, 3);
                let ds_wr = self.ds_write_op(16);
                self.wait_all_pending_ds();
                self.emit_lds_vaddr_v3(vi);
                if total_off > 0 {
                    self.line(format!(
                        "{ds_wr} v3, v[{}:{}] offset:{total_off}",
                        base_v,
                        base_v + 3
                    ));
                } else {
                    self.line(format!(
                        "{ds_wr} v3, v[{}:{}]",
                        base_v,
                        base_v + 3
                    ));
                }
            }

            IrOp::SVAtomicAdd {
                buf,
                idx,
                val,
                mask,
            } => {
                let dst = res.unwrap();
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let vi = self.get_v32(idx, 3);
                let mut vv = self.get_v32(val, 4);
                let sm_tok = self.get_mask_tok(mask, 6);
                self.wait_all_pending_ds();
                let d = self.dst_v32(dst);
                self.line(format!("v_lshlrev_b32 v3, 2, v{vi}"));
                if vv == d {
                    self.line(format!("v_mov_b32 v4, v{vv}"));
                    vv = 4;
                }
                self.line(format!("v_mov_b32 v{d}, 0"));
                self.emit_save_exec_and_mask(&sm_tok);
                if base_off > 0 {
                    self.line(format!("ds_add_rtn_u32 v{d}, v3, v{vv} offset:{base_off}"));
                } else {
                    self.line(format!("ds_add_rtn_u32 v{d}, v3, v{vv}"));
                }
                self.emit_restore_exec();
                self.emit_wait_ds();
            }

            IrOp::Barrier => {
                self.emit_barrier();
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

    fn pack_quad_vals(&mut self, vals: [ValueId; 4]) -> u8 {
        let mut vs = [0u8; 4];
        let mut all_fixed = true;
        for k in 0..4 {
            if let Some(v) = self.fixed_v32(vals[k]) {
                self.wait_if_pending_v(v);
                vs[k] = v;
            } else {
                all_fixed = false;
            }
        }
        if all_fixed && vs[1] == vs[0] + 1 && vs[2] == vs[0] + 2 && vs[3] == vs[0] + 3 {
            return vs[0];
        }
        for k in 0..4u8 {
            let v = self.get_v32(vals[k as usize], 4 + k);
            if v != 4 + k {
                self.line(format!("v_mov_b32 v{}, v{v}", 4 + k));
            }
        }
        4
    }

    fn emit_cast(
        &mut self,
        dst: ValueId,
        src: ValueId,
        to: IrType,
        sp: Span,
    ) -> Result<(), LangError> {
        let src_ty = self.m.val_ty(src);
        match (src_ty, to) {
            (IrType::Ptr(_), IrType::Ptr(_)) => {
                let d = self.dst_s64(dst);
                let s = self.get_s64(src, d);
                if s != d {
                    self.line(format!("s_mov_b64 s[{}:{}], s[{}:{}]", d, d + 1, s, s + 1));
                }
                Ok(())
            }
            (IrType::Scalar(src_st), IrType::Scalar(dst_st)) => {
                if src_st == dst_st {
                    if dst_st.is_64bit() {
                        let d = self.dst_s64(dst);
                        let s = self.get_s64(src, d);
                        if s != d {
                            self.line(format!(
                                "s_mov_b64 s[{}:{}], s[{}:{}]",
                                d,
                                d + 1,
                                s,
                                s + 1
                            ));
                        }
                    } else {
                        let d = self.dst_s32(dst);
                        let tok = self.scalar_op_tok(src, d, true);
                        if tok != format!("s{d}") {
                            self.line(format!("s_mov_b32 s{d}, {tok}"));
                        }
                    }
                    return Ok(());
                }
                match (src_st, dst_st) {
                    (ScalarType::U32 | ScalarType::U16 | ScalarType::U8 | ScalarType::Bool, ScalarType::U64 | ScalarType::I64) => {
                        let s = self.get_s32(src, 2);
                        let d = self.dst_s64(dst);
                        if s == d + 1 {
                            self.line(format!("s_mov_b32 s{d}, s{s}"));
                            self.line(format!("s_mov_b32 s{}, 0", d + 1));
                        } else {
                            self.line(format!("s_mov_b32 s{}, 0", d + 1));
                            if s != d {
                                self.line(format!("s_mov_b32 s{d}, s{s}"));
                            }
                        }
                    }
                    (ScalarType::I32 | ScalarType::I16 | ScalarType::I8, ScalarType::U64 | ScalarType::I64) => {
                        let s = self.get_s32(src, 2);
                        let d = self.dst_s64(dst);
                        if s == d + 1 {
                            self.line(format!("s_mov_b32 s{d}, s{s}"));
                            self.line(format!("s_ashr_i32 s{}, s{d}, 31", d + 1));
                        } else {
                            self.line(format!("s_ashr_i32 s{}, s{s}, 31", d + 1));
                            if s != d {
                                self.line(format!("s_mov_b32 s{d}, s{s}"));
                            }
                        }
                    }
                    (ScalarType::U64 | ScalarType::I64, dst_s) if !dst_s.is_64bit() && dst_s.is_int() => {
                        let s = self.get_s64(src, 4);
                        let d = self.dst_s32(dst);
                        if d != s {
                            self.line(format!("s_mov_b32 s{d}, s{s}"));
                        }
                    }
                    (src_s, ScalarType::F32) if src_s.is_int() && !src_s.is_64bit() => {
                        let stok = self.scalar_op_tok(src, 2, true);
                        let op = if src_s.is_signed() {
                            "v_cvt_f32_i32"
                        } else {
                            "v_cvt_f32_u32"
                        };
                        self.line(format!("{op} v3, {stok}"));
                        let d = self.dst_s32(dst);
                        self.line(format!("v_readfirstlane_b32 s{d}, v3"));
                    }
                    (ScalarType::F32, dst_s) if dst_s.is_int() && !dst_s.is_64bit() => {
                        let stok = self.scalar_op_tok(src, 2, true);
                        let op = if dst_s.is_signed() {
                            "v_cvt_i32_f32"
                        } else {
                            "v_cvt_u32_f32"
                        };
                        self.line(format!("{op} v3, {stok}"));
                        let d = self.dst_s32(dst);
                        self.line(format!("v_readfirstlane_b32 s{d}, v3"));
                    }
                    (a, b) if (a.is_int() || a == ScalarType::Bool) && (b.is_int() || b == ScalarType::Bool) && !a.is_64bit() && !b.is_64bit() => {
                        let d = self.dst_s32(dst);
                        let tok = self.scalar_op_tok(src, d, true);
                        if tok != format!("s{d}") {
                            self.line(format!("s_mov_b32 s{d}, {tok}"));
                        }
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported scalar cast {src_st} -> {dst_st} on RDNA"),
                        ));
                    }
                }
                Ok(())
            }
            (IrType::Vec(src_st), IrType::Vec(dst_st)) => {
                let sv = self.get_v32(src, 3);
                let d = self.dst_v32(dst);
                if src_st == dst_st {
                    if d != sv {
                        self.line(format!("v_mov_b32 v{d}, v{sv}"));
                    }
                    return Ok(());
                }
                match (src_st, dst_st) {
                    (src_s, ScalarType::F32) if src_s.is_int() && !src_s.is_64bit() => {
                        let op = if src_s.is_signed() {
                            "v_cvt_f32_i32"
                        } else {
                            "v_cvt_f32_u32"
                        };
                        self.line(format!("{op} v{d}, v{sv}"));
                    }
                    (ScalarType::F32, dst_s) if dst_s.is_int() && !dst_s.is_64bit() => {
                        let op = if dst_s.is_signed() {
                            "v_cvt_i32_f32"
                        } else {
                            "v_cvt_u32_f32"
                        };
                        self.line(format!("{op} v{d}, v{sv}"));
                    }
                    (a, b) if a.is_int() && b.is_int() && !a.is_64bit() && !b.is_64bit() => {
                        if d != sv {
                            self.line(format!("v_mov_b32 v{d}, v{sv}"));
                        }
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported vector cast vec<{src_st}> -> vec<{dst_st}> on RDNA"),
                        ));
                    }
                }
                Ok(())
            }
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("cannot cast {src_ty} to {to} on RDNA"),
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
        let b = self.get_s64(base, 4);
        let add_op = self.s_add_op();
        let addc_op = self.s_addc_op();
        let shift = match elem_bytes {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => unreachable!(),
        };

        // Fast path: constant offset -> 2 instructions, zero temp SGPRs!
        if let Some(k) = self.const_int(idx) {
            let bytes = ((k as i128) * (elem_bytes as i128)) as u64;
            let lo = bytes as u32;
            let hi = (bytes >> 32) as u32;
            let d = self.dst_s64(dst);
            let lo_tok = if (-16..=64).contains(&(lo as i32)) {
                (lo as i32).to_string()
            } else {
                format!("0x{lo:x}")
            };
            let hi_tok = if (-16..=64).contains(&(hi as i32)) {
                (hi as i32).to_string()
            } else {
                format!("0x{hi:x}")
            };
            self.line(format!("{add_op} s{d}, s{b}, {lo_tok}"));
            self.line(format!("{addc_op} s{}, s{}, {hi_tok}", d + 1, b + 1));
            return Ok(());
        }

        let idx_ty = self.m.val_ty(idx);
        let IrType::Scalar(ost) = idx_ty else {
            unreachable!()
        };
        if ost.is_64bit() {
            let o = self.get_s64(idx, 6);
            let (olo, ohi) = if shift > 0 {
                self.line(format!("s_lshl_b64 s[6:7], s[{}:{}], {shift}", o, o + 1));
                (6, 7)
            } else {
                (o, o + 1)
            };
            let d = self.dst_s64(dst);
            self.line(format!("{add_op} s{d}, s{b}, s{olo}"));
            self.line(format!("{addc_op} s{}, s{}, s{ohi}", d + 1, b + 1));
        } else {
            let o = self.get_s32(idx, 2);
            if shift == 0 {
                if ost.is_signed() {
                    self.line(format!("s_ashr_i32 s3, s{o}, 31"));
                    let d = self.dst_s64(dst);
                    self.line(format!("{add_op} s{d}, s{b}, s{o}"));
                    self.line(format!("{addc_op} s{}, s{}, s3", d + 1, b + 1));
                } else {
                    let d = self.dst_s64(dst);
                    self.line(format!("{add_op} s{d}, s{b}, s{o}"));
                    self.line(format!("{addc_op} s{}, s{}, 0", d + 1, b + 1));
                }
            } else {
                // Widen 32-bit element index to 64-bit BEFORE shifting so >1G elements never wrap!
                self.line(format!("s_mov_b32 s6, s{o}"));
                if ost.is_signed() {
                    self.line(format!("s_ashr_i32 s7, s{o}, 31"));
                } else {
                    self.line("s_mov_b32 s7, 0");
                }
                self.line(format!("s_lshl_b64 s[6:7], s[6:7], {shift}"));
                let d = self.dst_s64(dst);
                self.line(format!("{add_op} s{d}, s{b}, s6"));
                self.line(format!("{addc_op} s{}, s{}, s7", d + 1, b + 1));
            }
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
        let rty = self.m.val_ty(rhs);

        // Mask logical ops
        if lty == IrType::Mask && rty == IrType::Mask {
            if self.is_gcn5() {
                let l = self.get_s64(lhs, 4);
                let r = self.get_s64(rhs, 6);
                let d = self.dst_s64(dst);
                let sop = match op {
                    BinOp::LogAnd | BinOp::BitAnd => "s_and_b64",
                    BinOp::LogOr | BinOp::BitOr => "s_or_b64",
                    BinOp::BitXor => "s_xor_b64",
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("invalid mask operator {op:?}"),
                        ))
                    }
                };
                self.line(format!(
                    "{sop} s[{}:{}], s[{}:{}], s[{}:{}]",
                    d,
                    d + 1,
                    l,
                    l + 1,
                    r,
                    r + 1
                ));
            } else {
                let l = self.get_s32(lhs, 2);
                let r = self.scalar_op_tok(rhs, 3, true);
                let d = self.dst_s32(dst);
                match op {
                    BinOp::LogAnd | BinOp::BitAnd => self.line(format!("s_and_b32 s{d}, s{l}, {r}")),
                    BinOp::LogOr | BinOp::BitOr => self.line(format!("s_or_b32 s{d}, s{l}, {r}")),
                    BinOp::BitXor => self.line(format!("s_xor_b32 s{d}, s{l}, {r}")),
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("invalid mask operator {op:?}"),
                        ))
                    }
                }
            }
            return Ok(());
        }

        // Vector ops (with direct SGPR / inline-const src0 folding for folded `Splat`!)
        if let IrType::Vec(elem) = lty {
            let rl = self.resolve_alias(lhs);
            let rr = self.resolve_alias(rhs);
            let l_sp = self.folds.folded_splat.get(&rl).copied();
            let r_sp = self.folds.folded_splat.get(&rr).copied();

            // Vector comparisons -> Mask (SGPR32 on RDNA, even SGPR64 on GCN5)
            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                let suf = match elem {
                    ScalarType::F32 => "f32",
                    ScalarType::I32 => "i32",
                    _ => "u32",
                };
                let cmp_cc = |c: BinOp| match (c, elem) {
                    (BinOp::Eq, _) => "eq",
                    (BinOp::Ne, ScalarType::F32) => "neq",
                    (BinOp::Ne, _) => "ne",
                    (BinOp::Lt, _) => "lt",
                    (BinOp::Le, _) => "le",
                    (BinOp::Gt, _) => "gt",
                    (BinOp::Ge, _) => "ge",
                    _ => unreachable!(),
                };
                let d_tok = if self.is_gcn5() {
                    let d = self.dst_s64(dst);
                    format!("s[{}:{}]", d, d + 1)
                } else {
                    let d = self.dst_s32(dst);
                    format!("s{d}")
                };
                if let Some(ls) = l_sp {
                    let s0 = self.scalar_op_tok(ls, 2, false);
                    let rv = self.get_v32(rr, 3);
                    self.line(format!("v_cmp_{}_{suf}_e64 {d_tok}, {s0}, v{rv}", cmp_cc(op)));
                } else if let Some(rs) = r_sp {
                    let s0 = self.scalar_op_tok(rs, 2, false);
                    let lv = self.get_v32(rl, 3);
                    let flipped = match op {
                        BinOp::Lt => BinOp::Gt,
                        BinOp::Le => BinOp::Ge,
                        BinOp::Gt => BinOp::Lt,
                        BinOp::Ge => BinOp::Le,
                        other => other,
                    };
                    self.line(format!(
                        "v_cmp_{}_{suf}_e64 {d_tok}, {s0}, v{lv}",
                        cmp_cc(flipped)
                    ));
                } else {
                    let lv = self.get_v32(rl, 3);
                    let rv = self.get_v32(rr, 4);
                    self.line(format!("v_cmp_{}_{suf}_e64 {d_tok}, v{lv}, v{rv}", cmp_cc(op)));
                }
                return Ok(());
            }

            // Direct SGPR / literal src0 fast path when either operand is a folded Splat
            if l_sp.is_some() ^ r_sp.is_some() {
                let (scalar_v, vec_v, lhs_is_s) = match (l_sp, r_sp) {
                    (Some(s), None) => (s, rr, true),
                    (None, Some(s)) => (s, rl, false),
                    _ => unreachable!(),
                };
                // VOP2 accepts 32-bit literal directly; VOP3 (`v_mul_lo_u32`) needs SGPR/inline const.
                let allow_lit32 = !(op == BinOp::Mul && elem != ScalarType::F32);
                let s0 = self.scalar_op_tok(scalar_v, 2, allow_lit32);
                let v = self.get_v32(vec_v, 3);
                let d = self.dst_v32(dst);
                match (op, elem) {
                    (BinOp::Add, ScalarType::F32) => {
                        self.line(format!("v_add_f32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::Mul, ScalarType::F32) => {
                        self.line(format!("v_mul_f32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::Sub, ScalarType::F32) => {
                        let sop = if lhs_is_s { "v_sub_f32" } else { "v_subrev_f32" };
                        self.line(format!("{sop} v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::Add, _) => {
                        let vadd = self.v_add_u32_op();
                        self.line(format!("{vadd} v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::Mul, _) => {
                        self.line(format!("v_mul_lo_u32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::Sub, _) => {
                        let sop = if lhs_is_s {
                            self.v_sub_u32_op()
                        } else {
                            self.v_subrev_u32_op()
                        };
                        self.line(format!("{sop} v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::BitAnd, _) => {
                        self.line(format!("v_and_b32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::BitOr, _) => {
                        self.line(format!("v_or_b32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::BitXor, _) => {
                        self.line(format!("v_xor_b32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::Shl, _) if !lhs_is_s => {
                        self.line(format!("v_lshlrev_b32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::Shr, ScalarType::I32) if !lhs_is_s => {
                        self.line(format!("v_ashrrev_i32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    (BinOp::Shr, _) if !lhs_is_s => {
                        self.line(format!("v_lshrrev_b32 v{d}, {s0}, v{v}"));
                        return Ok(());
                    }
                    _ => {}
                }
            }

            let lv = self.get_v32(rl, 3);
            let rv = self.get_v32(rr, 4);
            let d = self.dst_v32(dst);
            match (op, elem) {
                (BinOp::Add, ScalarType::F32) => self.line(format!("v_add_f32 v{d}, v{lv}, v{rv}")),
                (BinOp::Sub, ScalarType::F32) => self.line(format!("v_sub_f32 v{d}, v{lv}, v{rv}")),
                (BinOp::Mul, ScalarType::F32) => self.line(format!("v_mul_f32 v{d}, v{lv}, v{rv}")),
                (BinOp::Div, ScalarType::F32) => {
                    self.line(format!("v_rcp_f32 v3, v{rv}"));
                    self.line(format!("v_mul_f32 v{d}, v{lv}, v3"));
                }
                (BinOp::Add, _) => {
                    let vadd = self.v_add_u32_op();
                    self.line(format!("{vadd} v{d}, v{lv}, v{rv}"));
                }
                (BinOp::Sub, _) => {
                    let vsub = self.v_sub_u32_op();
                    self.line(format!("{vsub} v{d}, v{lv}, v{rv}"));
                }
                (BinOp::Mul, _) => self.line(format!("v_mul_lo_u32 v{d}, v{lv}, v{rv}")),
                (BinOp::BitAnd, _) => self.line(format!("v_and_b32 v{d}, v{lv}, v{rv}")),
                (BinOp::BitOr, _) => self.line(format!("v_or_b32 v{d}, v{lv}, v{rv}")),
                (BinOp::BitXor, _) => self.line(format!("v_xor_b32 v{d}, v{lv}, v{rv}")),
                (BinOp::Shl, _) => self.line(format!("v_lshlrev_b32 v{d}, v{rv}, v{lv}")),
                (BinOp::Shr, ScalarType::I32) => {
                    self.line(format!("v_ashrrev_i32 v{d}, v{rv}, v{lv}"))
                }
                (BinOp::Shr, _) => self.line(format!("v_lshrrev_b32 v{d}, v{rv}, v{lv}")),
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported vector binary op {op:?} on vec<{elem}>"),
                    ));
                }
            }
            return Ok(());
        }

        // Scalar ops
        let IrType::Scalar(st) = lty else {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!("unsupported binary type {lty}"),
            ));
        };

        // 64-bit scalar integer ops
        if st.is_64bit() {
            let l = self.get_s64(lhs, 4);
            let add_op = self.s_add_op();
            let addc_op = self.s_addc_op();
            let sub_op = self.s_sub_op();
            let subb_op = self.s_subb_op();
            match op {
                BinOp::Add => {
                    let r = self.get_s64(rhs, 6);
                    let d = self.dst_s64(dst);
                    self.line(format!("{add_op} s{d}, s{l}, s{r}"));
                    self.line(format!("{addc_op} s{}, s{}, s{}", d + 1, l + 1, r + 1));
                }
                BinOp::Sub => {
                    let r = self.get_s64(rhs, 6);
                    let d = self.dst_s64(dst);
                    self.line(format!("{sub_op} s{d}, s{l}, s{r}"));
                    self.line(format!("{subb_op} s{}, s{}, s{}", d + 1, l + 1, r + 1));
                }
                BinOp::Mul => {
                    let r = self.get_s64(rhs, 6);
                    let d = self.dst_s64(dst);
                    // Compute into s[2:3] scratch if d overlaps l or r
                    let (tlo, thi, need_copy) = if d == l || d == r {
                        // Use s2/s3? We also need a temp for cross terms -> compute into d if disjoint,
                        // else copy l to s[4:5] if needed and compute into s[2:3]?
                        // Even simpler: compute lo -> s2, hi -> s3, using s4 for cross? Wait: l might be s4!
                        // Copy l to s[4:5] (if l!=4) and r to s[6:7] (if r!=6), then write directly into d!
                        (d, d + 1, true)
                    } else {
                        (d, d + 1, false)
                    };
                    let (ll, rr) = if need_copy {
                        if l != 4 {
                            self.line(format!("s_mov_b64 s[4:5], s[{}:{}]", l, l + 1));
                        }
                        if r != 6 {
                            self.line(format!("s_mov_b64 s[6:7], s[{}:{}]", r, r + 1));
                        }
                        (4, 6)
                    } else {
                        (l, r)
                    };
                    self.line(format!("s_mul_i32 s{tlo}, s{ll}, s{rr}"));
                    self.line(format!("s_mul_hi_u32 s{thi}, s{ll}, s{rr}"));
                    self.line(format!("s_mul_i32 s2, s{ll}, s{}", rr + 1));
                    self.line(format!("{add_op} s{thi}, s{thi}, s2"));
                    self.line(format!("s_mul_i32 s2, s{}, s{rr}", ll + 1));
                    self.line(format!("{add_op} s{thi}, s{thi}, s2"));
                }
                BinOp::Shl => {
                    let sh = self.scalar_op_tok(rhs, 2, true);
                    let d = self.dst_s64(dst);
                    self.line(format!(
                        "s_lshl_b64 s[{}:{}], s[{}:{}], {sh}",
                        d,
                        d + 1,
                        l,
                        l + 1
                    ));
                }
                BinOp::Shr => {
                    let sh = self.scalar_op_tok(rhs, 2, true);
                    let sop = if st.is_signed() {
                        "s_ashr_i64"
                    } else {
                        "s_lshr_b64"
                    };
                    let d = self.dst_s64(dst);
                    self.line(format!(
                        "{sop} s[{}:{}], s[{}:{}], {sh}",
                        d,
                        d + 1,
                        l,
                        l + 1
                    ));
                }
                BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                    let r = self.get_s64(rhs, 6);
                    let d = self.dst_s64(dst);
                    let mop = match op {
                        BinOp::BitAnd => "s_and_b64",
                        BinOp::BitOr => "s_or_b64",
                        _ => "s_xor_b64",
                    };
                    self.line(format!(
                        "{mop} s[{}:{}], s[{}:{}], s[{}:{}]",
                        d,
                        d + 1,
                        l,
                        l + 1,
                        r,
                        r + 1
                    ));
                }
                BinOp::Eq | BinOp::Ne => {
                    let r = self.get_s64(rhs, 6);
                    let d = self.dst_s32(dst);
                    let cop = if op == BinOp::Eq {
                        "s_cmp_eq_u64"
                    } else {
                        "s_cmp_lg_u64"
                    };
                    self.line(format!("{cop} s[{}:{}], s[{}:{}]", l, l + 1, r, r + 1));
                    self.line(format!("s_cselect_b32 s{d}, 1, 0"));
                }
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported 64-bit scalar op {op:?} on RDNA"),
                    ));
                }
            }
            return Ok(());
        }

        // Scalar 32-bit F32 ops
        if st == ScalarType::F32 {
            let lt = self.scalar_op_tok(lhs, 2, true);
            let rt = self.scalar_op_tok(rhs, 3, true);
            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                let cc = match op {
                    BinOp::Eq => "eq",
                    BinOp::Ne => "neq",
                    BinOp::Lt => "lt",
                    BinOp::Le => "le",
                    BinOp::Gt => "gt",
                    BinOp::Ge => "ge",
                    _ => unreachable!(),
                };
                self.line(format!("v_mov_b32 v3, {lt}"));
                self.line(format!("v_mov_b32 v4, {rt}"));
                if self.is_gcn5() {
                    self.line(format!("v_cmp_{cc}_f32_e64 s[2:3], v3, v4"));
                } else {
                    self.line(format!("v_cmp_{cc}_f32_e64 s2, v3, v4"));
                }
                let d = self.dst_s32(dst);
                self.line(format!("s_and_b32 s{d}, s2, 1"));
                return Ok(());
            }
            self.line(format!("v_mov_b32 v3, {lt}"));
            self.line(format!("v_mov_b32 v4, {rt}"));
            match op {
                BinOp::Add => self.line("v_add_f32 v3, v3, v4"),
                BinOp::Sub => self.line("v_sub_f32 v3, v3, v4"),
                BinOp::Mul => self.line("v_mul_f32 v3, v3, v4"),
                BinOp::Div => {
                    self.line("v_rcp_f32 v4, v4");
                    self.line("v_mul_f32 v3, v3, v4");
                }
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported f32 scalar op {op:?}"),
                    ));
                }
            }
            let d = self.dst_s32(dst);
            self.line(format!("v_readfirstlane_b32 s{d}, v3"));
            return Ok(());
        }

        // Scalar 32-bit integer / bool ops
        let l = self.get_s32(lhs, 2);
        let rtok = self.scalar_op_tok(rhs, 3, true);
        let d = self.dst_s32(dst);
        if matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ) {
            let cc = match op {
                BinOp::Eq => "eq",
                BinOp::Ne => "lg",
                BinOp::Lt => "lt",
                BinOp::Le => "le",
                BinOp::Gt => "gt",
                BinOp::Ge => "ge",
                _ => unreachable!(),
            };
            let suf = if st.is_signed() { "i32" } else { "u32" };
            self.line(format!("s_cmp_{cc}_{suf} s{l}, {rtok}"));
            self.line(format!("s_cselect_b32 s{d}, 1, 0"));
            return Ok(());
        }
        let add_op = self.s_add_op();
        let sub_op = self.s_sub_op();
        match op {
            BinOp::Add => self.line(format!("{add_op} s{d}, s{l}, {rtok}")),
            BinOp::Sub => self.line(format!("{sub_op} s{d}, s{l}, {rtok}")),
            BinOp::Mul => self.line(format!("s_mul_i32 s{d}, s{l}, {rtok}")),
            BinOp::BitAnd | BinOp::LogAnd => self.line(format!("s_and_b32 s{d}, s{l}, {rtok}")),
            BinOp::BitOr | BinOp::LogOr => self.line(format!("s_or_b32 s{d}, s{l}, {rtok}")),
            BinOp::BitXor => self.line(format!("s_xor_b32 s{d}, s{l}, {rtok}")),
            BinOp::Shl => self.line(format!("s_lshl_b32 s{d}, s{l}, {rtok}")),
            BinOp::Shr => {
                let sh = if st.is_signed() {
                    "s_ashr_i32"
                } else {
                    "s_lshr_b32"
                };
                self.line(format!("{sh} s{d}, s{l}, {rtok}"));
            }
            _ => {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unsupported scalar int op {op:?} on RDNA"),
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
        self.wait_all_pending_loads();
        self.wait_pending_vstores();
        self.has_issued_store = true;

        // Collect all SGPRs/VGPRs currently reserved or allocated anywhere in the kernel
        // so scratch regs picked for `@asm` NEVER collide with live values!
        let mut busy_s = [false; 104];
        busy_s[0] = true;
        busy_s[1] = true;
        if let Some(r) = self.s_wave_id {
            busy_s[r as usize] = true;
        }
        if let Some(r) = self.s_gidx {
            busy_s[r as usize] = true;
        }
        if let Some(r) = self.s_gidy {
            busy_s[r as usize] = true;
        }
        if let Some(r) = self.s_gidz {
            busy_s[r as usize] = true;
        }
        for pl in &self.param_locs {
            match *pl {
                ParamLoc::Sgpr32(r) => busy_s[r as usize] = true,
                ParamLoc::Sgpr64(r) => {
                    busy_s[r as usize] = true;
                    busy_s[(r + 1) as usize] = true;
                }
                _ => {}
            }
        }
        for &r in &self.ra.used_scalar_regs {
            if (r as usize) < busy_s.len() {
                busy_s[r as usize] = true;
            }
        }

        let mut busy_v = [false; 255];
        busy_v[0] = true;
        busy_v[1] = true;
        busy_v[2] = true;
        for &r in &self.ra.used_vec_regs {
            if (r as usize) < busy_v.len() {
                busy_v[r as usize] = true;
            }
        }

        let max_s: u8 = if self.is_gcn5() { 101 } else { 103 };
        let pick_free_s32 = |busy: &mut [bool; 104]| -> Result<u8, LangError> {
            for r in (2u8..=7).chain(8u8..=max_s) {
                if !busy[r as usize] {
                    busy[r as usize] = true;
                    return Ok(r);
                }
            }
            Err(LangError::new(
                sp.line,
                sp.col,
                "out of SGPRs in RDNA @asm block",
            ))
        };
        let pick_free_s64 = |busy: &mut [bool; 104]| -> Result<u8, LangError> {
            for r in (2u8..=6).step_by(2).chain((8u8..=max_s - 1).step_by(2)) {
                if !busy[r as usize] && !busy[(r + 1) as usize] {
                    busy[r as usize] = true;
                    busy[(r + 1) as usize] = true;
                    return Ok(r);
                }
            }
            Err(LangError::new(
                sp.line,
                sp.col,
                "out of 64-bit SGPR pairs in RDNA @asm block",
            ))
        };
        let pick_free_v32 = |busy: &mut [bool; 255]| -> Result<u8, LangError> {
            for r in (3u8..=7).chain(8u8..=254) {
                if !busy[r as usize] {
                    busy[r as usize] = true;
                    return Ok(r);
                }
            }
            Err(LangError::new(
                sp.line,
                sp.col,
                "out of VGPRs in RDNA @asm block",
            ))
        };

        let mut subs: HashMap<String, String> = HashMap::new();

        for (nm, &val) in input_names.iter().zip(inputs.iter()) {
            let ty = self.m.val_ty(val);
            if ty.is_vec() {
                let v = if let Some(r) = self.fixed_v32(val) {
                    r
                } else {
                    let fv = pick_free_v32(&mut busy_v)?;
                    self.get_v32(val, fv)
                };
                subs.insert(nm.clone(), format!("v{v}"));
            } else if is_64bit_scalar_ty(ty, self.is_gcn5()) {
                let s = if let Some(r) = self.fixed_s64(val) {
                    r
                } else {
                    let fs = pick_free_s64(&mut busy_s)?;
                    self.get_s64(val, fs)
                };
                subs.insert(nm.clone(), format!("s[{}:{}]", s, s + 1));
            } else {
                let s = if let Some(r) = self.fixed_s32(val) {
                    r
                } else {
                    let fs = pick_free_s32(&mut busy_s)?;
                    self.get_s32(val, fs)
                };
                subs.insert(nm.clone(), format!("s{s}"));
            }
        }

        // For each inout, copy into a dedicated non-colliding register (so live inputs/aliases
        // are never clobbered!) and record its location for the immediately-following Extract ops.
        for (idx, (nm, &val)) in inout_names.iter().zip(inouts.iter()).enumerate() {
            let ty = self.m.val_ty(val);
            if ty.is_vec() {
                let fv = pick_free_v32(&mut busy_v)?;
                let sv = self.get_v32(val, fv);
                if sv != fv {
                    self.line(format!("v_mov_b32 v{fv}, v{sv}"));
                }
                subs.insert(nm.clone(), format!("v{fv}"));
                if let Some(tup) = res {
                    self.asm_inout_locs.insert((tup, idx as u8), (true, false, fv));
                }
            } else if is_64bit_scalar_ty(ty, self.is_gcn5()) {
                let fs = pick_free_s64(&mut busy_s)?;
                let ss = self.get_s64(val, fs);
                if ss != fs {
                    self.line(format!(
                        "s_mov_b64 s[{}:{}], s[{}:{}]",
                        fs,
                        fs + 1,
                        ss,
                        ss + 1
                    ));
                }
                subs.insert(nm.clone(), format!("s[{}:{}]", fs, fs + 1));
                if let Some(tup) = res {
                    self.asm_inout_locs.insert((tup, idx as u8), (false, true, fs));
                }
            } else {
                let fs = pick_free_s32(&mut busy_s)?;
                let tok = self.scalar_op_tok(val, fs, true);
                if tok != format!("s{fs}") {
                    self.line(format!("s_mov_b32 s{fs}, {tok}"));
                }
                subs.insert(nm.clone(), format!("s{fs}"));
                if let Some(tup) = res {
                    self.asm_inout_locs.insert((tup, idx as u8), (false, false, fs));
                }
            }
        }

        for i in 0..scratch_s {
            let r = pick_free_s32(&mut busy_s)?;
            subs.insert(format!("s{i}"), format!("s{r}"));
        }
        for i in 0..scratch_v {
            let r = pick_free_v32(&mut busy_v)?;
            subs.insert(format!("v{i}"), format!("v{r}"));
        }
        for (k, (_, cv)) in &self.prog.consts {
            let val_s = match cv {
                ConstVal::Int(i) => i.to_string(),
                ConstVal::Float(f) => format!("0x{:08x}", f.to_bits()),
                ConstVal::Bool(b) => if *b { "1" } else { "0" }.to_owned(),
                ConstVal::Str(s) => s.clone(),
            };
            subs.entry(k.clone()).or_insert(val_s);
        }

        self.raw("    ; --- begin @asm ---");
        for raw_line in raw_asm.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let expanded = expand_asm_placeholders(trimmed, &subs, sp)?;
            if expanded.ends_with(':') {
                self.raw(expanded);
            } else {
                self.line(expanded);
            }
        }
        self.raw("    ; --- end @asm ---");
        Ok(())
    }
}

fn rdna_inline_f32_bits(bits: u32) -> Option<&'static str> {
    match bits {
        0x0000_0000 => Some("0"),
        0x3f00_0000 => Some("0.5"),
        0xbf00_0000 => Some("-0.5"),
        0x3f80_0000 => Some("1.0"),
        0xbf80_0000 => Some("-1.0"),
        0x4000_0000 => Some("2.0"),
        0xc000_0000 => Some("-2.0"),
        0x4080_0000 => Some("4.0"),
        0xc080_0000 => Some("-4.0"),
        _ => None,
    }
}

fn global_load_op(is_gcn5: bool, elem: ScalarType, sp: Span) -> Result<&'static str, LangError> {
    if is_gcn5 {
        match elem {
            ScalarType::U8 | ScalarType::Bool => Ok("global_load_ubyte"),
            ScalarType::I8 => Ok("global_load_sbyte"),
            ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => Ok("global_load_ushort"),
            ScalarType::I16 => Ok("global_load_sshort"),
            ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => Ok("global_load_dword"),
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("vload does not support 64-bit element type '{elem}' in v0.1"),
            )),
        }
    } else {
        match elem {
            ScalarType::U8 | ScalarType::Bool => Ok("global_load_u8"),
            ScalarType::I8 => Ok("global_load_i8"),
            ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => Ok("global_load_u16"),
            ScalarType::I16 => Ok("global_load_i16"),
            ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => Ok("global_load_b32"),
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("vload does not support 64-bit element type '{elem}' in v0.1"),
            )),
        }
    }
}

fn global_store_op(is_gcn5: bool, elem: ScalarType, sp: Span) -> Result<&'static str, LangError> {
    if is_gcn5 {
        match elem {
            ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => Ok("global_store_byte"),
            ScalarType::U16 | ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => {
                Ok("global_store_short")
            }
            ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => Ok("global_store_dword"),
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("vstore does not support 64-bit element type '{elem}' in v0.1"),
            )),
        }
    } else {
        match elem {
            ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => Ok("global_store_b8"),
            ScalarType::U16 | ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => {
                Ok("global_store_b16")
            }
            ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => Ok("global_store_b32"),
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("vstore does not support 64-bit element type '{elem}' in v0.1"),
            )),
        }
    }
}

pub(crate) fn expand_asm_placeholders(
    line: &str,
    subs: &HashMap<String, String>,
    sp: Span,
) -> Result<String, LangError> {
    let mut out = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'$' && bytes[i + 1] == b'(' {
            let start = i + 2;
            let Some(rel_end) = line[start..].find(')') else {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    "unclosed '$(' in @asm block",
                ));
            };
            let key = line[start..start + rel_end].trim();
            let Some(val) = subs.get(key) else {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unknown @asm placeholder '$({key})'"),
                ));
            };
            out.push_str(val);
            i = start + rel_end + 1;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    Ok(out)
}
