//! Shared target-independent SSA optimization passes on `IrModule`.
//!
//! Passes:
//! 1. Copy propagation, constant folding, algebraic & pointer-offset simplification
//! 2. Pointer alias & read-only root analysis (`PtrAliasInfo`)
//! 3. Induction-variable strength reduction (IVSR) for scalar & pointer loop striding
//! 4. Loop-invariant code motion (LICM) into loop preheaders
//! 5. Dominator-tree CSE / GVN
//! 6. Dead code & dead block-parameter elimination (DCE)

use crate::ast::{BinOp, ScalarType, Span, UnOp};
use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// Result of fixed-point pointer root & read-only analysis over an `IrModule`.
#[derive(Debug, Clone)]
pub struct PtrAliasInfo {
    /// Set of kernel parameter indices that each `ValueId` may alias (empty if unknown/non-ptr).
    pub roots: Vec<Vec<u32>>,
    /// True for each kernel parameter index if no store/scatter/asm writes to it.
    pub param_readonly: Vec<bool>,
}

impl PtrAliasInfo {
    pub fn analyze(m: &IrModule) -> Self {
        let n_vals = m.values.len();
        let n_params = m.params.len();
        let mut roots: Vec<Vec<u32>> = vec![Vec::new(); n_vals];
        let mut unknown = vec![false; n_vals];

        let rpo = m.rpo_blocks();
        let mut changed = true;
        while changed {
            changed = false;
            for &bb in &rpo {
                let b = &m.blocks[bb.0 as usize];
                for &iid in &b.insts {
                    let inst = &m.insts[iid.0 as usize];
                    let Some(res) = inst.result else { continue };
                    if !m.val_ty(res).is_ptr() {
                        continue;
                    }
                    let r = res.0 as usize;
                    match inst.op {
                        IrOp::Param(idx) => {
                            if !roots[r].contains(&idx) {
                                roots[r].push(idx);
                                changed = true;
                            }
                        }
                        IrOp::Copy(s)
                        | IrOp::Cast { src: s, .. }
                        | IrOp::PtrAdd { base: s, .. }
                        | IrOp::ByteOffset { base: s, .. } => {
                            let si = s.0 as usize;
                            if unknown[si] && !unknown[r] {
                                unknown[r] = true;
                                changed = true;
                            }
                            let src_roots = roots[si].clone();
                            for p in src_roots {
                                if !roots[r].contains(&p) {
                                    roots[r].push(p);
                                    changed = true;
                                }
                            }
                        }
                        IrOp::Undef => {}
                        _ => {
                            if !unknown[r] {
                                unknown[r] = true;
                                changed = true;
                            }
                        }
                    }
                }
                // Propagate across block edges to block params
                let mut prop = |target: BlockId, args: &[ValueId]| {
                    let params = &m.blocks[target.0 as usize].params;
                    for (&p, &a) in params.iter().zip(args.iter()) {
                        if !m.val_ty(p).is_ptr() {
                            continue;
                        }
                        let pi = p.0 as usize;
                        let ai = a.0 as usize;
                        if unknown[ai] && !unknown[pi] {
                            unknown[pi] = true;
                            changed = true;
                        }
                        let src_roots = roots[ai].clone();
                        for r_idx in src_roots {
                            if !roots[pi].contains(&r_idx) {
                                roots[pi].push(r_idx);
                                changed = true;
                            }
                        }
                    }
                };
                match &b.term {
                    Terminator::Jump { target, args } => prop(*target, args),
                    Terminator::Branch {
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                        ..
                    } => {
                        prop(*then_bb, then_args);
                        prop(*else_bb, else_args);
                    }
                    Terminator::Return => {}
                }
            }
        }

        let mut param_readonly = vec![true; n_params];
        let mut mark_written = |ptr: ValueId| {
            let pi = ptr.0 as usize;
            if unknown[pi] || roots[pi].is_empty() {
                for ro in &mut param_readonly {
                    *ro = false;
                }
            } else {
                for &idx in &roots[pi] {
                    if (idx as usize) < n_params {
                        param_readonly[idx as usize] = false;
                    }
                }
            }
        };

        for &bb in &rpo {
            for &iid in &m.blocks[bb.0 as usize].insts {
                let inst = &m.insts[iid.0 as usize];
                match &inst.op {
                    IrOp::Store { ptr, .. }
                    | IrOp::VStore { ptr, .. }
                    | IrOp::VStoreMasked { ptr, .. }
                    | IrOp::VScatterMasked { ptr, .. }
                    | IrOp::VScatterMaskedWide { ptr, .. }
                    | IrOp::VStore4 { ptr, .. }
                    | IrOp::VStore4Masked { ptr, .. }
                    | IrOp::VScatter4Masked { ptr, .. } => mark_written(*ptr),
                    IrOp::InlineAsm { inputs, inouts, .. } => {
                        for &v in inputs.iter().chain(inouts.iter()) {
                            if m.val_ty(v).is_ptr() {
                                mark_written(v);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        for (i, r) in roots.iter_mut().enumerate() {
            if unknown[i] {
                r.clear();
            } else {
                r.sort_unstable();
            }
        }
        Self {
            roots,
            param_readonly,
        }
    }

    pub fn is_readonly_ptr(&self, ptr: ValueId) -> bool {
        let r = &self.roots[ptr.0 as usize];
        !r.is_empty() && r.iter().all(|&p| self.param_readonly[p as usize])
    }
}

/// Dominator tree computed via Cooper-Harvey-Kennedy iterative algorithm.
pub struct Dominators {
    pub rpo: Vec<BlockId>,
    rpo_pos: Vec<u32>,
    idom: Vec<Option<BlockId>>,
    pub children: Vec<Vec<BlockId>>,
}

impl Dominators {
    pub fn compute(m: &IrModule) -> Self {
        let n = m.blocks.len();
        let rpo = m.rpo_blocks();
        let mut rpo_pos = vec![u32::MAX; n];
        for (i, &bb) in rpo.iter().enumerate() {
            rpo_pos[bb.0 as usize] = i as u32;
        }
        let preds = m.predecessors(&rpo);
        let mut idom: Vec<Option<BlockId>> = vec![None; n];
        idom[m.entry.0 as usize] = Some(m.entry);

        let intersect = |mut a: BlockId, mut b: BlockId, idom: &[Option<BlockId>]| -> BlockId {
            while a != b {
                while rpo_pos[a.0 as usize] > rpo_pos[b.0 as usize] {
                    a = idom[a.0 as usize].unwrap();
                }
                while rpo_pos[b.0 as usize] > rpo_pos[a.0 as usize] {
                    b = idom[b.0 as usize].unwrap();
                }
            }
            a
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &bb in rpo.iter().skip(1) {
                let mut new_idom: Option<BlockId> = None;
                for &p in &preds[bb.0 as usize] {
                    if idom[p.0 as usize].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(cur, p, &idom),
                        });
                    }
                }
                if new_idom != idom[bb.0 as usize] {
                    idom[bb.0 as usize] = new_idom;
                    changed = true;
                }
            }
        }

        let mut children = vec![Vec::new(); n];
        for &bb in rpo.iter().skip(1) {
            if let Some(p) = idom[bb.0 as usize] {
                if p != bb {
                    children[p.0 as usize].push(bb);
                }
            }
        }

        Self {
            rpo,
            rpo_pos,
            idom,
            children,
        }
    }

    pub fn dominates(&self, a: BlockId, mut b: BlockId) -> bool {
        if self.rpo_pos[a.0 as usize] == u32::MAX || self.rpo_pos[b.0 as usize] == u32::MAX {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            if self.rpo_pos[b.0 as usize] <= self.rpo_pos[a.0 as usize] {
                return false;
            }
            match self.idom[b.0 as usize] {
                Some(p) if p != b => b = p,
                _ => return false,
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct NaturalLoop {
    pub header: BlockId,
    pub preheader: Option<BlockId>,
    pub latches: Vec<BlockId>,
    pub body: HashSet<BlockId>,
}

pub fn find_natural_loops(m: &IrModule, dom: &Dominators) -> Vec<NaturalLoop> {
    let preds = m.predecessors(&dom.rpo);
    let mut header_latches: HashMap<BlockId, Vec<BlockId>> = HashMap::new();

    for &bb in &dom.rpo {
        for succ in m.blocks[bb.0 as usize].term.successors() {
            if dom.dominates(succ, bb) {
                header_latches.entry(succ).or_default().push(bb);
            }
        }
    }

    let mut loops = Vec::new();
    for (header, latches) in header_latches {
        let mut body = HashSet::new();
        body.insert(header);
        let mut worklist = Vec::new();
        for &l in &latches {
            if body.insert(l) {
                worklist.push(l);
            }
        }
        while let Some(cur) = worklist.pop() {
            for &p in &preds[cur.0 as usize] {
                if body.insert(p) {
                    worklist.push(p);
                }
            }
        }

        let outside_preds: Vec<BlockId> = preds[header.0 as usize]
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        let preheader = if outside_preds.len() == 1 {
            let ph = outside_preds[0];
            if matches!(
                m.blocks[ph.0 as usize].term,
                Terminator::Jump { target, .. } if target == header
            ) {
                Some(ph)
            } else {
                None
            }
        } else {
            None
        };

        loops.push(NaturalLoop {
            header,
            preheader,
            latches,
            body,
        });
    }

    // Innermost loops first (smaller body size first, deterministic tie-break by header id).
    loops.sort_by_key(|l| (l.body.len(), l.header.0));
    loops
}

/// Run the full shared SSA optimization pipeline to a fixpoint.
pub fn optimize(m: &mut IrModule) {
    for _ in 0..3 {
        let mut changed = false;
        changed |= copy_prop_and_simplify(m);
        changed |= cse(m);
        changed |= copy_prop_and_simplify(m);
        changed |= ivsr(m);
        changed |= copy_prop_and_simplify(m);
        changed |= licm(m);
        changed |= cse(m);
        changed |= copy_prop_and_simplify(m);
        changed |= dce(m);
        if !changed {
            break;
        }
    }
    let _ = dce(m);
}

// =========================================================================
// Pass 1: Copy propagation, constant folding, algebraic & pointer folding
// =========================================================================

fn as_const_int(m: &IrModule, v: ValueId) -> Option<i64> {
    match m.values[v.0 as usize].origin {
        ValueOrigin::Inst(iid) => match m.insts[iid.0 as usize].op {
            IrOp::ConstInt(c) => Some(c),
            _ => None,
        },
        _ => None,
    }
}

fn as_const_bool(m: &IrModule, v: ValueId) -> Option<bool> {
    match m.values[v.0 as usize].origin {
        ValueOrigin::Inst(iid) => match m.insts[iid.0 as usize].op {
            IrOp::ConstBool(b) => Some(b),
            _ => None,
        },
        _ => None,
    }
}

fn as_splat_const_int(m: &IrModule, v: ValueId) -> Option<i64> {
    match m.values[v.0 as usize].origin {
        ValueOrigin::Inst(iid) => match m.insts[iid.0 as usize].op {
            IrOp::Splat(s) => as_const_int(m, s),
            _ => None,
        },
        _ => None,
    }
}

fn mask_int(v: i64, st: ScalarType) -> i64 {
    match st {
        ScalarType::U8 => (v as u8) as i64,
        ScalarType::I8 => (v as i8) as i64,
        ScalarType::U16 => (v as u16) as i64,
        ScalarType::I16 => (v as i16) as i64,
        ScalarType::U32 => (v as u32) as i64,
        ScalarType::I32 => (v as i32) as i64,
        ScalarType::U64 | ScalarType::I64 => v,
        _ => v,
    }
}

fn copy_prop_and_simplify(m: &mut IrModule) -> bool {
    let mut changed = false;
    let rpo = m.rpo_blocks();
    let preds = m.predecessors(&rpo);

    // 1) Resolve `Copy(x)` and trivial block params (all non-self incoming args identical)
    let mut repl: Vec<Option<ValueId>> = vec![None; m.values.len()];

    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        if !b.params.is_empty() && !preds[bb.0 as usize].is_empty() {
            for (p_idx, &p_val) in b.params.iter().enumerate() {
                let mut uniq: Option<ValueId> = None;
                let mut trivial = true;
                for &pred in &preds[bb.0 as usize] {
                    let mut check_edge = |target: BlockId, args: &[ValueId]| {
                        if target != bb {
                            return;
                        }
                        let a = args[p_idx];
                        if a == p_val {
                            return;
                        }
                        match uniq {
                            None => uniq = Some(a),
                            Some(prev) if prev == a => {}
                            Some(_) => trivial = false,
                        }
                    };
                    match &m.blocks[pred.0 as usize].term {
                        Terminator::Jump { target, args } => check_edge(*target, args),
                        Terminator::Branch {
                            then_bb,
                            then_args,
                            else_bb,
                            else_args,
                            ..
                        } => {
                            check_edge(*then_bb, then_args);
                            check_edge(*else_bb, else_args);
                        }
                        Terminator::Return => {}
                    }
                }
                if trivial {
                    if let Some(u) = uniq {
                        repl[p_val.0 as usize] = Some(u);
                        changed = true;
                    }
                }
            }
        }
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            if let (Some(res), IrOp::Copy(src)) = (inst.result, &inst.op) {
                if *src != res {
                    repl[res.0 as usize] = Some(*src);
                    changed = true;
                }
            }
        }
    }

    let resolve = |mut v: ValueId, repl: &[Option<ValueId>]| -> ValueId {
        let mut hops = 0;
        while let Some(next) = repl[v.0 as usize] {
            if next == v || hops > 32 {
                break;
            }
            v = next;
            hops += 1;
        }
        v
    };

    if changed {
        for &bb in &rpo {
            let inst_ids = m.blocks[bb.0 as usize].insts.clone();
            for iid in inst_ids {
                m.insts[iid.0 as usize]
                    .op
                    .map_operands(|v| resolve(v, &repl));
            }
            m.blocks[bb.0 as usize]
                .term
                .map_operands(|v| resolve(v, &repl));
        }
    }

    // 2) Constant fold + algebraic & pointer offset simplification
    for &bb in &rpo {
        let inst_ids = m.blocks[bb.0 as usize].insts.clone();
        for iid in inst_ids {
            let (res, op, span) = {
                let inst = &m.insts[iid.0 as usize];
                (inst.result, inst.op.clone(), inst.span)
            };
            let Some(res) = res else { continue };
            let rty = m.val_ty(res);
            let mut new_op: Option<IrOp> = None;

            match op {
                IrOp::Unary { op: UnOp::Neg, src } => {
                    if let (IrType::Scalar(st), Some(c)) = (rty, as_const_int(m, src)) {
                        if st.is_int() {
                            new_op = Some(IrOp::ConstInt(mask_int(c.wrapping_neg(), st)));
                        }
                    } else if let ValueOrigin::Inst(si) = m.values[src.0 as usize].origin {
                        if let IrOp::ConstFloat(bits) = m.insts[si.0 as usize].op {
                            new_op = Some(IrOp::ConstFloat(bits ^ 0x8000_0000));
                        }
                    }
                }
                IrOp::Unary { op: UnOp::Not, src } => {
                    if let Some(b) = as_const_bool(m, src) {
                        new_op = Some(IrOp::ConstBool(!b));
                    } else if let (IrType::Scalar(st), Some(c)) = (rty, as_const_int(m, src)) {
                        if st.is_int() {
                            new_op = Some(IrOp::ConstInt(mask_int(!c, st)));
                        }
                    }
                }
                IrOp::Cast { src, to } => {
                    let sty = m.val_ty(src);
                    if sty == to {
                        new_op = Some(IrOp::Copy(src));
                    } else if let (IrType::Ptr(_), IrType::Ptr(_)) = (sty, to) {
                        if let ValueOrigin::Inst(si) = m.values[src.0 as usize].origin {
                            if let IrOp::Cast { src: orig, .. } = m.insts[si.0 as usize].op {
                                if m.val_ty(orig).is_ptr() {
                                    new_op = Some(if m.val_ty(orig) == to {
                                        IrOp::Copy(orig)
                                    } else {
                                        IrOp::Cast { src: orig, to }
                                    });
                                }
                            }
                        }
                    } else if let (IrType::Scalar(dst_st), Some(c)) = (to, as_const_int(m, src)) {
                        if dst_st.is_int() {
                            new_op = Some(IrOp::ConstInt(mask_int(c, dst_st)));
                        } else if dst_st == ScalarType::F32 {
                            let f = match sty {
                                IrType::Scalar(ScalarType::U32) => (c as u32) as f32,
                                IrType::Scalar(ScalarType::I32) => (c as i32) as f32,
                                _ => c as f32,
                            };
                            new_op = Some(IrOp::ConstFloat(f.to_bits()));
                        }
                    }
                }
                IrOp::Binary { op: bop, lhs, rhs } => {
                    let lty = m.val_ty(lhs);
                    if let (IrType::Scalar(st), Some(a), Some(b)) =
                        (lty, as_const_int(m, lhs), as_const_int(m, rhs))
                    {
                        if st.is_int() {
                            let folded = match bop {
                                BinOp::Add => Some(IrOp::ConstInt(mask_int(a.wrapping_add(b), st))),
                                BinOp::Sub => Some(IrOp::ConstInt(mask_int(a.wrapping_sub(b), st))),
                                BinOp::Mul => Some(IrOp::ConstInt(mask_int(a.wrapping_mul(b), st))),
                                BinOp::Div if b != 0 => {
                                    let q = if st.is_signed() {
                                        (a as i32).wrapping_div(b as i32) as i64
                                    } else {
                                        ((a as u32) / (b as u32)) as i64
                                    };
                                    Some(IrOp::ConstInt(mask_int(q, st)))
                                }
                                BinOp::BitAnd => Some(IrOp::ConstInt(mask_int(a & b, st))),
                                BinOp::BitOr => Some(IrOp::ConstInt(mask_int(a | b, st))),
                                BinOp::BitXor => Some(IrOp::ConstInt(mask_int(a ^ b, st))),
                                BinOp::Shl => {
                                    Some(IrOp::ConstInt(mask_int(a.wrapping_shl(b as u32), st)))
                                }
                                BinOp::Shr => {
                                    let v = if st.is_signed() {
                                        (a as i32).wrapping_shr(b as u32) as i64
                                    } else {
                                        (a as u32).wrapping_shr(b as u32) as i64
                                    };
                                    Some(IrOp::ConstInt(mask_int(v, st)))
                                }
                                BinOp::Eq => Some(IrOp::ConstBool(mask_int(a, st) == mask_int(b, st))),
                                BinOp::Ne => Some(IrOp::ConstBool(mask_int(a, st) != mask_int(b, st))),
                                BinOp::Lt => Some(IrOp::ConstBool(if st.is_signed() {
                                    (a as i32) < (b as i32)
                                } else {
                                    (a as u32) < (b as u32)
                                })),
                                BinOp::Le => Some(IrOp::ConstBool(if st.is_signed() {
                                    (a as i32) <= (b as i32)
                                } else {
                                    (a as u32) <= (b as u32)
                                })),
                                BinOp::Gt => Some(IrOp::ConstBool(if st.is_signed() {
                                    (a as i32) > (b as i32)
                                } else {
                                    (a as u32) > (b as u32)
                                })),
                                BinOp::Ge => Some(IrOp::ConstBool(if st.is_signed() {
                                    (a as i32) >= (b as i32)
                                } else {
                                    (a as u32) >= (b as u32)
                                })),
                                _ => None,
                            };
                            new_op = folded;
                        }
                    }
                    if new_op.is_none() {
                        if let IrType::Scalar(st) = lty {
                            if st.is_int() {
                                let rc = as_const_int(m, rhs);
                                let lc = as_const_int(m, lhs);
                                match (bop, lc, rc) {
                                    (BinOp::Add, _, Some(0))
                                    | (BinOp::Sub, _, Some(0))
                                    | (BinOp::BitOr, _, Some(0))
                                    | (BinOp::BitXor, _, Some(0))
                                    | (BinOp::Shl, _, Some(0))
                                    | (BinOp::Shr, _, Some(0))
                                    | (BinOp::Mul, _, Some(1)) => new_op = Some(IrOp::Copy(lhs)),
                                    (BinOp::Add, Some(0), _)
                                    | (BinOp::BitOr, Some(0), _)
                                    | (BinOp::BitXor, Some(0), _)
                                    | (BinOp::Mul, Some(1), _) => new_op = Some(IrOp::Copy(rhs)),
                                    (BinOp::Sub, Some(0), _)
                                        if st.is_signed() && !st.is_64bit() =>
                                    {
                                        new_op = Some(IrOp::Unary {
                                            op: UnOp::Neg,
                                            src: rhs,
                                        });
                                    }
                                    (BinOp::Mul, _, Some(0))
                                    | (BinOp::Mul, Some(0), _)
                                    | (BinOp::BitAnd, _, Some(0))
                                    | (BinOp::BitAnd, Some(0), _) => {
                                        new_op = Some(IrOp::ConstInt(0))
                                    }
                                    (BinOp::Mul, _, Some(k))
                                        if k > 0 && (k as u64).is_power_of_two() =>
                                    {
                                        let sh = (k as u64).trailing_zeros() as i64;
                                        let sh_v =
                                            insert_const_before(m, bb, iid, IrType::Scalar(st), sh, span);
                                        new_op = Some(IrOp::Binary {
                                            op: BinOp::Shl,
                                            lhs,
                                            rhs: sh_v,
                                        });
                                    }
                                    (BinOp::Mul, Some(k), _)
                                        if k > 0 && (k as u64).is_power_of_two() =>
                                    {
                                        let sh = (k as u64).trailing_zeros() as i64;
                                        let sh_v =
                                            insert_const_before(m, bb, iid, IrType::Scalar(st), sh, span);
                                        new_op = Some(IrOp::Binary {
                                            op: BinOp::Shl,
                                            lhs: rhs,
                                            rhs: sh_v,
                                        });
                                    }
                                    _ => {}
                                }
                            }
                        } else if let IrType::Vec(st) = lty {
                            if st.is_int() && bop == BinOp::Mul {
                                if let Some(k) = as_splat_const_int(m, rhs) {
                                    if k == 1 {
                                        new_op = Some(IrOp::Copy(lhs));
                                    } else if k > 0 && (k as u64).is_power_of_two() {
                                        let sh = (k as u64).trailing_zeros() as i64;
                                        let sh_s = insert_const_before(
                                            m,
                                            bb,
                                            iid,
                                            IrType::Scalar(st),
                                            sh,
                                            span,
                                        );
                                        let sh_v = insert_op_before(
                                            m,
                                            bb,
                                            iid,
                                            IrType::Vec(st),
                                            IrOp::Splat(sh_s),
                                            span,
                                        );
                                        new_op = Some(IrOp::Binary {
                                            op: BinOp::Shl,
                                            lhs,
                                            rhs: sh_v,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                IrOp::PtrAdd {
                    base,
                    idx,
                    elem_bytes,
                } => {
                    if let Some(0) = as_const_int(m, idx) {
                        new_op = Some(IrOp::Copy(base));
                    } else if let Some(c2) = as_const_int(m, idx) {
                        // Fold PtrAdd(PtrAdd(p, c1, eb), c2, eb) or PtrAdd(ByteOffset(p, c1), c2, eb)
                        if let ValueOrigin::Inst(bi) = m.values[base.0 as usize].origin {
                            match m.insts[bi.0 as usize].op {
                                IrOp::PtrAdd {
                                    base: p0,
                                    idx: idx0,
                                    elem_bytes: eb0,
                                } if eb0 == elem_bytes => {
                                    if let Some(c1) = as_const_int(m, idx0) {
                                        let sum = c1.wrapping_add(c2);
                                        let sum_v = insert_const_before(
                                            m,
                                            bb,
                                            iid,
                                            m.val_ty(idx),
                                            sum,
                                            span,
                                        );
                                        new_op = Some(IrOp::PtrAdd {
                                            base: p0,
                                            idx: sum_v,
                                            elem_bytes,
                                        });
                                    }
                                }
                                IrOp::ByteOffset {
                                    base: p0,
                                    off: off0,
                                } => {
                                    if let Some(c1) = as_const_int(m, off0) {
                                        let sum = c1.wrapping_add(c2.wrapping_mul(elem_bytes as i64));
                                        let sum_v = insert_const_before(
                                            m,
                                            bb,
                                            iid,
                                            IrType::Scalar(ScalarType::U64),
                                            sum,
                                            span,
                                        );
                                        new_op = Some(IrOp::ByteOffset {
                                            base: p0,
                                            off: sum_v,
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    } else if let ValueOrigin::Inst(ii) = m.values[idx.0 as usize].origin {
                        // Reassociate `PtrAdd(base, x + small_pos_const, eb)` ->
                        // `PtrAdd(PtrAdd(base, x, eb), small_pos_const, eb)` so IVSR/CSE
                        // shares `PtrAdd(base, x, eb)` and backends fold the const disp!
                        if let IrOp::Binary {
                            op: BinOp::Add,
                            lhs: a,
                            rhs: b,
                        } = m.insts[ii.0 as usize].op
                        {
                            let split = if let Some(c) = as_const_int(m, b) {
                                if c > 0 && c < 0x10000 { Some((a, b)) } else { None }
                            } else if let Some(c) = as_const_int(m, a) {
                                if c > 0 && c < 0x10000 { Some((b, a)) } else { None }
                            } else {
                                None
                            };
                            if let Some((var_idx, const_idx)) = split {
                                let mid = insert_op_before(
                                    m,
                                    bb,
                                    iid,
                                    rty,
                                    IrOp::PtrAdd {
                                        base,
                                        idx: var_idx,
                                        elem_bytes,
                                    },
                                    span,
                                );
                                new_op = Some(IrOp::PtrAdd {
                                    base: mid,
                                    idx: const_idx,
                                    elem_bytes,
                                });
                            }
                        }
                    }
                }
                IrOp::ByteOffset { base, off } => {
                    if let Some(0) = as_const_int(m, off) {
                        new_op = Some(IrOp::Copy(base));
                    } else if let Some(c2) = as_const_int(m, off) {
                        if let ValueOrigin::Inst(bi) = m.values[base.0 as usize].origin {
                            match m.insts[bi.0 as usize].op {
                                IrOp::ByteOffset {
                                    base: p0,
                                    off: off0,
                                } => {
                                    if let Some(c1) = as_const_int(m, off0) {
                                        let sum = c1.wrapping_add(c2);
                                        let sum_v = insert_const_before(
                                            m,
                                            bb,
                                            iid,
                                            IrType::Scalar(ScalarType::U64),
                                            sum,
                                            span,
                                        );
                                        new_op = Some(IrOp::ByteOffset {
                                            base: p0,
                                            off: sum_v,
                                        });
                                    }
                                }
                                IrOp::PtrAdd {
                                    base: p0,
                                    idx: idx0,
                                    elem_bytes: eb0,
                                } => {
                                    if let Some(c1) = as_const_int(m, idx0) {
                                        let sum = c1.wrapping_mul(eb0 as i64).wrapping_add(c2);
                                        let sum_v = insert_const_before(
                                            m,
                                            bb,
                                            iid,
                                            IrType::Scalar(ScalarType::U64),
                                            sum,
                                            span,
                                        );
                                        new_op = Some(IrOp::ByteOffset {
                                            base: p0,
                                            off: sum_v,
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    } else if let ValueOrigin::Inst(oi) = m.values[off.0 as usize].origin {
                        if let IrOp::Binary {
                            op: BinOp::Add,
                            lhs: a,
                            rhs: b,
                        } = m.insts[oi.0 as usize].op
                        {
                            let split = if let Some(c) = as_const_int(m, b) {
                                if c > 0 && c < 0x10000 { Some((a, b)) } else { None }
                            } else if let Some(c) = as_const_int(m, a) {
                                if c > 0 && c < 0x10000 { Some((b, a)) } else { None }
                            } else {
                                None
                            };
                            if let Some((var_off, const_off)) = split {
                                let mid = insert_op_before(
                                    m,
                                    bb,
                                    iid,
                                    rty,
                                    IrOp::ByteOffset { base, off: var_off },
                                    span,
                                );
                                new_op = Some(IrOp::ByteOffset {
                                    base: mid,
                                    off: const_off,
                                });
                            }
                        }
                    }
                }
                _ => {}
            }

            if let Some(op2) = new_op {
                m.insts[iid.0 as usize].op = op2;
                changed = true;
            }
        }

        // Fold Branch on constant bool
        let term_fold = match &m.blocks[bb.0 as usize].term {
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => as_const_bool(m, *cond).map(|b| {
                if b {
                    Terminator::Jump {
                        target: *then_bb,
                        args: then_args.clone(),
                    }
                } else {
                    Terminator::Jump {
                        target: *else_bb,
                        args: else_args.clone(),
                    }
                }
            }),
            _ => None,
        };
        if let Some(t) = term_fold {
            m.blocks[bb.0 as usize].term = t;
            changed = true;
        }
    }

    changed
}

fn insert_op_before(
    m: &mut IrModule,
    bb: BlockId,
    before_iid: InstId,
    ty: IrType,
    op: IrOp,
    span: Span,
) -> ValueId {
    let inst_id = InstId(m.insts.len() as u32);
    let val_id = ValueId(m.values.len() as u32);
    m.values.push(ValueInfo {
        ty,
        origin: ValueOrigin::Inst(inst_id),
    });
    m.insts.push(Inst {
        result: Some(val_id),
        op,
        span,
    });
    let list = &mut m.blocks[bb.0 as usize].insts;
    let pos = list
        .iter()
        .position(|&x| x == before_iid)
        .unwrap_or(list.len());
    list.insert(pos, inst_id);
    val_id
}

fn insert_const_before(
    m: &mut IrModule,
    bb: BlockId,
    before_iid: InstId,
    ty: IrType,
    val: i64,
    span: Span,
) -> ValueId {
    insert_op_before(m, bb, before_iid, ty, IrOp::ConstInt(val), span)
}

// =========================================================================
// Pass 3: Induction-Variable Strength Reduction (IVSR)
// =========================================================================

fn def_block(m: &IrModule, v: ValueId, inst_bb: &[Option<BlockId>]) -> Option<BlockId> {
    match m.values[v.0 as usize].origin {
        ValueOrigin::BlockParam { bb, .. } => Some(bb),
        ValueOrigin::Inst(iid) => inst_bb[iid.0 as usize],
    }
}

fn build_inst_bb_map(m: &IrModule) -> Vec<Option<BlockId>> {
    let mut map = vec![None; m.insts.len()];
    for (i, b) in m.blocks.iter().enumerate() {
        let bb = BlockId(i as u32);
        for &iid in &b.insts {
            map[iid.0 as usize] = Some(bb);
        }
    }
    map
}

fn is_loop_invariant(
    m: &IrModule,
    v: ValueId,
    body: &HashSet<BlockId>,
    inst_bb: &[Option<BlockId>],
) -> bool {
    match def_block(m, v, inst_bb) {
        Some(bb) => !body.contains(&bb),
        None => true,
    }
}

/// Strength-reduce affine scalar multiplies (`iv * const`) and pointer strides
/// (`base + iv * const_bytes`) inside single-latch natural loops.
fn ivsr(m: &mut IrModule) -> bool {
    let dom = Dominators::compute(m);
    let loops = find_natural_loops(m, &dom);
    let mut changed = false;

    for lp in loops {
        let Some(preheader) = lp.preheader else {
            continue;
        };
        if lp.latches.len() != 1 {
            continue;
        }
        let latch = lp.latches[0];
        let Terminator::Jump { target: lt, .. } = m.blocks[latch.0 as usize].term else {
            continue;
        };
        if lt != lp.header {
            continue;
        }

        // Identify basic affine induction variables: header param `iv` updated as `iv + const_step`
        // (with initial value `init` from preheader).
        let hdr_params = m.blocks[lp.header.0 as usize].params.clone();
        let pre_args = match &m.blocks[preheader.0 as usize].term {
            Terminator::Jump { args, .. } => args.clone(),
            _ => continue,
        };
        let latch_args = match &m.blocks[latch.0 as usize].term {
            Terminator::Jump { args, .. } => args.clone(),
            _ => continue,
        };

        // Map: ValueId -> (init_val, step_i64) for affine integer IVs in this loop
        let mut iv_info: HashMap<ValueId, (ValueId, i64, IrType)> = HashMap::new();
        for (i, &p) in hdr_params.iter().enumerate() {
            let pty = m.val_ty(p);
            if !matches!(pty, IrType::Scalar(st) if st.is_int()) {
                continue;
            }
            let next_v = latch_args[i];
            if let ValueOrigin::Inst(ni) = m.values[next_v.0 as usize].origin {
                if let IrOp::Binary {
                    op: BinOp::Add,
                    lhs,
                    rhs,
                } = m.insts[ni.0 as usize].op
                {
                    if lhs == p {
                        if let Some(step) = as_const_int(m, rhs) {
                            iv_info.insert(p, (pre_args[i], step, pty));
                        }
                    } else if rhs == p {
                        if let Some(step) = as_const_int(m, lhs) {
                            iv_info.insert(p, (pre_args[i], step, pty));
                        }
                    }
                }
            }
        }
        if iv_info.is_empty() {
            continue;
        }

        // Collect loop body blocks in RPO order
        let body_rpo: Vec<BlockId> = dom
            .rpo
            .iter()
            .copied()
            .filter(|b| lp.body.contains(b))
            .collect();

        // Phase A: Strength-reduce `iv * const_stride` (and `iv << const_shift`) into scalar IVs
        for &bb in &body_rpo {
            let inst_ids = m.blocks[bb.0 as usize].insts.clone();
            for iid in inst_ids {
                let (Some(res), op, span) = (
                    m.insts[iid.0 as usize].result,
                    m.insts[iid.0 as usize].op.clone(),
                    m.insts[iid.0 as usize].span,
                ) else {
                    continue;
                };
                let rty = m.val_ty(res);
                if !matches!(rty, IrType::Scalar(st) if st.is_int()) {
                    continue;
                }
                let matched = match op {
                    IrOp::Binary {
                        op: BinOp::Mul,
                        lhs,
                        rhs,
                    } => {
                        if let (Some(&(init, step, _)), Some(c)) =
                            (iv_info.get(&lhs), as_const_int(m, rhs))
                        {
                            Some((init, step, c))
                        } else if let (Some(&(init, step, _)), Some(c)) =
                            (iv_info.get(&rhs), as_const_int(m, lhs))
                        {
                            Some((init, step, c))
                        } else {
                            None
                        }
                    }
                    IrOp::Binary {
                        op: BinOp::Shl,
                        lhs,
                        rhs,
                    } => {
                        if let (Some(&(init, step, _)), Some(sh)) =
                            (iv_info.get(&lhs), as_const_int(m, rhs))
                        {
                            if (0..31).contains(&sh) {
                                Some((init, step, 1i64 << sh))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let Some((init_iv, iv_step, stride)) = matched else {
                    continue;
                };
                let Some(new_step) = iv_step.checked_mul(stride) else {
                    continue;
                };
                if new_step == 0 {
                    continue;
                }
                // Compute init value in preheader: `init_iv * stride` (or 0 if init_iv == 0)
                let init_val = if let Some(c0) = as_const_int(m, init_iv) {
                    m.push_inst(
                        preheader,
                        rty,
                        IrOp::ConstInt(c0.wrapping_mul(stride)),
                        span,
                    )
                    .1
                    .unwrap()
                } else {
                    let c_stride = m
                        .push_inst(preheader, rty, IrOp::ConstInt(stride), span)
                        .1
                        .unwrap();
                    m.push_inst(
                        preheader,
                        rty,
                        IrOp::Binary {
                            op: BinOp::Mul,
                            lhs: init_iv,
                            rhs: c_stride,
                        },
                        span,
                    )
                    .1
                    .unwrap()
                };
                let new_param = m.add_block_param(lp.header, rty);
                let step_c = m
                    .push_inst(latch, rty, IrOp::ConstInt(new_step), span)
                    .1
                    .unwrap();
                let next_val = m
                    .push_inst(
                        latch,
                        rty,
                        IrOp::Binary {
                            op: BinOp::Add,
                            lhs: new_param,
                            rhs: step_c,
                        },
                        span,
                    )
                    .1
                    .unwrap();
                if let Terminator::Jump { args, .. } = &mut m.blocks[preheader.0 as usize].term {
                    args.push(init_val);
                }
                if let Terminator::Jump { args, .. } = &mut m.blocks[latch.0 as usize].term {
                    args.push(next_val);
                }
                m.insts[iid.0 as usize].op = IrOp::Copy(new_param);
                iv_info.insert(new_param, (init_val, new_step, rty));
                iv_info.insert(res, (init_val, new_step, rty));
                changed = true;
            }
        }

        // Phase B: Strength-reduce pointer offsets `PtrAdd(base, iv, eb)` and `ByteOffset(base, iv)`
        // where `base` is loop-invariant and `iv` is an affine IV with constant step!
        let inst_bb = build_inst_bb_map(m);
        let mut ptr_iv_dedup: HashMap<(ValueId, ValueId, i64, IrType), ValueId> = HashMap::new();
        for &bb in &body_rpo {
            let inst_ids = m.blocks[bb.0 as usize].insts.clone();
            for iid in inst_ids {
                let (Some(res), op, span) = (
                    m.insts[iid.0 as usize].result,
                    m.insts[iid.0 as usize].op.clone(),
                    m.insts[iid.0 as usize].span,
                ) else {
                    continue;
                };
                let rty = m.val_ty(res);
                if !rty.is_ptr() {
                    continue;
                }
                let matched = match op {
                    IrOp::PtrAdd {
                        base,
                        idx,
                        elem_bytes,
                    } if is_loop_invariant(m, base, &lp.body, &inst_bb) => {
                        iv_info
                            .get(&idx)
                            .copied()
                            .map(|(init, step, _)| (base, init, step, elem_bytes as i64))
                    }
                    IrOp::ByteOffset { base, off }
                        if is_loop_invariant(m, base, &lp.body, &inst_bb) =>
                    {
                        iv_info
                            .get(&off)
                            .copied()
                            .map(|(init, step, _)| (base, init, step, 1i64))
                    }
                    _ => None,
                };
                let Some((base, init_iv, iv_step, scale)) = matched else {
                    continue;
                };
                let Some(byte_step) = iv_step.checked_mul(scale) else {
                    continue;
                };
                if byte_step == 0 {
                    continue;
                }
                let dedup_key = (base, init_iv, byte_step, rty);
                if let Some(&existing) = ptr_iv_dedup.get(&dedup_key) {
                    m.insts[iid.0 as usize].op = IrOp::Copy(existing);
                    changed = true;
                    continue;
                }
                // Compute initial pointer in preheader
                let init_ptr = if let Some(0) = as_const_int(m, init_iv) {
                    base
                } else if scale == 1 {
                    m.push_inst(
                        preheader,
                        rty,
                        IrOp::ByteOffset {
                            base,
                            off: init_iv,
                        },
                        span,
                    )
                    .1
                    .unwrap()
                } else {
                    m.push_inst(
                        preheader,
                        rty,
                        IrOp::PtrAdd {
                            base,
                            idx: init_iv,
                            elem_bytes: scale as u32,
                        },
                        span,
                    )
                    .1
                    .unwrap()
                };
                let new_param = m.add_block_param(lp.header, rty);
                let step_c = m
                    .push_inst(
                        latch,
                        IrType::Scalar(ScalarType::U64),
                        IrOp::ConstInt(byte_step),
                        span,
                    )
                    .1
                    .unwrap();
                let next_ptr = m
                    .push_inst(
                        latch,
                        rty,
                        IrOp::ByteOffset {
                            base: new_param,
                            off: step_c,
                        },
                        span,
                    )
                    .1
                    .unwrap();
                if let Terminator::Jump { args, .. } = &mut m.blocks[preheader.0 as usize].term {
                    args.push(init_ptr);
                }
                if let Terminator::Jump { args, .. } = &mut m.blocks[latch.0 as usize].term {
                    args.push(next_ptr);
                }
                m.insts[iid.0 as usize].op = IrOp::Copy(new_param);
                ptr_iv_dedup.insert(dedup_key, new_param);
                changed = true;
            }
        }
    }

    changed
}

// =========================================================================
// Pass 4: Loop-Invariant Code Motion (LICM)
// =========================================================================

fn can_hoist_op(m: &IrModule, op: &IrOp) -> bool {
    if !op.is_pure() {
        return false;
    }
    match op {
        IrOp::Undef | IrOp::Copy(_) | IrOp::Extract { .. } => false,
        // Never hoist integer division (could divide by zero if loop executes 0 times)
        IrOp::Binary { op: BinOp::Div, lhs, .. } => !matches!(
            m.val_ty(*lhs),
            IrType::Scalar(st) | IrType::Vec(st) if st.is_int()
        ),
        _ => true,
    }
}

fn licm(m: &mut IrModule) -> bool {
    let dom = Dominators::compute(m);
    let loops = find_natural_loops(m, &dom);
    let mut changed = false;

    for lp in loops {
        let Some(preheader) = lp.preheader else {
            continue;
        };
        let mut inst_bb = build_inst_bb_map(m);
        let body_rpo: Vec<BlockId> = dom
            .rpo
            .iter()
            .copied()
            .filter(|b| lp.body.contains(b))
            .collect();

        let mut loop_changed = true;
        while loop_changed {
            loop_changed = false;
            for &bb in &body_rpo {
                let mut keep = Vec::with_capacity(m.blocks[bb.0 as usize].insts.len());
                let inst_ids = std::mem::take(&mut m.blocks[bb.0 as usize].insts);
                for iid in inst_ids {
                    let op = &m.insts[iid.0 as usize].op;
                    let mut all_inv = can_hoist_op(m, op);
                    if all_inv {
                        op.for_each_operand(|v| {
                            if !is_loop_invariant(m, v, &lp.body, &inst_bb) {
                                all_inv = false;
                            }
                        });
                    }
                    if all_inv {
                        m.blocks[preheader.0 as usize].insts.push(iid);
                        inst_bb[iid.0 as usize] = Some(preheader);
                        loop_changed = true;
                        changed = true;
                    } else {
                        keep.push(iid);
                    }
                }
                m.blocks[bb.0 as usize].insts = keep;
            }
        }
    }

    changed
}

// =========================================================================
// Pass 5: Dominator-Tree CSE / GVN
// =========================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CseKey {
    ConstInt(IrType, i64),
    ConstFloat(u32),
    ConstBool(bool),
    Param(u32),
    Gid(u8),
    Gdim(u8),
    LaneId,
    WaveId,
    Unary(IrType, UnOp, ValueId),
    Binary(IrType, BinOp, ValueId, ValueId),
    Cast(ValueId, IrType),
    PtrAdd(IrType, ValueId, ValueId, u32),
    ByteOffset(IrType, ValueId, ValueId),
    Splat(IrType, ValueId),
    Select(IrType, ValueId, ValueId, ValueId),
    Fma(IrType, ValueId, ValueId, ValueId),
    Dot4U8I8(ValueId, ValueId, ValueId),
    Dot4I8I8(ValueId, ValueId, ValueId),
    PackF16x2(ValueId, ValueId),
    SplatF16x2(ValueId),
    UnpackF16x2Lo(ValueId),
    UnpackF16x2Hi(ValueId),
    HFma2(ValueId, ValueId, ValueId, u8),
    HMul2(ValueId, ValueId),
    HAdd2(ValueId, ValueId),
    Lut16B8(ValueId, ValueId),
    VPerm(IrType, ValueId, ValueId),
    Min(IrType, ValueId, ValueId),
    Max(IrType, ValueId, ValueId),
    MulWide(ValueId, ValueId),
    MulHi(IrType, ValueId, ValueId),
    IsNull(ValueId),
    BitcastU32(IrType, ValueId),
    BitcastF32(IrType, ValueId),
    UnaryMath(IrType, MathOp, ValueId),
    MaskAny(ValueId),
    MaskCount(ValueId),
}

fn cse_key(ty: IrType, op: &IrOp) -> Option<CseKey> {
    let norm = |a: ValueId, b: ValueId| if a <= b { (a, b) } else { (b, a) };
    Some(match *op {
        IrOp::ConstInt(c) => CseKey::ConstInt(ty, c),
        IrOp::ConstFloat(bits) => CseKey::ConstFloat(bits),
        IrOp::ConstBool(b) => CseKey::ConstBool(b),
        IrOp::Param(i) => CseKey::Param(i),
        IrOp::Gid(c) => CseKey::Gid(c),
        IrOp::Gdim(c) => CseKey::Gdim(c),
        IrOp::LaneId => CseKey::LaneId,
        IrOp::WaveId => CseKey::WaveId,
        IrOp::Unary { op, src } => CseKey::Unary(ty, op, src),
        IrOp::Binary { op, lhs, rhs } => {
            let (a, b) = match op {
                BinOp::Add
                | BinOp::Mul
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Eq
                | BinOp::Ne
                | BinOp::LogAnd
                | BinOp::LogOr => norm(lhs, rhs),
                _ => (lhs, rhs),
            };
            CseKey::Binary(ty, op, a, b)
        }
        IrOp::Cast { src, to } => CseKey::Cast(src, to),
        IrOp::PtrAdd {
            base,
            idx,
            elem_bytes,
        } => CseKey::PtrAdd(ty, base, idx, elem_bytes),
        IrOp::ByteOffset { base, off } => CseKey::ByteOffset(ty, base, off),
        IrOp::Splat(s) => CseKey::Splat(ty, s),
        IrOp::Select { cond, t, f } => CseKey::Select(ty, cond, t, f),
        IrOp::Fma { a, b, c } => {
            let (a, b) = norm(a, b);
            CseKey::Fma(ty, a, b, c)
        }
        IrOp::Dot4U8I8 { a, b, acc } => CseKey::Dot4U8I8(a, b, acc),
        IrOp::Dot4I8I8 { a, b, acc } => {
            let (a, b) = norm(a, b);
            CseKey::Dot4I8I8(a, b, acc)
        }
        IrOp::PackF16x2 { lo, hi } => CseKey::PackF16x2(lo, hi),
        IrOp::SplatF16x2(x) => CseKey::SplatF16x2(x),
        IrOp::UnpackF16x2Lo(x) => CseKey::UnpackF16x2Lo(x),
        IrOp::UnpackF16x2Hi(x) => CseKey::UnpackF16x2Hi(x),
        IrOp::HFma2 { a, b, c, swizzle } => {
            let (a, b) = if swizzle == 0 { norm(a, b) } else { (a, b) };
            CseKey::HFma2(a, b, c, swizzle)
        }
        IrOp::HMul2 { a, b } => {
            let (a, b) = norm(a, b);
            CseKey::HMul2(a, b)
        }
        IrOp::HAdd2 { a, b } => {
            let (a, b) = norm(a, b);
            CseKey::HAdd2(a, b)
        }
        IrOp::Lut16B8 { lut, idx } => CseKey::Lut16B8(lut, idx),
        IrOp::VPerm { src, idx } => CseKey::VPerm(ty, src, idx),
        IrOp::Min { a, b } => {
            let (a, b) = norm(a, b);
            CseKey::Min(ty, a, b)
        }
        IrOp::Max { a, b } => {
            let (a, b) = norm(a, b);
            CseKey::Max(ty, a, b)
        }
        IrOp::MulWide { a, b } => {
            let (a, b) = norm(a, b);
            CseKey::MulWide(a, b)
        }
        IrOp::MulHi { a, b } => {
            let (a, b) = norm(a, b);
            CseKey::MulHi(ty, a, b)
        }
        IrOp::IsNull(p) => CseKey::IsNull(p),
        IrOp::BitcastU32(s) => CseKey::BitcastU32(ty, s),
        IrOp::BitcastF32(s) => CseKey::BitcastF32(ty, s),
        IrOp::UnaryMath { op, src } => CseKey::UnaryMath(ty, op, src),
        IrOp::MaskAny(m) => CseKey::MaskAny(m),
        IrOp::MaskCount(m) => CseKey::MaskCount(m),
        _ => return None,
    })
}

fn cse(m: &mut IrModule) -> bool {
    let dom = Dominators::compute(m);
    let mut table: HashMap<CseKey, ValueId> = HashMap::new();
    let mut changed = false;

    fn walk(
        m: &mut IrModule,
        dom: &Dominators,
        bb: BlockId,
        table: &mut HashMap<CseKey, ValueId>,
        changed: &mut bool,
    ) {
        let mut inserted = Vec::new();
        let inst_ids = m.blocks[bb.0 as usize].insts.clone();
        for iid in inst_ids {
            let Some(res) = m.insts[iid.0 as usize].result else {
                continue;
            };
            let ty = m.val_ty(res);
            if let Some(key) = cse_key(ty, &m.insts[iid.0 as usize].op) {
                if let Some(&prev) = table.get(&key) {
                    if prev != res {
                        m.insts[iid.0 as usize].op = IrOp::Copy(prev);
                        *changed = true;
                    }
                } else {
                    table.insert(key.clone(), res);
                    inserted.push(key);
                }
            }
        }
        for &child in &dom.children[bb.0 as usize] {
            walk(m, dom, child, table, changed);
        }
        for k in inserted {
            table.remove(&k);
        }
    }

    walk(m, &dom, m.entry, &mut table, &mut changed);
    changed
}

// =========================================================================
// Pass 6: Dead Code & Dead Block-Parameter Elimination (DCE)
// =========================================================================

fn dce(m: &mut IrModule) -> bool {
    let rpo = m.rpo_blocks();
    let n_vals = m.values.len();
    let mut live_val = vec![false; n_vals];
    let mut worklist: Vec<ValueId> = Vec::new();

    let mark = |v: ValueId, live: &mut [bool], wl: &mut Vec<ValueId>| {
        if !live[v.0 as usize] {
            live[v.0 as usize] = true;
            wl.push(v);
        }
    };

    // Seed from side-effecting instructions and branch conditions
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            if inst.op.is_side_effecting() {
                if let Some(r) = inst.result {
                    mark(r, &mut live_val, &mut worklist);
                }
                inst.op.for_each_operand(|v| mark(v, &mut live_val, &mut worklist));
            }
        }
        if let Terminator::Branch { cond, .. } = b.term {
            mark(cond, &mut live_val, &mut worklist);
        }
    }

    // Build reverse edges for block parameters: param -> incoming args from reachable preds
    let mut param_incoming: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    for &bb in &rpo {
        let mut add_edge = |target: BlockId, args: &[ValueId]| {
            let params = &m.blocks[target.0 as usize].params;
            for (&p, &a) in params.iter().zip(args.iter()) {
                param_incoming.entry(p).or_default().push(a);
            }
        };
        match &m.blocks[bb.0 as usize].term {
            Terminator::Jump { target, args } => add_edge(*target, args),
            Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                add_edge(*then_bb, then_args);
                add_edge(*else_bb, else_args);
            }
            Terminator::Return => {}
        }
    }

    while let Some(v) = worklist.pop() {
        match m.values[v.0 as usize].origin {
            ValueOrigin::Inst(iid) => {
                m.insts[iid.0 as usize]
                    .op
                    .for_each_operand(|opv| mark(opv, &mut live_val, &mut worklist));
            }
            ValueOrigin::BlockParam { .. } => {
                if let Some(in_args) = param_incoming.get(&v) {
                    for &a in in_args {
                        mark(a, &mut live_val, &mut worklist);
                    }
                }
            }
        }
    }

    let mut changed = false;

    // Prune dead instructions
    for &bb in &rpo {
        let old_len = m.blocks[bb.0 as usize].insts.len();
        m.blocks[bb.0 as usize].insts.retain(|&iid| {
            let inst = &m.insts[iid.0 as usize];
            if inst.op.is_side_effecting() {
                return true;
            }
            match inst.result {
                Some(r) => live_val[r.0 as usize],
                None => false,
            }
        });
        if m.blocks[bb.0 as usize].insts.len() != old_len {
            changed = true;
        }
    }

    // Prune dead block parameters and matching terminator arguments
    let mut keep_param_mask: Vec<Vec<bool>> = vec![Vec::new(); m.blocks.len()];
    let mut any_param_dropped = false;
    for &bb in &rpo {
        let params = &mut m.blocks[bb.0 as usize].params;
        if params.is_empty() {
            continue;
        }
        let mask: Vec<bool> = params.iter().map(|p| live_val[p.0 as usize]).collect();
        if mask.iter().any(|&k| !k) {
            any_param_dropped = true;
            let mut new_params = Vec::with_capacity(params.len());
            for (i, &p) in params.iter().enumerate() {
                if mask[i] {
                    let new_idx = new_params.len() as u32;
                    m.values[p.0 as usize].origin = ValueOrigin::BlockParam { bb, idx: new_idx };
                    new_params.push(p);
                }
            }
            *params = new_params;
        }
        keep_param_mask[bb.0 as usize] = mask;
    }

    if any_param_dropped {
        changed = true;
        for &bb in &rpo {
            let filter_args = |target: BlockId, args: &mut Vec<ValueId>| {
                let mask = &keep_param_mask[target.0 as usize];
                if mask.is_empty() {
                    return;
                }
                let mut i = 0;
                args.retain(|_| {
                    let k = mask[i];
                    i += 1;
                    k
                });
            };
            match &mut m.blocks[bb.0 as usize].term {
                Terminator::Jump { target, args } => filter_args(*target, args),
                Terminator::Branch {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    filter_args(*then_bb, then_args);
                    filter_args(*else_bb, else_args);
                }
                Terminator::Return => {}
            }
        }
    }

    changed
}
