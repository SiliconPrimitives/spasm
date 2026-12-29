//! Shared target-parameterized liveness analysis, linear-scan register allocator,
//! and parallel-copy resolver for `IrModule`.
//!
//! Designed to allocate GPRs + SIMD vectors on x86-64, SGPRs + VGPRs on RDNA,
//! and future target register files from the exact same algorithm.

use crate::ir::*;
use crate::opt::{find_natural_loops, Dominators};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegClass {
    Scalar,
    Vec,
    Mask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysLoc {
    /// Physical register index within its `RegClass` (target-specific encoding).
    Reg(RegClass, u16),
    /// Reusable spill slot index within its `RegClass`.
    Spill(RegClass, u32),
    /// Not allocated (folded constant / folded addressing / void / tuple).
    None,
}

pub struct RegAllocConfig<'a> {
    pub scalar_regs: &'a [u16],
    pub vec_regs: &'a [u16],
    pub mask_regs: &'a [u16],
    /// Map an `IrType` to its register class (`None` for non-register types like Void/Tuple).
    pub class_of: fn(IrType) -> Option<RegClass>,
    /// Map an `IrType` to `(reg_width, reg_align)` contiguous registers within its class.
    /// E.g. `(1, 1)` for 32-bit regs / x86 GPR & ZMM, `(2, 2)` for RDNA even-aligned SGPR pairs,
    /// `(4, 1)` for RDNA contiguous 4-VGPR quads (`global_load_b128`).
    pub width_align_of: fn(IrType) -> (u16, u16),
}

impl<'a> RegAllocConfig<'a> {
    fn regs(&self, c: RegClass) -> &'a [u16] {
        match c {
            RegClass::Scalar => self.scalar_regs,
            RegClass::Vec => self.vec_regs,
            RegClass::Mask => self.mask_regs,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RegAllocResult {
    /// Allocated physical location for every `ValueId`.
    pub locs: Vec<PhysLoc>,
    /// RPO block order used during allocation.
    pub rpo: Vec<BlockId>,
    /// Number of spill slots needed per `RegClass`.
    pub num_scalar_spills: u32,
    pub num_vec_spills: u32,
    pub num_mask_spills: u32,
    /// Set of physical register IDs actually used in each class (for minimal callee-save prologues).
    pub used_scalar_regs: Vec<u16>,
    pub used_vec_regs: Vec<u16>,
    pub used_mask_regs: Vec<u16>,
}

#[derive(Debug, Clone)]
struct Interval {
    val: ValueId,
    start: u32,
    end: u32,
    weight: u64,
    width: u16,
    align: u16,
    loc: PhysLoc,
}

/// Run exact CFG liveness + loop-weighted coalescing linear-scan register allocation.
///
/// `skip_alloc[v.0]` = true for values that the backend will fold inline (e.g. scalar
/// constants, folded address arithmetic, or folded memory operands) and therefore do not
/// need a dedicated register.
pub fn allocate(
    m: &IrModule,
    cfg: &RegAllocConfig<'_>,
    skip_alloc: &[bool],
) -> RegAllocResult {
    let dom = Dominators::compute(m);
    let rpo = dom.rpo.clone();
    let loops = find_natural_loops(m, &dom);
    let n_blocks = m.blocks.len();
    let n_vals = m.values.len();

    // Loop nesting depth per block (for spill weight prioritization)
    let mut loop_depth = vec![0u32; n_blocks];
    for lp in &loops {
        for &bb in &lp.body {
            loop_depth[bb.0 as usize] += 1;
        }
    }

    // Assign linear positions across RPO blocks:
    //   block_start[bb]: position of block entry (block params defined here)
    //   inst_pos[iid]:   position of each instruction (step by 2)
    //   block_end[bb]:   position of block terminator
    let mut block_start = vec![0u32; n_blocks];
    let mut block_end = vec![0u32; n_blocks];
    let mut inst_pos = vec![0u32; m.insts.len()];
    let mut cur_pos = 0u32;
    for &bb in &rpo {
        block_start[bb.0 as usize] = cur_pos;
        cur_pos += 2;
        for &iid in &m.blocks[bb.0 as usize].insts {
            inst_pos[iid.0 as usize] = cur_pos;
            cur_pos += 2;
        }
        block_end[bb.0 as usize] = cur_pos;
        cur_pos += 2;
    }

    // Compute per-block use/def sets and backward CFG liveness (live_in / live_out).
    // Block parameters are defined at block entry (`block_start[bb]`), and incoming edge
    // arguments are used at the predecessor's terminator (`block_end[pred]`).
    let mut live_in: Vec<HashSet<ValueId>> = vec![HashSet::new(); n_blocks];
    let mut live_out: Vec<HashSet<ValueId>> = vec![HashSet::new(); n_blocks];

    let mut blk_gen: Vec<HashSet<ValueId>> = vec![HashSet::new(); n_blocks];
    let mut blk_kill: Vec<HashSet<ValueId>> = vec![HashSet::new(); n_blocks];

    let need_alloc = |v: ValueId| -> bool {
        let idx = v.0 as usize;
        if idx >= n_vals || skip_alloc[idx] {
            return false;
        }
        (cfg.class_of)(m.val_ty(v)).is_some()
    };

    fn add_gen_rec(
        m: &IrModule,
        v: ValueId,
        skip_alloc: &[bool],
        need_alloc: &impl Fn(ValueId) -> bool,
        blk_kill: &HashSet<ValueId>,
        blk_gen: &mut HashSet<ValueId>,
    ) {
        if need_alloc(v) {
            if !blk_kill.contains(&v) {
                blk_gen.insert(v);
            }
            return;
        }
        if (v.0 as usize) < skip_alloc.len() && skip_alloc[v.0 as usize] {
            if let ValueOrigin::Inst(iid) = m.values[v.0 as usize].origin {
                m.insts[iid.0 as usize].op.for_each_operand(|opv| {
                    add_gen_rec(m, opv, skip_alloc, need_alloc, blk_kill, blk_gen);
                });
            }
        }
    }

    for &bb in &rpo {
        let bi = bb.0 as usize;
        let b = &m.blocks[bi];
        for &p in &b.params {
            if need_alloc(p) {
                blk_kill[bi].insert(p);
            }
        }
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            let is_folded = inst.result.is_some_and(|r| skip_alloc[r.0 as usize]);
            if !is_folded {
                inst.op.for_each_operand(|v| {
                    add_gen_rec(m, v, skip_alloc, &need_alloc, &blk_kill[bi], &mut blk_gen[bi]);
                });
            }
            if let Some(res) = inst.result {
                if need_alloc(res) {
                    blk_kill[bi].insert(res);
                }
            }
        }
        b.term.for_each_operand(|v| {
            add_gen_rec(m, v, skip_alloc, &need_alloc, &blk_kill[bi], &mut blk_gen[bi]);
        });
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &bb in rpo.iter().rev() {
            let bi = bb.0 as usize;
            let mut new_out: HashSet<ValueId> = HashSet::new();
            for succ in m.blocks[bi].term.successors() {
                let si = succ.0 as usize;
                for &v in &live_in[si] {
                    new_out.insert(v);
                }
            }
            // Note: block params of succ are in blk_kill[si], so they are NOT in live_in[si];
            // terminator args are already in blk_gen[bi] if not killed in bi.
            let mut new_in = blk_gen[bi].clone();
            for &v in &new_out {
                if !blk_kill[bi].contains(&v) {
                    new_in.insert(v);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
    }

    // Build initial [start, end] intervals and loop-weighted spill costs.
    let mut iv_start = vec![u32::MAX; n_vals];
    let mut iv_end = vec![0u32; n_vals];
    let mut weight = vec![0u64; n_vals];

    let add_range = |v: ValueId, s: u32, e: u32, st: &mut [u32], en: &mut [u32]| {
        let i = v.0 as usize;
        if s < st[i] {
            st[i] = s;
        }
        if e > en[i] {
            en[i] = e;
        }
    };

    // Recursively extend live range of operands of skipped (folded) instructions to `use_pos`
    fn mark_folded_operands(
        m: &IrModule,
        v: ValueId,
        use_pos: u32,
        w_add: u64,
        skip_alloc: &[bool],
        need_alloc: &impl Fn(ValueId) -> bool,
        iv_start: &mut [u32],
        iv_end: &mut [u32],
        weight: &mut [u64],
    ) {
        if need_alloc(v) {
            let i = v.0 as usize;
            if use_pos > iv_end[i] {
                iv_end[i] = use_pos;
            }
            weight[i] = weight[i].saturating_add(w_add);
            return;
        }
        if skip_alloc[v.0 as usize] {
            if let ValueOrigin::Inst(iid) = m.values[v.0 as usize].origin {
                m.insts[iid.0 as usize].op.for_each_operand(|opv| {
                    mark_folded_operands(
                        m,
                        opv,
                        use_pos,
                        w_add,
                        skip_alloc,
                        need_alloc,
                        iv_start,
                        iv_end,
                        weight,
                    );
                });
            }
        }
    }

    for &bb in &rpo {
        let bi = bb.0 as usize;
        let b = &m.blocks[bi];
        let bstart = block_start[bi];
        let bend = block_end[bi];
        let w = 10u64.saturating_pow(loop_depth[bi].min(6));

        for &v in &live_in[bi] {
            add_range(v, bstart, bstart, &mut iv_start, &mut iv_end);
        }
        for &p in &b.params {
            if need_alloc(p) {
                add_range(p, bstart, bstart + 1, &mut iv_start, &mut iv_end);
                weight[p.0 as usize] = weight[p.0 as usize].saturating_add(w * 2);
            }
        }
        for &iid in &b.insts {
            let pos = inst_pos[iid.0 as usize];
            let inst = &m.insts[iid.0 as usize];
            let is_folded = inst.result.is_some_and(|r| skip_alloc[r.0 as usize]);
            if !is_folded {
                inst.op.for_each_operand(|opv| {
                    mark_folded_operands(
                        m,
                        opv,
                        pos,
                        w,
                        skip_alloc,
                        &need_alloc,
                        &mut iv_start,
                        &mut iv_end,
                        &mut weight,
                    );
                });
            }
            if let Some(res) = inst.result {
                if need_alloc(res) {
                    add_range(res, pos, pos + 1, &mut iv_start, &mut iv_end);
                    weight[res.0 as usize] = weight[res.0 as usize].saturating_add(w);
                }
            }
        }
        b.term.for_each_operand(|opv| {
            mark_folded_operands(
                m,
                opv,
                bend,
                w,
                skip_alloc,
                &need_alloc,
                &mut iv_start,
                &mut iv_end,
                &mut weight,
            );
        });
        for &v in &live_out[bi] {
            add_range(v, bstart, bend, &mut iv_start, &mut iv_end);
        }
    }

    // Extend intervals for values live at loop headers across the entire loop span
    // so linear scan never reuses their registers inside a loop body.
    for lp in &loops {
        let mut lp_end = 0u32;
        for &bb in &lp.body {
            lp_end = lp_end.max(block_end[bb.0 as usize]);
        }
        let hi = lp.header.0 as usize;
        for &v in &live_in[hi] {
            if iv_start[v.0 as usize] != u32::MAX && lp_end > iv_end[v.0 as usize] {
                iv_end[v.0 as usize] = lp_end;
            }
        }
        for &p in &m.blocks[hi].params {
            if need_alloc(p) && iv_start[p.0 as usize] != u32::MAX && lp_end > iv_end[p.0 as usize] {
                iv_end[p.0 as usize] = lp_end;
            }
        }
    }

    // Collect register coalescing affinity hints:
    //  - (block_param, incoming_arg) -> eliminates edge copies!
    //  - (fma_res, fma_c) -> enables in-place `vfmadd231ps` with zero `vmovups`!
    //  - (binop_res, binop_lhs) -> enables in-place 2-op x86 ALU (`add reg, imm`)!
    let mut hints: Vec<Vec<ValueId>> = vec![Vec::new(); n_vals];
    let mut add_hint = |a: ValueId, b: ValueId| {
        if a != b
            && need_alloc(a)
            && need_alloc(b)
            && (cfg.class_of)(m.val_ty(a)) == (cfg.class_of)(m.val_ty(b))
            && (cfg.width_align_of)(m.val_ty(a)) == (cfg.width_align_of)(m.val_ty(b))
        {
            if !hints[a.0 as usize].contains(&b) {
                hints[a.0 as usize].push(b);
            }
            if !hints[b.0 as usize].contains(&a) {
                hints[b.0 as usize].push(a);
            }
        }
    };
    for &bb in &rpo {
        let b = &m.blocks[bb.0 as usize];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            if let Some(res) = inst.result {
                match inst.op {
                    IrOp::Fma { c, .. }
                    | IrOp::Dot4U8I8 { acc: c, .. }
                    | IrOp::Dot4I8I8 { acc: c, .. } => add_hint(res, c),
                    IrOp::Select { f, .. } => add_hint(res, f),
                    IrOp::Binary { lhs, .. } => add_hint(res, lhs),
                    IrOp::ByteOffset { base, .. } | IrOp::PtrAdd { base, .. } => add_hint(res, base),
                    IrOp::Copy(src) => add_hint(res, src),
                    _ => {}
                }
            }
        }
        let mut edge_hints = |target: BlockId, args: &[ValueId]| {
            for (&p, &a) in m.blocks[target.0 as usize].params.iter().zip(args.iter()) {
                add_hint(p, a);
            }
        };
        match &b.term {
            Terminator::Jump { target, args } => edge_hints(*target, args),
            Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                edge_hints(*then_bb, then_args);
                edge_hints(*else_bb, else_args);
            }
            Terminator::Return => {}
        }
    }

    // Exact in-place loop-carried coalescing:
    // For a single-latch, single-header-exit loop `lp`, merge non-interfering update chains
    // `hdr_param -> v1 -> ... -> latch_arg` into a single equivalence class so accumulators
    // (`acc = fma(..., acc)`) and induction variables (`p += 128`, `blk += 1`) stay in one
    // register with zero copies on the back-edge!
    let mut inst_bb = vec![None; m.insts.len()];
    for &bb in &rpo {
        for &iid in &m.blocks[bb.0 as usize].insts {
            inst_bb[iid.0 as usize] = Some(bb);
        }
    }
    let val_def_bb = |v: ValueId| -> Option<BlockId> {
        match m.values[v.0 as usize].origin {
            ValueOrigin::BlockParam { bb, .. } => Some(bb),
            ValueOrigin::Inst(iid) => inst_bb[iid.0 as usize],
        }
    };
    let val_def_pos = |v: ValueId| -> u32 {
        match m.values[v.0 as usize].origin {
            ValueOrigin::BlockParam { bb, .. } => block_start[bb.0 as usize],
            ValueOrigin::Inst(iid) => inst_pos[iid.0 as usize],
        }
    };

    let mut coalesce_rep: Vec<ValueId> = (0..n_vals).map(|i| ValueId(i as u32)).collect();
    let mut merged_into_chain = vec![false; n_vals];

    fn collect_uses_rec(
        m: &IrModule,
        v: ValueId,
        bb: BlockId,
        pos: u32,
        skip_alloc: &[bool],
        need_alloc: &impl Fn(ValueId) -> bool,
        uses: &mut Vec<Vec<(BlockId, u32)>>,
    ) {
        if need_alloc(v) {
            uses[v.0 as usize].push((bb, pos));
            return;
        }
        if (v.0 as usize) < skip_alloc.len() && skip_alloc[v.0 as usize] {
            if let ValueOrigin::Inst(iid) = m.values[v.0 as usize].origin {
                m.insts[iid.0 as usize].op.for_each_operand(|opv| {
                    collect_uses_rec(m, opv, bb, pos, skip_alloc, need_alloc, uses);
                });
            }
        }
    }

    let mut val_uses: Vec<Vec<(BlockId, u32)>> = vec![Vec::new(); n_vals];
    for &bb in &rpo {
        let bi = bb.0 as usize;
        let b = &m.blocks[bi];
        for &iid in &b.insts {
            let inst = &m.insts[iid.0 as usize];
            if inst.result.is_some_and(|r| skip_alloc[r.0 as usize]) {
                continue;
            }
            let pos = inst_pos[iid.0 as usize];
            inst.op.for_each_operand(|opv| {
                collect_uses_rec(m, opv, bb, pos, skip_alloc, &need_alloc, &mut val_uses);
            });
        }
        let bend = block_end[bi];
        b.term.for_each_operand(|opv| {
            collect_uses_rec(m, opv, bb, bend, skip_alloc, &need_alloc, &mut val_uses);
        });
    }

    for lp in &loops {
        if lp.latches.len() != 1 {
            continue;
        }
        let latch = lp.latches[0];
        let Terminator::Jump {
            target: lt,
            args: ref latch_args,
        } = m.blocks[latch.0 as usize].term
        else {
            continue;
        };
        if lt != lp.header {
            continue;
        }
        // Require single exit at header so loop-carried values can safely update in-place
        let single_exit_at_header = lp.body.iter().all(|&bb| {
            bb == lp.header
                || m.blocks[bb.0 as usize]
                    .term
                    .successors()
                    .into_iter()
                    .all(|s| lp.body.contains(&s))
        });
        if !single_exit_at_header {
            continue;
        }
        let hdr_depth = loop_depth[lp.header.0 as usize];
        let hdr_params = &m.blocks[lp.header.0 as usize].params;

        for (pi, (&p, &arg)) in hdr_params.iter().zip(latch_args.iter()).enumerate() {
            if p == arg || !need_alloc(p) || !need_alloc(arg) {
                continue;
            }
            if merged_into_chain[p.0 as usize] || merged_into_chain[arg.0 as usize] {
                continue;
            }
            if (cfg.class_of)(m.val_ty(p)) != (cfg.class_of)(m.val_ty(arg))
                || (cfg.width_align_of)(m.val_ty(p)) != (cfg.width_align_of)(m.val_ty(arg))
            {
                continue;
            }
            // Ensure `arg` is not also passed to another param of `lp.header`
            if latch_args
                .iter()
                .enumerate()
                .any(|(j, &a)| j != pi && a == arg)
            {
                continue;
            }

            // Trace backward chain arg -> ... -> p within `lp.body` at depth `hdr_depth`
            let mut chain: Vec<ValueId> = vec![arg];
            let mut cur = arg;
            let mut valid = true;
            for _ in 0..16 {
                if cur == p {
                    break;
                }
                if merged_into_chain[cur.0 as usize] {
                    valid = false;
                    break;
                }
                // Intermediate/final updates must not be used outside the loop
                if val_uses[cur.0 as usize]
                    .iter()
                    .any(|&(ubb, _)| !lp.body.contains(&ubb))
                {
                    valid = false;
                    break;
                }
                let ValueOrigin::Inst(ciid) = m.values[cur.0 as usize].origin else {
                    valid = false;
                    break;
                };
                let Some(cbb) = inst_bb[ciid.0 as usize] else {
                    valid = false;
                    break;
                };
                // Never coalesce an update inside `lp.header` itself, because `lp.header`
                // holds the loop exit branch: overwriting `p` before that branch corrupts
                // `p` on the loop-exit path (e.g. `while j + STEP <= n`).
                if cbb == lp.header || !lp.body.contains(&cbb) || loop_depth[cbb.0 as usize] != hdr_depth {
                    valid = false;
                    break;
                }
                let prev_cand = match m.insts[ciid.0 as usize].op {
                    IrOp::Fma { c, .. }
                    | IrOp::Dot4U8I8 { acc: c, .. }
                    | IrOp::Dot4I8I8 { acc: c, .. } => Some(c),
                    IrOp::Binary { lhs, .. } => Some(lhs),
                    IrOp::ByteOffset { base, .. } | IrOp::PtrAdd { base, .. } => Some(base),
                    IrOp::Copy(src) => Some(src),
                    _ => None,
                };
                let Some(prev) = prev_cand else {
                    valid = false;
                    break;
                };
                if !need_alloc(prev)
                    || (cfg.class_of)(m.val_ty(prev)) != (cfg.class_of)(m.val_ty(p))
                    || (cfg.width_align_of)(m.val_ty(prev)) != (cfg.width_align_of)(m.val_ty(p))
                {
                    valid = false;
                    break;
                }
                let Some(pbb) = val_def_bb(prev) else {
                    valid = false;
                    break;
                };
                if !lp.body.contains(&pbb) {
                    valid = false;
                    break;
                }
                let cur_pos = val_def_pos(cur);
                let prev_pos = val_def_pos(prev);
                if prev_pos >= cur_pos {
                    valid = false;
                    break;
                }
                // `prev` must have NO uses inside `lp.body` after `cur_pos`!
                if val_uses[prev.0 as usize]
                    .iter()
                    .any(|&(ubb, upos)| lp.body.contains(&ubb) && upos > cur_pos)
                {
                    valid = false;
                    break;
                }
                if chain.contains(&prev) {
                    valid = false;
                    break;
                }
                chain.push(prev);
                cur = prev;
            }

            if valid && cur == p && chain.len() >= 2 {
                // Merge every member of `chain` into `p`!
                for &v in &chain {
                    merged_into_chain[v.0 as usize] = true;
                    coalesce_rep[v.0 as usize] = p;
                }
            }
        }
    }

    // Build sorted interval lists per RegClass (one merged interval per coalesced group!)
    let mut locs = vec![PhysLoc::None; n_vals];
    let mut num_spills = [0u32; 3];
    let mut used_regs: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    for (ci, class) in [RegClass::Scalar, RegClass::Vec, RegClass::Mask]
        .into_iter()
        .enumerate()
    {
        let avail_regs = cfg.regs(class);
        // Aggregate [start, end, weight] per representative
        let mut rep_start = iv_start.clone();
        let mut rep_end = iv_end.clone();
        let mut rep_weight = weight.clone();
        for v_idx in 0..n_vals {
            let v = ValueId(v_idx as u32);
            let rep = coalesce_rep[v_idx];
            if rep != v && iv_start[v_idx] != u32::MAX {
                let ri = rep.0 as usize;
                rep_start[ri] = rep_start[ri].min(iv_start[v_idx]);
                rep_end[ri] = rep_end[ri].max(iv_end[v_idx]);
                rep_weight[ri] = rep_weight[ri].saturating_add(weight[v_idx]);
            }
        }

        let mut intervals: Vec<Interval> = Vec::new();
        for v_idx in 0..n_vals {
            let v = ValueId(v_idx as u32);
            if coalesce_rep[v_idx] != v {
                continue;
            }
            if !need_alloc(v) || rep_start[v_idx] == u32::MAX {
                continue;
            }
            if (cfg.class_of)(m.val_ty(v)) != Some(class) {
                continue;
            }
            let (width, align) = (cfg.width_align_of)(m.val_ty(v));
            intervals.push(Interval {
                val: v,
                start: rep_start[v_idx],
                end: rep_end[v_idx],
                weight: rep_weight[v_idx],
                width: width.max(1),
                align: align.max(1),
                loc: PhysLoc::None,
            });
        }
        intervals.sort_by_key(|iv| (iv.start, iv.end, iv.val.0));

        // Pass A: Multi-width / alignment-aware linear-scan register assignment.
        // Evicted intervals are marked Spill(_, u32::MAX) and assigned non-overlapping
        // spill slots in Pass B below.
        let max_reg_id = avail_regs
            .iter()
            .copied()
            .max()
            .map(|r| r as usize + 1)
            .unwrap_or(0);
        let mut valid_reg = vec![false; max_reg_id];
        for &r in avail_regs {
            valid_reg[r as usize] = true;
        }
        let mut in_use = vec![false; max_reg_id];
        let mut active_regs: Vec<usize> = Vec::new(); // indices into `intervals`
        let mut used_set: HashSet<u16> = HashSet::new();

        let can_place = |base: u16, width: u16, align: u16, valid: &[bool], used: &[bool]| -> bool {
            if !base.is_multiple_of(align) {
                return false;
            }
            let b = base as usize;
            let w = width as usize;
            if b + w > valid.len() {
                return false;
            }
            (0..w).all(|k| valid[b + k] && !used[b + k])
        };

        for idx in 0..intervals.len() {
            let cur_start = intervals[idx].start;
            let cur_width = intervals[idx].width;
            let cur_align = intervals[idx].align;

            // Expire finished register intervals (end <= cur_start)
            let mut i = 0;
            while i < active_regs.len() {
                let a_idx = active_regs[i];
                if intervals[a_idx].end <= cur_start {
                    if let PhysLoc::Reg(_, r) = intervals[a_idx].loc {
                        let w = intervals[a_idx].width as usize;
                        for k in 0..w {
                            in_use[r as usize + k] = false;
                        }
                    }
                    active_regs.swap_remove(i);
                } else {
                    i += 1;
                }
            }

            let cur_val = intervals[idx].val;

            // Try to honor a coalescing hint first!
            let mut chosen_reg: Option<u16> = None;
            for &partner in &hints[cur_val.0 as usize] {
                if let PhysLoc::Reg(pc, pr) = locs[partner.0 as usize] {
                    if pc == class && can_place(pr, cur_width, cur_align, &valid_reg, &in_use) {
                        chosen_reg = Some(pr);
                        break;
                    }
                }
            }
            if chosen_reg.is_none() {
                // Pick lowest-index valid aligned register from `avail_regs` order
                if let Some(&r) = avail_regs
                    .iter()
                    .find(|&&r| can_place(r, cur_width, cur_align, &valid_reg, &in_use))
                {
                    chosen_reg = Some(r);
                }
            }

            if let Some(r) = chosen_reg {
                for k in 0..cur_width {
                    in_use[(r + k) as usize] = true;
                    used_set.insert(r + k);
                }
                intervals[idx].loc = PhysLoc::Reg(class, r);
                locs[cur_val.0 as usize] = PhysLoc::Reg(class, r);
                active_regs.push(idx);
            } else if cur_width == 1 && cur_align == 1 {
                // Fast path for 1-wide registers: evict single lowest-weight active interval
                let victim = active_regs.iter().enumerate().min_by_key(|&(_, &a_idx)| {
                    (intervals[a_idx].weight, std::cmp::Reverse(intervals[a_idx].end))
                });
                let cur_w = intervals[idx].weight;
                let cur_end = intervals[idx].end;
                let should_evict = victim.is_some_and(|(_, &v_idx)| {
                    intervals[v_idx].weight < cur_w
                        || (intervals[v_idx].weight == cur_w && intervals[v_idx].end > cur_end)
                });
                if should_evict {
                    let (act_pos, &v_idx) = victim.unwrap();
                    let PhysLoc::Reg(_, r) = intervals[v_idx].loc else {
                        unreachable!()
                    };
                    let v_val = intervals[v_idx].val;
                    let v_width = intervals[v_idx].width;
                    for k in 0..v_width {
                        in_use[(r + k) as usize] = false;
                    }
                    intervals[v_idx].loc = PhysLoc::Spill(class, u32::MAX);
                    locs[v_val.0 as usize] = PhysLoc::Spill(class, u32::MAX);
                    active_regs.swap_remove(act_pos);

                    in_use[r as usize] = true;
                    used_set.insert(r);
                    intervals[idx].loc = PhysLoc::Reg(class, r);
                    locs[cur_val.0 as usize] = PhysLoc::Reg(class, r);
                    active_regs.push(idx);
                } else {
                    intervals[idx].loc = PhysLoc::Spill(class, u32::MAX);
                    locs[cur_val.0 as usize] = PhysLoc::Spill(class, u32::MAX);
                }
            } else {
                // General multi-width eviction: find aligned window [r, r + cur_width) whose
                // conflicting active intervals all have strictly lower weight than `cur_w`.
                let cur_w = intervals[idx].weight;
                let mut best: Option<(u64, u64, u16)> = None; // (max_w, sum_w, base_r)
                for &r in avail_regs {
                    if !r.is_multiple_of(cur_align)
                        || (r as usize + cur_width as usize) > valid_reg.len()
                        || !(0..cur_width).all(|k| valid_reg[(r + k) as usize])
                    {
                        continue;
                    }
                    let mut max_vw = 0u64;
                    let mut sum_vw = 0u64;
                    let mut ok = true;
                    for &a_idx in &active_regs {
                        let PhysLoc::Reg(_, ar) = intervals[a_idx].loc else {
                            continue;
                        };
                        let aw = intervals[a_idx].width;
                        if ar < r + cur_width && r < ar + aw {
                            let vw = intervals[a_idx].weight;
                            if vw >= cur_w {
                                ok = false;
                                break;
                            }
                            max_vw = max_vw.max(vw);
                            sum_vw = sum_vw.saturating_add(vw);
                        }
                    }
                    if ok && best.is_none_or(|(bm, bs, _)| (max_vw, sum_vw) < (bm, bs)) {
                        best = Some((max_vw, sum_vw, r));
                    }
                }
                if let Some((_, _, r)) = best {
                    let mut i = 0;
                    while i < active_regs.len() {
                        let a_idx = active_regs[i];
                        if let PhysLoc::Reg(_, ar) = intervals[a_idx].loc {
                            let aw = intervals[a_idx].width;
                            if ar < r + cur_width && r < ar + aw {
                                for k in 0..aw {
                                    in_use[(ar + k) as usize] = false;
                                }
                                let v_val = intervals[a_idx].val;
                                intervals[a_idx].loc = PhysLoc::Spill(class, u32::MAX);
                                locs[v_val.0 as usize] = PhysLoc::Spill(class, u32::MAX);
                                active_regs.swap_remove(i);
                                continue;
                            }
                        }
                        i += 1;
                    }
                    for k in 0..cur_width {
                        in_use[(r + k) as usize] = true;
                        used_set.insert(r + k);
                    }
                    intervals[idx].loc = PhysLoc::Reg(class, r);
                    locs[cur_val.0 as usize] = PhysLoc::Reg(class, r);
                    active_regs.push(idx);
                } else {
                    intervals[idx].loc = PhysLoc::Spill(class, u32::MAX);
                    locs[cur_val.0 as usize] = PhysLoc::Spill(class, u32::MAX);
                }
            }
        }

        // Pass B: Interference-free spill-slot assignment over finalized spilled intervals
        // (already sorted by `start`, with zero evictions so slot reuse is 100% sound).
        let mut active_spills: Vec<(u32, u32)> = Vec::new(); // (end, slot)
        let mut free_spills: Vec<u32> = Vec::new();
        let mut next_spill = 0u32;
        for iv in &mut intervals {
            if !matches!(iv.loc, PhysLoc::Spill(_, _)) {
                continue;
            }
            let mut j = 0;
            while j < active_spills.len() {
                if active_spills[j].0 <= iv.start {
                    free_spills.push(active_spills[j].1);
                    active_spills.swap_remove(j);
                } else {
                    j += 1;
                }
            }
            let s = free_spills.pop().unwrap_or_else(|| {
                let s = next_spill;
                next_spill += 1;
                s
            });
            iv.loc = PhysLoc::Spill(class, s);
            locs[iv.val.0 as usize] = PhysLoc::Spill(class, s);
            active_spills.push((iv.end, s));
        }

        num_spills[ci] = next_spill;
        let mut ur: Vec<u16> = used_set.into_iter().collect();
        ur.sort_unstable();
        used_regs[ci] = ur;
    }

    // Propagate allocated locations from coalesced representatives to all chain members
    for v_idx in 0..n_vals {
        let rep = coalesce_rep[v_idx];
        if rep.0 as usize != v_idx {
            locs[v_idx] = locs[rep.0 as usize];
        }
    }

    RegAllocResult {
        locs,
        rpo,
        num_scalar_spills: num_spills[0],
        num_vec_spills: num_spills[1],
        num_mask_spills: num_spills[2],
        used_scalar_regs: std::mem::take(&mut used_regs[0]),
        used_vec_regs: std::mem::take(&mut used_regs[1]),
        used_mask_regs: std::mem::take(&mut used_regs[2]),
    }
}

/// Ordered move step produced by `resolve_parallel_copies`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyOp<T: Copy + Eq> {
    Move { dst: T, src: T },
    SaveToScratch { src: T },
    LoadFromScratch { dst: T },
}

/// Convert a set of simultaneous parallel assignments `dst[i] <- src[i]` into an ordered
/// sequence of sequential moves using at most one scratch register to break cycles.
///
/// Precondition: all `dst` entries in `copies` are distinct.
pub fn resolve_parallel_copies<T: Copy + Eq + std::hash::Hash>(
    copies: &[(T, T)],
) -> Vec<CopyOp<T>> {
    // Filter out no-op self-moves
    let mut pending: Vec<(T, T)> = copies
        .iter()
        .copied()
        .filter(|(d, s)| d != s)
        .collect();
    let mut out = Vec::with_capacity(pending.len() + 2);

    while !pending.is_empty() {
        // Find a copy (dst, src) whose `dst` is NOT read as any pending `src`
        let ready = pending
            .iter()
            .position(|&(d, _)| !pending.iter().any(|&(_, s)| s == d));
        if let Some(i) = ready {
            let (dst, src) = pending.swap_remove(i);
            out.push(CopyOp::Move { dst, src });
        } else {
            // Pure cycle: save pending[0].src -> scratch, resolve chain, then dst <- scratch
            let (first_dst, first_src) = pending.swap_remove(0);
            out.push(CopyOp::SaveToScratch { src: first_src });
            // Now `first_src` is free to be overwritten; any pending copy reading `first_src`
            // (there are none left because we removed it!) — wait: `first_dst` is read by the
            // next element in the cycle! Follow the cycle until we hit `dst == first_src`.
            let mut cur_free = first_src;
            loop {
                if let Some(pos) = pending.iter().position(|&(d, _)| d == cur_free) {
                    let (d, s) = pending.swap_remove(pos);
                    out.push(CopyOp::Move { dst: d, src: s });
                    cur_free = s;
                    if cur_free == first_dst {
                        break;
                    }
                } else {
                    break;
                }
            }
            out.push(CopyOp::LoadFromScratch { dst: first_dst });
        }
    }

    out
}
