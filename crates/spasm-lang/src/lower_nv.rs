//! IR-based `.spcl` -> NVIDIA Turing (`sm_75`) SASS lowering.
//!
//! Consumes the shared optimized SSA IR (`ir.rs` + `opt.rs`) and multi-width linear-scan
//! register allocator (`regalloc.rs`), emitting `.spasm` Turing `sm_75` SASS text that
//! assembles via `spasm_isa::nv::asm` with automatic stall-count & dependency-barrier
//! scheduling.
//!
//! Warp / Register conventions (Warp32, `W = 32`):
//! - `R0`:     `lane_id` (`0..31`, loaded via `S2R R0, SR_LANEID` when needed).
//! - `R1`:     `wave_id` (`SR_TID.X >> 5`, when `num_waves > 1` and `wave_id()` is used).
//! - `R2`:     `gid.x` (`SR_CTAID.X`, when used).
//! - `R3`:     `gid.y` (`SR_CTAID.Y`, when used).
//! - `R4`:     `gid.z` (`SR_CTAID.Z`, when used).
//! - `R5`:     internal scratch GPR (`t5`).
//! - `R6:R7`:  even-aligned internal scratch 64-bit pair (`t6`, `t7`).
//! - `R8:R9`:  even-aligned internal scratch 64-bit pair (`t8`, `t9`, global mem address).
//! - `R10:R11`: even-aligned internal scratch 64-bit pair (`t10`, `t11`).
//! - `R12:R15`: 4-aligned internal scratch quad (`t12..t15`, `VStore4` pack & `Lut16B8`).
//! - `R16..R247`: linear-scan allocated GPRs (1-reg scalars/vecs/masks, 2-aligned 64-bit
//!   pairs for `ptr`/`u64`/`i64`, 4-aligned quads for `vload4`/`vstore4`).
//! - `P0`, `P1`, `P2`: scratch predicates.

use crate::ast::{BinOp, ScalarType, Span, UnOp};
use crate::ir::*;
use crate::opt;
use crate::regalloc::{self, CopyOp, PhysLoc, RegAllocConfig, RegAllocResult, RegClass};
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

fn nv_class_of(ty: IrType) -> Option<RegClass> {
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

struct NvFolds {
    skip_alloc: Vec<bool>,
    /// Zero-cost aliases (`Ptr->Ptr Cast`, `BitcastU32`, `BitcastF32`, `Splat`).
    folded_alias: HashMap<ValueId, ValueId>,
    /// Folded `Extract { src: quad, idx }` -> `(quad_val, lane_idx)`.
    folded_quad_extract: HashMap<ValueId, (ValueId, u8)>,
    /// Folded `PtrAdd`/`ByteOffset` with constant byte offset in `-0x7f_0000..=0x7f_0000`.
    folded_ptr: HashMap<ValueId, (ValueId, i32)>,
}

fn analyze_nv_folds(m: &IrModule) -> NvFolds {
    let n_vals = m.values.len();
    let rpo = m.rpo_blocks();
    let mut skip_alloc = vec![false; n_vals];
    let mut folded_alias: HashMap<ValueId, ValueId> = HashMap::new();
    let mut folded_quad_extract: HashMap<ValueId, (ValueId, u8)> = HashMap::new();
    let mut folded_ptr: HashMap<ValueId, (ValueId, i32)> = HashMap::new();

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

    // 1) Skip allocation for constants, HW IDs, params, undef, quad extracts, and aliases
    //    (including `Splat(s)` since scalars and vectors share the unified GPR file on NVIDIA!).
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
                | IrOp::Param(_)
                | IrOp::Gid(_)
                | IrOp::Gdim(_)
                | IrOp::LaneId
                | IrOp::WaveId => {
                    skip_alloc[r] = true;
                }
                IrOp::Extract { src, idx }
                    if matches!(m.val_ty(src), IrType::Quad(_)) && !in_asm[r] =>
                {
                    skip_alloc[r] = true;
                    folded_quad_extract.insert(res, (src, idx));
                }
                IrOp::Cast { src, to }
                    if to.is_ptr() && m.val_ty(src).is_ptr() && !in_asm[r] =>
                {
                    skip_alloc[r] = true;
                    folded_alias.insert(res, src);
                }
                IrOp::BitcastU32(src) | IrOp::BitcastF32(src) | IrOp::Splat(src) if !in_asm[r] => {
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

    NvFolds {
        skip_alloc,
        folded_alias,
        folded_quad_extract,
        folded_ptr,
    }
}

fn emit_nv_from_ir(m: &IrModule) -> Result<String, LangError> {
    let folds = analyze_nv_folds(m);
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

    // Unified allocatable GPR pool: R16..R247 (232 GPRs; leaves R0..R15 fixed/scratch and
    // respects Turing's 255-reg ceiling + 2 HW reserved GPRs).
    let gpr_pool: Vec<u16> = (16u16..248u16).collect();
    let cfg = RegAllocConfig {
        scalar_regs: &[],
        vec_regs: &gpr_pool,
        mask_regs: &[],
        class_of: nv_class_of,
        width_align_of: nv_width_align_of,
    };
    let ra = regalloc::allocate(m, &cfg, &folds.skip_alloc);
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
        out: String::with_capacity(4096),
        next_lbl: 0,
        asm_inout_locs: HashMap::new(),
    };

    emitter.raw(format!("; compiled from .spcl kernel `{}`", m.kernel_name));
    emitter.raw(".arch sm75");
    if m.lds_bytes > 0 {
        emitter.raw(format!(".lds {}", m.lds_bytes));
    }
    if m.kernarg_size > 0 {
        emitter.raw(format!(".kernarg {}", m.kernarg_size));
    }

    // Prologue: load requested hardware IDs into fixed GPRs R0..R4.
    if uses_lane_id {
        emitter.line("S2R R0, SR_LANEID");
    }
    if m.num_waves > 1 && uses_wave_id {
        emitter.line("S2R R1, SR_TID.X");
        emitter.line("SHF.R.U32.W R1, R1, 5, RZ");
    }
    if uses_gid[0] {
        emitter.line("S2R R2, SR_CTAID.X");
    }
    if uses_gid[1] {
        emitter.line("S2R R3, SR_CTAID.Y");
    }
    if uses_gid[2] {
        emitter.line("S2R R4, SR_CTAID.Z");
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
    out: String,
    next_lbl: u32,
    asm_inout_locs: HashMap<(ValueId, u8), (bool, u8)>, // (is_64, base_reg)
}

impl<'a> NvEmitter<'a> {
    fn raw(&mut self, s: impl AsRef<str>) {
        let _ = writeln!(self.out, "{}", s.as_ref());
    }

    fn line(&mut self, s: impl AsRef<str>) {
        let _ = writeln!(self.out, "    {}", s.as_ref());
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

    /// Return a 32-bit ALU operand token (`R<n>`, `RZ`, `c[0][off]`, or `0x...`) usable in `src1`
    /// of SM75 ALU instructions.
    fn alu_src32(&mut self, v: ValueId) -> String {
        let v = self.resolve_alias(v);
        if let Some(&(q, idx)) = self.folds.folded_quad_extract.get(&v) {
            let base = self.dst_quad(q);
            return format!("R{}", base + idx);
        }
        if let PhysLoc::Reg(RegClass::Vec, r) = self.ra.locs[v.0 as usize] {
            return format!("R{r}");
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
                        "R1".to_owned()
                    } else {
                        "RZ".to_owned()
                    }
                }
                IrOp::Gid(0) => "R2".to_owned(),
                IrOp::Gid(1) => "R3".to_owned(),
                IrOp::Gid(2) => "R4".to_owned(),
                ref op => panic!("unexpected unallocated 32-bit value v{} ({op:?})", v.0),
            },
            ValueOrigin::BlockParam { .. } => {
                panic!("block param v{} missing GPR allocation", v.0)
            }
        }
    }

    /// Materialize a 32-bit value into a GPR (`R0..R247` or `RZ` = 255), using `scratch` if needed.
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

    /// Materialize a 64-bit value (Ptr / U64 / I64) into an even-aligned GPR pair, using `scratch_even`
    /// (`scratch_even` and `scratch_even + 1`) if not already in a GPR pair.
    fn get_r64(&mut self, v: ValueId, scratch_even: u8) -> u8 {
        debug_assert!(scratch_even % 2 == 0);
        let v = self.resolve_alias(v);
        if let PhysLoc::Reg(RegClass::Vec, r) = self.ra.locs[v.0 as usize] {
            debug_assert!(r % 2 == 0);
            return r as u8;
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
                panic!("64-bit block param v{} missing GPR allocation", v.0)
            }
        }
    }

    /// Resolve a memory pointer into `(even_pair_reg, signed_byte_disp)`.
    fn get_mem_ptr(&mut self, ptr: ValueId, scratch_even: u8) -> (u8, i32) {
        let ptr = self.resolve_alias(ptr);
        if let Some(&(base, disp)) = self.folds.folded_ptr.get(&ptr) {
            let p = self.get_r64(base, scratch_even);
            return (p, disp);
        }
        let p = self.get_r64(ptr, scratch_even);
        (p, 0)
    }

    fn fmt_reg(r: u8) -> String {
        if r == 255 {
            "RZ".to_owned()
        } else {
            format!("R{r}")
        }
    }

    fn fmt_mem64(addr_reg: u8, off: i32) -> String {
        if off > 0 {
            format!("[R{addr_reg}.64 + 0x{off:x}]")
        } else if off < 0 {
            format!("[R{addr_reg}.64 - 0x{:x}]", (-off) as u32)
        } else {
            format!("[R{addr_reg}.64]")
        }
    }

    fn fmt_mem32(addr_reg: u8, off: u32) -> String {
        if off > 0 {
            format!("[{} + 0x{off:x}]", Self::fmt_reg(addr_reg))
        } else {
            format!("[{}]", Self::fmt_reg(addr_reg))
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
    /// `fb` for masked-off lanes using `P0` (which holds `mask != 0`).
    fn emit_widen_half(&mut self, dst: u8, elem: ScalarType, masked_fb: Option<ValueId>) {
        match elem {
            ScalarType::F16 => {
                self.line(format!("F2F.F32.F16.RN R{dst}, R{dst}"));
            }
            ScalarType::BF16 => {
                self.line(format!("SHF.L.U32.W R{dst}, R{dst}, 16, RZ"));
            }
            _ => return,
        }
        if let Some(fb) = masked_fb {
            if !self.is_zero_const(fb) {
                let fb_tok = self.alu_src32(fb);
                self.line(format!("SEL R{dst}, R{dst}, {fb_tok}, P0"));
            }
        }
    }

    /// Pack 4 values into a 4-aligned quad (either reusing them directly if already contiguous
    /// and 4-aligned, or copying into `R12..R15`).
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
            self.line(format!("MOV R{}, {tok}", 12 + i as u8));
        }
        12
    }

    fn emit_edge_copies(&mut self, target: BlockId, args: &[ValueId]) {
        let params = self.m.blocks[target.0 as usize].params.clone();
        debug_assert_eq!(params.len(), args.len());
        let mut reg_copies: Vec<(u8, u8)> = Vec::new();
        let mut non_reg_copies: Vec<(ValueId, ValueId)> = Vec::new();

        for (&param, &arg) in params.iter().zip(args.iter()) {
            let ty = self.m.val_ty(param);
            if nv_class_of(ty).is_none() || self.folds.skip_alloc[param.0 as usize] {
                continue;
            }
            let rarg = self.resolve_alias(arg);
            if is_64bit_ty(ty) {
                let dst_p = self.dst_r64(param);
                if let PhysLoc::Reg(RegClass::Vec, src_p) = self.ra.locs[rarg.0 as usize] {
                    reg_copies.push((dst_p, src_p as u8));
                    reg_copies.push((dst_p + 1, src_p as u8 + 1));
                } else {
                    non_reg_copies.push((param, rarg));
                }
            } else if matches!(ty, IrType::Quad(_)) {
                let dst_q = self.dst_quad(param);
                if let PhysLoc::Reg(RegClass::Vec, src_q) = self.ra.locs[rarg.0 as usize] {
                    for k in 0..4u8 {
                        reg_copies.push((dst_q + k, src_q as u8 + k));
                    }
                } else {
                    non_reg_copies.push((param, rarg));
                }
            } else {
                let dst_r = self.dst_r32(param);
                if let Some(&(q, idx)) = self.folds.folded_quad_extract.get(&rarg) {
                    reg_copies.push((dst_r, self.dst_quad(q) + idx));
                } else if let PhysLoc::Reg(RegClass::Vec, src_r) = self.ra.locs[rarg.0 as usize] {
                    reg_copies.push((dst_r, src_r as u8));
                } else {
                    non_reg_copies.push((param, rarg));
                }
            }
        }

        for op in regalloc::resolve_parallel_copies(&reg_copies) {
            match op {
                CopyOp::Move { dst, src } => self.line(format!("MOV R{dst}, R{src}")),
                CopyOp::SaveToScratch { src } => self.line(format!("MOV R5, R{src}")),
                CopyOp::LoadFromScratch { dst } => self.line(format!("MOV R{dst}, R5")),
            }
        }

        for (param, arg) in non_reg_copies {
            let ty = self.m.val_ty(param);
            if is_64bit_ty(ty) {
                let dst_p = self.dst_r64(param);
                let src_p = self.get_r64(arg, dst_p);
                if src_p != dst_p {
                    self.line(format!("MOV R{dst_p}, R{src_p}"));
                    self.line(format!("MOV R{}, R{}", dst_p + 1, src_p + 1));
                }
            } else {
                let dst_r = self.dst_r32(param);
                let tok = self.alu_src32(arg);
                if tok != format!("R{dst_r}") {
                    self.line(format!("MOV R{dst_r}, {tok}"));
                }
            }
        }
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
                let rc = self.get_r32(cond, 5);
                self.line(format!("ISETP.NE.U32.AND P0, PT, {}, RZ, PT", Self::fmt_reg(rc)));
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
            | IrOp::Param(_)
            | IrOp::Gid(_)
            | IrOp::Gdim(_)
            | IrOp::LaneId
            | IrOp::WaveId => {}

            IrOp::Copy(src) | IrOp::BitcastU32(src) | IrOp::BitcastF32(src) | IrOp::Splat(src) => {
                let dst = res.unwrap();
                let ty = self.m.val_ty(dst);
                if is_64bit_ty(ty) {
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
                let d = self.dst_r32(dst);
                let rs = self.get_r32(src, 5);
                let sr = Self::fmt_reg(rs);
                match (op, ty) {
                    (UnOp::Neg, IrType::Scalar(ScalarType::F32) | IrType::Vec(ScalarType::F32)) => {
                        self.line(format!("LOP3 R{d}, {sr}, 0x80000000, RZ, 0x3c"));
                    }
                    (UnOp::Neg, IrType::Scalar(ScalarType::I32) | IrType::Vec(ScalarType::I32)) => {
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
                let rc = self.get_r32(cond, 5);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rc)
                ));
                if is_64bit_ty(ty) {
                    let rt = self.get_r64(t, 6);
                    let rf = self.get_r64(f, 8);
                    let d = self.dst_r64(dst);
                    if d == rt || d == rf {
                        self.line(format!("SEL R10, R{rt}, R{rf}, P0"));
                        self.line(format!("SEL R11, R{}, R{}, P0", rt + 1, rf + 1));
                        self.line(format!("MOV R{d}, R10"));
                        self.line(format!("MOV R{}, R11", d + 1));
                    } else {
                        self.line(format!("SEL R{d}, R{rt}, R{rf}, P0"));
                        self.line(format!("SEL R{}, R{}, R{}, P0", d + 1, rt + 1, rf + 1));
                    }
                } else {
                    let rt = self.get_r32(t, 6);
                    let ft = self.alu_src32(f);
                    let d = self.dst_r32(dst);
                    self.line(format!("SEL R{d}, {}, {ft}, P0", Self::fmt_reg(rt)));
                }
            }

            IrOp::Fma { a, b, c } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 5);
                let rb = self.alu_src32(b);
                let rc = self.get_r32(c, 6);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "FFMA R{d}, {}, {rb}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rc)
                ));
            }

            IrOp::Dot4U8I8 { a, b, acc } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 5);
                let rb = self.get_r32(b, 6);
                let rc = self.get_r32(acc, 7);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "IDP4A.U8.S8 R{d}, {}, {}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rb),
                    Self::fmt_reg(rc)
                ));
            }

            IrOp::Dot4I8I8 { a, b, acc } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 5);
                let rb = self.get_r32(b, 6);
                let rc = self.get_r32(acc, 7);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "IDP4A.S8.S8 R{d}, {}, {}, {}",
                    Self::fmt_reg(ra),
                    Self::fmt_reg(rb),
                    Self::fmt_reg(rc)
                ));
            }

            IrOp::Lut16B8 { lut, idx } => {
                let dst = res.unwrap();
                let rl = self.get_r32(lut, 5);
                let ri = self.get_r32(idx, 6);
                let d = self.dst_r32(dst);
                // Broadcast the 16-byte LUT from lanes 0..3 into R12..R15.
                self.line(format!("SHFL.IDX R12, {}, 0, 0x1f", Self::fmt_reg(rl)));
                self.line(format!("SHFL.IDX R13, {}, 1, 0x1f", Self::fmt_reg(rl)));
                self.line(format!("SHFL.IDX R14, {}, 2, 0x1f", Self::fmt_reg(rl)));
                self.line(format!("SHFL.IDX R15, {}, 3, 0x1f", Self::fmt_reg(rl)));
                // Pack 4 low-3-bit byte indices into 16-bit PRMT selector in R7:
                //   nibble0 = idx[2:0], nibble1 = idx[10:8] << 4,
                //   nibble2 = idx[18:16] << 8, nibble3 = idx[26:24] << 12.
                let ir = Self::fmt_reg(ri);
                self.line(format!("LOP3 R7, {ir}, 0x7, RZ, 0xc0"));
                self.line(format!("SHF.R.U32.W R8, {ir}, 4, RZ"));
                self.line("LOP3 R8, R8, 0x70, RZ, 0xc0");
                self.line("LOP3 R7, R7, R8, RZ, 0xfc");
                self.line(format!("SHF.R.U32.W R8, {ir}, 8, RZ"));
                self.line("LOP3 R8, R8, 0x700, RZ, 0xc0");
                self.line("LOP3 R7, R7, R8, RZ, 0xfc");
                self.line(format!("SHF.R.U32.W R8, {ir}, 12, RZ"));
                self.line("LOP3 R8, R8, 0x7000, RZ, 0xc0");
                self.line("LOP3 R7, R7, R8, RZ, 0xfc");
                // Permute low 8 bytes (R12..R13) and high 8 bytes (R14..R15).
                self.line("PRMT R8, R12, R7, R13");
                self.line("PRMT R9, R14, R7, R15");
                // Build per-byte select mask from bit 3 of each index byte:
                //   (idx & 0x08080808) >> 3 gives 0x00/0x01 per byte; * 0xff gives 0x00/0xff.
                self.line(format!("LOP3 R10, {ir}, 0x08080808, RZ, 0xc0"));
                self.line("SHF.R.U32.W R10, R10, 3, RZ");
                self.line("IMAD R10, R10, 0xff, RZ");
                // Blend: (R10 & R9) | (~R10 & R8) => LOP3 LUT 0xCA (A=R10, B=R9, C=R8)
                self.line(format!("LOP3 R{d}, R10, R9, R8, 0xca"));
            }

            IrOp::VPerm { src, idx } => {
                let dst = res.unwrap();
                let rs = self.get_r32(src, 5);
                let ri = self.get_r32(idx, 6);
                let d = self.dst_r32(dst);
                self.line(format!("LOP3 R7, {}, 0x1f, RZ, 0xc0", Self::fmt_reg(ri)));
                self.line(format!("SHFL.IDX R{d}, {}, R7, 0x1f", Self::fmt_reg(rs)));
            }

            IrOp::Min { a, b } | IrOp::Max { a, b } => {
                let is_max = matches!(inst.op, IrOp::Max { .. });
                let dst = res.unwrap();
                let elem = match self.m.val_ty(dst) {
                    IrType::Scalar(s) | IrType::Vec(s) => s,
                    _ => unreachable!(),
                };
                let ra = self.get_r32(a, 5);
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

            IrOp::MulWide { a, b } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 5);
                let bt = self.alu_src32(b);
                let d = self.dst_r64(dst);
                self.line(format!(
                    "IMAD.WIDE.U32 R{d}, {}, {bt}, RZ",
                    Self::fmt_reg(ra)
                ));
            }

            IrOp::MulHi { a, b } => {
                let dst = res.unwrap();
                let ra = self.get_r32(a, 5);
                let bt = self.alu_src32(b);
                let d = self.dst_r32(dst);
                self.line(format!("IMAD.WIDE.U32 R6, {}, {bt}, RZ", Self::fmt_reg(ra)));
                self.line(format!("MOV R{d}, R7"));
            }

            IrOp::IsNull(ptr) => {
                let dst = res.unwrap();
                let p = self.get_r64(ptr, 6);
                let d = self.dst_r32(dst);
                self.line(format!("LOP3 R5, R{p}, R{}, RZ, 0xfc", p + 1));
                self.line("ISETP.EQ.U32.AND P0, PT, R5, RZ, PT");
                self.line(format!("SEL R{d}, RZ, 1, !P0"));
            }

            IrOp::UnaryMath { op, src } => {
                let dst = res.unwrap();
                let rs = self.get_r32(src, 5);
                let d = self.dst_r32(dst);
                let sr = Self::fmt_reg(rs);
                match op {
                    MathOp::Sqrt => self.line(format!("MUFU.SQRT R{d}, {sr}")),
                    MathOp::Rsqrt => self.line(format!("MUFU.RSQ R{d}, {sr}")),
                    MathOp::Rcp => self.line(format!("MUFU.RCP R{d}, {sr}")),
                    MathOp::Abs => self.line(format!("LOP3 R{d}, {sr}, 0x7fffffff, RZ, 0xc0")),
                    MathOp::Exp2 => self.line(format!("MUFU.EX2 R{d}, {sr}")),
                    MathOp::Exp => {
                        // exp(x) = exp2(x * log2(e))
                        self.line(format!("FMUL R5, {sr}, 0x3fb8aa3b"));
                        self.line(format!("MUFU.EX2 R{d}, R5"));
                    }
                    MathOp::Log2 => self.line(format!("MUFU.LG2 R{d}, {sr}")),
                    MathOp::Tanh => self.line(format!("MUFU.TANH R{d}, {sr}")),
                    MathOp::Sin => {
                        // Cody-Waite range reduction into [-0.5, 0.5] turns before MUFU.SIN:
                        //   k = round(x / (2*pi))
                        //   r = fma(k, two_pi_hi - 2*pi, fma(k, -two_pi_hi, x))
                        //   t = r / (2*pi)
                        self.line(format!("FMUL R6, {sr}, 0x3e22f983"));
                        self.line("FRND.F32.RN R6, R6");
                        self.line(format!("FFMA R5, R6, 0xc0c90fdb, {sr}"));
                        self.line("FFMA R5, R6, 0x343bbd2e, R5");
                        self.line("FMUL R5, R5, 0x3e22f983");
                        self.line(format!("MUFU.SIN R{d}, R5"));
                    }
                    MathOp::Cos => {
                        self.line(format!("FMUL R6, {sr}, 0x3e22f983"));
                        self.line("FRND.F32.RN R6, R6");
                        self.line(format!("FFMA R5, R6, 0xc0c90fdb, {sr}"));
                        self.line("FFMA R5, R6, 0x343bbd2e, R5");
                        self.line("FMUL R5, R5, 0x3e22f983");
                        self.line(format!("MUFU.COS R{d}, R5"));
                    }
                    MathOp::Floor => self.line(format!("FRND.F32.RM R{d}, {sr}")),
                    MathOp::Ceil => self.line(format!("FRND.F32.RP R{d}, {sr}")),
                    MathOp::Trunc => self.line(format!("FRND.F32.RZ R{d}, {sr}")),
                }
            }

            IrOp::Reduce { op, src } => {
                let dst = res.unwrap();
                let IrType::Vec(elem) = self.m.val_ty(src) else {
                    unreachable!()
                };
                let rs = self.get_r32(src, 5);
                let d = self.dst_r32(dst);
                if rs != 5 {
                    self.line(format!("MOV R5, {}", Self::fmt_reg(rs)));
                }
                for &lane_xor in &[16u32, 8, 4, 2, 1] {
                    self.line(format!("SHFL.BFLY R6, R5, {lane_xor}, 0x1f"));
                    let out_r = if lane_xor == 1 { d } else { 5 };
                    match (op, elem) {
                        (ReduceOp::Sum, ScalarType::F32) => {
                            self.line(format!("FADD R{out_r}, R5, R6"));
                        }
                        (ReduceOp::Sum, _) => {
                            self.line(format!("IADD3 R{out_r}, R5, R6, RZ"));
                        }
                        (ReduceOp::Max, ScalarType::F32) => {
                            self.line(format!("FMNMX R{out_r}, R5, R6, !PT"));
                        }
                        (ReduceOp::Min, ScalarType::F32) => {
                            self.line(format!("FMNMX R{out_r}, R5, R6, PT"));
                        }
                        (ReduceOp::Max, ScalarType::I32) => {
                            self.line(format!("IMNMX.S32 R{out_r}, R5, R6, !PT"));
                        }
                        (ReduceOp::Min, ScalarType::I32) => {
                            self.line(format!("IMNMX.S32 R{out_r}, R5, R6, PT"));
                        }
                        (ReduceOp::Max, ScalarType::U32) => {
                            self.line(format!("IMNMX.U32 R{out_r}, R5, R6, !PT"));
                        }
                        (ReduceOp::Min, ScalarType::U32) => {
                            self.line(format!("IMNMX.U32 R{out_r}, R5, R6, PT"));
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
            }

            IrOp::WaveShuffleXor { src, mask } => {
                let dst = res.unwrap();
                let rs = self.get_r32(src, 5);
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
                let rm = self.get_r32(mask, 5);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                self.line("VOTE.ANY RZ, P1, P0");
                self.line(format!("SEL R{d}, RZ, 1, !P1"));
            }

            IrOp::MaskCount(mask) => {
                let dst = res.unwrap();
                let rm = self.get_r32(mask, 5);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                self.line("VOTE.ANY R5, PT, P0");
                self.line(format!("POPC R{d}, R5"));
            }

            IrOp::MaskPrefixCount(mask) => {
                let dst = res.unwrap();
                let rm = self.get_r32(mask, 5);
                let d = self.dst_r32(dst);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                self.line("VOTE.ANY R5, PT, P0");
                // lanemask_lt = (1 << lane_id) - 1
                self.line("MOV R6, 1");
                self.line("SHF.L.U32.W R6, R6, R0, RZ");
                self.line("IADD3 R6, R6, 0xffffffff, RZ");
                self.line("LOP3 R5, R5, R6, RZ, 0xc0");
                self.line(format!("POPC R{d}, R5"));
            }

            // ---- Global memory ----
            IrOp::Load { ptr, elem } => {
                let dst = res.unwrap();
                let (p, off) = self.get_mem_ptr(ptr, 8);
                let mem = Self::fmt_mem64(p, off);
                let suf = ldg_suffix(elem);
                if elem.is_64bit() {
                    let d = self.dst_r64(dst);
                    self.line(format!("LDG.E.{suf}.SYS R{d}, {mem}"));
                } else {
                    let d = self.dst_r32(dst);
                    self.line(format!("LDG.E.{suf}.SYS R{d}, {mem}"));
                    self.emit_widen_half(d, elem, None);
                }
            }

            IrOp::Store { ptr, val, elem } => {
                let (p, off) = self.get_mem_ptr(ptr, 8);
                let mem = Self::fmt_mem64(p, off);
                let suf = stg_suffix(elem);
                self.line("ISETP.EQ.U32.AND P0, PT, R0, RZ, PT");
                if elem.is_64bit() {
                    let sv = self.get_r64(val, 6);
                    self.line(format!("@P0 STG.E.{suf}.SYS {mem}, R{sv}"));
                } else {
                    let sv = self.get_r32(val, 6);
                    let sv = self.emit_narrow_half(sv, elem, 5);
                    self.line(format!("@P0 STG.E.{suf}.SYS {mem}, {}", Self::fmt_reg(sv)));
                }
            }

            IrOp::VLoad { ptr, elem } => {
                let dst = res.unwrap();
                let (p, off) = self.get_mem_ptr(ptr, 6);
                let stride = elem.size_bytes();
                self.line(format!("IMAD.WIDE.U32 R8, R0, {stride}, R{p}"));
                let d = self.dst_r32(dst);
                let suf = ldg_suffix(elem);
                self.line(format!("LDG.E.{suf}.SYS R{d}, {}", Self::fmt_mem64(8, off)));
                self.emit_widen_half(d, elem, None);
            }

            IrOp::VLoadMasked {
                ptr,
                mask,
                fb,
                elem,
            } => {
                let dst = res.unwrap();
                let (p, off) = self.get_mem_ptr(ptr, 6);
                let stride = elem.size_bytes();
                self.line(format!("IMAD.WIDE.U32 R8, R0, {stride}, R{p}"));
                let rm = self.get_r32(mask, 5);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let d = self.dst_r32(dst);
                if elem.is_half() {
                    self.line(format!("MOV R{d}, RZ"));
                } else {
                    let fb_tok = self.alu_src32(fb);
                    self.line(format!("MOV R{d}, {fb_tok}"));
                }
                let suf = ldg_suffix(elem);
                self.line(format!(
                    "@P0 LDG.E.{suf}.SYS R{d}, {}",
                    Self::fmt_mem64(8, off)
                ));
                self.emit_widen_half(d, elem, Some(fb));
            }

            IrOp::VGatherMasked {
                ptr,
                off: v_off,
                mask,
                fb,
                elem,
            } => {
                let dst = res.unwrap();
                let (p, imm_off) = self.get_mem_ptr(ptr, 6);
                let vo = self.get_r32(v_off, 5);
                self.line(format!(
                    "IMAD.WIDE.U32 R8, {}, 1, R{p}",
                    Self::fmt_reg(vo)
                ));
                let rm = self.get_r32(mask, 5);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let d = self.dst_r32(dst);
                if elem.is_half() {
                    self.line(format!("MOV R{d}, RZ"));
                } else {
                    let fb_tok = self.alu_src32(fb);
                    self.line(format!("MOV R{d}, {fb_tok}"));
                }
                let suf = ldg_suffix(elem);
                self.line(format!(
                    "@P0 LDG.E.{suf}.SYS R{d}, {}",
                    Self::fmt_mem64(8, imm_off)
                ));
                self.emit_widen_half(d, elem, Some(fb));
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
                let (p, imm_off) = self.get_mem_ptr(ptr, 6);
                let vlo = self.get_r32(off_lo, 5);
                let vhi = self.get_r32(off_hi, 10);
                self.line(format!("IADD3 R8, P1, R{p}, {}, RZ", Self::fmt_reg(vlo)));
                self.line(format!(
                    "IADD3.X R9, R{}, {}, RZ, P1",
                    p + 1,
                    Self::fmt_reg(vhi)
                ));
                let rm = self.get_r32(mask, 5);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let d = self.dst_r32(dst);
                if elem.is_half() {
                    self.line(format!("MOV R{d}, RZ"));
                } else {
                    let fb_tok = self.alu_src32(fb);
                    self.line(format!("MOV R{d}, {fb_tok}"));
                }
                let suf = ldg_suffix(elem);
                self.line(format!(
                    "@P0 LDG.E.{suf}.SYS R{d}, {}",
                    Self::fmt_mem64(8, imm_off)
                ));
                self.emit_widen_half(d, elem, Some(fb));
            }

            IrOp::VStore { ptr, val, elem } => {
                let (p, off) = self.get_mem_ptr(ptr, 6);
                let stride = elem.size_bytes();
                self.line(format!("IMAD.WIDE.U32 R8, R0, {stride}, R{p}"));
                let vv = self.get_r32(val, 10);
                let sv = self.emit_narrow_half(vv, elem, 5);
                let suf = stg_suffix(elem);
                self.line(format!(
                    "STG.E.{suf}.SYS {}, {}",
                    Self::fmt_mem64(8, off),
                    Self::fmt_reg(sv)
                ));
            }

            IrOp::VStoreMasked {
                ptr,
                val,
                mask,
                elem,
            } => {
                let (p, off) = self.get_mem_ptr(ptr, 6);
                let stride = elem.size_bytes();
                self.line(format!("IMAD.WIDE.U32 R8, R0, {stride}, R{p}"));
                let vv = self.get_r32(val, 10);
                let sv = self.emit_narrow_half(vv, elem, 5);
                let rm = self.get_r32(mask, 11);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let suf = stg_suffix(elem);
                self.line(format!(
                    "@P0 STG.E.{suf}.SYS {}, {}",
                    Self::fmt_mem64(8, off),
                    Self::fmt_reg(sv)
                ));
            }

            IrOp::VScatterMasked {
                ptr,
                off: v_off,
                val,
                mask,
                elem,
            } => {
                let (p, imm_off) = self.get_mem_ptr(ptr, 6);
                let vo = self.get_r32(v_off, 5);
                self.line(format!(
                    "IMAD.WIDE.U32 R8, {}, 1, R{p}",
                    Self::fmt_reg(vo)
                ));
                let vv = self.get_r32(val, 10);
                let sv = self.emit_narrow_half(vv, elem, 5);
                let rm = self.get_r32(mask, 11);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let suf = stg_suffix(elem);
                self.line(format!(
                    "@P0 STG.E.{suf}.SYS {}, {}",
                    Self::fmt_mem64(8, imm_off),
                    Self::fmt_reg(sv)
                ));
            }

            IrOp::VScatterMaskedWide {
                ptr,
                off_lo,
                off_hi,
                val,
                mask,
                elem,
            } => {
                let (p, imm_off) = self.get_mem_ptr(ptr, 6);
                let vlo = self.get_r32(off_lo, 5);
                let vhi = self.get_r32(off_hi, 10);
                self.line(format!("IADD3 R8, P1, R{p}, {}, RZ", Self::fmt_reg(vlo)));
                self.line(format!(
                    "IADD3.X R9, R{}, {}, RZ, P1",
                    p + 1,
                    Self::fmt_reg(vhi)
                ));
                let vv = self.get_r32(val, 10);
                let sv = self.emit_narrow_half(vv, elem, 5);
                let rm = self.get_r32(mask, 11);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let suf = stg_suffix(elem);
                self.line(format!(
                    "@P0 STG.E.{suf}.SYS {}, {}",
                    Self::fmt_mem64(8, imm_off),
                    Self::fmt_reg(sv)
                ));
            }

            IrOp::VLoad4 { ptr, .. } => {
                let dst = res.unwrap();
                let (p, off) = self.get_mem_ptr(ptr, 6);
                self.line(format!("IMAD.WIDE.U32 R8, R0, 16, R{p}"));
                let base = self.dst_quad(dst);
                self.line(format!(
                    "LDG.E.128.SYS R{base}, {}",
                    Self::fmt_mem64(8, off)
                ));
            }

            IrOp::VLoad4Masked { ptr, mask, fb, .. } => {
                let dst = res.unwrap();
                let (p, off) = self.get_mem_ptr(ptr, 6);
                self.line(format!("IMAD.WIDE.U32 R8, R0, 16, R{p}"));
                let rm = self.get_r32(mask, 5);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let fb_tok = self.alu_src32(fb);
                let base = self.dst_quad(dst);
                for k in 0..4u8 {
                    self.line(format!("MOV R{}, {fb_tok}", base + k));
                }
                self.line(format!(
                    "@P0 LDG.E.128.SYS R{base}, {}",
                    Self::fmt_mem64(8, off)
                ));
            }

            IrOp::VGather4Masked {
                ptr,
                off: v_off,
                mask,
                fb,
                ..
            } => {
                let dst = res.unwrap();
                let (p, imm_off) = self.get_mem_ptr(ptr, 6);
                let vo = self.get_r32(v_off, 5);
                self.line(format!(
                    "IMAD.WIDE.U32 R8, {}, 1, R{p}",
                    Self::fmt_reg(vo)
                ));
                let rm = self.get_r32(mask, 5);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let fb_tok = self.alu_src32(fb);
                let base = self.dst_quad(dst);
                for k in 0..4u8 {
                    self.line(format!("MOV R{}, {fb_tok}", base + k));
                }
                self.line(format!(
                    "@P0 LDG.E.128.SYS R{base}, {}",
                    Self::fmt_mem64(8, imm_off)
                ));
            }

            IrOp::VStore4 { ptr, vals, .. } => {
                let (p, off) = self.get_mem_ptr(ptr, 6);
                self.line(format!("IMAD.WIDE.U32 R8, R0, 16, R{p}"));
                let base = self.pack_quad_vals(vals);
                self.line(format!(
                    "STG.E.128.SYS {}, R{base}",
                    Self::fmt_mem64(8, off)
                ));
            }

            IrOp::VStore4Masked {
                ptr, vals, mask, ..
            } => {
                let (p, off) = self.get_mem_ptr(ptr, 6);
                self.line(format!("IMAD.WIDE.U32 R8, R0, 16, R{p}"));
                let base = self.pack_quad_vals(vals);
                let rm = self.get_r32(mask, 5);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                self.line(format!(
                    "@P0 STG.E.128.SYS {}, R{base}",
                    Self::fmt_mem64(8, off)
                ));
            }

            IrOp::VScatter4Masked {
                ptr,
                off: v_off,
                vals,
                mask,
                ..
            } => {
                let (p, imm_off) = self.get_mem_ptr(ptr, 6);
                let vo = self.get_r32(v_off, 5);
                self.line(format!(
                    "IMAD.WIDE.U32 R8, {}, 1, R{p}",
                    Self::fmt_reg(vo)
                ));
                let base = self.pack_quad_vals(vals);
                let rm = self.get_r32(mask, 5);
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                self.line(format!(
                    "@P0 STG.E.128.SYS {}, R{base}",
                    Self::fmt_mem64(8, imm_off)
                ));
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
                            if is_64 {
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

            // ---- Shared memory ----
            IrOp::SLoad { buf, idx } => {
                let dst = res.unwrap();
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let d = self.dst_r32(dst);
                if let Some(k) = self.const_int(idx) {
                    let off = base_off.wrapping_add((k as u32).wrapping_mul(4));
                    self.line(format!("LDS R{d}, {}", Self::fmt_mem32(255, off)));
                } else {
                    let ri = self.get_r32(idx, 5);
                    self.line(format!("SHF.L.U32.W R5, {}, 2, RZ", Self::fmt_reg(ri)));
                    self.line(format!("LDS R{d}, {}", Self::fmt_mem32(5, base_off)));
                }
            }

            IrOp::SStore { buf, idx, val } => {
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let rv = self.get_r32(val, 6);
                self.line("ISETP.EQ.U32.AND P0, PT, R0, RZ, PT");
                if let Some(k) = self.const_int(idx) {
                    let off = base_off.wrapping_add((k as u32).wrapping_mul(4));
                    self.line(format!(
                        "@P0 STS {}, {}",
                        Self::fmt_mem32(255, off),
                        Self::fmt_reg(rv)
                    ));
                } else {
                    let ri = self.get_r32(idx, 5);
                    self.line(format!("SHF.L.U32.W R5, {}, 2, RZ", Self::fmt_reg(ri)));
                    self.line(format!(
                        "@P0 STS {}, {}",
                        Self::fmt_mem32(5, base_off),
                        Self::fmt_reg(rv)
                    ));
                }
            }

            IrOp::SVLoad { buf, idx } => {
                let dst = res.unwrap();
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let itok = self.alu_src32(idx);
                let d = self.dst_r32(dst);
                self.line(format!("IADD3 R5, R0, {itok}, RZ"));
                self.line("SHF.L.U32.W R5, R5, 2, RZ");
                self.line(format!("LDS R{d}, {}", Self::fmt_mem32(5, base_off)));
            }

            IrOp::SVStore { buf, idx, val } => {
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let itok = self.alu_src32(idx);
                let rv = self.get_r32(val, 6);
                self.line(format!("IADD3 R5, R0, {itok}, RZ"));
                self.line("SHF.L.U32.W R5, R5, 2, RZ");
                self.line(format!(
                    "STS {}, {}",
                    Self::fmt_mem32(5, base_off),
                    Self::fmt_reg(rv)
                ));
            }

            IrOp::SVLoadAt { buf, idx } => {
                let dst = res.unwrap();
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let ri = self.get_r32(idx, 5);
                let d = self.dst_r32(dst);
                self.line(format!("SHF.L.U32.W R5, {}, 2, RZ", Self::fmt_reg(ri)));
                self.line(format!("LDS R{d}, {}", Self::fmt_mem32(5, base_off)));
            }

            IrOp::SVStoreAt { buf, idx, val } => {
                let base_off = self.m.shared_bufs[buf as usize].byte_offset;
                let ri = self.get_r32(idx, 5);
                let rv = self.get_r32(val, 6);
                self.line(format!("SHF.L.U32.W R5, {}, 2, RZ", Self::fmt_reg(ri)));
                self.line(format!(
                    "STS {}, {}",
                    Self::fmt_mem32(5, base_off),
                    Self::fmt_reg(rv)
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
                let ri = self.get_r32(idx, 5);
                let rv = self.get_r32(val, 6);
                let rm = self.get_r32(mask, 7);
                let d = self.dst_r32(dst);
                self.line(format!("SHF.L.U32.W R5, {}, 2, RZ", Self::fmt_reg(ri)));
                self.line(format!(
                    "ISETP.NE.U32.AND P0, PT, {}, RZ, PT",
                    Self::fmt_reg(rm)
                ));
                let rv_safe = if rv == d {
                    self.line(format!("MOV R6, {}", Self::fmt_reg(rv)));
                    6
                } else {
                    rv
                };
                self.line(format!("MOV R{d}, RZ"));
                self.line(format!(
                    "@P0 ATOMS.ADD.{aty} R{d}, {}, {}",
                    Self::fmt_mem32(5, base_off),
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
        match (src_ty, to) {
            (IrType::Ptr(_), IrType::Ptr(_)) => {
                let d = self.dst_r64(dst);
                let s = self.get_r64(src, d);
                if s != d {
                    self.line(format!("MOV R{d}, R{s}"));
                    self.line(format!("MOV R{}, R{}", d + 1, s + 1));
                }
                Ok(())
            }
            (IrType::Scalar(src_st), IrType::Scalar(dst_st)) => {
                if src_st == dst_st {
                    if dst_st.is_64bit() {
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
                        let s = self.get_r32(src, 5);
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
                    (
                        ScalarType::I32 | ScalarType::I16 | ScalarType::I8,
                        ScalarType::U64 | ScalarType::I64,
                    ) => {
                        let s = self.get_r32(src, 5);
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
                    (ScalarType::U64 | ScalarType::I64, dst_s)
                        if !dst_s.is_64bit() && dst_s.is_int() =>
                    {
                        let s = self.get_r64(src, 6);
                        let d = self.dst_r32(dst);
                        if d != s {
                            self.line(format!("MOV R{d}, R{s}"));
                        }
                    }
                    (src_s, ScalarType::F32) if src_s.is_int() && !src_s.is_64bit() => {
                        let tok = self.alu_src32(src);
                        let d = self.dst_r32(dst);
                        let isuf = if src_s.is_signed() { "S32" } else { "U32" };
                        self.line(format!("I2F.F32.{isuf}.RN R{d}, {tok}"));
                    }
                    (ScalarType::F32, dst_s) if dst_s.is_int() && !dst_s.is_64bit() => {
                        let tok = self.alu_src32(src);
                        let d = self.dst_r32(dst);
                        let isuf = if dst_s.is_signed() { "S32" } else { "U32" };
                        self.line(format!("F2I.{isuf}.F32.RZ R{d}, {tok}"));
                    }
                    (a, b)
                        if (a.is_int() || a == ScalarType::Bool)
                            && (b.is_int() || b == ScalarType::Bool)
                            && !a.is_64bit()
                            && !b.is_64bit() =>
                    {
                        let d = self.dst_r32(dst);
                        let tok = self.alu_src32(src);
                        if tok != format!("R{d}") {
                            self.line(format!("MOV R{d}, {tok}"));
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
        let b = self.get_r64(base, 6);
        let d = self.dst_r64(dst);

        if let Some(k) = self.const_int(idx) {
            let bytes = ((k as i128) * (elem_bytes as i128)) as u64;
            let lo = bytes as u32;
            let hi = (bytes >> 32) as u32;
            if d == b {
                self.line(format!("IADD3 R8, P0, R{b}, {}, RZ", fmt_imm(lo)));
                self.line(format!("IADD3.X R9, R{}, {}, RZ, P0", b + 1, fmt_imm(hi)));
                self.line(format!("MOV R{d}, R8"));
                self.line(format!("MOV R{}, R9", d + 1));
            } else {
                self.line(format!("IADD3 R{d}, P0, R{b}, {}, RZ", fmt_imm(lo)));
                self.line(format!(
                    "IADD3.X R{}, R{}, {}, RZ, P0",
                    d + 1,
                    b + 1,
                    fmt_imm(hi)
                ));
            }
            return Ok(());
        }

        let IrType::Scalar(ist) = self.m.val_ty(idx) else {
            unreachable!()
        };
        if ist.is_64bit() {
            let ri = self.get_r64(idx, 8);
            let (olo, ohi) = match elem_bytes {
                1 => (ri, ri + 1),
                2 | 4 | 8 => {
                    let sh = elem_bytes.trailing_zeros();
                    self.line(format!("SHF.L.U32.W.HI R11, R{ri}, {sh}, R{}", ri + 1));
                    self.line(format!("SHF.L.U32.W R10, R{ri}, {sh}, RZ"));
                    (10, 11)
                }
                _ => unreachable!(),
            };
            if d == b || d == olo {
                self.line(format!("IADD3 R8, P0, R{b}, R{olo}, RZ"));
                self.line(format!("IADD3.X R9, R{}, R{ohi}, RZ, P0", b + 1));
                self.line(format!("MOV R{d}, R8"));
                self.line(format!("MOV R{}, R9", d + 1));
            } else {
                self.line(format!("IADD3 R{d}, P0, R{b}, R{olo}, RZ"));
                self.line(format!("IADD3.X R{}, R{}, R{ohi}, RZ, P0", d + 1, b + 1));
            }
        } else if !ist.is_signed() {
            let ri = self.get_r32(idx, 5);
            self.line(format!(
                "IMAD.WIDE.U32 R{d}, {}, {elem_bytes}, R{b}",
                Self::fmt_reg(ri)
            ));
        } else {
            // Signed 32-bit index: IMAD.WIDE.S32 sign-extends product before adding 64-bit base.
            let ri = self.get_r32(idx, 5);
            self.line(format!(
                "IMAD.WIDE.S32 R{d}, {}, {elem_bytes}, R{b}",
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

        // Mask bitwise ops (0/1 per lane)
        if lty == IrType::Mask {
            let rl = self.get_r32(lhs, 5);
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
            let rl = self.get_r64(lhs, 6);
            let rr = self.get_r64(rhs, 8);
            let signed = matches!(lty, IrType::Scalar(ScalarType::I64));

            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                let d = self.dst_r32(dst);
                match op {
                    BinOp::Eq | BinOp::Ne => {
                        self.line(format!("LOP3 R5, R{rl}, R{rr}, RZ, 0x3c"));
                        self.line(format!("LOP3 R10, R{}, R{}, RZ, 0x3c", rl + 1, rr + 1));
                        self.line("LOP3 R5, R5, R10, RZ, 0xfc");
                        let cc = if op == BinOp::Eq { "EQ" } else { "NE" };
                        self.line(format!("ISETP.{cc}.U32.AND P0, PT, R5, RZ, PT"));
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
                        self.line("SEL R5, RZ, 1, !P2");
                        self.line("SEL R10, RZ, 1, !P0");
                        self.line(format!("SEL R{d}, R5, R10, P1"));
                    }
                }
                return Ok(());
            }

            let d = self.dst_r64(dst);
            match op {
                BinOp::Add => {
                    self.line(format!("IADD3 R10, P0, R{rl}, R{rr}, RZ"));
                    self.line(format!("IADD3.X R11, R{}, R{}, RZ, P0", rl + 1, rr + 1));
                    self.line(format!("MOV R{d}, R10"));
                    self.line(format!("MOV R{}, R11", d + 1));
                }
                BinOp::Sub => {
                    // a - b = a + (~b) + 1 (exact 64-bit carry propagation; LOP3 ~A = 0x0f)
                    self.line(format!("LOP3 R5, R{rr}, RZ, RZ, 0x0f"));
                    self.line(format!("IADD3 R10, P0, R{rl}, 1, R5"));
                    self.line(format!("LOP3 R5, R{}, RZ, RZ, 0x0f", rr + 1));
                    self.line(format!("IADD3.X R11, R{}, R5, RZ, P0", rl + 1));
                    self.line(format!("MOV R{d}, R10"));
                    self.line(format!("MOV R{}, R11", d + 1));
                }
                BinOp::Mul => {
                    // (a_hi:a_lo) * (b_hi:b_lo) = IMAD.WIDE(a_lo, b_lo) + ((a_lo*b_hi + a_hi*b_lo) << 32)
                    self.line(format!("IMAD.WIDE.U32 R10, R{rl}, R{rr}, RZ"));
                    self.line(format!("IMAD R11, R{rl}, R{}, R11", rr + 1));
                    self.line(format!("IMAD R11, R{}, R{rr}, R11", rl + 1));
                    self.line(format!("MOV R{d}, R10"));
                    self.line(format!("MOV R{}, R11", d + 1));
                }
                BinOp::BitAnd => {
                    self.line(format!("LOP3 R10, R{rl}, R{rr}, RZ, 0xc0"));
                    self.line(format!("LOP3 R11, R{}, R{}, RZ, 0xc0", rl + 1, rr + 1));
                    self.line(format!("MOV R{d}, R10"));
                    self.line(format!("MOV R{}, R11", d + 1));
                }
                BinOp::BitOr => {
                    self.line(format!("LOP3 R10, R{rl}, R{rr}, RZ, 0xfc"));
                    self.line(format!("LOP3 R11, R{}, R{}, RZ, 0xfc", rl + 1, rr + 1));
                    self.line(format!("MOV R{d}, R10"));
                    self.line(format!("MOV R{}, R11", d + 1));
                }
                BinOp::BitXor => {
                    self.line(format!("LOP3 R10, R{rl}, R{rr}, RZ, 0x3c"));
                    self.line(format!("LOP3 R11, R{}, R{}, RZ, 0x3c", rl + 1, rr + 1));
                    self.line(format!("MOV R{d}, R10"));
                    self.line(format!("MOV R{}, R11", d + 1));
                }
                BinOp::Shl => {
                    // Shift amount is in low 32 bits of rhs (clamped/wrapped 0..63).
                    self.line(format!("SHF.L.U64.W.HI R11, R{rl}, R{rr}, R{}", rl + 1));
                    self.line(format!("SHF.L.U64.W R10, R{rl}, R{rr}, RZ"));
                    self.line(format!("ISETP.GE.U32.AND P0, PT, R{rr}, 32, PT"));
                    self.line("SEL R11, R10, R11, P0");
                    self.line("SEL R10, RZ, R10, P0");
                    self.line(format!("MOV R{d}, R10"));
                    self.line(format!("MOV R{}, R11", d + 1));
                }
                BinOp::Shr => {
                    let s64 = if signed { "S64" } else { "U64" };
                    self.line(format!("SHF.R.{s64}.W R10, R{rl}, R{rr}, R{}", rl + 1));
                    if signed {
                        self.line(format!("SHF.R.S32.W.HI R11, RZ, R{rr}, R{}", rl + 1));
                        self.line(format!("SHF.R.S32.W.HI R5, RZ, 31, R{}", rl + 1));
                        self.line(format!("ISETP.GE.U32.AND P0, PT, R{rr}, 32, PT"));
                        self.line("SEL R10, R11, R10, P0");
                        self.line("SEL R11, R5, R11, P0");
                    } else {
                        self.line(format!("SHF.R.U32.W R11, R{}, R{rr}, RZ", rl + 1));
                        self.line(format!("ISETP.GE.U32.AND P0, PT, R{rr}, 32, PT"));
                        self.line("SEL R10, R11, R10, P0");
                        self.line("SEL R11, RZ, R11, P0");
                    }
                    self.line(format!("MOV R{d}, R10"));
                    self.line(format!("MOV R{}, R11", d + 1));
                }
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported 64-bit op {op:?} on SM75"),
                    ));
                }
            }
            return Ok(());
        }

        // 32-bit Scalar or Vec ops (unified GPR file on NVIDIA!)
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

        let rl = self.get_r32(lhs, 5);
        let rt = self.alu_src32(rhs);
        let d = self.dst_r32(dst);
        let lr = Self::fmt_reg(rl);

        // Comparisons -> 0/1 GPR (same for Scalar bool and Vec Mask!)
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
            self.line(format!("SEL R{d}, RZ, 1, !P0"));
            return Ok(());
        }

        // F32 arithmetic
        if elem == ScalarType::F32 {
            match op {
                BinOp::Add => self.line(format!("FADD R{d}, {lr}, {rt}")),
                BinOp::Sub => {
                    let rr = self.get_r32(rhs, 6);
                    self.line(format!("FADD R{d}, {lr}, -{}", Self::fmt_reg(rr)));
                }
                BinOp::Mul => self.line(format!("FMUL R{d}, {lr}, {rt}")),
                BinOp::Div => {
                    self.line(format!("MUFU.RCP R6, {rt}"));
                    self.line(format!("FMUL R{d}, {lr}, R6"));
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

        // 32-bit integer / bool ops
        match op {
            BinOp::Add => self.line(format!("IADD3 R{d}, {lr}, {rt}, RZ")),
            BinOp::Sub => {
                let rr = self.get_r32(rhs, 6);
                self.line(format!("IADD3 R{d}, {lr}, -{}, RZ", Self::fmt_reg(rr)));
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
        for r in 0..5 {
            busy[r] = true;
        }
        for &r in &self.ra.used_vec_regs {
            if (r as usize) < busy.len() {
                busy[r as usize] = true;
            }
        }
        let pick_r32 = |busy: &mut [bool; 248]| -> Result<u8, LangError> {
            for r in (5u8..16).chain(16u8..248) {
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
            for r in (6u8..16).step_by(2).chain((16u8..248).step_by(2)) {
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
