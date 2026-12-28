//! `.spcl` -> RDNA 3.5 (`gfx1150`..`gfx1153`) and RDNA 4 (`gfx1200`..`gfx1201`) `.spasm` lowering.
//!
//! Register conventions:
//! - `s[0:1]`: kernarg pointer (preserved for the entire kernel).
//! - `v0`:     hardware `lane_id` (0..31 on Wave32, preserved for the entire kernel).
//! - `s2..s7`: reserved internal scratch SGPRs (`s[2:3]`, `s[4:5]`, `s[6:7]` even-aligned).
//! - `v1..v3`: reserved internal scratch VGPRs.
//! - `v4`:     precomputed `lane_id * 4` byte offset (preserved for the entire kernel).
//! - `v5`:     precomputed `lane_id * 16` byte offset (when kernel uses `vload4`/`vstore4`).
//! - `s8..`:   allocated permanent SGPRs (variables, params, gid), followed by per-statement temps.
//! - `v8..`:   allocated permanent VGPRs (vector variables), followed by per-statement temps.

use crate::ast::*;
use crate::typeck::{select_asm_target, CheckedProgram};
use crate::LangError;
use spasm_isa::Arch;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

#[derive(Debug, Clone, Copy)]
enum Loc {
    Sgpr32(u8),
    Sgpr64(u8), // even-aligned pair s[lo:lo+1]
    Vgpr32(u8),
    /// On-demand kernarg parameter at byte offset from `s[0:1]` (used when kernarg_size > 128B).
    Kernarg(u32),
}

impl Loc {
    fn asm_name(self) -> String {
        match self {
            Self::Sgpr32(r) => format!("s{r}"),
            Self::Sgpr64(r) => format!("s[{}:{}]", r, r + 1),
            Self::Vgpr32(r) => format!("v{r}"),
            Self::Kernarg(off) => panic!("cannot format Kernarg({off}) directly as register"),
        }
    }

    fn s32(self) -> u8 {
        match self {
            Self::Sgpr32(r) => r,
            _ => panic!("expected Sgpr32, got {self:?}"),
        }
    }

    fn s64(self) -> u8 {
        match self {
            Self::Sgpr64(r) => r,
            _ => panic!("expected Sgpr64, got {self:?}"),
        }
    }

    fn v32(self) -> u8 {
        match self {
            Self::Vgpr32(r) => r,
            _ => panic!("expected Vgpr32, got {self:?}"),
        }
    }
}

struct PtrAnalysis {
    readonly_roots: HashSet<String>,
    var_roots: HashMap<String, Option<HashSet<String>>>,
    uses_b128_lane_off: bool,
}

impl PtrAnalysis {
    fn analyze(prog: &CheckedProgram) -> Self {
        let mut var_roots: HashMap<String, Option<HashSet<String>>> = HashMap::new();
        let mut param_ptrs: HashSet<String> = HashSet::new();
        for p in &prog.params {
            if matches!(p.ty, Type::Ptr(_)) {
                let mut set = HashSet::new();
                set.insert(p.name.clone());
                var_roots.insert(p.name.clone(), Some(set));
                param_ptrs.insert(p.name.clone());
            }
        }

        fn expr_roots(
            e: &Expr,
            var_roots: &HashMap<String, Option<HashSet<String>>>,
        ) -> Option<HashSet<String>> {
            match &e.kind {
                ExprKind::Ident(n) => var_roots.get(n).cloned().flatten(),
                ExprKind::Cast { expr, .. } => expr_roots(expr, var_roots),
                ExprKind::Binary {
                    op: BinOp::Add | BinOp::Sub,
                    lhs,
                    ..
                } => expr_roots(lhs, var_roots),
                ExprKind::Call { name, args } if name == "byte_offset" && !args.is_empty() => {
                    expr_roots(&args[0], var_roots)
                }
                _ => None,
            }
        }

        fn merge_var(
            var_roots: &mut HashMap<String, Option<HashSet<String>>>,
            name: &str,
            new_roots: Option<HashSet<String>>,
        ) -> bool {
            match (var_roots.get_mut(name), new_roots) {
                (None, nr) => {
                    var_roots.insert(name.to_owned(), nr);
                    true
                }
                (Some(None), _) => false,
                (Some(slot @ Some(_)), None) => {
                    *slot = None;
                    true
                }
                (Some(Some(existing)), Some(add)) => {
                    let before = existing.len();
                    existing.extend(add);
                    existing.len() != before
                }
            }
        }

        fn walk_prop(
            stmts: &[Stmt],
            var_roots: &mut HashMap<String, Option<HashSet<String>>>,
        ) -> bool {
            let mut changed = false;
            for st in stmts {
                match &st.kind {
                    StmtKind::Let {
                        name, ty, init, ..
                    } => {
                        if matches!(ty, Some(Type::Ptr(_))) || var_roots.contains_key(name) {
                            let r = expr_roots(init, var_roots);
                            changed |= merge_var(var_roots, name, r);
                        }
                    }
                    StmtKind::Assign { name, value } => {
                        if var_roots.contains_key(name) {
                            let r = expr_roots(value, var_roots);
                            changed |= merge_var(var_roots, name, r);
                        }
                    }
                    StmtKind::Block(inner) => changed |= walk_prop(inner, var_roots),
                    StmtKind::If {
                        then_body,
                        else_body,
                        ..
                    } => {
                        changed |= walk_prop(then_body, var_roots);
                        changed |= walk_prop(else_body, var_roots);
                    }
                    StmtKind::For { body, .. } | StmtKind::While { body, .. } => {
                        changed |= walk_prop(body, var_roots);
                    }
                    _ => {}
                }
            }
            changed
        }

        for _ in 0..8 {
            if !walk_prop(&prog.body, &mut var_roots) {
                break;
            }
        }

        let mut written_roots: HashSet<String> = HashSet::new();
        let mut all_written = false;
        let mut uses_b128_lane_off = false;

        fn scan_expr(
            e: &Expr,
            var_roots: &HashMap<String, Option<HashSet<String>>>,
            written_roots: &mut HashSet<String>,
            all_written: &mut bool,
            uses_b128_lane_off: &mut bool,
        ) {
            match &e.kind {
                ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
                    scan_expr(expr, var_roots, written_roots, all_written, uses_b128_lane_off);
                }
                ExprKind::Binary { lhs, rhs, .. } => {
                    scan_expr(lhs, var_roots, written_roots, all_written, uses_b128_lane_off);
                    scan_expr(rhs, var_roots, written_roots, all_written, uses_b128_lane_off);
                }
                ExprKind::Call { name, args } => {
                    if matches!(
                        name.as_str(),
                        "vload4" | "vload4_masked" | "vstore4" | "vstore4_masked"
                    ) {
                        *uses_b128_lane_off = true;
                    }
                    if matches!(
                        name.as_str(),
                        "store"
                            | "vstore"
                            | "vstore_masked"
                            | "vscatter_masked"
                            | "vscatter_masked_wide"
                            | "vstore4"
                            | "vstore4_masked"
                            | "vscatter4_masked"
                    ) {
                        if let Some(roots) = args.first().and_then(|a| expr_roots(a, var_roots)) {
                            written_roots.extend(roots);
                        } else {
                            *all_written = true;
                        }
                    }
                    for a in args {
                        scan_expr(a, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                }
                _ => {}
            }
        }

        fn scan_stmts(
            stmts: &[Stmt],
            var_roots: &HashMap<String, Option<HashSet<String>>>,
            written_roots: &mut HashSet<String>,
            all_written: &mut bool,
            uses_b128_lane_off: &mut bool,
        ) {
            for st in stmts {
                match &st.kind {
                    StmtKind::Let { init, .. } => {
                        scan_expr(init, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::LetQuad { init, .. } => {
                        scan_expr(init, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::Assign { value, .. } => {
                        scan_expr(value, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::Expr(e) => {
                        scan_expr(e, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::Return(Some(e)) => {
                        scan_expr(e, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::Block(inner) => {
                        scan_stmts(inner, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::If {
                        cond,
                        then_body,
                        else_body,
                    } => {
                        scan_expr(cond, var_roots, written_roots, all_written, uses_b128_lane_off);
                        scan_stmts(then_body, var_roots, written_roots, all_written, uses_b128_lane_off);
                        scan_stmts(else_body, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::For {
                        start,
                        end,
                        step,
                        body,
                        ..
                    } => {
                        scan_expr(start, var_roots, written_roots, all_written, uses_b128_lane_off);
                        scan_expr(end, var_roots, written_roots, all_written, uses_b128_lane_off);
                        if let Some(s) = step {
                            scan_expr(s, var_roots, written_roots, all_written, uses_b128_lane_off);
                        }
                        scan_stmts(body, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::While { cond, body } => {
                        scan_expr(cond, var_roots, written_roots, all_written, uses_b128_lane_off);
                        scan_stmts(body, var_roots, written_roots, all_written, uses_b128_lane_off);
                    }
                    StmtKind::Asm(_) => {
                        *all_written = true;
                    }
                    _ => {}
                }
            }
        }

        scan_stmts(
            &prog.body,
            &var_roots,
            &mut written_roots,
            &mut all_written,
            &mut uses_b128_lane_off,
        );

        let readonly_roots = if all_written {
            HashSet::new()
        } else {
            param_ptrs
                .into_iter()
                .filter(|r| !written_roots.contains(r))
                .collect()
        };

        Self {
            readonly_roots,
            var_roots,
            uses_b128_lane_off,
        }
    }

    fn expr_roots(&self, e: &Expr) -> Option<HashSet<String>> {
        match &e.kind {
            ExprKind::Ident(n) => self.var_roots.get(n).cloned().flatten(),
            ExprKind::Cast { expr, .. } => self.expr_roots(expr),
            ExprKind::Binary {
                op: BinOp::Add | BinOp::Sub,
                lhs,
                ..
            } => self.expr_roots(lhs),
            ExprKind::Call { name, args } if name == "byte_offset" && !args.is_empty() => {
                self.expr_roots(&args[0])
            }
            _ => None,
        }
    }

    fn is_readonly_ptr(&self, e: &Expr) -> bool {
        match self.expr_roots(e) {
            Some(roots) if !roots.is_empty() => {
                roots.iter().all(|r| self.readonly_roots.contains(r))
            }
            _ => false,
        }
    }
}

struct RdnaLower<'a> {
    arch: Arch,
    prog: &'a CheckedProgram,
    ptr_analysis: PtrAnalysis,
    out: String,
    // Permanent register watermarks
    perm_s: u8,
    perm_v: u8,
    // Per-statement temp watermarks (always >= perm_s / perm_v)
    temp_s: u8,
    temp_v: u8,
    // Named variable -> (Loc, Type) in lexical scopes
    scopes: Vec<HashMap<String, (Loc, Type)>>,
    // Saved workgroup IDs & optional multi-wave ID
    s_gidx: u8,
    s_gidy: Option<u8>,
    s_gidz: Option<u8>,
    s_wave_id: Option<u8>,
    next_label: u32,
    // Deferred VMEM load, LDS load, SMEM load & VMEM store tracking
    pending_vloads: [bool; 256],
    pending_half_widens: [Option<ScalarType>; 256],
    any_pending_vloads: bool,
    pending_ds: [bool; 256],
    any_pending_ds: bool,
    pending_sloads: [bool; 128],
    any_pending_sloads: bool,
    any_pending_vstores: bool,
    pending_store_roots: HashSet<String>,
    pending_store_unknown: bool,
    // Read-only uniform scalar K$ load tracking
    has_issued_store: bool,
    loop_depth: u32,
}

pub fn lower_to_rdna(prog: &CheckedProgram, arch: Arch) -> Result<String, LangError> {
    let ptr_analysis = PtrAnalysis::analyze(prog);
    let mut ctx = RdnaLower {
        arch,
        prog,
        ptr_analysis,
        out: String::with_capacity(4096),
        perm_s: 8,
        perm_v: 8,
        temp_s: 8,
        temp_v: 8,
        scopes: vec![HashMap::new()],
        s_gidx: 0,
        s_gidy: None,
        s_gidz: None,
        s_wave_id: None,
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
        loop_depth: 0,
    };
    ctx.emit_program()?;
    Ok(ctx.out)
}

impl<'a> RdnaLower<'a> {
    fn is_rdna4(&self) -> bool {
        self.arch.is_rdna4()
    }

    fn line(&mut self, s: impl AsRef<str>) {
        self.out.push_str("    ");
        self.out.push_str(s.as_ref());
        self.out.push('\n');
    }

    fn raw(&mut self, s: impl AsRef<str>) {
        self.out.push_str(s.as_ref());
        self.out.push('\n');
    }

    fn new_label(&mut self, prefix: &str) -> String {
        let id = self.next_label;
        self.next_label += 1;
        format!(".L_{prefix}_{id}")
    }

    fn reset_temps(&mut self) {
        self.temp_s = self.perm_s;
        self.temp_v = self.perm_v;
    }

    fn alloc_perm(&mut self, ty: Type) -> Result<Loc, LangError> {
        let loc = match ty {
            Type::Ptr(_) | Type::Scalar(ScalarType::U64 | ScalarType::I64) => {
                let r = (self.perm_s + 1) & !1;
                if r + 1 > 103 {
                    return Err(LangError::new(0, 0, "RDNA SGPR register limit exceeded"));
                }
                self.perm_s = r + 2;
                Loc::Sgpr64(r)
            }
            Type::Scalar(_) | Type::Mask => {
                let r = self.perm_s;
                if r > 103 {
                    return Err(LangError::new(0, 0, "RDNA SGPR register limit exceeded"));
                }
                self.perm_s = r + 1;
                Loc::Sgpr32(r)
            }
            Type::Vec(_) => {
                let r = self.perm_v;
                if r > 254 {
                    return Err(LangError::new(0, 0, "RDNA VGPR register limit exceeded"));
                }
                self.perm_v = r + 1;
                Loc::Vgpr32(r)
            }
            Type::Shared(_) => unreachable!("shared<T> parameters are aliased during type checking"),
        };
        if self.temp_s < self.perm_s {
            self.temp_s = self.perm_s;
        }
        if self.temp_v < self.perm_v {
            self.temp_v = self.perm_v;
        }
        Ok(loc)
    }

    fn alloc_temp_s32(&mut self) -> Result<u8, LangError> {
        let r = self.temp_s;
        if r > 103 {
            return Err(LangError::new(0, 0, "RDNA temporary SGPR limit exceeded"));
        }
        self.temp_s = r + 1;
        Ok(r)
    }

    fn alloc_temp_s64(&mut self) -> Result<u8, LangError> {
        let r = (self.temp_s + 1) & !1;
        if r + 1 > 103 {
            return Err(LangError::new(0, 0, "RDNA temporary SGPR limit exceeded"));
        }
        self.temp_s = r + 2;
        Ok(r)
    }

    fn alloc_temp_v32(&mut self) -> Result<u8, LangError> {
        let r = self.temp_v;
        if r > 254 {
            return Err(LangError::new(0, 0, "RDNA temporary VGPR limit exceeded"));
        }
        self.temp_v = r + 1;
        Ok(r)
    }

    fn alloc_perm_v128(&mut self) -> Result<u8, LangError> {
        let r = self.perm_v;
        if r + 3 > 254 {
            return Err(LangError::new(0, 0, "RDNA VGPR limit exceeded"));
        }
        self.perm_v = r + 4;
        if self.temp_v < self.perm_v {
            self.temp_v = self.perm_v;
        }
        Ok(r)
    }

    fn alloc_temp_v128(&mut self) -> Result<u8, LangError> {
        let r = self.temp_v;
        if r + 3 > 254 {
            return Err(LangError::new(0, 0, "RDNA temporary VGPR limit exceeded"));
        }
        self.temp_v = r + 4;
        Ok(r)
    }

    fn lookup(&self, name: &str) -> Option<(Loc, Type)> {
        for sc in self.scopes.iter().rev() {
            if let Some(&v) = sc.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn bind(&mut self, name: &str, loc: Loc, ty: Type) {
        self.scopes
            .last_mut()
            .unwrap()
            .insert(name.to_owned(), (loc, ty));
    }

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

    fn wait_all_pending_vloads(&mut self) {
        if self.any_pending_vloads {
            self.emit_wait_load();
        }
    }

    fn wait_all_pending_ds(&mut self) {
        if self.any_pending_ds {
            self.emit_wait_ds();
        }
    }

    fn wait_all_pending_sloads(&mut self) {
        if self.any_pending_sloads {
            self.emit_wait_km();
        }
    }

    fn wait_all_pending_loads(&mut self) {
        self.wait_all_pending_vloads();
        self.wait_all_pending_ds();
        self.wait_all_pending_sloads();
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

    fn emit_wait_store(&mut self) {
        if self.is_rdna4() {
            self.line("s_wait_storecnt 0");
        } else {
            self.line("s_waitcnt_vscnt null, 0");
        }
        self.any_pending_vstores = false;
        self.pending_store_roots.clear();
        self.pending_store_unknown = false;
    }

    fn wait_pending_vstores(&mut self) {
        if self.any_pending_vstores {
            self.emit_wait_store();
        }
    }

    fn mark_pending_vstore(&mut self, ptr_expr: &Expr) {
        self.any_pending_vstores = true;
        self.has_issued_store = true;
        if let Some(roots) = self.ptr_analysis.expr_roots(ptr_expr) {
            self.pending_store_roots.extend(roots);
        } else if let Some(root) = ptr_root_name(ptr_expr) {
            self.pending_store_roots.insert(root.to_owned());
        } else {
            self.pending_store_unknown = true;
        }
    }

    fn wait_vstores_for_ptr(&mut self, ptr_expr: &Expr) {
        if !self.any_pending_vstores {
            return;
        }
        let alias = self.pending_store_unknown
            || match self.ptr_analysis.expr_roots(ptr_expr) {
                Some(roots) if !roots.is_empty() => {
                    roots.iter().any(|r| self.pending_store_roots.contains(r))
                }
                _ => match ptr_root_name(ptr_expr) {
                    Some(root) => self.pending_store_roots.contains(root),
                    None => true,
                },
            };
        if alias {
            self.emit_wait_store();
        }
    }

    fn try_const_u32(&self, e: &Expr) -> Option<u32> {
        let v = match &e.kind {
            ExprKind::IntLit(v) => *v,
            ExprKind::Ident(n) => match self.prog.consts.get(n) {
                Some((ConstType::Scalar(ty), ConstVal::Int(v))) if !ty.is_64bit() => *v,
                _ => return None,
            },
            _ => return None,
        };
        if v >= 0 && v <= u32::MAX as i64 {
            Some(v as u32)
        } else {
            None
        }
    }

    /// Lower a pointer expression, folding a trailing constant `+ const_el` or
    /// `byte_offset(base, const_bytes)` into an immediate byte offset `0..=max_off`.
    fn lower_ptr_with_offset(
        &mut self,
        e: &Expr,
        max_off: u32,
    ) -> Result<(u8, ScalarType, u32), LangError> {
        match &e.kind {
            ExprKind::Binary {
                op: BinOp::Add,
                lhs,
                rhs,
            } => {
                if let Some(k) = self.try_const_u32(rhs) {
                    let (ploc, pty) = self.lower_expr(lhs, None)?;
                    let Type::Ptr(elem) = pty else { unreachable!() };
                    if let Some(byte_off) = (k as u64).checked_mul(elem.size_bytes() as u64) {
                        if byte_off <= max_off as u64 {
                            return Ok((ploc.s64(), elem, byte_off as u32));
                        }
                    }
                    let shift = match elem.size_bytes() {
                        1 => 0,
                        2 => 1,
                        4 => 2,
                        8 => 3,
                        _ => unreachable!(),
                    };
                    let byte_off64 = (k as u64) << shift;
                    let tmp = self.alloc_temp_s64()?;
                    self.line(format!("s_mov_b32 s{tmp}, 0x{:x}", byte_off64 as u32));
                    self.line(format!(
                        "s_mov_b32 s{}, 0x{:x}",
                        tmp + 1,
                        (byte_off64 >> 32) as u32
                    ));
                    let d = self.emit_ptr_add_bytes(
                        ploc.s64(),
                        Loc::Sgpr64(tmp),
                        ScalarType::U64,
                    )?;
                    return Ok((d, elem, 0));
                }
            }
            ExprKind::Call { name, args } if name == "byte_offset" && args.len() == 2 => {
                if let Some(b) = self.try_const_u32(&args[1]) {
                    if b <= max_off {
                        let (ploc, pty) = self.lower_expr(&args[0], None)?;
                        let Type::Ptr(elem) = pty else { unreachable!() };
                        return Ok((ploc.s64(), elem, b));
                    }
                }
            }
            _ => {}
        }
        let (ploc, pty) = self.lower_expr(e, None)?;
        let Type::Ptr(elem) = pty else { unreachable!() };
        Ok((ploc.s64(), elem, 0))
    }

    /// If `e` is an RDNA VOP inline constant (`-16..=64` int or `0.0/±0.5/±1.0/±2.0/±4.0` f32),
    /// return its assembly token so callers can avoid materializing it into an SGPR.
    fn try_inline_val_lit(&self, e: &Expr) -> Option<String> {
        match &e.kind {
            ExprKind::IntLit(v) if (-16..=64).contains(v) => Some(v.to_string()),
            ExprKind::FloatLit(f) => rdna_inline_f32_lit(*f).map(str::to_owned),
            ExprKind::Ident(n) => match self.prog.consts.get(n) {
                Some((ConstType::Scalar(ty), ConstVal::Int(v)))
                    if !ty.is_64bit() && (-16..=64).contains(v) =>
                {
                    Some(v.to_string())
                }
                Some((_, ConstVal::Float(f))) => rdna_inline_f32_lit(*f).map(str::to_owned),
                _ => None,
            },
            _ => None,
        }
    }

    /// Return `Some(shift)` if `e` (or `splat(e)`) is a compile-time power-of-2 integer in `2..=2^30`.
    fn try_pow2_shift(&self, e: &Expr) -> Option<u32> {
        let inner = match &e.kind {
            ExprKind::Call { name, args } if name == "splat" && args.len() == 1 => &args[0],
            _ => e,
        };
        let v = match &inner.kind {
            ExprKind::IntLit(v) => *v,
            ExprKind::Ident(n) => match self.prog.consts.get(n) {
                Some((ConstType::Scalar(ty), ConstVal::Int(v))) if !ty.is_64bit() => *v,
                _ => return None,
            },
            _ => return None,
        };
        if v >= 2 && v <= (1i64 << 30) && (v as u32).is_power_of_two() {
            Some((v as u32).trailing_zeros())
        } else {
            None
        }
    }

    /// Return `Some(inner)` if `e` is `splat(inner)`.
    fn try_unwrap_splat(e: &Expr) -> Option<&Expr> {
        match &e.kind {
            ExprKind::Call { name, args } if name == "splat" && args.len() == 1 => Some(&args[0]),
            _ => None,
        }
    }

    /// Emit fused uniform branch: jump to `target` if `cond` evaluates to `branch_on` (`false` or `true`).
    fn emit_cond_branch(&mut self, cond: &Expr, branch_on: bool, target: &str) -> Result<(), LangError> {
        match &cond.kind {
            ExprKind::Unary {
                op: UnOp::Not,
                expr,
            } => {
                return self.emit_cond_branch(expr, !branch_on, target);
            }
            ExprKind::Binary {
                op: BinOp::LogAnd,
                lhs,
                rhs,
            } if !branch_on => {
                self.emit_cond_branch(lhs, false, target)?;
                self.reset_temps();
                self.emit_cond_branch(rhs, false, target)?;
                return Ok(());
            }
            ExprKind::Binary {
                op: BinOp::LogOr,
                lhs,
                rhs,
            } if branch_on => {
                self.emit_cond_branch(lhs, true, target)?;
                self.reset_temps();
                self.emit_cond_branch(rhs, true, target)?;
                return Ok(());
            }
            ExprKind::Call { name, args } if name == "is_null" && args.len() == 1 => {
                let (ploc, _) = self.lower_expr(&args[0], None)?;
                let p = ploc.s64();
                self.line(format!("s_or_b32 s2, s{p}, s{}", p + 1));
                self.line("s_cmp_eq_u32 s2, 0");
                let br = if branch_on { "s_cbranch_scc1" } else { "s_cbranch_scc0" };
                self.line(format!("{br} {target}"));
                return Ok(());
            }
            ExprKind::Call { name, args } if name == "mask_any" && args.len() == 1 => {
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                self.line(format!("s_cmp_lg_u32 s{}, 0", mloc.s32()));
                let br = if branch_on { "s_cbranch_scc1" } else { "s_cbranch_scc0" };
                self.line(format!("{br} {target}"));
                return Ok(());
            }
            ExprKind::Binary { op, lhs, rhs }
                if matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                ) =>
            {
                let (lloc, lty) = self.lower_expr(lhs, None)?;
                if let Type::Scalar(st) = lty {
                    if (st.is_int() || st == ScalarType::Bool) && !st.is_64bit() {
                        let rhs_tok = if let Some(imm) = self.try_inline_int_lit(rhs) {
                            imm.to_string()
                        } else {
                            let (rloc, _) = self.lower_expr(rhs, Some(lty))?;
                            format!("s{}", rloc.s32())
                        };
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
                        self.line(format!("s_cmp_{cc}_{suf} s{}, {rhs_tok}", lloc.s32()));
                        let br = if branch_on { "s_cbranch_scc1" } else { "s_cbranch_scc0" };
                        self.line(format!("{br} {target}"));
                        return Ok(());
                    } else if st.is_64bit() && matches!(op, BinOp::Eq | BinOp::Ne) {
                        let (rloc, _) = self.lower_expr(rhs, Some(lty))?;
                        let l = lloc.s64();
                        let r = rloc.s64();
                        let cop = if *op == BinOp::Eq { "s_cmp_eq_u64" } else { "s_cmp_lg_u64" };
                        self.line(format!("{cop} s[{}:{}], s[{}:{}]", l, l + 1, r, r + 1));
                        let br = if branch_on { "s_cbranch_scc1" } else { "s_cbranch_scc0" };
                        self.line(format!("{br} {target}"));
                        return Ok(());
                    } else if st == ScalarType::F32 {
                        let (rloc, _) = self.lower_expr(rhs, Some(lty))?;
                        let cc = match op {
                            BinOp::Eq => "eq",
                            BinOp::Ne => "neq",
                            BinOp::Lt => "lt",
                            BinOp::Le => "le",
                            BinOp::Gt => "gt",
                            BinOp::Ge => "ge",
                            _ => unreachable!(),
                        };
                        self.line(format!("v_mov_b32 v1, s{}", lloc.s32()));
                        self.line(format!("v_mov_b32 v2, s{}", rloc.s32()));
                        self.line(format!("v_cmp_{cc}_f32_e64 s2, v1, v2"));
                        self.line("s_and_b32 s2, s2, 1");
                        self.line("s_cmp_eq_u32 s2, 0");
                        let br = if branch_on { "s_cbranch_scc0" } else { "s_cbranch_scc1" };
                        self.line(format!("{br} {target}"));
                        return Ok(());
                    }
                }
            }
            _ => {}
        }
        let (cloc, _) = self.lower_expr(cond, Some(Type::Scalar(ScalarType::Bool)))?;
        self.line(format!("s_cmp_eq_u32 s{}, 0", cloc.s32()));
        let br = if branch_on { "s_cbranch_scc0" } else { "s_cbranch_scc1" };
        self.line(format!("{br} {target}"));
        Ok(())
    }

    /// If `e` is a small integer constant (`-16..=64`), return its RDNA inline literal string.
    fn try_inline_int_lit(&self, e: &Expr) -> Option<i64> {
        let v = match &e.kind {
            ExprKind::IntLit(v) => *v,
            ExprKind::Ident(n) => match self.prog.consts.get(n) {
                Some((ConstType::Scalar(ty), ConstVal::Int(v))) if !ty.is_64bit() => *v,
                _ => return None,
            },
            _ => return None,
        };
        if (-16..=64).contains(&v) {
            Some(v)
        } else {
            None
        }
    }

    /// Convert a loaded `f16` or `bf16` VGPR in-place to `f32`, preserving `fb` in inactive lanes.
    fn emit_widen_half_vec(&mut self, v: u8, elem: ScalarType, mask_and_fb: Option<(u8, u8, bool)>) {
        if !elem.is_half() {
            return;
        }
        self.wait_if_pending_v(v);
        match elem {
            ScalarType::F16 => {
                self.line(format!("v_cvt_f32_f16 v{v}, v{v}"));
            }
            ScalarType::BF16 => {
                self.line(format!("v_lshlrev_b32 v{v}, 16, v{v}"));
            }
            _ => unreachable!(),
        }
        if let Some((s_mask, s_fb, is_lit_zero)) = mask_and_fb {
            if !is_lit_zero {
                self.line(format!("v_mov_b32 v2, s{s_fb}"));
                self.line(format!("v_cndmask_b32_e64 v{v}, v2, v{v}, s{s_mask}"));
            }
        }
    }

    /// Narrow an `f32` VGPR into `v2` scratch as `f16` or `bf16` (round-to-nearest-even).
    fn emit_narrow_half_vec(&mut self, v_src: u8, elem: ScalarType) -> u8 {
        match elem {
            ScalarType::F16 => {
                self.line(format!("v_cvt_f16_f32 v2, v{v_src}"));
                2
            }
            ScalarType::BF16 => {
                // IEEE RNE f32 -> bf16: ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
                self.line(format!("v_lshrrev_b32 v2, 16, v{v_src}"));
                self.line("v_and_b32 v2, 1, v2");
                self.line(format!("v_add_nc_u32 v2, v{v_src}, v2"));
                self.line("v_add_nc_u32 v2, 0x7fff, v2");
                self.line("v_lshrrev_b32 v2, 16, v2");
                2
            }
            _ => v_src,
        }
    }

    /// Emit RDNA unary float math (`sqrt`, `rsqrt`, `rcp`, `abs`, `exp2`, `exp`, `log2`, `tanh`, `sin`, `cos`)
    /// from `v_src` into `v_dst` (may clobber `v1`, `v2`).
    fn emit_unary_f32_vec(&mut self, name: &str, v_dst: u8, v_src: u8) {
        match name {
            "sqrt" => self.line(format!("v_sqrt_f32 v{v_dst}, v{v_src}")),
            "rsqrt" => self.line(format!("v_rsq_f32 v{v_dst}, v{v_src}")),
            "rcp" => self.line(format!("v_rcp_f32 v{v_dst}, v{v_src}")),
            "abs" => self.line(format!("v_and_b32 v{v_dst}, 0x7fffffff, v{v_src}")),
            "exp2" => self.line(format!("v_exp_f32 v{v_dst}, v{v_src}")),
            "exp" => {
                self.line(format!("v_mul_f32 v1, 0x3fb8aa3b, v{v_src}"));
                self.line(format!("v_exp_f32 v{v_dst}, v1"));
            }
            "log2" => self.line(format!("v_log_f32 v{v_dst}, v{v_src}")),
            "tanh" => {
                let min_op = self.v_min_f32_op();
                let max_op = self.v_max_f32_op();
                self.line(format!("{min_op} v1, 0x41200000, v{v_src}"));
                self.line(format!("{max_op} v1, 0xc1200000, v1"));
                self.line("v_mul_f32 v1, 0x4038aa3b, v1");
                self.line("v_exp_f32 v1, v1");
                self.line("v_add_f32 v2, 0xbf800000, v1");
                self.line("v_add_f32 v1, 0x3f800000, v1");
                self.line("v_rcp_f32 v1, v1");
                self.line(format!("v_mul_f32 v{v_dst}, v2, v1"));
            }
            "sin" => {
                self.line(format!("v_mul_f32 v1, 0x3e22f983, v{v_src}"));
                self.line(format!("v_sin_f32 v{v_dst}, v1"));
            }
            "cos" => {
                self.line(format!("v_mul_f32 v1, 0x3e22f983, v{v_src}"));
                self.line(format!("v_cos_f32 v{v_dst}, v1"));
            }
            "floor" => self.line(format!("v_floor_f32 v{v_dst}, v{v_src}")),
            "ceil" => self.line(format!("v_ceil_f32 v{v_dst}, v{v_src}")),
            "trunc" => self.line(format!("v_trunc_f32 v{v_dst}, v{v_src}")),
            _ => unreachable!(),
        }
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

    fn emit_program(&mut self) -> Result<(), LangError> {
        let _ = writeln!(
            self.out,
            "; Generated by spasm-lang (.spcl -> .spasm)\n\
             ; kernel {} (kernarg_size={}, W=32, NUM_WAVES={}, lds_bytes={})\n\
             .arch {}",
            self.prog.kernel_name,
            self.prog.kernarg_size,
            self.prog.num_waves,
            self.prog.lds_bytes,
            self.arch.model()
        );
        if self.prog.wg_dims > 1 {
            let _ = writeln!(self.out, ".wg_dims {}", self.prog.wg_dims);
        }
        if self.prog.lds_bytes > 0 {
            let _ = writeln!(self.out, ".lds {}", self.prog.lds_bytes);
        }
        self.out.push('\n');

        // 0) For multi-wave workgroups, extract uniform `wave_id = v0 >> 5` and mask `v0 = lane_id (0..31)`
        if self.prog.num_waves > 1 {
            let sw = self.alloc_perm(Type::Scalar(ScalarType::U32))?.s32();
            self.s_wave_id = Some(sw);
            self.line("v_lshrrev_b32 v1, 5, v0");
            self.line(format!("v_readfirstlane_b32 s{sw}, v1"));
            self.line("v_and_b32 v0, 31, v0");
        }

        // 1) Save hardware workgroup IDs BEFORE any s_load / scratch clobber!
        self.s_gidx = self.alloc_perm(Type::Scalar(ScalarType::U32))?.s32();
        if self.is_rdna4() {
            self.line(format!("s_mov_b32 s{}, ttmp9", self.s_gidx));
            if self.prog.wg_dims >= 2 {
                let gy = self.alloc_perm(Type::Scalar(ScalarType::U32))?.s32();
                self.s_gidy = Some(gy);
                self.line(format!("s_and_b32 s{gy}, ttmp7, 0xffff"));
            }
            if self.prog.wg_dims >= 3 {
                let gz = self.alloc_perm(Type::Scalar(ScalarType::U32))?.s32();
                self.s_gidz = Some(gz);
                self.line(format!("s_lshr_b32 s{gz}, ttmp7, 16"));
            }
        } else {
            self.line(format!("s_mov_b32 s{}, s2", self.s_gidx));
            if self.prog.wg_dims >= 2 {
                let gy = self.alloc_perm(Type::Scalar(ScalarType::U32))?.s32();
                self.s_gidy = Some(gy);
                self.line(format!("s_mov_b32 s{gy}, s3"));
            }
            if self.prog.wg_dims >= 3 {
                let gz = self.alloc_perm(Type::Scalar(ScalarType::U32))?.s32();
                self.s_gidz = Some(gz);
                self.line(format!("s_mov_b32 s{gz}, s4"));
            }
        }

        // 2) Coalesced kernarg loads from s[0:1] into a 4-SGPR-aligned contiguous block.
        // Only load up through the highest actually-referenced parameter so unused trailing pads
        // or dead `if const` struct variants neither waste SGPRs nor read past smaller ABIs.
        // For huge kernarg structs (> 128B / 32 dwords), preload the first 24 dwords into SGPRs
        // and load remaining params on-demand from `s[0:1]` so RDNA stays well under 103 SGPRs!
        let used_idents = crate::ast::used_idents_in_stmts(&self.prog.body);
        let used_kernarg_bytes = self
            .prog
            .params
            .iter()
            .filter(|p| used_idents.contains(&p.name))
            .map(|p| (p.offset + p.size + 3) & !3)
            .max()
            .unwrap_or(0);
        let total_dwords = (used_kernarg_bytes / 4) as u8;
        let preload_dwords = if total_dwords > 32 { 24 } else { total_dwords };
        let preload_bytes = (preload_dwords as u32) * 4;
        let mut sub32_fixups: Vec<(u8, u8, u32, ScalarType)> = Vec::new();
        if preload_dwords > 0 {
            let base_s = (self.perm_s + 3) & !3;
            if (base_s as u32) + (preload_dwords as u32) > 103 {
                return Err(LangError::new(0, 0, "RDNA SGPR limit exceeded by kernargs"));
            }
            self.perm_s = base_s + preload_dwords;
            if self.temp_s < self.perm_s {
                self.temp_s = self.perm_s;
            }
            let mut dw = 0u8;
            while dw < preload_dwords {
                let rem = preload_dwords - dw;
                let r = base_s + dw;
                let off = (dw as u32) * 4;
                if rem >= 16 && (r % 4 == 0) {
                    self.line(format!("s_load_b512 s[{}:{}], s[0:1], 0x{off:x}", r, r + 15));
                    dw += 16;
                } else if rem >= 8 && (r % 4 == 0) {
                    self.line(format!("s_load_b256 s[{}:{}], s[0:1], 0x{off:x}", r, r + 7));
                    dw += 8;
                } else if rem >= 4 && (r % 4 == 0) {
                    self.line(format!("s_load_b128 s[{}:{}], s[0:1], 0x{off:x}", r, r + 3));
                    dw += 4;
                } else if rem >= 2 && (r % 2 == 0) {
                    self.line(format!("s_load_b64 s[{}:{}], s[0:1], 0x{off:x}", r, r + 1));
                    dw += 2;
                } else {
                    self.line(format!("s_load_b32 s{r}, s[0:1], 0x{off:x}"));
                    dw += 1;
                }
            }
            for p in &self.prog.params {
                if !used_idents.contains(&p.name) {
                    continue;
                }
                if p.offset + p.size > preload_bytes {
                    self.bind(&p.name, Loc::Kernarg(p.offset), p.ty);
                    continue;
                }
                let src_r = base_s + (p.offset / 4) as u8;
                if p.size == 8 {
                    self.bind(&p.name, Loc::Sgpr64(src_r), p.ty);
                } else if p.size == 4 {
                    self.bind(&p.name, Loc::Sgpr32(src_r), p.ty);
                } else {
                    // Sub-32-bit param: extract into its own SGPR so adjacent packed params don't clobber each other
                    let dst_r = self.alloc_perm(Type::Scalar(ScalarType::U32))?.s32();
                    self.bind(&p.name, Loc::Sgpr32(dst_r), p.ty);
                    if let Type::Scalar(st) = p.ty {
                        sub32_fixups.push((dst_r, src_r, (p.offset & 3) * 8, st));
                    }
                }
            }
        }
        // Precompute `v4 = lane_id * 4` (and `v5 = lane_id * 16` when b128 is used) in the shadow
        // of kernarg s_loads!
        self.line("v_lshlrev_b32 v4, 2, v0");
        if self.ptr_analysis.uses_b128_lane_off {
            self.line("v_lshlrev_b32 v5, 4, v0");
        }
        if preload_dwords > 0 {
            self.emit_wait_km();
        }
        for (dst, src, shift, st) in sub32_fixups {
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

        // 3) Lower kernel body
        self.lower_block(&self.prog.body)?;
        self.wait_all_pending_loads();
        self.wait_pending_vstores();
        self.line("s_endpgm");
        Ok(())
    }

    fn lower_block(&mut self, stmts: &[Stmt]) -> Result<(), LangError> {
        let saved_s = self.perm_s;
        let saved_v = self.perm_v;
        self.scopes.push(HashMap::new());
        for st in stmts {
            self.reset_temps();
            self.lower_stmt(st)?;
        }
        self.scopes.pop();
        // If any inner local had a pending load before its VGPR/SGPR is reclaimed, wait now.
        if self.any_pending_vloads {
            for v in saved_v..self.perm_v {
                if self.pending_vloads[v as usize] {
                    self.emit_wait_load();
                    break;
                }
            }
        }
        if self.any_pending_ds {
            for v in saved_v..self.perm_v {
                if self.pending_ds[v as usize] {
                    self.emit_wait_ds();
                    break;
                }
            }
        }
        if self.any_pending_sloads {
            for s in saved_s..self.perm_s {
                if self.pending_sloads[s as usize] {
                    self.emit_wait_km();
                    break;
                }
            }
        }
        self.perm_s = saved_s;
        self.perm_v = saved_v;
        self.reset_temps();
        Ok(())
    }

    fn lower_stmt(&mut self, st: &Stmt) -> Result<(), LangError> {
        match &st.kind {
            StmtKind::Shared(_) => {}
            StmtKind::Block(inner) => {
                self.lower_block(inner)?;
            }
            StmtKind::DeclUninit { name, ty } => {
                let dst = self.alloc_perm(*ty)?;
                self.bind(name, dst, *ty);
            }
            StmtKind::Let { name, ty, init, .. } => {
                let ty = ty.expect("typeck annotates let");
                let dst = self.alloc_perm(ty)?;
                self.reset_temps();
                let (src, _) = self.lower_expr_into(init, Some(ty), Some(dst))?;
                self.emit_move(dst, src);
                self.bind(name, dst, ty);
            }
            StmtKind::LetQuad {
                names,
                elem_ty,
                init,
                ..
            } => {
                let elem = elem_ty.expect("typeck annotates LetQuad");
                let base_v = self.alloc_perm_v128()?;
                self.reset_temps();
                let ExprKind::Call { name: cname, args } = &init.kind else {
                    unreachable!()
                };
                self.wait_vstores_for_ptr(&args[0]);
                match cname.as_str() {
                    "vload4" => {
                        let (p, _, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                        if off > 0 {
                            self.line(format!(
                                "global_load_b128 v[{}:{}], v5, s[{}:{}] offset:{off}",
                                base_v,
                                base_v + 3,
                                p,
                                p + 1
                            ));
                        } else {
                            self.line(format!(
                                "global_load_b128 v[{}:{}], v5, s[{}:{}]",
                                base_v,
                                base_v + 3,
                                p,
                                p + 1
                            ));
                        }
                    }
                    "vload4_masked" => {
                        let (p, _, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                        let (mloc, _) = self.lower_expr(&args[1], Some(Type::Mask))?;
                        let fb_lit = self.try_inline_val_lit(&args[2]);
                        let fbloc = if fb_lit.is_none() {
                            Some(self.lower_expr(&args[2], Some(Type::Scalar(elem)))?.0)
                        } else {
                            None
                        };
                        for k in 0..4u8 {
                            if let Some(ref lit) = fb_lit {
                                self.line(format!("v_mov_b32 v{}, {lit}", base_v + k));
                            } else {
                                self.line(format!(
                                    "v_mov_b32 v{}, s{}",
                                    base_v + k,
                                    fbloc.unwrap().s32()
                                ));
                            }
                        }
                        self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                        if off > 0 {
                            self.line(format!(
                                "global_load_b128 v[{}:{}], v5, s[{}:{}] offset:{off}",
                                base_v,
                                base_v + 3,
                                p,
                                p + 1
                            ));
                        } else {
                            self.line(format!(
                                "global_load_b128 v[{}:{}], v5, s[{}:{}]",
                                base_v,
                                base_v + 3,
                                p,
                                p + 1
                            ));
                        }
                        self.line("s_mov_b32 exec_lo, s2");
                    }
                    "vgather4_masked" => {
                        let (p, _, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                        let (oloc, _) =
                            self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                        let (mloc, _) = self.lower_expr(&args[2], Some(Type::Mask))?;
                        let fb_lit = self.try_inline_val_lit(&args[3]);
                        let fbloc = if fb_lit.is_none() {
                            Some(self.lower_expr(&args[3], Some(Type::Scalar(elem)))?.0)
                        } else {
                            None
                        };
                        self.wait_if_pending_v(oloc.v32());
                        for k in 0..4u8 {
                            if let Some(ref lit) = fb_lit {
                                self.line(format!("v_mov_b32 v{}, {lit}", base_v + k));
                            } else {
                                self.line(format!(
                                    "v_mov_b32 v{}, s{}",
                                    base_v + k,
                                    fbloc.unwrap().s32()
                                ));
                            }
                        }
                        self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                        if off > 0 {
                            self.line(format!(
                                "global_load_b128 v[{}:{}], v{}, s[{}:{}] offset:{off}",
                                base_v,
                                base_v + 3,
                                oloc.v32(),
                                p,
                                p + 1
                            ));
                        } else {
                            self.line(format!(
                                "global_load_b128 v[{}:{}], v{}, s[{}:{}]",
                                base_v,
                                base_v + 3,
                                oloc.v32(),
                                p,
                                p + 1
                            ));
                        }
                        self.line("s_mov_b32 exec_lo, s2");
                    }
                    _ => unreachable!(),
                }
                for k in 0..4u8 {
                    self.mark_pending_vload(base_v + k);
                    self.bind(&names[k as usize], Loc::Vgpr32(base_v + k), Type::Vec(elem));
                }
            }
            StmtKind::Assign { name, value } => {
                let (dst, ty) = self.lookup(name).ok_or_else(|| {
                    LangError::new(st.span.line, st.span.col, format!("unknown var '{name}'"))
                })?;
                match dst {
                    Loc::Vgpr32(v) => self.wait_if_pending_v(v),
                    Loc::Sgpr32(s) => self.wait_if_pending_s(s),
                    Loc::Sgpr64(s) => {
                        self.wait_if_pending_s(s);
                        self.wait_if_pending_s(s + 1);
                    }
                    Loc::Kernarg(_) => unreachable!("kernarg params are immutable"),
                }
                let (src, _) = self.lower_expr_into(value, Some(ty), Some(dst))?;
                self.emit_move(dst, src);
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                self.wait_all_pending_loads();
                let lbl_else = self.new_label("else");
                let lbl_end = self.new_label("endif");
                if else_body.is_empty() {
                    self.emit_cond_branch(cond, false, &lbl_end)?;
                    self.wait_all_pending_loads();
                    self.lower_block(then_body)?;
                    self.wait_all_pending_loads();
                    self.raw(format!("{lbl_end}:"));
                } else {
                    self.emit_cond_branch(cond, false, &lbl_else)?;
                    self.wait_all_pending_loads();
                    self.lower_block(then_body)?;
                    self.wait_all_pending_loads();
                    self.line(format!("s_branch {lbl_end}"));
                    self.raw(format!("{lbl_else}:"));
                    self.lower_block(else_body)?;
                    self.wait_all_pending_loads();
                    self.raw(format!("{lbl_end}:"));
                }
            }
            StmtKind::For {
                var,
                start,
                end,
                step,
                unroll,
                body,
            } => {
                self.wait_all_pending_loads();
                let (sloc, sty) = self.lower_expr(start, Some(Type::Scalar(ScalarType::U32)))?;
                let signed = matches!(sty, Type::Scalar(ScalarType::I32));
                let var_loc = self.alloc_perm(sty)?;
                let end_loc = self.alloc_perm(sty)?;
                let step_loc = self.alloc_perm(sty)?;
                self.emit_move(var_loc, sloc);

                self.reset_temps();
                let (eloc, _) = self.lower_expr(end, Some(sty))?;
                self.emit_move(end_loc, eloc);

                self.reset_temps();
                if let Some(se) = step {
                    let (stloc, _) = self.lower_expr(se, Some(sty))?;
                    self.emit_move(step_loc, stloc);
                } else {
                    self.line(format!("s_mov_b32 s{}, 1", step_loc.s32()));
                }

                let unroll_n = match unroll {
                    UnrollHint::Resolved(n) => (*n).max(1),
                    _ => 1,
                };
                let cmp_op = if signed { "s_cmp_ge_i32" } else { "s_cmp_ge_u32" };
                let add_op = self.s_add_op();
                let sub_op = self.s_sub_op();

                self.scopes.push(HashMap::new());
                self.bind(var, var_loc, sty);
                self.loop_depth += 1;

                if unroll_n > 1 {
                    let nstep_loc = self.alloc_perm(sty)?;
                    self.line(format!("s_mov_b32 s2, {unroll_n}"));
                    self.line(format!(
                        "s_mul_i32 s{}, s{}, s2",
                        nstep_loc.s32(),
                        step_loc.s32()
                    ));
                    let lbl_main = self.new_label("for_unroll");
                    let lbl_tail = self.new_label("for_tail");
                    let lbl_done = self.new_label("endfor");
                    self.raw(format!("{lbl_main}:"));
                    self.line(format!(
                        "{cmp_op} s{}, s{}",
                        var_loc.s32(),
                        end_loc.s32()
                    ));
                    self.line(format!("s_cbranch_scc1 {lbl_done}"));
                    self.line(format!(
                        "{sub_op} s2, s{}, s{}",
                        end_loc.s32(),
                        var_loc.s32()
                    ));
                    let lt_op = if signed { "s_cmp_lt_i32" } else { "s_cmp_lt_u32" };
                    self.line(format!("{lt_op} s2, s{}", nstep_loc.s32()));
                    self.line(format!("s_cbranch_scc1 {lbl_tail}"));

                    for _ in 0..unroll_n {
                        self.lower_block(body)?;
                        self.line(format!(
                            "{add_op} s{}, s{}, s{}",
                            var_loc.s32(),
                            var_loc.s32(),
                            step_loc.s32()
                        ));
                    }
                    self.wait_all_pending_loads();
                    self.line(format!("s_branch {lbl_main}"));

                    self.raw(format!("{lbl_tail}:"));
                    self.line(format!(
                        "{cmp_op} s{}, s{}",
                        var_loc.s32(),
                        end_loc.s32()
                    ));
                    self.line(format!("s_cbranch_scc1 {lbl_done}"));
                    self.lower_block(body)?;
                    self.wait_all_pending_loads();
                    self.line(format!(
                        "{add_op} s{}, s{}, s{}",
                        var_loc.s32(),
                        var_loc.s32(),
                        step_loc.s32()
                    ));
                    self.line(format!("s_branch {lbl_tail}"));
                    self.raw(format!("{lbl_done}:"));
                } else {
                    let lbl_loop = self.new_label("for");
                    let lbl_done = self.new_label("endfor");
                    self.raw(format!("{lbl_loop}:"));
                    self.line(format!(
                        "{cmp_op} s{}, s{}",
                        var_loc.s32(),
                        end_loc.s32()
                    ));
                    self.line(format!("s_cbranch_scc1 {lbl_done}"));
                    self.lower_block(body)?;
                    self.wait_all_pending_loads();
                    self.line(format!(
                        "{add_op} s{}, s{}, s{}",
                        var_loc.s32(),
                        var_loc.s32(),
                        step_loc.s32()
                    ));
                    self.line(format!("s_branch {lbl_loop}"));
                    self.raw(format!("{lbl_done}:"));
                }
                self.loop_depth -= 1;
                self.scopes.pop();
            }
            StmtKind::While { cond, body } => {
                self.wait_all_pending_loads();
                let lbl_loop = self.new_label("while");
                let lbl_done = self.new_label("endwhile");
                self.raw(format!("{lbl_loop}:"));
                self.reset_temps();
                self.emit_cond_branch(cond, false, &lbl_done)?;
                self.wait_all_pending_loads();
                self.loop_depth += 1;
                self.lower_block(body)?;
                self.loop_depth -= 1;
                self.wait_all_pending_loads();
                self.line(format!("s_branch {lbl_loop}"));
                self.raw(format!("{lbl_done}:"));
            }
            StmtKind::Expr(e) => {
                let _ = self.lower_expr(e, None)?;
            }
            StmtKind::Asm(ab) => {
                self.wait_all_pending_loads();
                self.wait_pending_vstores();
                self.has_issued_store = true;
                if let Some(raw_asm) = select_asm_target(self.arch, &ab.targets) {
                    let mut subs: HashMap<String, String> = HashMap::new();
                    for name in ab.inputs.iter().chain(ab.inouts.iter()) {
                        let (loc, _) = self.lookup(name).ok_or_else(|| {
                            LangError::new(
                                st.span.line,
                                st.span.col,
                                format!("@asm var '{name}' not in scope"),
                            )
                        })?;
                        subs.insert(name.clone(), loc.asm_name());
                    }
                    for i in 0..ab.scratch_s {
                        let r = self.alloc_temp_s32()?;
                        subs.insert(format!("s{i}"), format!("s{r}"));
                    }
                    for i in 0..ab.scratch_v {
                        let r = self.alloc_temp_v32()?;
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
                        let expanded = expand_asm_placeholders(trimmed, &subs, st.span)?;
                        if expanded.ends_with(':') {
                            self.raw(expanded);
                        } else {
                            self.line(expanded);
                        }
                    }
                    self.raw("    ; --- end @asm ---");
                } else if let Some(fb) = &ab.fallback {
                    self.lower_block(fb)?;
                } else {
                    return Err(LangError::new(
                        st.span.line,
                        st.span.col,
                        "no matching @target or @fallback in @asm",
                    ));
                }
            }
            StmtKind::Return(_) => {
                self.wait_all_pending_loads();
                self.wait_pending_vstores();
                self.line("s_endpgm");
            }
            StmtKind::IfConst { .. } => unreachable!(),
        }
        Ok(())
    }

    fn emit_move(&mut self, dst: Loc, src: Loc) {
        match (dst, src) {
            (Loc::Sgpr32(d), Loc::Sgpr32(s)) if d != s => {
                self.wait_if_pending_s(s);
                self.wait_if_pending_s(d);
                self.line(format!("s_mov_b32 s{d}, s{s}"));
            }
            (Loc::Sgpr64(d), Loc::Sgpr64(s)) if d != s => {
                self.wait_if_pending_s(s);
                self.wait_if_pending_s(s + 1);
                self.wait_if_pending_s(d);
                self.wait_if_pending_s(d + 1);
                self.line(format!("s_mov_b64 s[{}:{}], s[{}:{}]", d, d + 1, s, s + 1));
            }
            (Loc::Vgpr32(d), Loc::Vgpr32(s)) if d != s => {
                self.wait_if_pending_v(s);
                self.wait_if_pending_v(d);
                self.line(format!("v_mov_b32 v{d}, v{s}"));
            }
            _ => {}
        }
    }

    /// True if `e` evaluates to a `vec<f32>`.
    fn is_vec_f32_expr(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Ident(n) => matches!(self.lookup(n), Some((_, Type::Vec(ScalarType::F32)))),
            ExprKind::Unary { expr, .. } => self.is_vec_f32_expr(expr),
            ExprKind::Cast { expr, ty } => {
                *ty == Type::Vec(ScalarType::F32)
                    || (*ty == Type::Scalar(ScalarType::F32) && self.is_vec_expr(expr))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                    && (self.is_vec_f32_expr(lhs) || self.is_vec_f32_expr(rhs))
            }
            ExprKind::Call { name, args } => match name.as_str() {
                "splat" => args.first().is_some_and(|a| self.is_scalar_f32_expr(a)),
                "bitcast_f32" => args.first().is_some_and(|a| self.is_vec_expr(a)),
                "fma" | "min" | "max" | "sqrt" | "rsqrt" | "rcp" | "abs" | "exp" | "exp2"
                | "log2" | "tanh" | "sin" | "cos" | "floor" | "ceil" | "trunc" => {
                    args.first().is_some_and(|a| self.is_vec_f32_expr(a))
                }
                "select" => args.get(1).is_some_and(|a| self.is_vec_f32_expr(a)),
                "wave_shuffle_xor" => args.first().is_some_and(|a| self.is_vec_f32_expr(a)),
                "svload" | "svload_at" => {
                    if let Some(ExprKind::Ident(bname)) = args.first().map(|a| &a.kind) {
                        self.prog
                            .shared_bufs
                            .iter()
                            .find(|b| b.name == *bname)
                            .is_some_and(|b| b.elem_ty == ScalarType::F32)
                    } else {
                        false
                    }
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn is_vec_expr(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Ident(n) => matches!(self.lookup(n), Some((_, Type::Vec(_)))),
            ExprKind::Unary { expr, .. } => self.is_vec_expr(expr),
            ExprKind::Cast { expr, ty } => ty.is_vec() || self.is_vec_expr(expr),
            ExprKind::Binary { lhs, rhs, .. } => self.is_vec_expr(lhs) || self.is_vec_expr(rhs),
            ExprKind::Call { name, args } => match name.as_str() {
                "lane_id" | "splat" | "vload" | "vload_masked" | "vgather_masked"
                | "vgather_masked_wide" | "svload" | "svload_at" | "svatomic_add" | "select"
                | "wave_shuffle_xor" | "mask_prefix_count" => true,
                "fma" | "min" | "max" | "sqrt" | "rsqrt" | "rcp" | "abs" | "exp" | "exp2"
                | "log2" | "tanh" | "sin" | "cos" | "floor" | "ceil" | "trunc" | "mul_hi"
                | "bitcast_u32" | "bitcast_f32" => args.first().is_some_and(|a| self.is_vec_expr(a)),
                _ => false,
            },
            _ => false,
        }
    }

    /// True if `e` evaluates to a scalar `f32`.
    fn is_scalar_f32_expr(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::FloatLit(_) => true,
            ExprKind::Ident(n) => {
                matches!(self.lookup(n), Some((_, Type::Scalar(ScalarType::F32))))
                    || matches!(self.prog.consts.get(n), Some((_, ConstVal::Float(_))))
            }
            ExprKind::Unary {
                op: UnOp::Neg,
                expr,
            } => self.is_scalar_f32_expr(expr),
            ExprKind::Cast { expr, ty } => {
                *ty == Type::Scalar(ScalarType::F32) && !self.is_vec_expr(expr)
            }
            ExprKind::Binary { op, lhs, rhs } => {
                matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                    && self.is_scalar_f32_expr(lhs)
                    && !self.is_vec_expr(rhs)
            }
            ExprKind::Call { name, args } => match name.as_str() {
                "fma" | "min" | "max" | "sqrt" | "rsqrt" | "rcp" | "abs" | "exp" | "exp2"
                | "log2" | "tanh" | "sin" | "cos" | "floor" | "ceil" | "trunc" => {
                    args.first().is_some_and(|a| self.is_scalar_f32_expr(a))
                }
                "reduce_sum" | "reduce_max" | "reduce_min" => {
                    args.first().is_some_and(|a| self.is_vec_f32_expr(a))
                }
                "bitcast_f32" => args.first().is_some_and(|a| !self.is_vec_expr(a)),
                "sload" => {
                    if let Some(ExprKind::Ident(bname)) = args.first().map(|a| &a.kind) {
                        self.prog
                            .shared_bufs
                            .iter()
                            .find(|b| b.name == *bname)
                            .is_some_and(|b| b.elem_ty == ScalarType::F32)
                    } else {
                        false
                    }
                }
                "load" => {
                    args.first()
                        .and_then(|a| self.infer_ptr_elem(a))
                        .is_some_and(|elem| elem.value_type() == ScalarType::F32)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn infer_ptr_elem(&self, e: &Expr) -> Option<ScalarType> {
        match &e.kind {
            ExprKind::Ident(n) => match self.lookup(n) {
                Some((_, Type::Ptr(elem))) => Some(elem),
                _ => None,
            },
            ExprKind::Cast {
                ty: Type::Ptr(elem),
                ..
            } => Some(*elem),
            ExprKind::Binary {
                op: BinOp::Add | BinOp::Sub,
                lhs,
                ..
            } => self.infer_ptr_elem(lhs),
            ExprKind::Call { name, args } if name == "byte_offset" && !args.is_empty() => {
                self.infer_ptr_elem(&args[0])
            }
            _ => None,
        }
    }

    /// True if `e` is a scalar `f32` operation that natively runs on VALU (avoiding
    /// `v_readfirstlane_b32` -> `v_mov_b32` VALU<->SALU round-trips when kept in VGPRs).
    fn is_scalar_f32_valu_op(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Binary { op, lhs, rhs } => {
                matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                    && self.is_scalar_f32_expr(lhs)
                    && !self.is_vec_expr(rhs)
            }
            ExprKind::Cast {
                expr,
                ty: Type::Scalar(ScalarType::F32),
            } => !self.is_vec_expr(expr) && !self.is_scalar_f32_expr(expr),
            ExprKind::Unary {
                op: UnOp::Neg,
                expr,
            } => self.is_scalar_f32_valu_op(expr),
            ExprKind::Call { name, args } => match name.as_str() {
                "fma" | "min" | "max" | "sqrt" | "rsqrt" | "rcp" | "abs" | "exp" | "exp2"
                | "log2" | "tanh" | "sin" | "cos" | "floor" | "ceil" | "trunc" => {
                    args.first().is_some_and(|a| self.is_scalar_f32_expr(a))
                }
                "reduce_sum" | "reduce_max" | "reduce_min" => {
                    args.first().is_some_and(|a| self.is_vec_f32_expr(a))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// True if `e` is a compound scalar `f32` VALU tree with at least one nested VALU child.
    fn is_compound_scalar_f32(&self, e: &Expr) -> bool {
        if !self.is_scalar_f32_valu_op(e) {
            return false;
        }
        match &e.kind {
            ExprKind::Binary { lhs, rhs, .. } => {
                self.is_scalar_f32_valu_op(lhs) || self.is_scalar_f32_valu_op(rhs)
            }
            ExprKind::Unary { expr, .. } => self.is_scalar_f32_valu_op(expr),
            ExprKind::Call { name, args } => {
                if matches!(name.as_str(), "reduce_sum" | "reduce_max" | "reduce_min") {
                    false
                } else {
                    args.iter().any(|a| self.is_scalar_f32_valu_op(a))
                }
            }
            _ => false,
        }
    }

    /// Evaluate a scalar `f32` expression tree directly into VGPR `dst_v` (uniform across all
    /// 32 lanes), eliminating intermediate `v_readfirstlane_b32` <-> `v_mov_b32` round-trips.
    fn lower_scalar_f32_in_v(&mut self, e: &Expr, dst_v: u8) -> Result<(), LangError> {
        debug_assert!(dst_v >= 8);
        match &e.kind {
            ExprKind::FloatLit(f) => {
                if let Some(lit) = rdna_inline_f32_lit(*f) {
                    self.line(format!("v_mov_b32 v{dst_v}, {lit}"));
                } else {
                    self.line(format!("v_mov_b32 v{dst_v}, 0x{:08x}", f.to_bits()));
                }
                Ok(())
            }
            ExprKind::Unary {
                op: UnOp::Neg,
                expr,
            } if self.is_scalar_f32_valu_op(expr) => {
                self.lower_scalar_f32_in_v(expr, dst_v)?;
                self.line(format!("v_xor_b32 v{dst_v}, 0x80000000, v{dst_v}"));
                Ok(())
            }
            ExprKind::Cast {
                expr,
                ty: Type::Scalar(ScalarType::F32),
            } => {
                let (loc, src_ty) = self.lower_expr(expr, None)?;
                match src_ty {
                    Type::Scalar(ScalarType::F32) => {
                        self.line(format!("v_mov_b32 v{dst_v}, s{}", loc.s32()));
                    }
                    Type::Scalar(ScalarType::I32) => {
                        self.line(format!("v_cvt_f32_i32 v{dst_v}, s{}", loc.s32()));
                    }
                    Type::Scalar(ScalarType::U32) => {
                        self.line(format!("v_cvt_f32_u32 v{dst_v}, s{}", loc.s32()));
                    }
                    _ => {
                        let (sloc, _) = self.lower_cast(loc, src_ty, ScalarType::F32, e.span)?;
                        self.line(format!("v_mov_b32 v{dst_v}, s{}", sloc.s32()));
                    }
                }
                Ok(())
            }
            ExprKind::Binary { op, lhs, rhs }
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) =>
            {
                let lhs_v = self.is_scalar_f32_valu_op(lhs);
                let rhs_v = self.is_scalar_f32_valu_op(rhs);
                // Fast path: one operand is a leaf (inline lit or SGPR) and op is Add/Sub/Mul
                if !matches!(op, BinOp::Div) && (!lhs_v || !rhs_v) {
                    let (tree_expr, leaf_expr, leaf_is_lhs) = if rhs_v && !lhs_v {
                        (rhs, lhs, true)
                    } else {
                        (lhs, rhs, false)
                    };
                    self.lower_scalar_f32_in_v(tree_expr, dst_v)?;
                    let src0 = if let Some(lit) = self.try_inline_val_lit(leaf_expr) {
                        lit
                    } else {
                        let (sloc, _) =
                            self.lower_expr(leaf_expr, Some(Type::Scalar(ScalarType::F32)))?;
                        format!("s{}", sloc.s32())
                    };
                    match op {
                        BinOp::Add => self.line(format!("v_add_f32 v{dst_v}, {src0}, v{dst_v}")),
                        BinOp::Mul => self.line(format!("v_mul_f32 v{dst_v}, {src0}, v{dst_v}")),
                        BinOp::Sub => {
                            let sop = if leaf_is_lhs {
                                "v_sub_f32"
                            } else {
                                "v_subrev_f32"
                            };
                            self.line(format!("{sop} v{dst_v}, {src0}, v{dst_v}"));
                        }
                        _ => unreachable!(),
                    }
                    return Ok(());
                }
                let lv = self.alloc_temp_v32()?;
                self.lower_scalar_f32_in_v(lhs, lv)?;
                let rv = self.alloc_temp_v32()?;
                self.lower_scalar_f32_in_v(rhs, rv)?;
                match op {
                    BinOp::Add => self.line(format!("v_add_f32 v{dst_v}, v{lv}, v{rv}")),
                    BinOp::Sub => self.line(format!("v_sub_f32 v{dst_v}, v{lv}, v{rv}")),
                    BinOp::Mul => self.line(format!("v_mul_f32 v{dst_v}, v{lv}, v{rv}")),
                    BinOp::Div => {
                        self.line(format!("v_rcp_f32 v1, v{rv}"));
                        self.line(format!("v_mul_f32 v{dst_v}, v{lv}, v1"));
                    }
                    _ => unreachable!(),
                }
                Ok(())
            }
            ExprKind::Call { name, args } => match name.as_str() {
                "fma" => {
                    let av = self.alloc_temp_v32()?;
                    self.lower_scalar_f32_in_v(&args[0], av)?;
                    let bv = self.alloc_temp_v32()?;
                    self.lower_scalar_f32_in_v(&args[1], bv)?;
                    let cv = self.alloc_temp_v32()?;
                    self.lower_scalar_f32_in_v(&args[2], cv)?;
                    self.line(format!("v_fma_f32 v{dst_v}, v{av}, v{bv}, v{cv}"));
                    Ok(())
                }
                "min" | "max" => {
                    let op = if name == "max" {
                        self.v_max_f32_op()
                    } else {
                        self.v_min_f32_op()
                    };
                    let av = self.alloc_temp_v32()?;
                    self.lower_scalar_f32_in_v(&args[0], av)?;
                    let bv = self.alloc_temp_v32()?;
                    self.lower_scalar_f32_in_v(&args[1], bv)?;
                    self.line(format!("{op} v{dst_v}, v{av}, v{bv}"));
                    Ok(())
                }
                "sqrt" | "rsqrt" | "rcp" | "abs" | "exp2" | "exp" | "log2" | "tanh" | "sin"
                | "cos" | "floor" | "ceil" | "trunc" => {
                    if name == "exp" {
                        if let ExprKind::Unary {
                            op: UnOp::Neg,
                            expr: inner,
                        } = &args[0].kind
                        {
                            self.lower_scalar_f32_in_v(inner, dst_v)?;
                            self.line(format!("v_mul_f32 v1, 0xbfb8aa3b, v{dst_v}"));
                            self.line(format!("v_exp_f32 v{dst_v}, v1"));
                            return Ok(());
                        }
                    }
                    self.lower_scalar_f32_in_v(&args[0], dst_v)?;
                    self.emit_unary_f32_vec(name, dst_v, dst_v);
                    Ok(())
                }
                "reduce_sum" | "reduce_max" | "reduce_min" => {
                    let (vloc, _) = self.lower_expr(&args[0], None)?;
                    self.wait_if_pending_v(vloc.v32());
                    let comb = match name.as_str() {
                        "reduce_sum" => "v_add_f32",
                        "reduce_max" => self.v_max_f32_op(),
                        "reduce_min" => self.v_min_f32_op(),
                        _ => unreachable!(),
                    };
                    self.line(format!("v_mov_b32 v1, v{}", vloc.v32()));
                    self.line(format!("{comb}_dpp v1, v1, v1 quad_perm:[1,0,3,2]"));
                    self.line(format!("{comb}_dpp v1, v1, v1 quad_perm:[2,3,0,1]"));
                    self.line(format!("{comb}_dpp v1, v1, v1 row_xmask:4"));
                    self.line(format!("{comb}_dpp v1, v1, v1 row_xmask:8"));
                    self.line("s_mov_b32 s2, 0x76543210");
                    self.line("s_mov_b32 s3, 0xfedcba98");
                    self.line("v_permlanex16_b32 v2, v1, s2, s3");
                    self.line(format!("{comb} v{dst_v}, v1, v2"));
                    Ok(())
                }
                _ => {
                    let (sloc, _) = self.lower_expr(e, Some(Type::Scalar(ScalarType::F32)))?;
                    self.line(format!("v_mov_b32 v{dst_v}, s{}", sloc.s32()));
                    Ok(())
                }
            },
            _ => {
                if let Some(lit) = self.try_inline_val_lit(e) {
                    self.line(format!("v_mov_b32 v{dst_v}, {lit}"));
                } else {
                    let (sloc, _) = self.lower_expr(e, Some(Type::Scalar(ScalarType::F32)))?;
                    self.line(format!("v_mov_b32 v{dst_v}, s{}", sloc.s32()));
                }
                Ok(())
            }
        }
    }

    fn lower_expr(&mut self, e: &Expr, hint: Option<Type>) -> Result<(Loc, Type), LangError> {
        self.lower_expr_into(e, hint, None)
    }

    fn lower_expr_into(
        &mut self,
        e: &Expr,
        hint: Option<Type>,
        dst_hint: Option<Loc>,
    ) -> Result<(Loc, Type), LangError> {
        let dst_v_hint = match dst_hint {
            Some(Loc::Vgpr32(v)) => Some(v),
            _ => None,
        };
        let dst_s32_hint = match dst_hint {
            Some(Loc::Sgpr32(s)) => Some(s),
            _ => None,
        };
        // Evaluate compound scalar f32 trees entirely in VGPRs with a single v_readfirstlane_b32!
        if self.is_compound_scalar_f32(e) {
            let tv = self.alloc_temp_v32()?;
            self.lower_scalar_f32_in_v(e, tv)?;
            let d = match dst_s32_hint {
                Some(s) => {
                    self.wait_if_pending_s(s);
                    s
                }
                None => self.alloc_temp_s32()?,
            };
            self.line(format!("v_readfirstlane_b32 s{d}, v{tv}"));
            return Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::F32)));
        }
        let sp = e.span;
        match &e.kind {
            ExprKind::IntLit(v) => {
                let st = match hint {
                    Some(Type::Scalar(s)) if s.is_int() => s,
                    _ => ScalarType::U32,
                };
                if st.is_64bit() {
                    let r = match dst_hint {
                        Some(Loc::Sgpr64(s)) => {
                            self.wait_if_pending_s(s);
                            self.wait_if_pending_s(s + 1);
                            s
                        }
                        _ => self.alloc_temp_s64()?,
                    };
                    let lo = (*v as u64) as u32;
                    let hi = ((*v as u64) >> 32) as u32;
                    self.line(format!("s_mov_b32 s{r}, 0x{lo:x}"));
                    self.line(format!("s_mov_b32 s{}, 0x{hi:x}", r + 1));
                    Ok((Loc::Sgpr64(r), Type::Scalar(st)))
                } else {
                    let r = match dst_s32_hint {
                        Some(s) => {
                            self.wait_if_pending_s(s);
                            s
                        }
                        None => self.alloc_temp_s32()?,
                    };
                    self.line(format!("s_mov_b32 s{r}, 0x{:x}", *v as u32));
                    Ok((Loc::Sgpr32(r), Type::Scalar(st)))
                }
            }
            ExprKind::FloatLit(f) => {
                let r = match dst_s32_hint {
                    Some(s) => {
                        self.wait_if_pending_s(s);
                        s
                    }
                    None => self.alloc_temp_s32()?,
                };
                self.line(format!("s_mov_b32 s{r}, 0x{:08x}", f.to_bits()));
                Ok((Loc::Sgpr32(r), Type::Scalar(ScalarType::F32)))
            }
            ExprKind::BoolLit(b) => {
                let r = match dst_s32_hint {
                    Some(s) => {
                        self.wait_if_pending_s(s);
                        s
                    }
                    None => self.alloc_temp_s32()?,
                };
                self.line(format!("s_mov_b32 s{r}, {}", if *b { 1 } else { 0 }));
                Ok((Loc::Sgpr32(r), Type::Scalar(ScalarType::Bool)))
            }
            ExprKind::StrLit(_) => unreachable!("string literals are compile-time only"),
            ExprKind::Ident(name) => {
                if let Some((loc, ty)) = self.lookup(name) {
                    match loc {
                        Loc::Sgpr32(s) => {
                            self.wait_if_pending_s(s);
                            return Ok((loc, ty));
                        }
                        Loc::Sgpr64(s) => {
                            self.wait_if_pending_s(s);
                            self.wait_if_pending_s(s + 1);
                            return Ok((loc, ty));
                        }
                        Loc::Vgpr32(_) => return Ok((loc, ty)),
                        Loc::Kernarg(off) => {
                            match ty {
                                Type::Ptr(_) | Type::Scalar(ScalarType::U64 | ScalarType::I64) => {
                                    let r = self.alloc_temp_s64()?;
                                    self.line(format!(
                                        "s_load_b64 s[{}:{}], s[0:1], 0x{off:x}",
                                        r,
                                        r + 1
                                    ));
                                    self.emit_wait_km();
                                    return Ok((Loc::Sgpr64(r), ty));
                                }
                                Type::Scalar(st) => {
                                    let r = self.alloc_temp_s32()?;
                                    let aligned = off & !3;
                                    self.line(format!("s_load_b32 s{r}, s[0:1], 0x{aligned:x}"));
                                    self.emit_wait_km();
                                    let shift = (off & 3) * 8;
                                    if shift > 0 {
                                        self.line(format!("s_lshr_b32 s{r}, s{r}, {shift}"));
                                    }
                                    match st {
                                        ScalarType::U8 | ScalarType::Bool => {
                                            self.line(format!("s_and_b32 s{r}, s{r}, 0xff"));
                                        }
                                        ScalarType::I8 => {
                                            self.line(format!("s_sext_i32_i8 s{r}, s{r}"));
                                        }
                                        ScalarType::U16 => {
                                            self.line(format!("s_and_b32 s{r}, s{r}, 0xffff"));
                                        }
                                        ScalarType::I16 => {
                                            self.line(format!("s_sext_i32_i16 s{r}, s{r}"));
                                        }
                                        _ => {}
                                    }
                                    return Ok((Loc::Sgpr32(r), ty));
                                }
                                _ => unreachable!(),
                            }
                        }
                    }
                }
                if let Some((ConstType::Scalar(cty), cv)) = self.prog.consts.get(name) {
                    let cty = *cty;
                    return match cv {
                        ConstVal::Int(v) => {
                            let v = *v;
                            if cty.is_64bit() {
                                let r = self.alloc_temp_s64()?;
                                self.line(format!("s_mov_b32 s{r}, 0x{:x}", (v as u64) as u32));
                                self.line(format!(
                                    "s_mov_b32 s{}, 0x{:x}",
                                    r + 1,
                                    ((v as u64) >> 32) as u32
                                ));
                                Ok((Loc::Sgpr64(r), Type::Scalar(cty)))
                            } else {
                                let r = self.alloc_temp_s32()?;
                                self.line(format!("s_mov_b32 s{r}, 0x{:x}", v as u32));
                                Ok((Loc::Sgpr32(r), Type::Scalar(cty)))
                            }
                        }
                        ConstVal::Float(f) => {
                            let r = self.alloc_temp_s32()?;
                            self.line(format!("s_mov_b32 s{r}, 0x{:08x}", f.to_bits()));
                            Ok((Loc::Sgpr32(r), Type::Scalar(ScalarType::F32)))
                        }
                        ConstVal::Bool(b) => {
                            let r = self.alloc_temp_s32()?;
                            self.line(format!("s_mov_b32 s{r}, {}", if *b { 1 } else { 0 }));
                            Ok((Loc::Sgpr32(r), Type::Scalar(ScalarType::Bool)))
                        }
                        ConstVal::Str(_) => unreachable!(),
                    };
                }
                Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("undeclared identifier '{name}'"),
                ))
            }
            ExprKind::Field { base, field } => match (base.as_str(), field.as_str()) {
                ("gid", "x") => Ok((Loc::Sgpr32(self.s_gidx), Type::Scalar(ScalarType::U32))),
                ("gid", "y") => Ok((
                    Loc::Sgpr32(self.s_gidy.expect("wg_dims >= 2")),
                    Type::Scalar(ScalarType::U32),
                )),
                ("gid", "z") => Ok((
                    Loc::Sgpr32(self.s_gidz.expect("wg_dims >= 3")),
                    Type::Scalar(ScalarType::U32),
                )),
                ("gdim", _) => Err(LangError::new(
                    sp.line,
                    sp.col,
                    "`gdim.x`/`gdim.y` is not passed in hardware SGPRs on RDNA; pass grid dimensions as kernel parameters",
                )),
                _ => Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unknown field '{base}.{field}'"),
                )),
            },
            ExprKind::Unary { op, expr } => {
                let (loc, ty) = self.lower_expr(expr, hint)?;
                match (op, ty) {
                    (UnOp::Neg, Type::Scalar(ScalarType::F32)) => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_xor_b32 s{d}, s{}, 0x80000000", loc.s32()));
                        Ok((Loc::Sgpr32(d), ty))
                    }
                    (UnOp::Neg, Type::Scalar(ScalarType::I32)) => {
                        let d = self.alloc_temp_s32()?;
                        let sub_op = self.s_sub_op();
                        self.line(format!("{sub_op} s{d}, 0, s{}", loc.s32()));
                        Ok((Loc::Sgpr32(d), ty))
                    }
                    (UnOp::Neg, Type::Vec(ScalarType::F32)) => {
                        self.wait_if_pending_v(loc.v32());
                        let d = dst_v_hint.unwrap_or(self.alloc_temp_v32()?);
                        self.line(format!("v_xor_b32 v{d}, 0x80000000, v{}", loc.v32()));
                        Ok((Loc::Vgpr32(d), ty))
                    }
                    (UnOp::Neg, Type::Vec(ScalarType::I32)) => {
                        self.wait_if_pending_v(loc.v32());
                        let d = dst_v_hint.unwrap_or(self.alloc_temp_v32()?);
                        self.line(format!("v_sub_nc_u32 v{d}, 0, v{}", loc.v32()));
                        Ok((Loc::Vgpr32(d), ty))
                    }
                    (UnOp::Not, Type::Scalar(ScalarType::Bool)) => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_xor_b32 s{d}, s{}, 1", loc.s32()));
                        Ok((Loc::Sgpr32(d), ty))
                    }
                    (UnOp::Not, Type::Mask) => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_not_b32 s{d}, s{}", loc.s32()));
                        Ok((Loc::Sgpr32(d), Type::Mask))
                    }
                    _ => Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported unary op {op:?} for {ty}"),
                    )),
                }
            }
            ExprKind::Cast { expr, ty: dst_ty } => {
                let (loc, src_ty) = self.lower_expr(expr, None)?;
                match (src_ty, *dst_ty) {
                    (Type::Ptr(_), Type::Ptr(dst_elem)) => Ok((loc, Type::Ptr(dst_elem))),
                    (_, Type::Scalar(dst_st)) | (_, Type::Vec(dst_st)) => {
                        self.lower_cast(loc, src_ty, dst_st, sp)
                    }
                    _ => Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("cannot cast {src_ty} to {dst_ty}"),
                    )),
                }
            }
            ExprKind::Binary { op, lhs, rhs } => self.lower_binary(*op, lhs, rhs, dst_hint, sp),
            ExprKind::Call { name, args } => self.lower_call(name, args, dst_hint, sp),
        }
    }

    fn lower_cast(
        &mut self,
        loc: Loc,
        src_ty: Type,
        dst_st: ScalarType,
        sp: Span,
    ) -> Result<(Loc, Type), LangError> {
        match src_ty {
            Type::Scalar(src_st) => {
                if src_st == dst_st {
                    return Ok((loc, Type::Scalar(dst_st)));
                }
                match (src_st, dst_st) {
                    (ScalarType::U32, ScalarType::U64 | ScalarType::I64) => {
                        let d = self.alloc_temp_s64()?;
                        self.line(format!("s_mov_b32 s{d}, s{}", loc.s32()));
                        self.line(format!("s_mov_b32 s{}, 0", d + 1));
                        Ok((Loc::Sgpr64(d), Type::Scalar(dst_st)))
                    }
                    (ScalarType::I32, ScalarType::U64 | ScalarType::I64) => {
                        let d = self.alloc_temp_s64()?;
                        self.line(format!("s_mov_b32 s{d}, s{}", loc.s32()));
                        self.line(format!("s_ashr_i32 s{}, s{}, 31", d + 1, loc.s32()));
                        Ok((Loc::Sgpr64(d), Type::Scalar(dst_st)))
                    }
                    (ScalarType::U64 | ScalarType::I64, ScalarType::U32 | ScalarType::I32) => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_mov_b32 s{d}, s{}", loc.s64()));
                        Ok((Loc::Sgpr32(d), Type::Scalar(dst_st)))
                    }
                    (ScalarType::U32 | ScalarType::I32, ScalarType::F32) => {
                        let d = self.alloc_temp_s32()?;
                        let op = if src_st == ScalarType::I32 {
                            "v_cvt_f32_i32"
                        } else {
                            "v_cvt_f32_u32"
                        };
                        self.line(format!("{op} v1, s{}", loc.s32()));
                        self.line(format!("v_readfirstlane_b32 s{d}, v1"));
                        Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::F32)))
                    }
                    (ScalarType::F32, ScalarType::U32 | ScalarType::I32) => {
                        let d = self.alloc_temp_s32()?;
                        let op = if dst_st == ScalarType::I32 {
                            "v_cvt_i32_f32"
                        } else {
                            "v_cvt_u32_f32"
                        };
                        self.line(format!("{op} v1, s{}", loc.s32()));
                        self.line(format!("v_readfirstlane_b32 s{d}, v1"));
                        Ok((Loc::Sgpr32(d), Type::Scalar(dst_st)))
                    }
                    (a, b) if a.is_int() && b.is_int() && !a.is_64bit() && !b.is_64bit() => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_mov_b32 s{d}, s{}", loc.s32()));
                        Ok((Loc::Sgpr32(d), Type::Scalar(dst_st)))
                    }
                    _ => Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported scalar cast {src_st} -> {dst_st} on RDNA"),
                    )),
                }
            }
            Type::Vec(src_st) => {
                if src_st == dst_st {
                    return Ok((loc, Type::Vec(dst_st)));
                }
                self.wait_if_pending_v(loc.v32());
                let d = self.alloc_temp_v32()?;
                match (src_st, dst_st) {
                    (ScalarType::U32, ScalarType::F32) => {
                        self.line(format!("v_cvt_f32_u32 v{d}, v{}", loc.v32()));
                    }
                    (ScalarType::I32, ScalarType::F32) => {
                        self.line(format!("v_cvt_f32_i32 v{d}, v{}", loc.v32()));
                    }
                    (ScalarType::F32, ScalarType::U32) => {
                        self.line(format!("v_cvt_u32_f32 v{d}, v{}", loc.v32()));
                    }
                    (ScalarType::F32, ScalarType::I32) => {
                        self.line(format!("v_cvt_i32_f32 v{d}, v{}", loc.v32()));
                    }
                    (a, b) if a.is_int() && b.is_int() && !a.is_64bit() && !b.is_64bit() => {
                        self.line(format!("v_mov_b32 v{d}, v{}", loc.v32()));
                    }
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unsupported vector cast vec<{src_st}> -> vec<{dst_st}> on RDNA"),
                        ));
                    }
                }
                Ok((Loc::Vgpr32(d), Type::Vec(dst_st)))
            }
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("cannot cast {src_ty}"),
            )),
        }
    }

    fn emit_ptr_add_bytes(&mut self, base_s64: u8, off_loc: Loc, off_st: ScalarType) -> Result<u8, LangError> {
        let d = self.alloc_temp_s64()?;
        let add_op = self.s_add_op();
        let addc_op = self.s_addc_op();
        match off_loc {
            Loc::Sgpr64(o) => {
                self.line(format!("{add_op} s{d}, s{base_s64}, s{o}"));
                self.line(format!(
                    "{addc_op} s{}, s{}, s{}",
                    d + 1,
                    base_s64 + 1,
                    o + 1
                ));
            }
            Loc::Sgpr32(o) => {
                self.line(format!("{add_op} s{d}, s{base_s64}, s{o}"));
                if off_st.is_signed() {
                    self.line(format!("s_ashr_i32 s2, s{o}, 31"));
                    self.line(format!("{addc_op} s{}, s{}, s2", d + 1, base_s64 + 1));
                } else {
                    self.line(format!("{addc_op} s{}, s{}, 0", d + 1, base_s64 + 1));
                }
            }
            Loc::Vgpr32(_) | Loc::Kernarg(_) => unreachable!(),
        }
        Ok(d)
    }

    fn lower_binary(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        dst_hint: Option<Loc>,
        sp: Span,
    ) -> Result<(Loc, Type), LangError> {
        let dst_v_hint = match dst_hint {
            Some(Loc::Vgpr32(v)) => Some(v),
            _ => None,
        };
        let dst_s32_hint = match dst_hint {
            Some(Loc::Sgpr32(s)) => Some(s),
            _ => None,
        };
        // Fold trivial `x + 0` (common after `@unroll for k in 0..64 step W`)
        if op == BinOp::Add && matches!(rhs.kind, ExprKind::IntLit(0)) {
            return self.lower_expr_into(lhs, None, dst_hint);
        }
        // Strength-reduce vector/scalar integer `x * splat(2^k)` / `x * 2^k` to 1-cycle shift!
        if op == BinOp::Mul {
            if let Some(sh) = self.try_pow2_shift(rhs) {
                let (lloc, lty) = self.lower_expr(lhs, None)?;
                match lty {
                    Type::Vec(e) if e.is_int() && !e.is_64bit() => {
                        self.wait_if_pending_v(lloc.v32());
                        let d = match dst_v_hint {
                            Some(v) => v,
                            None => self.alloc_temp_v32()?,
                        };
                        self.wait_if_pending_v(d);
                        self.line(format!("v_lshlrev_b32 v{d}, {sh}, v{}", lloc.v32()));
                        return Ok((Loc::Vgpr32(d), lty));
                    }
                    Type::Scalar(e) if e.is_int() && !e.is_64bit() => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_lshl_b32 s{d}, s{}, {sh}", lloc.s32()));
                        return Ok((Loc::Sgpr32(d), lty));
                    }
                    _ => {}
                }
            } else if let Some(sh) = self.try_pow2_shift(lhs) {
                let (rloc, rty) = self.lower_expr(rhs, None)?;
                match rty {
                    Type::Vec(e) if e.is_int() && !e.is_64bit() => {
                        self.wait_if_pending_v(rloc.v32());
                        let d = match dst_v_hint {
                            Some(v) => v,
                            None => self.alloc_temp_v32()?,
                        };
                        self.wait_if_pending_v(d);
                        self.line(format!("v_lshlrev_b32 v{d}, {sh}, v{}", rloc.v32()));
                        return Ok((Loc::Vgpr32(d), rty));
                    }
                    Type::Scalar(e) if e.is_int() && !e.is_64bit() => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_lshl_b32 s{d}, s{}, {sh}", rloc.s32()));
                        return Ok((Loc::Sgpr32(d), rty));
                    }
                    _ => {}
                }
            }
        }
        // Unwrap `splat(scalar) <op> vec` directly into SGPR src0 on RDNA VOP2/VOP3/VOPC!
        let lhs_unwrapped_splat =
            Self::try_unwrap_splat(lhs).filter(|_| Self::try_unwrap_splat(rhs).is_none());
        let (lloc, lty) = if let Some(inner) = lhs_unwrapped_splat {
            self.lower_expr(inner, None)?
        } else {
            self.lower_expr(lhs, None)?
        };

        // Pointer + integer element offset
        if let (BinOp::Add, Type::Ptr(elem)) = (op, lty) {
            let (rloc, rty) = self.lower_expr(rhs, Some(Type::Scalar(ScalarType::U32)))?;
            let Type::Scalar(rst) = rty else { unreachable!() };
            let shift = match elem.size_bytes() {
                1 => 0,
                2 => 1,
                4 => 2,
                8 => 3,
                _ => unreachable!(),
            };
            let byte_off = if shift == 0 {
                rloc
            } else {
                match rloc {
                    Loc::Sgpr64(o) => {
                        let tmp = self.alloc_temp_s64()?;
                        self.line(format!(
                            "s_lshl_b64 s[{}:{}], s[{}:{}], {shift}",
                            tmp,
                            tmp + 1,
                            o,
                            o + 1
                        ));
                        Loc::Sgpr64(tmp)
                    }
                    Loc::Sgpr32(o) => {
                        // Widen 32-bit element index to 64-bit BEFORE shifting so >1G elements don't wrap!
                        let tmp = self.alloc_temp_s64()?;
                        self.line(format!("s_mov_b32 s{tmp}, s{o}"));
                        if rst.is_signed() {
                            self.line(format!("s_ashr_i32 s{}, s{o}, 31", tmp + 1));
                        } else {
                            self.line(format!("s_mov_b32 s{}, 0", tmp + 1));
                        }
                        self.line(format!(
                            "s_lshl_b64 s[{}:{}], s[{}:{}], {shift}",
                            tmp,
                            tmp + 1,
                            tmp,
                            tmp + 1
                        ));
                        Loc::Sgpr64(tmp)
                    }
                    Loc::Vgpr32(_) | Loc::Kernarg(_) => unreachable!(),
                }
            };
            let d = self.emit_ptr_add_bytes(lloc.s64(), byte_off, ScalarType::U64)?;
            return Ok((Loc::Sgpr64(d), Type::Ptr(elem)));
        }

        // Fast path: 32-bit scalar int with inline literal RHS (-16..=64) -> zero temp SGPRs!
        if let Type::Scalar(st) = lty {
            if st.is_int() && !st.is_64bit() {
                if let Some(imm) = self.try_inline_int_lit(rhs) {
                    let l = lloc.s32();
                    let d = match dst_s32_hint {
                        Some(s) => {
                            self.wait_if_pending_s(s);
                            s
                        }
                        None => self.alloc_temp_s32()?,
                    };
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
                        self.line(format!("s_cmp_{cc}_{suf} s{l}, {imm}"));
                        self.line(format!("s_cselect_b32 s{d}, 1, 0"));
                        return Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::Bool)));
                    }
                    let add_op = self.s_add_op();
                    let sub_op = self.s_sub_op();
                    match op {
                        BinOp::Add => self.line(format!("{add_op} s{d}, s{l}, {imm}")),
                        BinOp::Sub => self.line(format!("{sub_op} s{d}, s{l}, {imm}")),
                        BinOp::Mul => self.line(format!("s_mul_i32 s{d}, s{l}, {imm}")),
                        BinOp::BitAnd | BinOp::LogAnd => self.line(format!("s_and_b32 s{d}, s{l}, {imm}")),
                        BinOp::BitOr | BinOp::LogOr => self.line(format!("s_or_b32 s{d}, s{l}, {imm}")),
                        BinOp::BitXor => self.line(format!("s_xor_b32 s{d}, s{l}, {imm}")),
                        BinOp::Shl => self.line(format!("s_lshl_b32 s{d}, s{l}, {imm}")),
                        BinOp::Shr => {
                            let sh = if st.is_signed() { "s_ashr_i32" } else { "s_lshr_b32" };
                            self.line(format!("{sh} s{d}, s{l}, {imm}"));
                        }
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("unsupported scalar int op {op:?} on RDNA"),
                            ));
                        }
                    }
                    return Ok((Loc::Sgpr32(d), lty));
                }
            }
        }

        // Unwrap `vec <op> splat(scalar)` directly into SGPR src0 on RDNA VOP2/VOP3/VOPC!
        let (rloc, rty) = if lty.is_vec() {
            if let Some(inner) = Self::try_unwrap_splat(rhs) {
                let elem_hint = match lty {
                    Type::Vec(e) => Some(Type::Scalar(e)),
                    _ => None,
                };
                self.lower_expr(inner, elem_hint)?
            } else {
                self.lower_expr(rhs, Some(lty))?
            }
        } else if lhs_unwrapped_splat.is_some() {
            self.lower_expr(rhs, None)?
        } else {
            self.lower_expr(rhs, Some(lty))?
        };

        // Mask logical ops
        if lty == Type::Mask && rty == Type::Mask {
            let d = match dst_s32_hint {
                Some(s) => {
                    self.wait_if_pending_s(s);
                    s
                }
                None => self.alloc_temp_s32()?,
            };
            match op {
                BinOp::LogAnd => self.line(format!("s_and_b32 s{d}, s{}, s{}", lloc.s32(), rloc.s32())),
                BinOp::LogOr => self.line(format!("s_or_b32 s{d}, s{}, s{}", lloc.s32(), rloc.s32())),
                _ => return Err(LangError::new(sp.line, sp.col, "invalid mask operator")),
            }
            return Ok((Loc::Sgpr32(d), Type::Mask));
        }

        // Vector / mixed-vector ops (with direct SGPR src0 encoding on RDNA VOP2/VOP3/VOPC!)
        if lty.is_vec() || rty.is_vec() {
            let elem = match (lty, rty) {
                (Type::Vec(e), _) | (_, Type::Vec(e)) => e,
                _ => unreachable!(),
            };
            if let Loc::Vgpr32(v) = lloc {
                self.wait_if_pending_v(v);
            }
            if let Loc::Vgpr32(v) = rloc {
                self.wait_if_pending_v(v);
            }
            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                let d = match dst_s32_hint {
                    Some(s) => {
                        self.wait_if_pending_s(s);
                        s
                    }
                    None => self.alloc_temp_s32()?,
                };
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
                match (lloc, rloc) {
                    (Loc::Vgpr32(lv), Loc::Vgpr32(rv)) => {
                        self.line(format!("v_cmp_{}_{suf}_e64 s{d}, v{lv}, v{rv}", cmp_cc(op)));
                    }
                    (Loc::Sgpr32(ls), Loc::Vgpr32(rv)) => {
                        self.line(format!("v_cmp_{}_{suf}_e64 s{d}, s{ls}, v{rv}", cmp_cc(op)));
                    }
                    (Loc::Vgpr32(lv), Loc::Sgpr32(rs)) => {
                        let flipped = match op {
                            BinOp::Lt => BinOp::Gt,
                            BinOp::Le => BinOp::Ge,
                            BinOp::Gt => BinOp::Lt,
                            BinOp::Ge => BinOp::Le,
                            other => other,
                        };
                        self.line(format!(
                            "v_cmp_{}_{suf}_e64 s{d}, s{rs}, v{lv}",
                            cmp_cc(flipped)
                        ));
                    }
                    _ => unreachable!(),
                }
                return Ok((Loc::Sgpr32(d), Type::Mask));
            }
            let d = match dst_v_hint {
                Some(v) => v,
                None => self.alloc_temp_v32()?,
            };
            self.wait_if_pending_v(d);
            // Direct SGPR src0 fast path for mixed scalar+vector integer & F32 ops
            if let (Loc::Sgpr32(s), Loc::Vgpr32(v)) | (Loc::Vgpr32(v), Loc::Sgpr32(s)) = (lloc, rloc)
            {
                let lhs_is_s = matches!(lloc, Loc::Sgpr32(_));
                match (op, elem) {
                    (BinOp::Add, ScalarType::F32) => {
                        self.line(format!("v_add_f32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::Mul, ScalarType::F32) => {
                        self.line(format!("v_mul_f32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::Sub, ScalarType::F32) => {
                        let sub_op = if lhs_is_s { "v_sub_f32" } else { "v_subrev_f32" };
                        self.line(format!("{sub_op} v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::Add, e) if e != ScalarType::F32 => {
                        self.line(format!("v_add_nc_u32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::Mul, e) if e != ScalarType::F32 => {
                        self.line(format!("v_mul_lo_u32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::BitAnd, _) => {
                        self.line(format!("v_and_b32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::BitOr, _) => {
                        self.line(format!("v_or_b32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::BitXor, _) => {
                        self.line(format!("v_xor_b32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::Sub, e) if e != ScalarType::F32 => {
                        let sub_op = if lhs_is_s {
                            "v_sub_nc_u32"
                        } else {
                            "v_subrev_nc_u32"
                        };
                        self.line(format!("{sub_op} v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::Shl, _) if !lhs_is_s => {
                        self.line(format!("v_lshlrev_b32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::Shr, ScalarType::I32) if !lhs_is_s => {
                        self.line(format!("v_ashrrev_i32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    (BinOp::Shr, _) if !lhs_is_s => {
                        self.line(format!("v_lshrrev_b32 v{d}, s{s}, v{v}"));
                        return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
                    }
                    _ => {}
                }
            }
            let lv = match lloc {
                Loc::Vgpr32(v) => v,
                Loc::Sgpr32(s) => {
                    let v = self.alloc_temp_v32()?;
                    self.line(format!("v_mov_b32 v{v}, s{s}"));
                    v
                }
                Loc::Sgpr64(_) | Loc::Kernarg(_) => unreachable!(),
            };
            let rv = match rloc {
                Loc::Vgpr32(v) => v,
                Loc::Sgpr32(s) => {
                    let v = self.alloc_temp_v32()?;
                    self.line(format!("v_mov_b32 v{v}, s{s}"));
                    v
                }
                Loc::Sgpr64(_) | Loc::Kernarg(_) => unreachable!(),
            };
            match (op, elem) {
                (BinOp::Add, ScalarType::F32) => self.line(format!("v_add_f32 v{d}, v{lv}, v{rv}")),
                (BinOp::Sub, ScalarType::F32) => self.line(format!("v_sub_f32 v{d}, v{lv}, v{rv}")),
                (BinOp::Mul, ScalarType::F32) => self.line(format!("v_mul_f32 v{d}, v{lv}, v{rv}")),
                (BinOp::Div, ScalarType::F32) => {
                    self.line(format!("v_rcp_f32 v1, v{rv}"));
                    self.line(format!("v_mul_f32 v{d}, v{lv}, v1"));
                }
                (BinOp::Add, _) => self.line(format!("v_add_nc_u32 v{d}, v{lv}, v{rv}")),
                (BinOp::Sub, _) => self.line(format!("v_sub_nc_u32 v{d}, v{lv}, v{rv}")),
                (BinOp::Mul, _) => self.line(format!("v_mul_lo_u32 v{d}, v{lv}, v{rv}")),
                (BinOp::BitAnd, _) => self.line(format!("v_and_b32 v{d}, v{lv}, v{rv}")),
                (BinOp::BitOr, _) => self.line(format!("v_or_b32 v{d}, v{lv}, v{rv}")),
                (BinOp::BitXor, _) => self.line(format!("v_xor_b32 v{d}, v{lv}, v{rv}")),
                (BinOp::Shl, _) => self.line(format!("v_lshlrev_b32 v{d}, v{rv}, v{lv}")),
                (BinOp::Shr, ScalarType::I32) => self.line(format!("v_ashrrev_i32 v{d}, v{rv}, v{lv}")),
                (BinOp::Shr, _) => self.line(format!("v_lshrrev_b32 v{d}, v{rv}, v{lv}")),
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported vector binary op {op:?} on vec<{elem}>"),
                    ));
                }
            }
            return Ok((Loc::Vgpr32(d), Type::Vec(elem)));
        }

        // Scalar ops
        let Type::Scalar(st) = lty else {
            return Err(LangError::new(sp.line, sp.col, format!("unsupported binary type {lty}")));
        };

        // Scalar 64-bit integer ops
        if st.is_64bit() {
            let l = lloc.s64();
            let r = rloc.s64();
            let add_op = self.s_add_op();
            let addc_op = self.s_addc_op();
            let sub_op = self.s_sub_op();
            let subb_op = self.s_subb_op();
            match op {
                BinOp::Add => {
                    let d = self.alloc_temp_s64()?;
                    self.line(format!("{add_op} s{d}, s{l}, s{r}"));
                    self.line(format!("{addc_op} s{}, s{}, s{}", d + 1, l + 1, r + 1));
                    return Ok((Loc::Sgpr64(d), lty));
                }
                BinOp::Sub => {
                    let d = self.alloc_temp_s64()?;
                    self.line(format!("{sub_op} s{d}, s{l}, s{r}"));
                    self.line(format!("{subb_op} s{}, s{}, s{}", d + 1, l + 1, r + 1));
                    return Ok((Loc::Sgpr64(d), lty));
                }
                BinOp::Mul => {
                    let d = self.alloc_temp_s64()?;
                    self.line(format!("s_mul_i32 s{d}, s{l}, s{r}"));
                    self.line(format!("s_mul_hi_u32 s{}, s{l}, s{r}", d + 1));
                    self.line(format!("s_mul_i32 s2, s{l}, s{}", r + 1));
                    self.line(format!("{add_op} s{}, s{}, s2", d + 1, d + 1));
                    self.line(format!("s_mul_i32 s2, s{}, s{r}", l + 1));
                    self.line(format!("{add_op} s{}, s{}, s2", d + 1, d + 1));
                    return Ok((Loc::Sgpr64(d), lty));
                }
                BinOp::Shl => {
                    let d = self.alloc_temp_s64()?;
                    self.line(format!("s_lshl_b64 s[{}:{}], s[{}:{}], s{r}", d, d + 1, l, l + 1));
                    return Ok((Loc::Sgpr64(d), lty));
                }
                BinOp::Shr => {
                    let d = self.alloc_temp_s64()?;
                    let sh = if st.is_signed() { "s_ashr_i64" } else { "s_lshr_b64" };
                    self.line(format!("{sh} s[{}:{}], s[{}:{}], s{r}", d, d + 1, l, l + 1));
                    return Ok((Loc::Sgpr64(d), lty));
                }
                BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                    let d = self.alloc_temp_s64()?;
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
                    return Ok((Loc::Sgpr64(d), lty));
                }
                BinOp::Eq | BinOp::Ne => {
                    let d = self.alloc_temp_s32()?;
                    let cop = if op == BinOp::Eq { "s_cmp_eq_u64" } else { "s_cmp_lg_u64" };
                    self.line(format!("{cop} s[{}:{}], s[{}:{}]", l, l + 1, r, r + 1));
                    self.line(format!("s_cselect_b32 s{d}, 1, 0"));
                    return Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::Bool)));
                }
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported 64-bit scalar op {op:?} on RDNA"),
                    ));
                }
            }
        }

        // Scalar 32-bit F32 ops (via v1/v2 scratch + v_readfirstlane_b32 for exact RDNA3.5/4 parity)
        if st == ScalarType::F32 {
            let l = lloc.s32();
            let r = rloc.s32();
            if matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                let d = self.alloc_temp_s32()?;
                let cc = match op {
                    BinOp::Eq => "eq",
                    BinOp::Ne => "neq",
                    BinOp::Lt => "lt",
                    BinOp::Le => "le",
                    BinOp::Gt => "gt",
                    BinOp::Ge => "ge",
                    _ => unreachable!(),
                };
                self.line(format!("v_mov_b32 v1, s{l}"));
                self.line(format!("v_mov_b32 v2, s{r}"));
                self.line(format!("v_cmp_{cc}_f32_e64 s2, v1, v2"));
                self.line(format!("s_and_b32 s{d}, s2, 1"));
                return Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::Bool)));
            }
            let d = self.alloc_temp_s32()?;
            self.line(format!("v_mov_b32 v1, s{l}"));
            self.line(format!("v_mov_b32 v2, s{r}"));
            match op {
                BinOp::Add => self.line("v_add_f32 v1, v1, v2"),
                BinOp::Sub => self.line("v_sub_f32 v1, v1, v2"),
                BinOp::Mul => self.line("v_mul_f32 v1, v1, v2"),
                BinOp::Div => {
                    self.line("v_rcp_f32 v2, v2");
                    self.line("v_mul_f32 v1, v1, v2");
                }
                _ => {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unsupported f32 scalar op {op:?}"),
                    ));
                }
            }
            self.line(format!("v_readfirstlane_b32 s{d}, v1"));
            return Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::F32)));
        }

        // Scalar 32-bit integer / bool ops (with inline literal folding for -16..=64!)
        let l = lloc.s32();
        let d = match dst_s32_hint {
            Some(s) => {
                self.wait_if_pending_s(s);
                s
            }
            None => self.alloc_temp_s32()?,
        };
        let rhs_imm = self.try_inline_int_lit(rhs);
        let rhs_tok = match rhs_imm {
            Some(v) => v.to_string(),
            None => format!("s{}", rloc.s32()),
        };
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
            self.line(format!("s_cmp_{cc}_{suf} s{l}, {rhs_tok}"));
            self.line(format!("s_cselect_b32 s{d}, 1, 0"));
            return Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::Bool)));
        }
        let add_op = self.s_add_op();
        let sub_op = self.s_sub_op();
        match op {
            BinOp::Add => self.line(format!("{add_op} s{d}, s{l}, {rhs_tok}")),
            BinOp::Sub => self.line(format!("{sub_op} s{d}, s{l}, {rhs_tok}")),
            BinOp::Mul => self.line(format!("s_mul_i32 s{d}, s{l}, {rhs_tok}")),
            BinOp::BitAnd | BinOp::LogAnd => self.line(format!("s_and_b32 s{d}, s{l}, {rhs_tok}")),
            BinOp::BitOr | BinOp::LogOr => self.line(format!("s_or_b32 s{d}, s{l}, {rhs_tok}")),
            BinOp::BitXor => self.line(format!("s_xor_b32 s{d}, s{l}, {rhs_tok}")),
            BinOp::Shl => self.line(format!("s_lshl_b32 s{d}, s{l}, {rhs_tok}")),
            BinOp::Shr => {
                let sh = if st.is_signed() { "s_ashr_i32" } else { "s_lshr_b32" };
                self.line(format!("{sh} s{d}, s{l}, {rhs_tok}"));
            }
            _ => {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unsupported scalar int op {op:?} on RDNA"),
                ));
            }
        }
        Ok((Loc::Sgpr32(d), lty))
    }

    fn lower_call(
        &mut self,
        name: &str,
        args: &[Expr],
        dst_hint: Option<Loc>,
        sp: Span,
    ) -> Result<(Loc, Type), LangError> {
        let dst_v_hint = match dst_hint {
            Some(Loc::Vgpr32(v)) => Some(v),
            _ => None,
        };
        let dst_s32_hint = match dst_hint {
            Some(Loc::Sgpr32(s)) => Some(s),
            _ => None,
        };
        let dst_s64_hint = match dst_hint {
            Some(Loc::Sgpr64(s)) => Some(s),
            _ => None,
        };
        match name {
            "lane_id" => Ok((Loc::Vgpr32(0), Type::Vec(ScalarType::U32))),
            "wave_id" => {
                if let Some(sw) = self.s_wave_id {
                    Ok((Loc::Sgpr32(sw), Type::Scalar(ScalarType::U32)))
                } else {
                    let d = self.alloc_temp_s32()?;
                    self.line(format!("s_mov_b32 s{d}, 0"));
                    Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::U32)))
                }
            }
            "barrier" => {
                self.emit_barrier();
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "sload" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let base_off = sh.byte_offset;
                let elem = sh.elem_ty;
                let (iloc, _) = self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                let d = self.alloc_temp_s32()?;
                self.line(format!("v_mov_b32 v1, s{}", iloc.s32()));
                self.line("v_lshlrev_b32 v1, 2, v1");
                if base_off > 0 {
                    self.line(format!("ds_load_b32 v2, v1 offset:{base_off}"));
                } else {
                    self.line("ds_load_b32 v2, v1");
                }
                self.emit_wait_ds();
                self.line(format!("v_readfirstlane_b32 s{d}, v2"));
                Ok((Loc::Sgpr32(d), Type::Scalar(elem)))
            }
            "sstore" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let base_off = sh.byte_offset;
                let elem = sh.elem_ty;
                let (iloc, _) = self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                let (vloc, _) = self.lower_expr(&args[2], Some(Type::Scalar(elem)))?;
                self.wait_all_pending_ds();
                self.line(format!("v_mov_b32 v1, s{}", iloc.s32()));
                self.line("v_lshlrev_b32 v1, 2, v1");
                self.line(format!("v_mov_b32 v2, s{}", vloc.s32()));
                self.line("s_mov_b32 s2, exec_lo");
                self.line("s_mov_b32 exec_lo, 1");
                if base_off > 0 {
                    self.line(format!("ds_store_b32 v1, v2 offset:{base_off}"));
                } else {
                    self.line("ds_store_b32 v1, v2");
                }
                self.line("s_mov_b32 exec_lo, s2");
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "svload" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let base_off = sh.byte_offset;
                let elem = sh.elem_ty;
                let (iloc, _) = self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                let d = match dst_v_hint {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                self.line(format!("v_add_nc_u32 v1, s{}, v0", iloc.s32()));
                self.line("v_lshlrev_b32 v1, 2, v1");
                if base_off > 0 {
                    self.line(format!("ds_load_b32 v{d}, v1 offset:{base_off}"));
                } else {
                    self.line(format!("ds_load_b32 v{d}, v1"));
                }
                self.mark_pending_ds(d);
                Ok((Loc::Vgpr32(d), Type::Vec(elem)))
            }
            "svstore" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let base_off = sh.byte_offset;
                let elem = sh.elem_ty;
                let (iloc, _) = self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                let (vloc, _) = self.lower_expr(&args[2], Some(Type::Vec(elem)))?;
                self.wait_if_pending_v(vloc.v32());
                self.wait_all_pending_ds();
                self.line(format!("v_add_nc_u32 v1, s{}, v0", iloc.s32()));
                self.line("v_lshlrev_b32 v1, 2, v1");
                if base_off > 0 {
                    self.line(format!("ds_store_b32 v1, v{} offset:{base_off}", vloc.v32()));
                } else {
                    self.line(format!("ds_store_b32 v1, v{}", vloc.v32()));
                }
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "svload_at" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let base_off = sh.byte_offset;
                let elem = sh.elem_ty;
                let (iloc, _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                self.wait_if_pending_v(iloc.v32());
                let d = match dst_v_hint {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                self.line(format!("v_lshlrev_b32 v1, 2, v{}", iloc.v32()));
                if base_off > 0 {
                    self.line(format!("ds_load_b32 v{d}, v1 offset:{base_off}"));
                } else {
                    self.line(format!("ds_load_b32 v{d}, v1"));
                }
                self.mark_pending_ds(d);
                Ok((Loc::Vgpr32(d), Type::Vec(elem)))
            }
            "svstore_at" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let base_off = sh.byte_offset;
                let elem = sh.elem_ty;
                let (iloc, _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (vloc, _) = self.lower_expr(&args[2], Some(Type::Vec(elem)))?;
                self.wait_if_pending_v(iloc.v32());
                self.wait_if_pending_v(vloc.v32());
                self.wait_all_pending_ds();
                self.line(format!("v_lshlrev_b32 v1, 2, v{}", iloc.v32()));
                if base_off > 0 {
                    self.line(format!(
                        "ds_store_b32 v1, v{} offset:{base_off}",
                        vloc.v32()
                    ));
                } else {
                    self.line(format!("ds_store_b32 v1, v{}", vloc.v32()));
                }
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "svatomic_add" => {
                let ExprKind::Ident(ref bname) = args[0].kind else { unreachable!() };
                let sh = self
                    .prog
                    .shared_bufs
                    .iter()
                    .find(|b| b.name == *bname)
                    .unwrap();
                let base_off = sh.byte_offset;
                let elem = sh.elem_ty;
                let (iloc, _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (vloc, _) = self.lower_expr(&args[2], Some(Type::Vec(elem)))?;
                let (mloc, _) = self.lower_expr(&args[3], Some(Type::Mask))?;
                self.wait_if_pending_v(iloc.v32());
                self.wait_if_pending_v(vloc.v32());
                self.wait_all_pending_ds();
                let d = match dst_v_hint.filter(|&v| v != iloc.v32() && v != vloc.v32()) {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                self.line(format!("v_lshlrev_b32 v1, 2, v{}", iloc.v32()));
                self.line(format!("v_mov_b32 v{d}, 0"));
                self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                if base_off > 0 {
                    self.line(format!(
                        "ds_add_rtn_u32 v{d}, v1, v{} offset:{base_off}",
                        vloc.v32()
                    ));
                } else {
                    self.line(format!("ds_add_rtn_u32 v{d}, v1, v{}", vloc.v32()));
                }
                self.line("s_mov_b32 exec_lo, s2");
                self.emit_wait_ds();
                Ok((Loc::Vgpr32(d), Type::Vec(elem)))
            }
            "mask_any" => {
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                let d = match dst_s32_hint {
                    Some(s) => {
                        self.wait_if_pending_s(s);
                        s
                    }
                    None => self.alloc_temp_s32()?,
                };
                self.line(format!("s_cmp_lg_u32 s{}, 0", mloc.s32()));
                self.line(format!("s_cselect_b32 s{d}, 1, 0"));
                Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::Bool)))
            }
            "mask_count" => {
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                let d = match dst_s32_hint {
                    Some(s) => {
                        self.wait_if_pending_s(s);
                        s
                    }
                    None => self.alloc_temp_s32()?,
                };
                self.line(format!("s_bcnt1_i32_b32 s{d}, s{}", mloc.s32()));
                Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::U32)))
            }
            "mask_prefix_count" => {
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                let d = match dst_v_hint {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                self.line("v_mov_b32 v1, 0");
                self.line(format!("v_mbcnt_lo_u32_b32 v{d}, s{}, v1", mloc.s32()));
                Ok((Loc::Vgpr32(d), Type::Vec(ScalarType::U32)))
            }
            "wave_shuffle_xor" => {
                let (vloc, vty) = self.lower_expr(&args[0], None)?;
                let ExprKind::IntLit(mask) = args[1].kind else { unreachable!() };
                self.wait_if_pending_v(vloc.v32());
                let src_v = vloc.v32();
                let d = match dst_v_hint.filter(|&v| v != src_v) {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                match mask {
                    0 => {
                        if d != src_v {
                            self.line(format!("v_mov_b32 v{d}, v{src_v}"));
                        }
                    }
                    1 => self.line(format!("v_mov_b32_dpp v{d}, v{src_v} quad_perm:[1,0,3,2]")),
                    2 => self.line(format!("v_mov_b32_dpp v{d}, v{src_v} quad_perm:[2,3,0,1]")),
                    4 => self.line(format!("v_mov_b32_dpp v{d}, v{src_v} row_xmask:4")),
                    8 => self.line(format!("v_mov_b32_dpp v{d}, v{src_v} row_xmask:8")),
                    16 => {
                        self.line("s_mov_b32 s2, 0x76543210");
                        self.line("s_mov_b32 s3, 0xfedcba98");
                        self.line(format!("v_permlanex16_b32 v{d}, v{src_v}, s2, s3"));
                    }
                    m => {
                        let off = ((m as u32 & 31) << 10) | 0x1f;
                        self.line(format!("ds_swizzle_b32 v{d}, v{src_v} offset:0x{off:04x}"));
                        self.emit_wait_ds();
                    }
                }
                Ok((Loc::Vgpr32(d), vty))
            }
            "splat" => {
                if self.is_scalar_f32_valu_op(&args[0]) {
                    let d = match dst_v_hint {
                        Some(v) => v,
                        None => self.alloc_temp_v32()?,
                    };
                    self.wait_if_pending_v(d);
                    self.lower_scalar_f32_in_v(&args[0], d)?;
                    return Ok((Loc::Vgpr32(d), Type::Vec(ScalarType::F32)));
                }
                if let Some(lit) = self.try_inline_val_lit(&args[0]) {
                    let st = match &args[0].kind {
                        ExprKind::FloatLit(_) => ScalarType::F32,
                        ExprKind::IntLit(_) => ScalarType::U32,
                        ExprKind::Ident(n) => match self.prog.consts[n].0 {
                            ConstType::Scalar(s) => s,
                            ConstType::Str => unreachable!(),
                        },
                        _ => unreachable!(),
                    };
                    let d = match dst_v_hint {
                        Some(v) => v,
                        None => self.alloc_temp_v32()?,
                    };
                    self.wait_if_pending_v(d);
                    self.line(format!("v_mov_b32 v{d}, {lit}"));
                    return Ok((Loc::Vgpr32(d), Type::Vec(st)));
                }
                let (sloc, sty) = self.lower_expr(&args[0], None)?;
                let Type::Scalar(st) = sty else { unreachable!() };
                let d = match dst_v_hint {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                self.line(format!("v_mov_b32 v{d}, s{}", sloc.s32()));
                Ok((Loc::Vgpr32(d), Type::Vec(st)))
            }
            "mul_wide" => {
                let (aloc, _) = self.lower_expr(&args[0], Some(Type::Scalar(ScalarType::U32)))?;
                let (bloc, _) = self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                let d = self.alloc_temp_s64()?;
                self.line(format!("s_mul_i32 s{d}, s{}, s{}", aloc.s32(), bloc.s32()));
                self.line(format!(
                    "s_mul_hi_u32 s{}, s{}, s{}",
                    d + 1,
                    aloc.s32(),
                    bloc.s32()
                ));
                Ok((Loc::Sgpr64(d), Type::Scalar(ScalarType::U64)))
            }
            "mul_hi" => {
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                let (bloc, _) = self.lower_expr(&args[1], Some(ty))?;
                match ty {
                    Type::Scalar(ScalarType::U32) => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_mul_hi_u32 s{d}, s{}, s{}", aloc.s32(), bloc.s32()));
                        Ok((Loc::Sgpr32(d), ty))
                    }
                    Type::Vec(ScalarType::U32) => {
                        self.wait_if_pending_v(aloc.v32());
                        self.wait_if_pending_v(bloc.v32());
                        let d = match dst_v_hint {
                            Some(v) => v,
                            None => self.alloc_temp_v32()?,
                        };
                        self.wait_if_pending_v(d);
                        self.line(format!("v_mul_hi_u32 v{d}, v{}, v{}", aloc.v32(), bloc.v32()));
                        Ok((Loc::Vgpr32(d), ty))
                    }
                    _ => unreachable!(),
                }
            }
            "byte_offset" => {
                let (ploc, pty) = self.lower_expr(&args[0], None)?;
                let (oloc, oty) = self.lower_expr(&args[1], Some(Type::Scalar(ScalarType::U64)))?;
                let Type::Scalar(ost) = oty else { unreachable!() };
                let d = self.emit_ptr_add_bytes(ploc.s64(), oloc, ost)?;
                Ok((Loc::Sgpr64(d), pty))
            }
            "is_null" => {
                let (ploc, _) = self.lower_expr(&args[0], None)?;
                let p = ploc.s64();
                let d = self.alloc_temp_s32()?;
                self.line(format!("s_or_b32 s2, s{p}, s{}", p + 1));
                self.line("s_cmp_eq_u32 s2, 0");
                self.line(format!("s_cselect_b32 s{d}, 1, 0"));
                Ok((Loc::Sgpr32(d), Type::Scalar(ScalarType::Bool)))
            }
            "load" => {
                self.wait_vstores_for_ptr(&args[0]);
                // Read-only uniform 32/64-bit loads (prologue or read-only pointer root) use the
                // scalar K$ (`s_load_b32`/`b64`) with constant offset folding and deferred waits!
                let can_kcache = (self.loop_depth == 0 && !self.has_issued_store)
                    || self.ptr_analysis.is_readonly_ptr(&args[0]);
                let (p, elem, off) = self.lower_ptr_with_offset(
                    &args[0],
                    if can_kcache { 0x7ffff } else { 4095 },
                )?;
                if can_kcache
                    && matches!(
                        elem,
                        ScalarType::U32
                            | ScalarType::I32
                            | ScalarType::F32
                            | ScalarType::U64
                            | ScalarType::I64
                    )
                {
                    if elem.is_64bit() {
                        if let Some(d) = dst_s64_hint
                            .filter(|&d| d != p && d != p + 1 && d + 1 != p && d + 1 != p + 1)
                        {
                            self.wait_if_pending_s(d);
                            self.wait_if_pending_s(d + 1);
                            self.line(format!(
                                "s_load_b64 s[{}:{}], s[{}:{}], 0x{off:x}",
                                d,
                                d + 1,
                                p,
                                p + 1
                            ));
                            self.mark_pending_sload(d);
                            self.mark_pending_sload(d + 1);
                            return Ok((Loc::Sgpr64(d), Type::Scalar(elem)));
                        }
                        let d = self.alloc_temp_s64()?;
                        self.line(format!(
                            "s_load_b64 s[{}:{}], s[{}:{}], 0x{off:x}",
                            d,
                            d + 1,
                            p,
                            p + 1
                        ));
                        self.emit_wait_km();
                        return Ok((Loc::Sgpr64(d), Type::Scalar(elem)));
                    } else {
                        if let Some(d) = dst_s32_hint.filter(|&d| d != p && d != p + 1) {
                            self.wait_if_pending_s(d);
                            self.line(format!("s_load_b32 s{d}, s[{}:{}], 0x{off:x}", p, p + 1));
                            self.mark_pending_sload(d);
                            return Ok((Loc::Sgpr32(d), Type::Scalar(elem)));
                        }
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("s_load_b32 s{d}, s[{}:{}], 0x{off:x}", p, p + 1));
                        self.emit_wait_km();
                        return Ok((Loc::Sgpr32(d), Type::Scalar(elem)));
                    }
                }
                // Fallback: non-K$ global load (half/byte types or possibly-written pointer)
                let (p, off) = if off > 4095 {
                    let tmp = self.alloc_temp_s64()?;
                    self.line(format!("s_mov_b32 s{tmp}, 0x{off:x}"));
                    self.line(format!("s_mov_b32 s{}, 0", tmp + 1));
                    let d = self.emit_ptr_add_bytes(p, Loc::Sgpr64(tmp), ScalarType::U64)?;
                    (d, 0)
                } else {
                    (p, off)
                };
                self.line("v_mov_b32 v1, 0");
                let load_op = match elem {
                    ScalarType::U8 | ScalarType::Bool => "global_load_u8",
                    ScalarType::I8 => "global_load_i8",
                    ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "global_load_u16",
                    ScalarType::I16 => "global_load_i16",
                    ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => "global_load_b32",
                    ScalarType::U64 | ScalarType::I64 => "global_load_b64",
                };
                let off_s = if off > 0 {
                    format!(" offset:{off}")
                } else {
                    String::new()
                };
                if elem.is_64bit() {
                    let d = self.alloc_temp_s64()?;
                    self.line(format!("{load_op} v[2:3], v1, s[{}:{}]{off_s}", p, p + 1));
                    self.emit_wait_load();
                    self.line(format!("v_readfirstlane_b32 s{d}, v2"));
                    self.line(format!("v_readfirstlane_b32 s{}, v3", d + 1));
                    Ok((Loc::Sgpr64(d), Type::Scalar(elem)))
                } else {
                    let d = match dst_s32_hint {
                        Some(s) => {
                            self.wait_if_pending_s(s);
                            s
                        }
                        None => self.alloc_temp_s32()?,
                    };
                    self.line(format!("{load_op} v2, v1, s[{}:{}]{off_s}", p, p + 1));
                    self.emit_wait_load();
                    if elem == ScalarType::F16 {
                        self.line("v_cvt_f32_f16 v2, v2");
                    } else if elem == ScalarType::BF16 {
                        self.line("v_lshlrev_b32 v2, 16, v2");
                    }
                    self.line(format!("v_readfirstlane_b32 s{d}, v2"));
                    Ok((Loc::Sgpr32(d), Type::Scalar(elem.value_type())))
                }
            }
            "store" => {
                let (p, elem, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                let (vloc, _) = self.lower_expr(&args[1], Some(Type::Scalar(elem.value_type())))?;
                let store_op = match elem {
                    ScalarType::U8 | ScalarType::I8 | ScalarType::Bool => "global_store_b8",
                    ScalarType::U16 | ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => {
                        "global_store_b16"
                    }
                    ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => "global_store_b32",
                    ScalarType::U64 | ScalarType::I64 => "global_store_b64",
                };
                let off_s = if off > 0 {
                    format!(" offset:{off}")
                } else {
                    String::new()
                };
                self.line("v_mov_b32 v1, 0");
                if elem.is_64bit() {
                    let s = vloc.s64();
                    self.line(format!("v_mov_b32 v2, s{s}"));
                    self.line(format!("v_mov_b32 v3, s{}", s + 1));
                    self.line("s_mov_b32 s2, exec_lo");
                    self.line("s_mov_b32 exec_lo, 1");
                    self.line(format!("{store_op} v1, v[2:3], s[{}:{}]{off_s}", p, p + 1));
                    self.line("s_mov_b32 exec_lo, s2");
                } else {
                    self.line(format!("v_mov_b32 v3, s{}", vloc.s32()));
                    let sv = if elem.is_half() {
                        self.emit_narrow_half_vec(3, elem)
                    } else {
                        3
                    };
                    self.line("s_mov_b32 s2, exec_lo");
                    self.line("s_mov_b32 exec_lo, 1");
                    self.line(format!("{store_op} v1, v{sv}, s[{}:{}]{off_s}", p, p + 1));
                    self.line("s_mov_b32 exec_lo, s2");
                }
                self.mark_pending_vstore(&args[0]);
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "vload" => {
                self.wait_vstores_for_ptr(&args[0]);
                let (p, elem, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                let d = match dst_v_hint {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                let voff = self.lane_byte_offset_v(elem);
                let load_op = global_load_op(elem, sp)?;
                if off > 0 {
                    self.line(format!(
                        "{load_op} v{d}, v{voff}, s[{}:{}] offset:{off}",
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!("{load_op} v{d}, v{voff}, s[{}:{}]", p, p + 1));
                }
                self.mark_pending_vload(d);
                if elem.is_half() {
                    self.pending_half_widens[d as usize] = Some(elem);
                }
                Ok((Loc::Vgpr32(d), Type::Vec(elem.value_type())))
            }
            "vload_masked" => {
                self.wait_vstores_for_ptr(&args[0]);
                let (p, elem, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                let val_ty = elem.value_type();
                let (mloc, _) = self.lower_expr(&args[1], Some(Type::Mask))?;
                let is_lit_zero = matches!(args[2].kind, ExprKind::FloatLit(f) if f.to_bits() == 0)
                    || matches!(args[2].kind, ExprKind::IntLit(0));
                let fb_lit = if !elem.is_half() {
                    self.try_inline_val_lit(&args[2])
                } else {
                    None
                };
                let fbloc = if fb_lit.is_none() && !(elem.is_half() && is_lit_zero) {
                    Some(self.lower_expr(&args[2], Some(Type::Scalar(val_ty)))?.0)
                } else {
                    None
                };
                let d = match dst_v_hint {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                if elem.is_half() {
                    self.line(format!("v_mov_b32 v{d}, 0"));
                } else if let Some(ref lit) = fb_lit {
                    self.line(format!("v_mov_b32 v{d}, {lit}"));
                } else {
                    self.line(format!("v_mov_b32 v{d}, s{}", fbloc.unwrap().s32()));
                }
                let voff = self.lane_byte_offset_v(elem);
                let load_op = global_load_op(elem, sp)?;
                self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                if off > 0 {
                    self.line(format!(
                        "{load_op} v{d}, v{voff}, s[{}:{}] offset:{off}",
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!("{load_op} v{d}, v{voff}, s[{}:{}]", p, p + 1));
                }
                self.line("s_mov_b32 exec_lo, s2");
                self.mark_pending_vload(d);
                if elem.is_half() {
                    if is_lit_zero {
                        self.pending_half_widens[d as usize] = Some(elem);
                    } else {
                        self.emit_widen_half_vec(
                            d,
                            elem,
                            Some((mloc.s32(), fbloc.unwrap().s32(), false)),
                        );
                    }
                }
                Ok((Loc::Vgpr32(d), Type::Vec(val_ty)))
            }
            "vgather_masked" => {
                self.wait_vstores_for_ptr(&args[0]);
                let (ploc, pty) = self.lower_expr(&args[0], None)?;
                let Type::Ptr(elem) = pty else { unreachable!() };
                let val_ty = elem.value_type();
                let (oloc, _) = self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (mloc, _) = self.lower_expr(&args[2], Some(Type::Mask))?;
                let is_lit_zero = matches!(args[3].kind, ExprKind::FloatLit(f) if f.to_bits() == 0)
                    || matches!(args[3].kind, ExprKind::IntLit(0));
                let fb_lit = if !elem.is_half() {
                    self.try_inline_val_lit(&args[3])
                } else {
                    None
                };
                let fbloc = if fb_lit.is_none() && !(elem.is_half() && is_lit_zero) {
                    Some(self.lower_expr(&args[3], Some(Type::Scalar(val_ty)))?.0)
                } else {
                    None
                };
                self.wait_if_pending_v(oloc.v32());
                let p = ploc.s64();
                let d = match dst_v_hint.filter(|&v| v != oloc.v32()) {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                if elem.is_half() {
                    self.line(format!("v_mov_b32 v{d}, 0"));
                } else if let Some(ref lit) = fb_lit {
                    self.line(format!("v_mov_b32 v{d}, {lit}"));
                } else {
                    self.line(format!("v_mov_b32 v{d}, s{}", fbloc.unwrap().s32()));
                }
                let load_op = global_load_op(elem, sp)?;
                self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                self.line(format!("{load_op} v{d}, v{}, s[{}:{}]", oloc.v32(), p, p + 1));
                self.line("s_mov_b32 exec_lo, s2");
                self.mark_pending_vload(d);
                if elem.is_half() {
                    if is_lit_zero {
                        self.pending_half_widens[d as usize] = Some(elem);
                    } else {
                        self.emit_widen_half_vec(
                            d,
                            elem,
                            Some((mloc.s32(), fbloc.unwrap().s32(), false)),
                        );
                    }
                }
                Ok((Loc::Vgpr32(d), Type::Vec(val_ty)))
            }
            "vstore" => {
                let (p, elem, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                let (vloc, _) = self.lower_expr(&args[1], Some(Type::Vec(elem.value_type())))?;
                self.wait_if_pending_v(vloc.v32());
                let sv = self.emit_narrow_half_vec(vloc.v32(), elem);
                let voff = self.lane_byte_offset_v(elem);
                let store_op = global_store_op(elem, sp)?;
                if off > 0 {
                    self.line(format!(
                        "{store_op} v{voff}, v{sv}, s[{}:{}] offset:{off}",
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!("{store_op} v{voff}, v{sv}, s[{}:{}]", p, p + 1));
                }
                self.mark_pending_vstore(&args[0]);
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "vstore_masked" => {
                let (p, elem, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                let (vloc, _) = self.lower_expr(&args[1], Some(Type::Vec(elem.value_type())))?;
                let (mloc, _) = self.lower_expr(&args[2], Some(Type::Mask))?;
                self.wait_if_pending_v(vloc.v32());
                let sv = self.emit_narrow_half_vec(vloc.v32(), elem);
                let voff = self.lane_byte_offset_v(elem);
                let store_op = global_store_op(elem, sp)?;
                self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                if off > 0 {
                    self.line(format!(
                        "{store_op} v{voff}, v{sv}, s[{}:{}] offset:{off}",
                        p,
                        p + 1
                    ));
                } else {
                    self.line(format!("{store_op} v{voff}, v{sv}, s[{}:{}]", p, p + 1));
                }
                self.line("s_mov_b32 exec_lo, s2");
                self.mark_pending_vstore(&args[0]);
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "vscatter_masked" => {
                let (ploc, pty) = self.lower_expr(&args[0], None)?;
                let Type::Ptr(elem) = pty else { unreachable!() };
                let (oloc, _) = self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (vloc, _) = self.lower_expr(&args[2], Some(Type::Vec(elem.value_type())))?;
                let (mloc, _) = self.lower_expr(&args[3], Some(Type::Mask))?;
                self.wait_if_pending_v(oloc.v32());
                self.wait_if_pending_v(vloc.v32());
                let sv = self.emit_narrow_half_vec(vloc.v32(), elem);
                let p = ploc.s64();
                let store_op = global_store_op(elem, sp)?;
                self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                self.line(format!(
                    "{store_op} v{}, v{sv}, s[{}:{}]",
                    oloc.v32(),
                    p,
                    p + 1
                ));
                self.line("s_mov_b32 exec_lo, s2");
                self.mark_pending_vstore(&args[0]);
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "vgather_masked_wide" => {
                self.wait_vstores_for_ptr(&args[0]);
                let (ploc, pty) = self.lower_expr(&args[0], None)?;
                let Type::Ptr(elem) = pty else { unreachable!() };
                let val_ty = elem.value_type();
                let (loloc, _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (hiloc, _) =
                    self.lower_expr(&args[2], Some(Type::Vec(ScalarType::U32)))?;
                let (mloc, _) = self.lower_expr(&args[3], Some(Type::Mask))?;
                let is_lit_zero = matches!(args[4].kind, ExprKind::FloatLit(f) if f.to_bits() == 0)
                    || matches!(args[4].kind, ExprKind::IntLit(0));
                let fb_lit = if !elem.is_half() {
                    self.try_inline_val_lit(&args[4])
                } else {
                    None
                };
                let fbloc = if fb_lit.is_none() && !(elem.is_half() && is_lit_zero) {
                    Some(self.lower_expr(&args[4], Some(Type::Scalar(val_ty)))?.0)
                } else {
                    None
                };
                self.wait_if_pending_v(loloc.v32());
                self.wait_if_pending_v(hiloc.v32());
                let p = ploc.s64();
                let d = match dst_v_hint.filter(|&v| v != loloc.v32() && v != hiloc.v32()) {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                if elem.is_half() {
                    self.line(format!("v_mov_b32 v{d}, 0"));
                } else if let Some(ref lit) = fb_lit {
                    self.line(format!("v_mov_b32 v{d}, {lit}"));
                } else {
                    self.line(format!("v_mov_b32 v{d}, s{}", fbloc.unwrap().s32()));
                }
                self.line(format!(
                    "v_add_co_u32 v2, vcc_lo, s{p}, v{}",
                    loloc.v32()
                ));
                self.line(format!(
                    "v_add_co_ci_u32 v3, vcc_lo, s{}, v{}, vcc_lo",
                    p + 1,
                    hiloc.v32()
                ));
                let load_op = global_load_op(elem, sp)?;
                self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                self.line(format!("{load_op} v{d}, v[2:3], off"));
                self.line("s_mov_b32 exec_lo, s2");
                self.mark_pending_vload(d);
                if elem.is_half() {
                    if is_lit_zero {
                        self.pending_half_widens[d as usize] = Some(elem);
                    } else {
                        self.emit_widen_half_vec(
                            d,
                            elem,
                            Some((mloc.s32(), fbloc.unwrap().s32(), false)),
                        );
                    }
                }
                Ok((Loc::Vgpr32(d), Type::Vec(val_ty)))
            }
            "vscatter_masked_wide" => {
                let (ploc, pty) = self.lower_expr(&args[0], None)?;
                let Type::Ptr(elem) = pty else { unreachable!() };
                let (loloc, _) =
                    self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (hiloc, _) =
                    self.lower_expr(&args[2], Some(Type::Vec(ScalarType::U32)))?;
                let (vloc, _) =
                    self.lower_expr(&args[3], Some(Type::Vec(elem.value_type())))?;
                let (mloc, _) = self.lower_expr(&args[4], Some(Type::Mask))?;
                self.wait_if_pending_v(loloc.v32());
                self.wait_if_pending_v(hiloc.v32());
                self.wait_if_pending_v(vloc.v32());
                let sv_raw = self.emit_narrow_half_vec(vloc.v32(), elem);
                let sv = if sv_raw == 2 || sv_raw == 3 {
                    let t = self.alloc_temp_v32()?;
                    self.line(format!("v_mov_b32 v{t}, v{sv_raw}"));
                    t
                } else {
                    sv_raw
                };
                let p = ploc.s64();
                self.line(format!(
                    "v_add_co_u32 v2, vcc_lo, s{p}, v{}",
                    loloc.v32()
                ));
                self.line(format!(
                    "v_add_co_ci_u32 v3, vcc_lo, s{}, v{}, vcc_lo",
                    p + 1,
                    hiloc.v32()
                ));
                let store_op = global_store_op(elem, sp)?;
                self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                self.line(format!("{store_op} v[2:3], v{sv}, off"));
                self.line("s_mov_b32 exec_lo, s2");
                self.mark_pending_vstore(&args[0]);
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "vstore4" | "vstore4_masked" => {
                let (p, elem, off) = self.lower_ptr_with_offset(&args[0], 4095)?;
                let mut vs = [0u8; 4];
                for k in 0..4 {
                    let (vloc, _) = self.lower_expr(&args[1 + k], Some(Type::Vec(elem)))?;
                    self.wait_if_pending_v(vloc.v32());
                    vs[k] = vloc.v32();
                }
                let mloc = if name == "vstore4_masked" {
                    Some(self.lower_expr(&args[5], Some(Type::Mask))?.0)
                } else {
                    None
                };
                let base_v = if vs[1] == vs[0] + 1 && vs[2] == vs[0] + 2 && vs[3] == vs[0] + 3 {
                    vs[0]
                } else {
                    let t = self.alloc_temp_v128()?;
                    for k in 0..4u8 {
                        self.line(format!("v_mov_b32 v{}, v{}", t + k, vs[k as usize]));
                    }
                    t
                };
                let off_s = if off > 0 {
                    format!(" offset:{off}")
                } else {
                    String::new()
                };
                if let Some(ml) = mloc {
                    self.line(format!("s_and_saveexec_b32 s2, s{}", ml.s32()));
                    self.line(format!(
                        "global_store_b128 v5, v[{}:{}], s[{}:{}]{off_s}",
                        base_v,
                        base_v + 3,
                        p,
                        p + 1
                    ));
                    self.line("s_mov_b32 exec_lo, s2");
                } else {
                    self.line(format!(
                        "global_store_b128 v5, v[{}:{}], s[{}:{}]{off_s}",
                        base_v,
                        base_v + 3,
                        p,
                        p + 1
                    ));
                }
                self.mark_pending_vstore(&args[0]);
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "vscatter4_masked" => {
                let (ploc, pty) = self.lower_expr(&args[0], None)?;
                let Type::Ptr(elem) = pty else { unreachable!() };
                let (oloc, _) = self.lower_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                self.wait_if_pending_v(oloc.v32());
                let mut vs = [0u8; 4];
                for k in 0..4 {
                    let (vloc, _) = self.lower_expr(&args[2 + k], Some(Type::Vec(elem)))?;
                    self.wait_if_pending_v(vloc.v32());
                    vs[k] = vloc.v32();
                }
                let (mloc, _) = self.lower_expr(&args[6], Some(Type::Mask))?;
                let base_v = if vs[1] == vs[0] + 1 && vs[2] == vs[0] + 2 && vs[3] == vs[0] + 3 {
                    vs[0]
                } else {
                    let t = self.alloc_temp_v128()?;
                    for k in 0..4u8 {
                        self.line(format!("v_mov_b32 v{}, v{}", t + k, vs[k as usize]));
                    }
                    t
                };
                let p = ploc.s64();
                self.line(format!("s_and_saveexec_b32 s2, s{}", mloc.s32()));
                self.line(format!(
                    "global_store_b128 v{}, v[{}:{}], s[{}:{}]",
                    oloc.v32(),
                    base_v,
                    base_v + 3,
                    p,
                    p + 1
                ));
                self.line("s_mov_b32 exec_lo, s2");
                self.mark_pending_vstore(&args[0]);
                Ok((Loc::Sgpr32(2), Type::Scalar(ScalarType::U32)))
            }
            "fma" => {
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                let (bloc, _) = self.lower_expr(&args[1], Some(ty))?;
                let (cloc, _) = self.lower_expr(&args[2], Some(ty))?;
                match ty {
                    Type::Vec(ScalarType::F32) => {
                        self.wait_if_pending_v(aloc.v32());
                        self.wait_if_pending_v(bloc.v32());
                        self.wait_if_pending_v(cloc.v32());
                        let d = match dst_v_hint {
                            Some(v) => v,
                            None => self.alloc_temp_v32()?,
                        };
                        self.wait_if_pending_v(d);
                        self.line(format!(
                            "v_fma_f32 v{d}, v{}, v{}, v{}",
                            aloc.v32(),
                            bloc.v32(),
                            cloc.v32()
                        ));
                        Ok((Loc::Vgpr32(d), ty))
                    }
                    Type::Scalar(ScalarType::F32) => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("v_mov_b32 v1, s{}", aloc.s32()));
                        self.line(format!("v_mov_b32 v2, s{}", bloc.s32()));
                        self.line(format!("v_mov_b32 v3, s{}", cloc.s32()));
                        self.line("v_fma_f32 v1, v1, v2, v3");
                        self.line(format!("v_readfirstlane_b32 s{d}, v1"));
                        Ok((Loc::Sgpr32(d), ty))
                    }
                    _ => unreachable!(),
                }
            }
            "min" | "max" => {
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                let (bloc, _) = self.lower_expr(&args[1], Some(ty))?;
                let is_max = name == "max";
                match ty {
                    Type::Vec(elem) => {
                        self.wait_if_pending_v(aloc.v32());
                        self.wait_if_pending_v(bloc.v32());
                        let d = match dst_v_hint {
                            Some(v) => v,
                            None => self.alloc_temp_v32()?,
                        };
                        self.wait_if_pending_v(d);
                        let op = match (is_max, elem) {
                            (true, ScalarType::F32) => self.v_max_f32_op(),
                            (false, ScalarType::F32) => self.v_min_f32_op(),
                            (true, ScalarType::I32) => "v_max_i32",
                            (false, ScalarType::I32) => "v_min_i32",
                            (true, _) => "v_max_u32",
                            (false, _) => "v_min_u32",
                        };
                        self.line(format!("{op} v{d}, v{}, v{}", aloc.v32(), bloc.v32()));
                        Ok((Loc::Vgpr32(d), ty))
                    }
                    Type::Scalar(ScalarType::F32) => {
                        let d = self.alloc_temp_s32()?;
                        let op = if is_max {
                            self.v_max_f32_op()
                        } else {
                            self.v_min_f32_op()
                        };
                        self.line(format!("v_mov_b32 v1, s{}", aloc.s32()));
                        self.line(format!("v_mov_b32 v2, s{}", bloc.s32()));
                        self.line(format!("{op} v1, v1, v2"));
                        self.line(format!("v_readfirstlane_b32 s{d}, v1"));
                        Ok((Loc::Sgpr32(d), ty))
                    }
                    Type::Scalar(elem) => {
                        let d = self.alloc_temp_s32()?;
                        let op = match (is_max, elem.is_signed()) {
                            (true, true) => "s_max_i32",
                            (false, true) => "s_min_i32",
                            (true, false) => "s_max_u32",
                            (false, false) => "s_min_u32",
                        };
                        self.line(format!("{op} s{d}, s{}, s{}", aloc.s32(), bloc.s32()));
                        Ok((Loc::Sgpr32(d), ty))
                    }
                    _ => unreachable!(),
                }
            }
            "bitcast_u32" => {
                let (aloc, ty) = self.lower_expr_into(&args[0], None, dst_hint)?;
                let out_ty = match ty {
                    Type::Vec(ScalarType::F32) => Type::Vec(ScalarType::U32),
                    Type::Scalar(ScalarType::F32) => Type::Scalar(ScalarType::U32),
                    _ => unreachable!(),
                };
                Ok((aloc, out_ty))
            }
            "bitcast_f32" => {
                let (aloc, ty) = self.lower_expr_into(&args[0], None, dst_hint)?;
                let out_ty = match ty {
                    Type::Vec(ScalarType::U32) => Type::Vec(ScalarType::F32),
                    Type::Scalar(ScalarType::U32) => Type::Scalar(ScalarType::F32),
                    _ => unreachable!(),
                };
                Ok((aloc, out_ty))
            }
            "sqrt" | "rsqrt" | "rcp" | "abs" | "exp2" | "exp" | "log2" | "tanh" | "sin" | "cos"
            | "floor" | "ceil" | "trunc" => {
                // Fold `exp(-x)` into a single `v_mul_f32 v1, 0xbfb8aa3b, v_x; v_exp_f32`!
                if name == "exp" {
                    if let ExprKind::Unary {
                        op: UnOp::Neg,
                        expr: inner,
                    } = &args[0].kind
                    {
                        let (aloc, ty) = self.lower_expr(inner, None)?;
                        return match ty {
                            Type::Vec(ScalarType::F32) => {
                                self.wait_if_pending_v(aloc.v32());
                                let d = match dst_v_hint {
                                    Some(v) => v,
                                    None => self.alloc_temp_v32()?,
                                };
                                self.wait_if_pending_v(d);
                                self.line(format!("v_mul_f32 v1, 0xbfb8aa3b, v{}", aloc.v32()));
                                self.line(format!("v_exp_f32 v{d}, v1"));
                                Ok((Loc::Vgpr32(d), ty))
                            }
                            Type::Scalar(ScalarType::F32) => {
                                let d = self.alloc_temp_s32()?;
                                self.line(format!("v_mov_b32 v1, s{}", aloc.s32()));
                                self.line("v_mul_f32 v1, 0xbfb8aa3b, v1");
                                self.line("v_exp_f32 v1, v1");
                                self.line(format!("v_readfirstlane_b32 s{d}, v1"));
                                Ok((Loc::Sgpr32(d), ty))
                            }
                            _ => unreachable!(),
                        };
                    }
                }
                let (aloc, ty) = self.lower_expr(&args[0], None)?;
                match ty {
                    Type::Vec(ScalarType::F32) => {
                        self.wait_if_pending_v(aloc.v32());
                        let d = match dst_v_hint {
                            Some(v) => v,
                            None => self.alloc_temp_v32()?,
                        };
                        self.wait_if_pending_v(d);
                        self.emit_unary_f32_vec(name, d, aloc.v32());
                        Ok((Loc::Vgpr32(d), ty))
                    }
                    Type::Scalar(ScalarType::F32) => {
                        let d = self.alloc_temp_s32()?;
                        self.line(format!("v_mov_b32 v3, s{}", aloc.s32()));
                        self.emit_unary_f32_vec(name, 3, 3);
                        self.line(format!("v_readfirstlane_b32 s{d}, v3"));
                        Ok((Loc::Sgpr32(d), ty))
                    }
                    _ => unreachable!(),
                }
            }
            "select" => {
                let (mloc, _) = self.lower_expr(&args[0], Some(Type::Mask))?;
                let (aloc, ty) = self.lower_expr(&args[1], None)?;
                let (bloc, _) = self.lower_expr(&args[2], Some(ty))?;
                self.wait_if_pending_v(aloc.v32());
                self.wait_if_pending_v(bloc.v32());
                let d = match dst_v_hint {
                    Some(v) => v,
                    None => self.alloc_temp_v32()?,
                };
                self.wait_if_pending_v(d);
                // RDNA v_cndmask_b32 vdst, src0(false), src1(true), ssrc2(mask)
                self.line(format!(
                    "v_cndmask_b32_e64 v{d}, v{}, v{}, s{}",
                    bloc.v32(),
                    aloc.v32(),
                    mloc.s32()
                ));
                Ok((Loc::Vgpr32(d), ty))
            }
            "reduce_sum" | "reduce_max" | "reduce_min" => {
                let (vloc, vty) = self.lower_expr(&args[0], None)?;
                let Type::Vec(elem) = vty else { unreachable!() };
                self.wait_if_pending_v(vloc.v32());
                let comb = match (name, elem) {
                    ("reduce_sum", ScalarType::F32) => "v_add_f32",
                    ("reduce_max", ScalarType::F32) => self.v_max_f32_op(),
                    ("reduce_min", ScalarType::F32) => self.v_min_f32_op(),
                    ("reduce_sum", _) => "v_add_nc_u32",
                    ("reduce_max", ScalarType::I32) => "v_max_i32",
                    ("reduce_min", ScalarType::I32) => "v_min_i32",
                    ("reduce_max", ScalarType::U32) => "v_max_u32",
                    ("reduce_min", ScalarType::U32) => "v_min_u32",
                    _ => unreachable!(),
                };
                let d = self.alloc_temp_s32()?;
                // Copy input into v1 scratch so original vector stays untouched
                self.line(format!("v_mov_b32 v1, v{}", vloc.v32()));
                // Fused Wave32 DPP butterfly (strides 1, 2, 4, 8) + cross-half-wave stride 16
                self.line(format!("{comb}_dpp v1, v1, v1 quad_perm:[1,0,3,2]"));
                self.line(format!("{comb}_dpp v1, v1, v1 quad_perm:[2,3,0,1]"));
                self.line(format!("{comb}_dpp v1, v1, v1 row_xmask:4"));
                self.line(format!("{comb}_dpp v1, v1, v1 row_xmask:8"));
                self.line("s_mov_b32 s2, 0x76543210");
                self.line("s_mov_b32 s3, 0xfedcba98");
                self.line("v_permlanex16_b32 v2, v1, s2, s3");
                self.line(format!("{comb} v1, v1, v2"));
                // Broadcast lane 0 to scalar SGPR
                self.line(format!("v_readfirstlane_b32 s{d}, v1"));
                Ok((Loc::Sgpr32(d), Type::Scalar(elem)))
            }
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("unsupported builtin '{name}' on RDNA"),
            )),
        }
    }

    fn lane_byte_offset_v(&mut self, elem: ScalarType) -> u8 {
        match elem.size_bytes() {
            1 => 0,
            2 => {
                self.line("v_lshlrev_b32 v1, 1, v0");
                1
            }
            4 => 4, // precomputed `v4 = v0 << 2` in prologue
            8 => {
                self.line("v_lshlrev_b32 v1, 3, v0");
                1
            }
            _ => unreachable!(),
        }
    }
}

fn rdna_inline_f32_lit(f: f32) -> Option<&'static str> {
    match f.to_bits() {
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

fn ptr_root_name(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Ident(n) => Some(n.as_str()),
        ExprKind::Binary {
            op: BinOp::Add,
            lhs,
            ..
        } => ptr_root_name(lhs),
        ExprKind::Call { name, args } if name == "byte_offset" && !args.is_empty() => {
            ptr_root_name(&args[0])
        }
        ExprKind::Cast { expr, .. } => ptr_root_name(expr),
        _ => None,
    }
}

fn global_load_op(elem: ScalarType, sp: Span) -> Result<&'static str, LangError> {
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

fn global_store_op(elem: ScalarType, sp: Span) -> Result<&'static str, LangError> {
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
                return Err(LangError::new(sp.line, sp.col, "unclosed '$(' in @asm block"));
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
