//! Type checker, compile-time constant folding, and C-ABI kernarg layout for `.spcl`.

use crate::ast::*;
use crate::LangError;
use spasm_isa::Arch;
use std::collections::HashMap;

/// Target-specific compile-time parameters visible to `.spcl` type checking & lowering.
#[derive(Debug, Clone, Copy)]
pub struct TargetProps {
    pub arch: Arch,
    pub lane_width: u32,
}

impl TargetProps {
    pub fn for_arch(arch: Arch) -> Self {
        let lane_width = match arch {
            Arch::Rdna35Gfx1150
            | Arch::Rdna35Gfx1151
            | Arch::Rdna35Gfx1152
            | Arch::Rdna35Gfx1153
            | Arch::Rdna4Gfx1200
            | Arch::Rdna4Gfx1201 => 32,
            Arch::X86_64Avx512 => 16,
            Arch::X86_64Avx2 => 8,
            Arch::X86_64Baseline => 4,
        };
        Self { arch, lane_width }
    }
}

#[derive(Debug, Clone)]
pub struct ParamLayout {
    pub name: String,
    pub ty: Type,
    pub offset: u32,
    pub size: u32,
}

#[derive(Debug, Clone)]
pub struct SharedLayout {
    pub name: String,
    pub elem_ty: ScalarType,
    pub count: u32,
    pub byte_offset: u32,
    pub byte_size: u32,
}

#[derive(Debug, Clone)]
pub struct CheckedProgram {
    pub kernel_name: String,
    pub params: Vec<ParamLayout>,
    pub kernarg_size: u32,
    pub consts: HashMap<String, (ScalarType, ConstVal)>,
    pub wg_dims: u8,
    pub num_waves: u32,
    pub shared_bufs: Vec<SharedLayout>,
    pub lds_bytes: u32,
    pub body: Vec<Stmt>,
    pub var_types: HashMap<String, Type>,
}

pub fn check_program(
    prog: &Program,
    target: TargetProps,
    defines: &[(String, String)],
) -> Result<CheckedProgram, LangError> {
    let mut consts: HashMap<String, (ScalarType, ConstVal)> = HashMap::new();
    // Built-in compile-time constant `W` (lane width)
    consts.insert(
        "W".to_owned(),
        (ScalarType::U32, ConstVal::Int(target.lane_width as i64)),
    );

    let def_map: HashMap<&str, &str> = defines
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    for c in &prog.consts {
        let val = if let Some(&raw) = def_map.get(c.name.as_str()) {
            parse_define_val(raw, c.ty, c.span)?
        } else {
            validate_const_val(c.default_val, c.ty, c.span)?
        };
        consts.insert(c.name.clone(), (c.ty, val));
    }

    // Resolve `@waves(N)`: N on GPU (1..=32), always 1 on CPU (single-wave-per-WG in thread pool).
    let req_waves: u32 = if let Some(ref wexpr) = prog.kernel.waves {
        let w = eval_const_int_map(&consts, wexpr)?;
        if !(1..=32).contains(&w) {
            return Err(LangError::new(
                wexpr.span.line,
                wexpr.span.col,
                format!("`@waves({w})` must be between 1 and 32"),
            ));
        }
        w as u32
    } else {
        1
    };
    let num_waves = if target.arch.is_cpu() { 1 } else { req_waves };
    consts.insert(
        "NUM_WAVES".to_owned(),
        (ScalarType::U32, ConstVal::Int(num_waves as i64)),
    );

    // Compute C-struct kernarg layout
    let mut params = Vec::new();
    let mut off = 0u32;
    let mut scopes: Vec<HashMap<String, (Type, bool)>> = vec![HashMap::new()];
    let mut var_types = HashMap::new();

    for p in &prog.kernel.params {
        let Some((sz, align)) = p.ty.kernarg_size_align() else {
            return Err(LangError::new(
                p.span.line,
                p.span.col,
                format!("kernel parameter '{}' cannot have vector/mask type '{}'", p.name, p.ty),
            ));
        };
        off = (off + align - 1) & !(align - 1);
        params.push(ParamLayout {
            name: p.name.clone(),
            ty: p.ty,
            offset: off,
            size: sz,
        });
        off += sz;
        scopes[0].insert(p.name.clone(), (p.ty, false));
        var_types.insert(p.name.clone(), p.ty);
    }
    let kernarg_size = (off + 7) & !7;

    let mut ctx = CheckCtx {
        consts: &consts,
        scopes,
        var_types,
        wg_dims: 1,
        target,
        shared_bufs: Vec::new(),
        shared_map: HashMap::new(),
        lds_bytes: 0,
    };

    let body = ctx.check_block(&prog.kernel.body)?;
    let wg_dims = ctx.wg_dims;
    let var_types = ctx.var_types;
    let shared_bufs = ctx.shared_bufs;
    let lds_bytes = (ctx.lds_bytes + 15) & !15;

    Ok(CheckedProgram {
        kernel_name: prog.kernel.name.clone(),
        params,
        kernarg_size,
        consts,
        wg_dims,
        num_waves,
        shared_bufs,
        lds_bytes,
        body,
        var_types,
    })
}

fn parse_define_val(raw: &str, ty: ScalarType, sp: Span) -> Result<ConstVal, LangError> {
    let s = raw.trim();
    match ty {
        ScalarType::Bool => match s.to_ascii_lowercase().as_str() {
            "1" | "true" => Ok(ConstVal::Bool(true)),
            "0" | "false" => Ok(ConstVal::Bool(false)),
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("invalid bool define '{s}' (expected 0/1/true/false)"),
            )),
        },
        ScalarType::F32 => s
            .parse::<f32>()
            .map(ConstVal::Float)
            .map_err(|_| LangError::new(sp.line, sp.col, format!("invalid f32 define '{s}'"))),
        _ => s
            .parse::<i64>()
            .map(ConstVal::Int)
            .map_err(|_| LangError::new(sp.line, sp.col, format!("invalid int define '{s}'"))),
    }
}

fn validate_const_val(v: ConstVal, ty: ScalarType, sp: Span) -> Result<ConstVal, LangError> {
    match (ty, v) {
        (ScalarType::Bool, ConstVal::Bool(_)) => Ok(v),
        (ScalarType::F32, ConstVal::Float(_)) => Ok(v),
        (ScalarType::F32, ConstVal::Int(i)) => Ok(ConstVal::Float(i as f32)),
        (t, ConstVal::Int(_)) if t.is_int() => Ok(v),
        _ => Err(LangError::new(
            sp.line,
            sp.col,
            format!("constant initializer does not match declared type '{ty}'"),
        )),
    }
}

struct CheckCtx<'a> {
    consts: &'a HashMap<String, (ScalarType, ConstVal)>,
    scopes: Vec<HashMap<String, (Type, bool)>>,
    var_types: HashMap<String, Type>,
    wg_dims: u8,
    target: TargetProps,
    shared_bufs: Vec<SharedLayout>,
    shared_map: HashMap<String, ScalarType>,
    lds_bytes: u32,
}

fn eval_const_int_map(
    consts: &HashMap<String, (ScalarType, ConstVal)>,
    e: &Expr,
) -> Result<i64, LangError> {
    match &e.kind {
        ExprKind::IntLit(v) => Ok(*v),
        ExprKind::Ident(n) => match consts.get(n) {
            Some((_, ConstVal::Int(v))) => Ok(*v),
            _ => Err(LangError::new(
                e.span.line,
                e.span.col,
                format!("'{n}' is not a compile-time integer constant"),
            )),
        },
        ExprKind::Unary {
            op: UnOp::Neg,
            expr,
        } => Ok(-eval_const_int_map(consts, expr)?),
        ExprKind::Binary { op, lhs, rhs } => {
            let a = eval_const_int_map(consts, lhs)?;
            let b = eval_const_int_map(consts, rhs)?;
            match op {
                BinOp::Add => Ok(a + b),
                BinOp::Sub => Ok(a - b),
                BinOp::Mul => Ok(a * b),
                BinOp::Div if b != 0 => Ok(a / b),
                BinOp::Shl => Ok(a << b),
                BinOp::Shr => Ok(a >> b),
                _ => Err(LangError::new(
                    e.span.line,
                    e.span.col,
                    "unsupported operator in compile-time integer expression",
                )),
            }
        }
        _ => Err(LangError::new(
            e.span.line,
            e.span.col,
            "expected compile-time integer expression",
        )),
    }
}

impl<'a> CheckCtx<'a> {
    fn lookup_var(&self, name: &str) -> Option<(Type, bool)> {
        for sc in self.scopes.iter().rev() {
            if let Some(&v) = sc.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn declare(&mut self, name: &str, ty: Type, mutable: bool) {
        self.scopes.last_mut().unwrap().insert(name.to_owned(), (ty, mutable));
        self.var_types.insert(name.to_owned(), ty);
    }

    fn eval_const_bool(&self, e: &Expr) -> Result<bool, LangError> {
        match &e.kind {
            ExprKind::BoolLit(b) => Ok(*b),
            ExprKind::Ident(n) => match self.consts.get(n) {
                Some((_, ConstVal::Bool(b))) => Ok(*b),
                Some((_, ConstVal::Int(i))) => Ok(*i != 0),
                _ => Err(LangError::new(
                    e.span.line,
                    e.span.col,
                    format!("'{n}' is not a compile-time constant"),
                )),
            },
            ExprKind::Unary {
                op: UnOp::Not,
                expr,
            } => Ok(!self.eval_const_bool(expr)?),
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::LogAnd => Ok(self.eval_const_bool(lhs)? && self.eval_const_bool(rhs)?),
                BinOp::LogOr => Ok(self.eval_const_bool(lhs)? || self.eval_const_bool(rhs)?),
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    let a = self.eval_const_int(lhs)?;
                    let b = self.eval_const_int(rhs)?;
                    Ok(match op {
                        BinOp::Eq => a == b,
                        BinOp::Ne => a != b,
                        BinOp::Lt => a < b,
                        BinOp::Le => a <= b,
                        BinOp::Gt => a > b,
                        BinOp::Ge => a >= b,
                        _ => unreachable!(),
                    })
                }
                _ => Err(LangError::new(
                    e.span.line,
                    e.span.col,
                    "unsupported operator in `if const` condition",
                )),
            },
            _ => Err(LangError::new(
                e.span.line,
                e.span.col,
                "expected compile-time boolean expression in `if const`",
            )),
        }
    }

    fn eval_const_int(&self, e: &Expr) -> Result<i64, LangError> {
        eval_const_int_map(self.consts, e)
    }

    fn check_block(&mut self, stmts: &[Stmt]) -> Result<Vec<Stmt>, LangError> {
        self.scopes.push(HashMap::new());
        let mut out = Vec::new();
        for st in stmts {
            match &st.kind {
                StmtKind::IfConst {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let take = self.eval_const_bool(cond)?;
                    let chosen = if take { then_body } else { else_body };
                    let folded = self.check_block(chosen)?;
                    out.extend(folded);
                }
                StmtKind::For {
                    var,
                    start,
                    end,
                    step,
                    unroll,
                    body,
                } => {
                    let expanded = self.check_for_stmt(
                        st.span,
                        var,
                        start,
                        end,
                        step.as_ref(),
                        unroll,
                        body,
                    )?;
                    out.extend(expanded);
                }
                _ => {
                    out.push(self.check_stmt(st)?);
                }
            }
        }
        self.scopes.pop();
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_for_stmt(
        &mut self,
        sp: Span,
        var: &str,
        start: &Expr,
        end: &Expr,
        step: Option<&Expr>,
        unroll: &UnrollHint,
        body: &[Stmt],
    ) -> Result<Vec<Stmt>, LangError> {
        let sty = self.check_expr(start, Some(Type::Scalar(ScalarType::U32)))?;
        let ety = self.check_expr(end, Some(sty))?;
        if sty != ety || !matches!(sty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!("`for` bounds must be matching u32/i32, got '{sty}' and '{ety}'"),
            ));
        }
        if let Some(se) = step {
            let stepty = self.check_expr(se, Some(sty))?;
            if stepty != sty {
                return Err(LangError::new(
                    se.span.line,
                    se.span.col,
                    format!("`for` step must match loop variable type '{sty}', got '{stepty}'"),
                ));
            }
        }

        let const_bounds = self
            .eval_const_int(start)
            .ok()
            .zip(self.eval_const_int(end).ok())
            .zip(match step {
                Some(se) => self.eval_const_int(se).ok(),
                None => Some(1),
            });

        let (do_full_unroll, resolved_factor) = match unroll {
            UnrollHint::None => (false, 1u32),
            UnrollHint::Full => {
                if const_bounds.is_none() {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`@unroll` requires compile-time constant `for` bounds and step (use `@unroll(N)` for runtime bounds)",
                    ));
                }
                (true, 1u32)
            }
            UnrollHint::Factor(fe) => {
                let n = self.eval_const_int(fe)?;
                if !(1..=64).contains(&n) {
                    return Err(LangError::new(
                        fe.span.line,
                        fe.span.col,
                        format!("`@unroll({n})` factor must be between 1 and 64"),
                    ));
                }
                let n = n as u32;
                let collapse = if let Some(((s, e), st)) = const_bounds {
                    st > 0 && e > s && ((e - s + st - 1) / st) <= n as i64
                } else {
                    false
                };
                (collapse, n)
            }
            UnrollHint::Resolved(n) => (false, *n),
        };

        if do_full_unroll {
            let ((s, e), st) = const_bounds.unwrap();
            if st <= 0 {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("`@unroll` requires positive step, got {st}"),
                ));
            }
            let trips = if e <= s { 0 } else { (e - s + st - 1) / st };
            if trips > 64 {
                return Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("`@unroll` trip count {trips} exceeds maximum of 64 (use `@unroll(N)` for partial unrolling)"),
                ));
            }
            let mut out = Vec::new();
            let mut cur = s;
            while cur < e {
                let subst_body = subst_ident_stmts(body, var, cur);
                let checked = self.check_block(&subst_body)?;
                out.push(Stmt {
                    kind: StmtKind::Block(checked),
                    span: sp,
                });
                cur += st;
            }
            return Ok(out);
        }

        self.scopes.push(HashMap::new());
        self.declare(var, sty, false);
        let checked_body = self.check_block(body)?;
        self.scopes.pop();
        Ok(vec![Stmt {
            kind: StmtKind::For {
                var: var.to_owned(),
                start: start.clone(),
                end: end.clone(),
                step: step.cloned(),
                unroll: UnrollHint::Resolved(resolved_factor),
                body: checked_body,
            },
            span: sp,
        }])
    }

    fn check_stmt(&mut self, st: &Stmt) -> Result<Stmt, LangError> {
        let sp = st.span;
        match &st.kind {
            StmtKind::Let {
                name,
                mutable,
                ty,
                init,
            } => {
                let inferred = self.check_expr(init, *ty)?;
                if let Some(declared) = *ty {
                    if declared != inferred {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("type mismatch in `let {name}: {declared}`: initializer has type '{inferred}'"),
                        ));
                    }
                }
                self.declare(name, inferred, *mutable);
                Ok(Stmt {
                    kind: StmtKind::Let {
                        name: name.clone(),
                        mutable: *mutable,
                        ty: Some(inferred),
                        init: init.clone(),
                    },
                    span: sp,
                })
            }
            StmtKind::Assign { name, value } => {
                let Some((vty, mutable)) = self.lookup_var(name) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("assignment to undeclared variable '{name}'"),
                    ));
                };
                if !mutable {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("cannot assign to immutable variable '{name}' (declare with `let mut`)"),
                    ));
                }
                let rty = self.check_expr(value, Some(vty))?;
                if rty != vty {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("type mismatch assigning to '{name}': expected '{vty}', got '{rty}'"),
                    ));
                }
                Ok(st.clone())
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let cty = self.check_expr(cond, Some(Type::Scalar(ScalarType::Bool)))?;
                if cty != Type::Scalar(ScalarType::Bool) {
                    return Err(LangError::new(
                        cond.span.line,
                        cond.span.col,
                        format!("`if` condition must be uniform `bool`, got '{cty}' (use `select` or masked loads for `mask`)"),
                    ));
                }
                let tb = self.check_block(then_body)?;
                let eb = self.check_block(else_body)?;
                Ok(Stmt {
                    kind: StmtKind::If {
                        cond: cond.clone(),
                        then_body: tb,
                        else_body: eb,
                    },
                    span: sp,
                })
            }
            StmtKind::For { .. } | StmtKind::IfConst { .. } => unreachable!(),
            StmtKind::While { cond, body } => {
                let cty = self.check_expr(cond, Some(Type::Scalar(ScalarType::Bool)))?;
                if cty != Type::Scalar(ScalarType::Bool) {
                    return Err(LangError::new(
                        cond.span.line,
                        cond.span.col,
                        format!("`while` condition must be uniform `bool`, got '{cty}'"),
                    ));
                }
                let checked_body = self.check_block(body)?;
                Ok(Stmt {
                    kind: StmtKind::While {
                        cond: cond.clone(),
                        body: checked_body,
                    },
                    span: sp,
                })
            }
            StmtKind::Expr(e) => {
                let _ = self.check_expr(e, None)?;
                Ok(st.clone())
            }
            StmtKind::Asm(ab) => {
                for n in &ab.inputs {
                    if self.lookup_var(n).is_none() {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("@asm `in({n})` references undeclared variable"),
                        ));
                    }
                }
                for n in &ab.inouts {
                    let Some((_, mutable)) = self.lookup_var(n) else {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("@asm `inout({n})` references undeclared variable"),
                        ));
                    };
                    if !mutable {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("@asm `inout({n})` requires a `let mut` variable"),
                        ));
                    }
                }
                let matched_target = select_asm_target(self.target.arch, &ab.targets).is_some();
                let checked_fb = if let Some(fb) = &ab.fallback {
                    Some(self.check_block(fb)?)
                } else {
                    if !matched_target {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!(
                                "@asm block has no matching `@target(...)` for '{}' and no `@fallback`",
                                self.target.arch.model()
                            ),
                        ));
                    }
                    None
                };
                Ok(Stmt {
                    kind: StmtKind::Asm(AsmBlock {
                        inputs: ab.inputs.clone(),
                        inouts: ab.inouts.clone(),
                        scratch_s: ab.scratch_s,
                        scratch_v: ab.scratch_v,
                        targets: ab.targets.clone(),
                        fallback: checked_fb,
                    }),
                    span: sp,
                })
            }
            StmtKind::Shared(sd) => {
                if !matches!(sd.elem_ty, ScalarType::F32 | ScalarType::U32 | ScalarType::I32) {
                    return Err(LangError::new(
                        sd.span.line,
                        sd.span.col,
                        format!("`shared` currently supports 32-bit element types (f32/u32/i32), got '{}'", sd.elem_ty),
                    ));
                }
                let cnt = self.eval_const_int(&sd.count_expr)?;
                if !(1..=16384).contains(&cnt) {
                    return Err(LangError::new(
                        sd.count_expr.span.line,
                        sd.count_expr.span.col,
                        format!("`shared` array length {cnt} must be in 1..=16384"),
                    ));
                }
                if self.shared_map.contains_key(&sd.name) {
                    return Err(LangError::new(
                        sd.span.line,
                        sd.span.col,
                        format!("duplicate `shared` declaration '{}'", sd.name),
                    ));
                }
                let byte_offset = (self.lds_bytes + 15) & !15;
                let byte_size = (cnt as u32) * sd.elem_ty.size_bytes();
                if byte_offset + byte_size > 65536 {
                    return Err(LangError::new(
                        sd.span.line,
                        sd.span.col,
                        "total `shared` memory exceeds 64 KiB LDS limit",
                    ));
                }
                self.lds_bytes = byte_offset + byte_size;
                self.shared_map.insert(sd.name.clone(), sd.elem_ty);
                self.shared_bufs.push(SharedLayout {
                    name: sd.name.clone(),
                    elem_ty: sd.elem_ty,
                    count: cnt as u32,
                    byte_offset,
                    byte_size,
                });
                Ok(st.clone())
            }
            StmtKind::Block(inner) => {
                let checked = self.check_block(inner)?;
                Ok(Stmt {
                    kind: StmtKind::Block(checked),
                    span: sp,
                })
            }
            StmtKind::Return => Ok(st.clone()),
        }
    }

    pub fn check_expr(&mut self, e: &Expr, hint: Option<Type>) -> Result<Type, LangError> {
        let sp = e.span;
        match &e.kind {
            ExprKind::IntLit(_) => match hint {
                Some(Type::Scalar(s)) if s.is_int() => Ok(Type::Scalar(s)),
                _ => Ok(Type::Scalar(ScalarType::U32)),
            },
            ExprKind::FloatLit(_) => Ok(Type::Scalar(ScalarType::F32)),
            ExprKind::BoolLit(_) => Ok(Type::Scalar(ScalarType::Bool)),
            ExprKind::Ident(name) => {
                if let Some((ty, _)) = self.lookup_var(name) {
                    return Ok(ty);
                }
                if let Some(&(cty, _)) = self.consts.get(name) {
                    return Ok(Type::Scalar(cty));
                }
                Err(LangError::new(sp.line, sp.col, format!("undeclared identifier '{name}'")))
            }
            ExprKind::Field { base, field } => match (base.as_str(), field.as_str()) {
                ("gid", "x") => Ok(Type::Scalar(ScalarType::U32)),
                ("gid", "y") => {
                    self.wg_dims = self.wg_dims.max(2);
                    Ok(Type::Scalar(ScalarType::U32))
                }
                ("gid", "z") => {
                    self.wg_dims = self.wg_dims.max(3);
                    Ok(Type::Scalar(ScalarType::U32))
                }
                ("gdim", "x" | "y") => Ok(Type::Scalar(ScalarType::U32)),
                _ => Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("unknown builtin field '{base}.{field}'"),
                )),
            },
            ExprKind::Unary { op, expr } => {
                let t = self.check_expr(expr, hint)?;
                match op {
                    UnOp::Neg => match t {
                        Type::Scalar(ScalarType::F32 | ScalarType::I32 | ScalarType::I64)
                        | Type::Vec(ScalarType::F32 | ScalarType::I32) => Ok(t),
                        _ => Err(LangError::new(sp.line, sp.col, format!("cannot negate type '{t}'"))),
                    },
                    UnOp::Not => match t {
                        Type::Scalar(ScalarType::Bool) | Type::Mask => Ok(t),
                        _ => Err(LangError::new(sp.line, sp.col, format!("cannot apply `!` to type '{t}'"))),
                    },
                }
            }
            ExprKind::Cast { expr, ty } => {
                let src = self.check_expr(expr, None)?;
                match (src, *ty) {
                    (Type::Scalar(_), Type::Scalar(dst)) if !dst.is_half() => Ok(Type::Scalar(dst)),
                    (Type::Vec(_), Type::Scalar(dst)) if !dst.is_half() => Ok(Type::Vec(dst)),
                    (Type::Vec(_), Type::Vec(dst)) if !dst.is_half() => Ok(Type::Vec(dst)),
                    (Type::Ptr(_), Type::Ptr(dst)) => Ok(Type::Ptr(dst)),
                    _ => Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("cannot cast '{src}' to '{ty}'"),
                    )),
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let lt = self.check_expr(lhs, None)?;
                // Pointer + integer element offset
                if let (BinOp::Add, Type::Ptr(elem)) = (op, lt) {
                    let rt = self.check_expr(rhs, Some(Type::Scalar(ScalarType::U32)))?;
                    if matches!(rt, Type::Scalar(s) if s.is_int()) {
                        return Ok(Type::Ptr(elem));
                    }
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("pointer addition requires integer index, got '{rt}'"),
                    ));
                }
                // Scalar + Vec broadcast? Disallow implicit broadcast EXCEPT `u32 + vec<u32>` for `i + lane_id()`!
                let rt = self.check_expr(rhs, Some(lt))?;
                match op {
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div
                    | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
                        if lt == rt {
                            Ok(lt)
                        } else if matches!((lt, rt), (Type::Scalar(s), Type::Vec(vs)) if s == vs && s.is_int()) {
                            Ok(rt)
                        } else if matches!((lt, rt), (Type::Vec(vs), Type::Scalar(s)) if s == vs && s.is_int()) {
                            Ok(lt)
                        } else {
                            Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("binary op `{op:?}` type mismatch: '{lt}' vs '{rt}' (use `splat(...)` to broadcast scalar floats)"),
                            ))
                        }
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        match (lt, rt) {
                            (Type::Scalar(a), Type::Scalar(b)) if a == b => {
                                Ok(Type::Scalar(ScalarType::Bool))
                            }
                            (Type::Vec(a), Type::Vec(b)) if a == b => Ok(Type::Mask),
                            (Type::Vec(a), Type::Scalar(b)) | (Type::Scalar(b), Type::Vec(a))
                                if a == b =>
                            {
                                Ok(Type::Mask)
                            }
                            _ => Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("comparison type mismatch: '{lt}' vs '{rt}'"),
                            )),
                        }
                    }
                    BinOp::LogAnd | BinOp::LogOr => match (lt, rt) {
                        (Type::Scalar(ScalarType::Bool), Type::Scalar(ScalarType::Bool)) => {
                            Ok(Type::Scalar(ScalarType::Bool))
                        }
                        (Type::Mask, Type::Mask) => Ok(Type::Mask),
                        _ => Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("logical op requires matching `bool` or `mask`, got '{lt}' and '{rt}'"),
                        )),
                    },
                }
            }
            ExprKind::Call { name, args } => self.check_call(name, args, sp),
        }
    }

    fn check_call(&mut self, name: &str, args: &[Expr], sp: Span) -> Result<Type, LangError> {
        let expect_n = |n: usize| {
            if args.len() != n {
                Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("builtin `{name}` expects {n} argument(s), got {}", args.len()),
                ))
            } else {
                Ok(())
            }
        };
        match name {
            "lane_id" => {
                expect_n(0)?;
                Ok(Type::Vec(ScalarType::U32))
            }
            "wave_id" => {
                expect_n(0)?;
                Ok(Type::Scalar(ScalarType::U32))
            }
            "barrier" => {
                expect_n(0)?;
                Ok(Type::Scalar(ScalarType::U32))
            }
            "sload" => {
                expect_n(2)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(sp.line, sp.col, "`sload` 1st argument must be a `shared` array name"));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(sp.line, sp.col, format!("unknown `shared` array '{bname}'")));
                };
                let idx_ty = self.check_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(sp.line, sp.col, format!("`sload` index must be u32/i32, got '{idx_ty}'")));
                }
                Ok(Type::Scalar(elem))
            }
            "sstore" => {
                expect_n(3)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(sp.line, sp.col, "`sstore` 1st argument must be a `shared` array name"));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(sp.line, sp.col, format!("unknown `shared` array '{bname}'")));
                };
                let idx_ty = self.check_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(sp.line, sp.col, format!("`sstore` index must be u32/i32, got '{idx_ty}'")));
                }
                let val_ty = self.check_expr(&args[2], Some(Type::Scalar(elem)))?;
                if val_ty != Type::Scalar(elem) {
                    return Err(LangError::new(sp.line, sp.col, format!("`sstore` value mismatch: expected '{elem}', got '{val_ty}'")));
                }
                Ok(Type::Scalar(ScalarType::U32))
            }
            "svload" => {
                expect_n(2)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(sp.line, sp.col, "`svload` 1st argument must be a `shared` array name"));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(sp.line, sp.col, format!("unknown `shared` array '{bname}'")));
                };
                let idx_ty = self.check_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(sp.line, sp.col, format!("`svload` index must be u32/i32, got '{idx_ty}'")));
                }
                Ok(Type::Vec(elem))
            }
            "svstore" => {
                expect_n(3)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(sp.line, sp.col, "`svstore` 1st argument must be a `shared` array name"));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(sp.line, sp.col, format!("unknown `shared` array '{bname}'")));
                };
                let idx_ty = self.check_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(sp.line, sp.col, format!("`svstore` index must be u32/i32, got '{idx_ty}'")));
                }
                let val_ty = self.check_expr(&args[2], Some(Type::Vec(elem)))?;
                if val_ty != Type::Vec(elem) {
                    return Err(LangError::new(sp.line, sp.col, format!("`svstore` value mismatch: expected 'vec<{elem}>', got '{val_ty}'")));
                }
                Ok(Type::Scalar(ScalarType::U32))
            }
            "splat" => {
                expect_n(1)?;
                let t = self.check_expr(&args[0], None)?;
                match t {
                    Type::Scalar(s) => Ok(Type::Vec(s)),
                    _ => Err(LangError::new(sp.line, sp.col, format!("`splat` expects a scalar, got '{t}'"))),
                }
            }
            "mul_wide" => {
                expect_n(2)?;
                let a = self.check_expr(&args[0], Some(Type::Scalar(ScalarType::U32)))?;
                let b = self.check_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if a != Type::Scalar(ScalarType::U32) || b != Type::Scalar(ScalarType::U32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`mul_wide` expects (u32, u32), got ({a}, {b})"),
                    ));
                }
                Ok(Type::Scalar(ScalarType::U64))
            }
            "byte_offset" => {
                expect_n(2)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`byte_offset` 1st argument must be `ptr<T>`, got '{p}'"),
                    ));
                };
                let off = self.check_expr(&args[1], Some(Type::Scalar(ScalarType::U64)))?;
                if !matches!(off, Type::Scalar(s) if s.is_int()) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`byte_offset` 2nd argument must be integer, got '{off}'"),
                    ));
                }
                Ok(Type::Ptr(elem))
            }
            "load" => {
                expect_n(1)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`load` expects `ptr<T>`, got '{p}'")));
                };
                Ok(Type::Scalar(elem.value_type()))
            }
            "store" => {
                expect_n(2)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`store` 1st argument must be `ptr<T>`, got '{p}'")));
                };
                let val_ty = elem.value_type();
                let v = self.check_expr(&args[1], Some(Type::Scalar(val_ty)))?;
                if v != Type::Scalar(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`store` value type mismatch: expected '{val_ty}', got '{v}'"),
                    ));
                }
                Ok(Type::Scalar(ScalarType::U32))
            }
            "vload" => {
                expect_n(1)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vload` expects `ptr<T>`, got '{p}'")));
                };
                Ok(Type::Vec(elem.value_type()))
            }
            "vload_masked" => {
                expect_n(3)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vload_masked` 1st arg must be `ptr<T>`, got '{p}'")));
                };
                let val_ty = elem.value_type();
                let m = self.check_expr(&args[1], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(sp.line, sp.col, format!("`vload_masked` 2nd arg must be `mask`, got '{m}'")));
                }
                let fb = self.check_expr(&args[2], Some(Type::Scalar(val_ty)))?;
                if fb != Type::Scalar(val_ty) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vload_masked` fallback must be '{val_ty}', got '{fb}'")));
                }
                Ok(Type::Vec(val_ty))
            }
            "vstore" => {
                expect_n(2)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore` 1st arg must be `ptr<T>`, got '{p}'")));
                };
                let val_ty = elem.value_type();
                let v = self.check_expr(&args[1], Some(Type::Vec(val_ty)))?;
                if v != Type::Vec(val_ty) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore` value must be `vec<{val_ty}>`, got '{v}'")));
                }
                Ok(Type::Scalar(ScalarType::U32))
            }
            "vstore_masked" => {
                expect_n(3)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore_masked` 1st arg must be `ptr<T>`, got '{p}'")));
                };
                let val_ty = elem.value_type();
                let v = self.check_expr(&args[1], Some(Type::Vec(val_ty)))?;
                if v != Type::Vec(val_ty) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore_masked` value must be `vec<{val_ty}>`, got '{v}'")));
                }
                let m = self.check_expr(&args[2], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore_masked` 3rd arg must be `mask`, got '{m}'")));
                }
                Ok(Type::Scalar(ScalarType::U32))
            }
            "vgather_masked" => {
                expect_n(4)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vgather_masked` 1st arg must be `ptr<T>`, got '{p}'")));
                };
                let val_ty = elem.value_type();
                let off = self.check_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if off != Type::Vec(ScalarType::U32) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vgather_masked` 2nd arg (byte offsets) must be `vec<u32>`, got '{off}'")));
                }
                let m = self.check_expr(&args[2], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(sp.line, sp.col, format!("`vgather_masked` 3rd arg must be `mask`, got '{m}'")));
                }
                let fb = self.check_expr(&args[3], Some(Type::Scalar(val_ty)))?;
                if fb != Type::Scalar(val_ty) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vgather_masked` fallback must be '{val_ty}', got '{fb}'")));
                }
                Ok(Type::Vec(val_ty))
            }
            "vscatter_masked" => {
                expect_n(4)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vscatter_masked` 1st arg must be `ptr<T>`, got '{p}'")));
                };
                let val_ty = elem.value_type();
                let off = self.check_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if off != Type::Vec(ScalarType::U32) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vscatter_masked` 2nd arg (byte offsets) must be `vec<u32>`, got '{off}'")));
                }
                let v = self.check_expr(&args[2], Some(Type::Vec(val_ty)))?;
                if v != Type::Vec(val_ty) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vscatter_masked` value must be `vec<{val_ty}>`, got '{v}'")));
                }
                let m = self.check_expr(&args[3], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(sp.line, sp.col, format!("`vscatter_masked` 4th arg must be `mask`, got '{m}'")));
                }
                Ok(Type::Scalar(ScalarType::U32))
            }
            "fma" => {
                expect_n(3)?;
                let a = self.check_expr(&args[0], None)?;
                let b = self.check_expr(&args[1], Some(a))?;
                let c = self.check_expr(&args[2], Some(a))?;
                if a != b || a != c || !matches!(a, Type::Scalar(ScalarType::F32) | Type::Vec(ScalarType::F32)) {
                    return Err(LangError::new(sp.line, sp.col, format!("`fma` expects 3 matching f32 or vec<f32>, got ({a}, {b}, {c})")));
                }
                Ok(a)
            }
            "min" | "max" => {
                expect_n(2)?;
                let a = self.check_expr(&args[0], None)?;
                let b = self.check_expr(&args[1], Some(a))?;
                if a != b {
                    return Err(LangError::new(sp.line, sp.col, format!("`{name}` arguments must match, got ({a}, {b})")));
                }
                Ok(a)
            }
            "sqrt" | "rsqrt" | "rcp" | "abs" | "exp2" | "exp" | "log2" | "tanh" | "sin" | "cos" => {
                expect_n(1)?;
                let a = self.check_expr(&args[0], None)?;
                if !matches!(a, Type::Scalar(ScalarType::F32) | Type::Vec(ScalarType::F32)) {
                    return Err(LangError::new(sp.line, sp.col, format!("`{name}` expects f32 or vec<f32>, got '{a}'")));
                }
                Ok(a)
            }
            "select" => {
                expect_n(3)?;
                let m = self.check_expr(&args[0], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(sp.line, sp.col, format!("`select` 1st arg must be `mask`, got '{m}'")));
                }
                let a = self.check_expr(&args[1], None)?;
                let b = self.check_expr(&args[2], Some(a))?;
                if a != b || !a.is_vec() {
                    return Err(LangError::new(sp.line, sp.col, format!("`select` expects matching vec<T> arms, got ({a}, {b})")));
                }
                Ok(a)
            }
            "reduce_sum" | "reduce_max" | "reduce_min" => {
                expect_n(1)?;
                let v = self.check_expr(&args[0], Some(Type::Vec(ScalarType::F32)))?;
                if v != Type::Vec(ScalarType::F32) {
                    return Err(LangError::new(sp.line, sp.col, format!("`{name}` expects `vec<f32>`, got '{v}'")));
                }
                Ok(Type::Scalar(ScalarType::F32))
            }
            _ => Err(LangError::new(sp.line, sp.col, format!("unknown builtin function '{name}'"))),
        }
    }
}

/// Substitute a compile-time unrolled loop variable `var` with `IntLit(val)` in `stmts`,
/// respecting lexical shadowing.
fn subst_ident_stmts(stmts: &[Stmt], var: &str, val: i64) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for st in stmts {
        let kind = match &st.kind {
            StmtKind::Let {
                name,
                mutable,
                ty,
                init,
            } => {
                let new_init = subst_ident_expr(init, var, val);
                let res = StmtKind::Let {
                    name: name.clone(),
                    mutable: *mutable,
                    ty: *ty,
                    init: new_init,
                };
                out.push(Stmt {
                    kind: res,
                    span: st.span,
                });
                if name == var {
                    // Shadowed for the remainder of this block
                    out.extend_from_slice(&stmts[out.len()..]);
                    return out;
                }
                continue;
            }
            StmtKind::Assign { name, value } => StmtKind::Assign {
                name: name.clone(),
                value: subst_ident_expr(value, var, val),
            },
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => StmtKind::If {
                cond: subst_ident_expr(cond, var, val),
                then_body: subst_ident_stmts(then_body, var, val),
                else_body: subst_ident_stmts(else_body, var, val),
            },
            StmtKind::IfConst {
                cond,
                then_body,
                else_body,
            } => StmtKind::IfConst {
                cond: subst_ident_expr(cond, var, val),
                then_body: subst_ident_stmts(then_body, var, val),
                else_body: subst_ident_stmts(else_body, var, val),
            },
            StmtKind::For {
                var: fvar,
                start,
                end,
                step,
                unroll,
                body,
            } => StmtKind::For {
                var: fvar.clone(),
                start: subst_ident_expr(start, var, val),
                end: subst_ident_expr(end, var, val),
                step: step.as_ref().map(|e| subst_ident_expr(e, var, val)),
                unroll: match unroll {
                    UnrollHint::Factor(e) => UnrollHint::Factor(subst_ident_expr(e, var, val)),
                    other => other.clone(),
                },
                body: if fvar == var {
                    body.clone()
                } else {
                    subst_ident_stmts(body, var, val)
                },
            },
            StmtKind::While { cond, body } => StmtKind::While {
                cond: subst_ident_expr(cond, var, val),
                body: subst_ident_stmts(body, var, val),
            },
            StmtKind::Expr(e) => StmtKind::Expr(subst_ident_expr(e, var, val)),
            StmtKind::Asm(ab) => StmtKind::Asm(AsmBlock {
                inputs: ab.inputs.clone(),
                inouts: ab.inouts.clone(),
                scratch_s: ab.scratch_s,
                scratch_v: ab.scratch_v,
                targets: ab.targets.clone(),
                fallback: ab
                    .fallback
                    .as_ref()
                    .map(|fb| subst_ident_stmts(fb, var, val)),
            }),
            StmtKind::Shared(sd) => StmtKind::Shared(SharedDecl {
                name: sd.name.clone(),
                elem_ty: sd.elem_ty,
                count_expr: subst_ident_expr(&sd.count_expr, var, val),
                span: sd.span,
            }),
            StmtKind::Block(inner) => StmtKind::Block(subst_ident_stmts(inner, var, val)),
            StmtKind::Return => StmtKind::Return,
        };
        out.push(Stmt {
            kind,
            span: st.span,
        });
    }
    out
}

fn subst_ident_expr(e: &Expr, var: &str, val: i64) -> Expr {
    let kind = match &e.kind {
        ExprKind::Ident(n) if n == var => ExprKind::IntLit(val),
        ExprKind::Unary { op, expr } => ExprKind::Unary {
            op: *op,
            expr: Box::new(subst_ident_expr(expr, var, val)),
        },
        ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary {
            op: *op,
            lhs: Box::new(subst_ident_expr(lhs, var, val)),
            rhs: Box::new(subst_ident_expr(rhs, var, val)),
        },
        ExprKind::Cast { expr, ty } => ExprKind::Cast {
            expr: Box::new(subst_ident_expr(expr, var, val)),
            ty: *ty,
        },
        ExprKind::Call { name, args } => ExprKind::Call {
            name: name.clone(),
            args: args.iter().map(|a| subst_ident_expr(a, var, val)).collect(),
        },
        other => other.clone(),
    };
    Expr {
        kind,
        span: e.span,
    }
}

/// Select the most specific `@target(...)` body in an `@asm` block for `arch`.
pub fn select_asm_target<'a>(arch: Arch, targets: &'a [(String, String)]) -> Option<&'a str> {
    let prefs: &[&str] = match arch {
        Arch::Rdna35Gfx1150 | Arch::Rdna35Gfx1151 | Arch::Rdna35Gfx1152 | Arch::Rdna35Gfx1153 => {
            &["gfx1150", "rdna35", "rdna"]
        }
        Arch::Rdna4Gfx1200 | Arch::Rdna4Gfx1201 => &["gfx1201", "rdna4", "rdna"],
        Arch::X86_64Avx512 => &["avx512", "x86_64_avx512", "x86_64"],
        Arch::X86_64Avx2 => &["avx2", "x86_64_avx2", "x86_64"],
        Arch::X86_64Baseline => &["x86_64"],
    };
    for &p in prefs {
        if let Some((_, body)) = targets.iter().find(|(t, _)| t.eq_ignore_ascii_case(p)) {
            return Some(body.as_str());
        }
    }
    None
}
