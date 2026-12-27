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
pub struct CheckedProgram {
    pub kernel_name: String,
    pub params: Vec<ParamLayout>,
    pub kernarg_size: u32,
    pub consts: HashMap<String, (ScalarType, ConstVal)>,
    pub wg_dims: u8,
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
    };

    let body = ctx.check_block(&prog.kernel.body)?;
    let wg_dims = ctx.wg_dims;
    let var_types = ctx.var_types;

    Ok(CheckedProgram {
        kernel_name: prog.kernel.name.clone(),
        params,
        kernarg_size,
        consts,
        wg_dims,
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
        match &e.kind {
            ExprKind::IntLit(v) => Ok(*v),
            ExprKind::Ident(n) => match self.consts.get(n) {
                Some((_, ConstVal::Int(v))) => Ok(*v),
                _ => Err(LangError::new(
                    e.span.line,
                    e.span.col,
                    format!("'{n}' is not a compile-time integer constant"),
                )),
            },
            _ => Err(LangError::new(
                e.span.line,
                e.span.col,
                "expected compile-time integer expression",
            )),
        }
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
                _ => {
                    out.push(self.check_stmt(st)?);
                }
            }
        }
        self.scopes.pop();
        Ok(out)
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
            StmtKind::For {
                var,
                start,
                end,
                step,
                body,
            } => {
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
                self.scopes.push(HashMap::new());
                self.declare(var, sty, false);
                let checked_body = self.check_block(body)?;
                self.scopes.pop();
                Ok(Stmt {
                    kind: StmtKind::For {
                        var: var.clone(),
                        start: start.clone(),
                        end: end.clone(),
                        step: step.clone(),
                        body: checked_body,
                    },
                    span: sp,
                })
            }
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
            StmtKind::Return => Ok(st.clone()),
            StmtKind::IfConst { .. } => unreachable!(),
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
                match src {
                    Type::Scalar(_) => Ok(Type::Scalar(*ty)),
                    Type::Vec(_) => Ok(Type::Vec(*ty)),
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
                Ok(Type::Scalar(elem))
            }
            "store" => {
                expect_n(2)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`store` 1st argument must be `ptr<T>`, got '{p}'")));
                };
                let v = self.check_expr(&args[1], Some(Type::Scalar(elem)))?;
                if v != Type::Scalar(elem) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`store` value type mismatch: expected '{elem}', got '{v}'"),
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
                Ok(Type::Vec(elem))
            }
            "vload_masked" => {
                expect_n(3)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vload_masked` 1st arg must be `ptr<T>`, got '{p}'")));
                };
                let m = self.check_expr(&args[1], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(sp.line, sp.col, format!("`vload_masked` 2nd arg must be `mask`, got '{m}'")));
                }
                let fb = self.check_expr(&args[2], Some(Type::Scalar(elem)))?;
                if fb != Type::Scalar(elem) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vload_masked` fallback must be '{elem}', got '{fb}'")));
                }
                Ok(Type::Vec(elem))
            }
            "vstore" => {
                expect_n(2)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore` 1st arg must be `ptr<T>`, got '{p}'")));
                };
                let v = self.check_expr(&args[1], Some(Type::Vec(elem)))?;
                if v != Type::Vec(elem) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore` value must be `vec<{elem}>`, got '{v}'")));
                }
                Ok(Type::Scalar(ScalarType::U32))
            }
            "vstore_masked" => {
                expect_n(3)?;
                let p = self.check_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore_masked` 1st arg must be `ptr<T>`, got '{p}'")));
                };
                let v = self.check_expr(&args[1], Some(Type::Vec(elem)))?;
                if v != Type::Vec(elem) {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore_masked` value must be `vec<{elem}>`, got '{v}'")));
                }
                let m = self.check_expr(&args[2], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(sp.line, sp.col, format!("`vstore_masked` 3rd arg must be `mask`, got '{m}'")));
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
            "sqrt" | "rsqrt" | "rcp" => {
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
