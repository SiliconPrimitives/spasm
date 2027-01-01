//! Type checker, compile-time constant folding, inline `fn` expansion, and C-ABI kernarg layout for `.spcl`.

use crate::ast::*;
use crate::LangError;
use spasm_isa::{Arch, ArchCaps};
use std::collections::{HashMap, HashSet};

/// Target-specific compile-time parameters visible to `.spcl` type checking & lowering.
#[derive(Debug, Clone, Copy)]
pub struct TargetProps {
    pub arch: Arch,
    pub lane_width: u32,
    pub caps: ArchCaps,
}

impl TargetProps {
    pub fn for_arch(arch: Arch) -> Self {
        let caps = arch.caps();
        Self {
            arch,
            lane_width: caps.native_lane_width,
            caps,
        }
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
    pub consts: HashMap<String, (ConstType, ConstVal)>,
    pub wg_dims: u8,
    pub num_waves: u32,
    pub shared_bufs: Vec<SharedLayout>,
    pub lds_bytes: u32,
    pub body: Vec<Stmt>,
    pub var_types: HashMap<String, Type>,
}

fn is_builtin_fn(name: &str) -> bool {
    matches!(
        name,
        "lane_id"
            | "wave_id"
            | "barrier"
            | "sload"
            | "sstore"
            | "svload"
            | "svstore"
            | "svload_at"
            | "svstore_at"
            | "svload4_at"
            | "svstore4_at"
            | "svatomic_add"
            | "splat"
            | "mul_wide"
            | "mul_hi"
            | "dot4_u8_i8"
            | "dot4_i8_i8"
            | "pack_f16x2"
            | "splat_f16x2"
            | "unpack_f16x2_lo"
            | "unpack_f16x2_hi"
            | "hfma2"
            | "hfma2_lo"
            | "hfma2_hi"
            | "hmul2"
            | "hadd2"
            | "lut16_b8"
            | "vperm"
            | "byte_offset"
            | "is_null"
            | "mask_any"
            | "mask_count"
            | "mask_prefix_count"
            | "wave_shuffle_xor"
            | "load"
            | "store"
            | "vload"
            | "vload_masked"
            | "vstore"
            | "vstore_masked"
            | "vgather_masked"
            | "vscatter_masked"
            | "vgather_masked_wide"
            | "vscatter_masked_wide"
            | "vload4"
            | "vload4_masked"
            | "vgather4_masked"
            | "vstore4"
            | "vstore4_masked"
            | "vscatter4_masked"
            | "fma"
            | "min"
            | "max"
            | "sqrt"
            | "rsqrt"
            | "rcp"
            | "abs"
            | "exp2"
            | "exp"
            | "log2"
            | "tanh"
            | "sin"
            | "cos"
            | "floor"
            | "ceil"
            | "trunc"
            | "bitcast_u32"
            | "bitcast_f32"
            | "select"
            | "reduce_sum"
            | "reduce_max"
            | "reduce_min"
    )
}

pub fn check_program(
    prog: &Program,
    mut target: TargetProps,
    defines: &[(String, String)],
) -> Result<CheckedProgram, LangError> {
    let mut consts: HashMap<String, (ConstType, ConstVal)> = HashMap::new();
    let u32_ty = ConstType::Scalar(ScalarType::U32);
    let bool_ty = ConstType::Scalar(ScalarType::Bool);
    let caps = target.caps;
    // Built-in compile-time lane width & hardware capability constants
    consts.insert("W".to_owned(), (u32_ty, ConstVal::Int(target.lane_width as i64)));
    consts.insert("NATIVE_W".to_owned(), (u32_ty, ConstVal::Int(caps.native_lane_width as i64)));
    consts.insert("LDS_BYTES".to_owned(), (u32_ty, ConstVal::Int(caps.lds_bytes as i64)));
    consts.insert("IS_GPU".to_owned(), (bool_ty, ConstVal::Bool(caps.is_gpu)));
    consts.insert("IS_CPU".to_owned(), (bool_ty, ConstVal::Bool(!caps.is_gpu)));
    consts.insert("HAS_DOT4".to_owned(), (bool_ty, ConstVal::Bool(caps.has_dot4)));
    consts.insert("HAS_FP16_2X".to_owned(), (bool_ty, ConstVal::Bool(caps.has_fp16_2x)));
    consts.insert("HAS_WMMA".to_owned(), (bool_ty, ConstVal::Bool(caps.has_wmma)));
    consts.insert("HAS_LUT16_B8".to_owned(), (bool_ty, ConstVal::Bool(caps.has_lut16_b8)));
    consts.insert("HAS_VPERM".to_owned(), (bool_ty, ConstVal::Bool(caps.has_vperm)));
    consts.insert("HAS_UNALIGNED_VEC4".to_owned(), (bool_ty, ConstVal::Bool(caps.has_unaligned_vec4)));

    let def_map: HashMap<&str, &str> = defines
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    for c in &prog.consts {
        if consts.contains_key(c.name.as_str()) || c.name == "NUM_WAVES" {
            return Err(LangError::new(
                c.span.line,
                c.span.col,
                format!("`const {}` shadows built-in target constant", c.name),
            ));
        }
        let val = if let Some(&raw) = def_map.get(c.name.as_str()) {
            parse_define_val(raw, c.ty, c.span)?
        } else {
            validate_const_val(c.default_val.clone(), c.ty, c.span)?
        };
        consts.insert(c.name.clone(), (c.ty, val));
    }

    // Register & validate inline helper functions
    let mut fns: HashMap<String, &FnDecl> = HashMap::new();
    for f in &prog.fns {
        if is_builtin_fn(&f.name) {
            return Err(LangError::new(
                f.span.line,
                f.span.col,
                format!("inline function '{}' shadows built-in function", f.name),
            ));
        }
        if fns.contains_key(&f.name) {
            return Err(LangError::new(
                f.span.line,
                f.span.col,
                format!("duplicate inline function '{}'", f.name),
            ));
        }
        if let Some(Type::Shared(_)) = f.ret_ty {
            return Err(LangError::new(
                f.span.line,
                f.span.col,
                format!("inline function '{}' cannot return `shared<T>`", f.name),
            ));
        }
        let mut seen_params = HashSet::new();
        for p in &f.params {
            if !seen_params.insert(p.name.as_str()) {
                return Err(LangError::new(
                    p.span.line,
                    p.span.col,
                    format!("duplicate parameter '{}' in function '{}'", p.name, f.name),
                ));
            }
            if let Type::Shared(elem) = p.ty {
                if !matches!(elem, ScalarType::F32 | ScalarType::U32 | ScalarType::I32) {
                    return Err(LangError::new(
                        p.span.line,
                        p.span.col,
                        format!(
                            "`shared<{elem}>` parameter '{}' must use f32/u32/i32",
                            p.name
                        ),
                    ));
                }
            }
        }
        fns.insert(f.name.clone(), f);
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
    let num_waves = if target.arch.is_cpu() {
        1
    } else if target.arch.is_gcn5() {
        if req_waves == 1 {
            // Single-wave32 workgroups (wg_x = 32) run in 1 Wave64 with HW EXEC = 0xFFFF_FFFF.
            target.lane_width = 32;
            consts.insert(
                "W".to_owned(),
                (ConstType::Scalar(ScalarType::U32), ConstVal::Int(32)),
            );
            1
        } else {
            // Multi-wave workgroups (wg_x = req_waves * 32) pack 2 Wave32s per Wave64.
            target.lane_width = 64;
            consts.insert(
                "W".to_owned(),
                (ConstType::Scalar(ScalarType::U32), ConstVal::Int(64)),
            );
            (req_waves / 2).max(1)
        }
    } else {
        req_waves
    };
    consts.insert(
        "NUM_WAVES".to_owned(),
        (
            ConstType::Scalar(ScalarType::U32),
            ConstVal::Int(num_waves as i64),
        ),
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
                format!(
                    "kernel parameter '{}' cannot have vector/mask/shared type '{}'",
                    p.name, p.ty
                ),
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
        fns: &fns,
        inline_stack: Vec::new(),
        inline_counter: 0,
        pending_pre_stmts: Vec::new(),
        in_fn_ret: None,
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

fn parse_define_val(raw: &str, ty: ConstType, sp: Span) -> Result<ConstVal, LangError> {
    let s = raw.trim();
    match ty {
        ConstType::Str => {
            let unquoted = s
                .strip_prefix('"')
                .and_then(|r| r.strip_suffix('"'))
                .unwrap_or(s);
            Ok(ConstVal::Str(unquoted.to_owned()))
        }
        ConstType::Scalar(ScalarType::Bool) => match s.to_ascii_lowercase().as_str() {
            "1" | "true" => Ok(ConstVal::Bool(true)),
            "0" | "false" => Ok(ConstVal::Bool(false)),
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("invalid bool define '{s}' (expected 0/1/true/false)"),
            )),
        },
        ConstType::Scalar(ScalarType::F32) => s
            .parse::<f32>()
            .map(ConstVal::Float)
            .map_err(|_| LangError::new(sp.line, sp.col, format!("invalid f32 define '{s}'"))),
        ConstType::Scalar(_) => s
            .parse::<i64>()
            .map(ConstVal::Int)
            .map_err(|_| LangError::new(sp.line, sp.col, format!("invalid int define '{s}'"))),
    }
}

fn validate_const_val(v: ConstVal, ty: ConstType, sp: Span) -> Result<ConstVal, LangError> {
    match (ty, &v) {
        (ConstType::Str, ConstVal::Str(_)) => Ok(v),
        (ConstType::Scalar(ScalarType::Bool), ConstVal::Bool(_)) => Ok(v),
        (ConstType::Scalar(ScalarType::F32), ConstVal::Float(_)) => Ok(v),
        (ConstType::Scalar(ScalarType::F32), ConstVal::Int(i)) => Ok(ConstVal::Float(*i as f32)),
        (ConstType::Scalar(t), ConstVal::Int(_)) if t.is_int() => Ok(v),
        _ => Err(LangError::new(
            sp.line,
            sp.col,
            format!("constant initializer does not match declared type '{ty}'"),
        )),
    }
}

struct CheckCtx<'a> {
    consts: &'a HashMap<String, (ConstType, ConstVal)>,
    fns: &'a HashMap<String, &'a FnDecl>,
    inline_stack: Vec<String>,
    inline_counter: u32,
    pending_pre_stmts: Vec<Stmt>,
    /// `None` inside `kernel`, `Some(None)` inside void `fn`, `Some(Some(ty))` inside typed `fn`.
    in_fn_ret: Option<Option<Type>>,
    scopes: Vec<HashMap<String, (Type, bool)>>,
    var_types: HashMap<String, Type>,
    wg_dims: u8,
    target: TargetProps,
    shared_bufs: Vec<SharedLayout>,
    shared_map: HashMap<String, ScalarType>,
    lds_bytes: u32,
}

fn eval_const_int_map(
    consts: &HashMap<String, (ConstType, ConstVal)>,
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

fn stmts_contain_return(stmts: &[Stmt]) -> Option<Span> {
    for st in stmts {
        match &st.kind {
            StmtKind::Return(_) => return Some(st.span),
            StmtKind::If {
                then_body,
                else_body,
                ..
            }
            | StmtKind::IfConst {
                then_body,
                else_body,
                ..
            } => {
                if let Some(sp) = stmts_contain_return(then_body) {
                    return Some(sp);
                }
                if let Some(sp) = stmts_contain_return(else_body) {
                    return Some(sp);
                }
            }
            StmtKind::For { body, .. }
            | StmtKind::While { body, .. }
            | StmtKind::Block(body) => {
                if let Some(sp) = stmts_contain_return(body) {
                    return Some(sp);
                }
            }
            StmtKind::Asm(ab) => {
                if let Some(fb) = &ab.fallback {
                    if let Some(sp) = stmts_contain_return(fb) {
                        return Some(sp);
                    }
                }
            }
            _ => {}
        }
    }
    None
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
        self.scopes
            .last_mut()
            .unwrap()
            .insert(name.to_owned(), (ty, mutable));
        self.var_types.insert(name.to_owned(), ty);
    }

    fn drain_pre(&mut self, out: &mut Vec<Stmt>) {
        if !self.pending_pre_stmts.is_empty() {
            out.append(&mut self.pending_pre_stmts);
        }
    }

    fn is_const_str_expr(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::StrLit(_) => true,
            ExprKind::Ident(n) => matches!(self.consts.get(n), Some((ConstType::Str, _))),
            _ => false,
        }
    }

    fn eval_const_str<'b>(&'b self, e: &'b Expr) -> Result<&'b str, LangError> {
        match &e.kind {
            ExprKind::StrLit(s) => Ok(s.as_str()),
            ExprKind::Ident(n) => match self.consts.get(n) {
                Some((_, ConstVal::Str(s))) => Ok(s.as_str()),
                _ => Err(LangError::new(
                    e.span.line,
                    e.span.col,
                    format!("'{n}' is not a compile-time `str` constant"),
                )),
            },
            _ => Err(LangError::new(
                e.span.line,
                e.span.col,
                "expected compile-time string expression",
            )),
        }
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
                BinOp::Eq | BinOp::Ne if self.is_const_str_expr(lhs) || self.is_const_str_expr(rhs) => {
                    let a = self.eval_const_str(lhs)?;
                    let b = self.eval_const_str(rhs)?;
                    Ok(if *op == BinOp::Eq { a == b } else { a != b })
                }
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
            self.check_stmt_into(st, &mut out)?;
        }
        self.scopes.pop();
        Ok(out)
    }

    fn check_stmt_into(&mut self, st: &Stmt, out: &mut Vec<Stmt>) -> Result<(), LangError> {
        let sp = st.span;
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
                Ok(())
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
                    sp,
                    var,
                    start,
                    end,
                    step.as_ref(),
                    unroll,
                    body,
                    out,
                )?;
                out.extend(expanded);
                Ok(())
            }
            StmtKind::Let {
                name,
                mutable,
                ty,
                init,
            } => {
                let (new_init, inferred) = self.check_and_inline_expr(init, *ty)?;
                if let Some(declared) = *ty {
                    if declared != inferred {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!(
                                "type mismatch in `let {name}: {declared}`: initializer has type '{inferred}'"
                            ),
                        ));
                    }
                }
                self.drain_pre(out);
                self.declare(name, inferred, *mutable);
                out.push(Stmt {
                    kind: StmtKind::Let {
                        name: name.clone(),
                        mutable: *mutable,
                        ty: Some(inferred),
                        init: new_init,
                    },
                    span: sp,
                });
                Ok(())
            }
            StmtKind::LetQuad {
                names,
                mutable,
                init,
                ..
            } => {
                let (new_init, elem_ty) = self.check_vload4_call(init)?;
                self.drain_pre(out);
                for n in names {
                    self.declare(n, Type::Vec(elem_ty), *mutable);
                }
                out.push(Stmt {
                    kind: StmtKind::LetQuad {
                        names: names.clone(),
                        mutable: *mutable,
                        elem_ty: Some(elem_ty),
                        init: new_init,
                    },
                    span: sp,
                });
                Ok(())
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
                        format!(
                            "cannot assign to immutable variable '{name}' (declare with `let mut`)"
                        ),
                    ));
                }
                let (new_val, rty) = self.check_and_inline_expr(value, Some(vty))?;
                if rty != vty {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("type mismatch assigning to '{name}': expected '{vty}', got '{rty}'"),
                    ));
                }
                self.drain_pre(out);
                out.push(Stmt {
                    kind: StmtKind::Assign {
                        name: name.clone(),
                        value: new_val,
                    },
                    span: sp,
                });
                Ok(())
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let (new_cond, cty) =
                    self.check_and_inline_expr(cond, Some(Type::Scalar(ScalarType::Bool)))?;
                if cty != Type::Scalar(ScalarType::Bool) {
                    return Err(LangError::new(
                        cond.span.line,
                        cond.span.col,
                        format!(
                            "`if` condition must be uniform `bool`, got '{cty}' (use `select` or masked loads for `mask`)"
                        ),
                    ));
                }
                self.drain_pre(out);
                let tb = self.check_block(then_body)?;
                let eb = self.check_block(else_body)?;
                out.push(Stmt {
                    kind: StmtKind::If {
                        cond: new_cond,
                        then_body: tb,
                        else_body: eb,
                    },
                    span: sp,
                });
                Ok(())
            }
            StmtKind::While { cond, body } => {
                let saved_pre = std::mem::take(&mut self.pending_pre_stmts);
                let res = self.check_and_inline_expr(cond, Some(Type::Scalar(ScalarType::Bool)));
                let cond_pre = std::mem::replace(&mut self.pending_pre_stmts, saved_pre);
                let (new_cond, cty) = res?;
                if !cond_pre.is_empty() {
                    return Err(LangError::new(
                        cond.span.line,
                        cond.span.col,
                        "inline function calls cannot be used inside a `while` condition (bind to a `let mut` before and inside the loop)",
                    ));
                }
                if cty != Type::Scalar(ScalarType::Bool) {
                    return Err(LangError::new(
                        cond.span.line,
                        cond.span.col,
                        format!("`while` condition must be uniform `bool`, got '{cty}'"),
                    ));
                }
                let checked_body = self.check_block(body)?;
                out.push(Stmt {
                    kind: StmtKind::While {
                        cond: new_cond,
                        body: checked_body,
                    },
                    span: sp,
                });
                Ok(())
            }
            StmtKind::Expr(e) => {
                // Handle statement-level call to a void inline `fn` directly without emitting a dummy Expr stmt
                if let ExprKind::Call { name, args } = &e.kind {
                    if let Some(&fdecl) = self.fns.get(name.as_str()) {
                        if fdecl.ret_ty.is_none() {
                            self.inline_void_fn_call(fdecl, args, e.span)?;
                            self.drain_pre(out);
                            return Ok(());
                        }
                    }
                }
                let (new_e, _) = self.check_and_inline_expr(e, None)?;
                self.drain_pre(out);
                out.push(Stmt {
                    kind: StmtKind::Expr(new_e),
                    span: sp,
                });
                Ok(())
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
                out.push(Stmt {
                    kind: StmtKind::Asm(AsmBlock {
                        inputs: ab.inputs.clone(),
                        inouts: ab.inouts.clone(),
                        scratch_s: ab.scratch_s,
                        scratch_v: ab.scratch_v,
                        targets: ab.targets.clone(),
                        fallback: checked_fb,
                    }),
                    span: sp,
                });
                Ok(())
            }
            StmtKind::Shared(sd) => {
                if self.in_fn_ret.is_some() {
                    return Err(LangError::new(
                        sd.span.line,
                        sd.span.col,
                        "`shared` arrays must be declared in `kernel` and passed to `fn` via `shared<T>` parameters",
                    ));
                }
                if !matches!(sd.elem_ty, ScalarType::F32 | ScalarType::U32 | ScalarType::I32) {
                    return Err(LangError::new(
                        sd.span.line,
                        sd.span.col,
                        format!(
                            "`shared` currently supports 32-bit element types (f32/u32/i32), got '{}'",
                            sd.elem_ty
                        ),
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
                if byte_offset + byte_size > self.target.caps.lds_bytes {
                    return Err(LangError::new(
                        sd.span.line,
                        sd.span.col,
                        format!(
                            "total `shared` memory ({} B) exceeds target LDS limit ({} B)",
                            byte_offset + byte_size,
                            self.target.caps.lds_bytes
                        ),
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
                out.push(st.clone());
                Ok(())
            }
            StmtKind::Block(inner) => {
                let checked = self.check_block(inner)?;
                out.push(Stmt {
                    kind: StmtKind::Block(checked),
                    span: sp,
                });
                Ok(())
            }
            StmtKind::DeclUninit { name, ty } => {
                self.declare(name, *ty, true);
                out.push(st.clone());
                Ok(())
            }
            StmtKind::Return(opt_expr) => match (self.in_fn_ret, opt_expr) {
                (None, Some(_)) => Err(LangError::new(
                    sp.line,
                    sp.col,
                    "`kernel` cannot return a value (use bare `return;`)",
                )),
                (None, None) => {
                    out.push(Stmt {
                        kind: StmtKind::Return(None),
                        span: sp,
                    });
                    Ok(())
                }
                (Some(None), Some(_)) => Err(LangError::new(
                    sp.line,
                    sp.col,
                    "void `fn` cannot return a value (use bare `return;`)",
                )),
                (Some(None), None) => {
                    out.push(Stmt {
                        kind: StmtKind::Return(None),
                        span: sp,
                    });
                    Ok(())
                }
                (Some(Some(expected)), None) => Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("`fn` must return a value of type '{expected}'"),
                )),
                (Some(Some(expected)), Some(e)) => {
                    let (new_e, got) = self.check_and_inline_expr(e, Some(expected))?;
                    if got != expected {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("`return` type mismatch: expected '{expected}', got '{got}'"),
                        ));
                    }
                    self.drain_pre(out);
                    out.push(Stmt {
                        kind: StmtKind::Return(Some(new_e)),
                        span: sp,
                    });
                    Ok(())
                }
            },
        }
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
        pre_out: &mut Vec<Stmt>,
    ) -> Result<Vec<Stmt>, LangError> {
        let (new_start, sty) =
            self.check_and_inline_expr(start, Some(Type::Scalar(ScalarType::U32)))?;
        let (new_end, ety) = self.check_and_inline_expr(end, Some(sty))?;
        if sty != ety || !matches!(sty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!("`for` bounds must be matching u32/i32, got '{sty}' and '{ety}'"),
            ));
        }
        let new_step = if let Some(se) = step {
            let (ns, stepty) = self.check_and_inline_expr(se, Some(sty))?;
            if stepty != sty {
                return Err(LangError::new(
                    se.span.line,
                    se.span.col,
                    format!("`for` step must match loop variable type '{sty}', got '{stepty}'"),
                ));
            }
            Some(ns)
        } else {
            None
        };
        self.drain_pre(pre_out);

        let const_bounds = self
            .eval_const_int(&new_start)
            .ok()
            .zip(self.eval_const_int(&new_end).ok())
            .zip(match new_step.as_ref() {
                Some(se) => self.eval_const_int(se).ok(),
                None => Some(1),
            });

        let (do_full_unroll, resolved_factor) = match unroll {
            UnrollHint::None => {
                // Auto-collapse constant `for` loops that execute 0 or 1 times (e.g. `for c in 0..32 step W`
                // on Wave32/Wave64): strictly smaller code, zero loop branch/induction overhead.
                let collapse_trivial = matches!(
                    const_bounds,
                    Some(((s, e), st)) if st > 0 && (e <= s || (e - s + st - 1) / st <= 1)
                );
                (collapse_trivial, 1u32)
            }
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
                    format!(
                        "`@unroll` trip count {trips} exceeds maximum of 64 (use `@unroll(N)` for partial unrolling)"
                    ),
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
                start: new_start,
                end: new_end,
                step: new_step,
                unroll: UnrollHint::Resolved(resolved_factor),
                body: checked_body,
            },
            span: sp,
        }])
    }

    pub fn check_and_inline_expr(
        &mut self,
        e: &Expr,
        hint: Option<Type>,
    ) -> Result<(Expr, Type), LangError> {
        let sp = e.span;
        match &e.kind {
            ExprKind::IntLit(_) => {
                let ty = match hint {
                    Some(Type::Scalar(s)) if s.is_int() => Type::Scalar(s),
                    _ => Type::Scalar(ScalarType::U32),
                };
                Ok((e.clone(), ty))
            }
            ExprKind::FloatLit(_) => Ok((e.clone(), Type::Scalar(ScalarType::F32))),
            ExprKind::BoolLit(_) => Ok((e.clone(), Type::Scalar(ScalarType::Bool))),
            ExprKind::StrLit(_) => Err(LangError::new(
                sp.line,
                sp.col,
                "string literals can only be used in `const` declarations and `if const` conditions",
            )),
            ExprKind::Ident(name) => {
                if let Some((ty, _)) = self.lookup_var(name) {
                    return Ok((e.clone(), ty));
                }
                if let Some((cty, _)) = self.consts.get(name) {
                    return match cty {
                        ConstType::Scalar(s) => Ok((e.clone(), Type::Scalar(*s))),
                        ConstType::Str => Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("`str` constant '{name}' can only be used in `if const` conditions"),
                        )),
                    };
                }
                Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("undeclared identifier '{name}'"),
                ))
            }
            ExprKind::Field { base, field } => {
                let ty = match (base.as_str(), field.as_str()) {
                    ("gid", "x") => Type::Scalar(ScalarType::U32),
                    ("gid", "y") => {
                        self.wg_dims = self.wg_dims.max(2);
                        Type::Scalar(ScalarType::U32)
                    }
                    ("gid", "z") => {
                        self.wg_dims = self.wg_dims.max(3);
                        Type::Scalar(ScalarType::U32)
                    }
                    ("gdim", "x" | "y") => Type::Scalar(ScalarType::U32),
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unknown builtin field '{base}.{field}'"),
                        ))
                    }
                };
                Ok((e.clone(), ty))
            }
            ExprKind::Unary { op, expr } => {
                let (ne, t) = self.check_and_inline_expr(expr, hint)?;
                let out_ty = match op {
                    UnOp::Neg => match t {
                        Type::Scalar(ScalarType::F32 | ScalarType::I32 | ScalarType::I64)
                        | Type::Vec(ScalarType::F32 | ScalarType::I32) => t,
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("cannot negate type '{t}'"),
                            ))
                        }
                    },
                    UnOp::Not => match t {
                        Type::Scalar(ScalarType::Bool) | Type::Mask => t,
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!("cannot apply `!` to type '{t}'"),
                            ))
                        }
                    },
                };
                Ok((
                    Expr {
                        kind: ExprKind::Unary {
                            op: *op,
                            expr: Box::new(ne),
                        },
                        span: sp,
                    },
                    out_ty,
                ))
            }
            ExprKind::Cast { expr, ty } => {
                let (ne, src) = self.check_and_inline_expr(expr, None)?;
                let out_ty = match (src, *ty) {
                    (Type::Scalar(_), Type::Scalar(dst)) if !dst.is_half() => Type::Scalar(dst),
                    (Type::Vec(_), Type::Scalar(dst)) if !dst.is_half() => Type::Vec(dst),
                    (Type::Vec(_), Type::Vec(dst)) if !dst.is_half() => Type::Vec(dst),
                    (Type::Ptr(_), Type::Ptr(dst)) => Type::Ptr(dst),
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("cannot cast '{src}' to '{ty}'"),
                        ))
                    }
                };
                Ok((
                    Expr {
                        kind: ExprKind::Cast {
                            expr: Box::new(ne),
                            ty: *ty,
                        },
                        span: sp,
                    },
                    out_ty,
                ))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let (nlhs, lt) = self.check_and_inline_expr(lhs, None)?;
                // Pointer + integer element offset
                if let (BinOp::Add, Type::Ptr(elem)) = (op, lt) {
                    let (nrhs, rt) =
                        self.check_and_inline_expr(rhs, Some(Type::Scalar(ScalarType::U32)))?;
                    if matches!(rt, Type::Scalar(s) if s.is_int()) {
                        return Ok((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: *op,
                                    lhs: Box::new(nlhs),
                                    rhs: Box::new(nrhs),
                                },
                                span: sp,
                            },
                            Type::Ptr(elem),
                        ));
                    }
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("pointer addition requires integer index, got '{rt}'"),
                    ));
                }
                let (nrhs, rt) = self.check_and_inline_expr(rhs, Some(lt))?;
                let out_ty = match op {
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr => {
                        if lt == rt {
                            lt
                        } else if matches!((lt, rt), (Type::Scalar(s), Type::Vec(vs)) if s == vs && s.is_int())
                        {
                            rt
                        } else if matches!((lt, rt), (Type::Vec(vs), Type::Scalar(s)) if s == vs && s.is_int())
                        {
                            lt
                        } else {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!(
                                    "binary op `{op:?}` type mismatch: '{lt}' vs '{rt}' (use `splat(...)` to broadcast scalar floats)"
                                ),
                            ));
                        }
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        match (lt, rt) {
                            (Type::Scalar(a), Type::Scalar(b)) if a == b => {
                                Type::Scalar(ScalarType::Bool)
                            }
                            (Type::Vec(a), Type::Vec(b)) if a == b => Type::Mask,
                            (Type::Vec(a), Type::Scalar(b)) | (Type::Scalar(b), Type::Vec(a))
                                if a == b =>
                            {
                                Type::Mask
                            }
                            _ => {
                                return Err(LangError::new(
                                    sp.line,
                                    sp.col,
                                    format!("comparison type mismatch: '{lt}' vs '{rt}'"),
                                ))
                            }
                        }
                    }
                    BinOp::LogAnd | BinOp::LogOr => match (lt, rt) {
                        (Type::Scalar(ScalarType::Bool), Type::Scalar(ScalarType::Bool)) => {
                            Type::Scalar(ScalarType::Bool)
                        }
                        (Type::Mask, Type::Mask) => Type::Mask,
                        _ => {
                            return Err(LangError::new(
                                sp.line,
                                sp.col,
                                format!(
                                    "logical op requires matching `bool` or `mask`, got '{lt}' and '{rt}'"
                                ),
                            ))
                        }
                    },
                };
                Ok((
                    Expr {
                        kind: ExprKind::Binary {
                            op: *op,
                            lhs: Box::new(nlhs),
                            rhs: Box::new(nrhs),
                        },
                        span: sp,
                    },
                    out_ty,
                ))
            }
            ExprKind::Call { name, args } => self.check_call(name, args, sp),
        }
    }

    fn check_call(
        &mut self,
        name: &str,
        args: &[Expr],
        sp: Span,
    ) -> Result<(Expr, Type), LangError> {
        // User-defined inline function?
        if let Some(&fdecl) = self.fns.get(name) {
            return self.inline_value_fn_call(fdecl, args, sp);
        }

        let expect_n = |n: usize| {
            if args.len() != n {
                Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!(
                        "builtin `{name}` expects {n} argument(s), got {}",
                        args.len()
                    ),
                ))
            } else {
                Ok(())
            }
        };
        let make_call = |new_args: Vec<Expr>| Expr {
            kind: ExprKind::Call {
                name: name.to_owned(),
                args: new_args,
            },
            span: sp,
        };
        match name {
            "lane_id" => {
                expect_n(0)?;
                Ok((make_call(Vec::new()), Type::Vec(ScalarType::U32)))
            }
            "wave_id" => {
                expect_n(0)?;
                Ok((make_call(Vec::new()), Type::Scalar(ScalarType::U32)))
            }
            "barrier" => {
                expect_n(0)?;
                Ok((make_call(Vec::new()), Type::Scalar(ScalarType::U32)))
            }
            "sload" => {
                expect_n(2)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`sload` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`sload` index must be u32/i32, got '{idx_ty}'"),
                    ));
                }
                Ok((make_call(vec![args[0].clone(), idx_e]), Type::Scalar(elem)))
            }
            "sstore" => {
                expect_n(3)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`sstore` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`sstore` index must be u32/i32, got '{idx_ty}'"),
                    ));
                }
                let (val_e, val_ty) =
                    self.check_and_inline_expr(&args[2], Some(Type::Scalar(elem)))?;
                if val_ty != Type::Scalar(elem) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`sstore` value mismatch: expected '{elem}', got '{val_ty}'"),
                    ));
                }
                Ok((
                    make_call(vec![args[0].clone(), idx_e, val_e]),
                    Type::Scalar(ScalarType::U32),
                ))
            }
            "svstore4_at" => {
                expect_n(6)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`svstore4_at` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                if !matches!(elem, ScalarType::F32 | ScalarType::U32 | ScalarType::I32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svstore4_at` expects shared<f32/u32/i32>, got 'shared<{elem}>'"),
                    ));
                }
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Vec(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svstore4_at` index must be vec<u32>/vec<i32>, got '{idx_ty}'"),
                    ));
                }
                let mut out_args = vec![args[0].clone(), idx_e];
                for i in 2..6 {
                    let (ve, vt) =
                        self.check_and_inline_expr(&args[i], Some(Type::Vec(elem)))?;
                    if vt != Type::Vec(elem) {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!(
                                "`svstore4_at` value arg {} mismatch: expected 'vec<{elem}>', got '{vt}'",
                                i - 1
                            ),
                        ));
                    }
                    out_args.push(ve);
                }
                Ok((make_call(out_args), Type::Scalar(ScalarType::U32)))
            }
            "svload" => {
                expect_n(2)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`svload` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svload` index must be u32/i32, got '{idx_ty}'"),
                    ));
                }
                Ok((make_call(vec![args[0].clone(), idx_e]), Type::Vec(elem)))
            }
            "svstore" => {
                expect_n(3)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`svstore` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Scalar(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svstore` index must be u32/i32, got '{idx_ty}'"),
                    ));
                }
                let (val_e, val_ty) =
                    self.check_and_inline_expr(&args[2], Some(Type::Vec(elem)))?;
                if val_ty != Type::Vec(elem) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svstore` value mismatch: expected 'vec<{elem}>', got '{val_ty}'"),
                    ));
                }
                Ok((
                    make_call(vec![args[0].clone(), idx_e, val_e]),
                    Type::Scalar(ScalarType::U32),
                ))
            }
            "svload_at" => {
                expect_n(2)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`svload_at` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Vec(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svload_at` index must be vec<u32>/vec<i32>, got '{idx_ty}'"),
                    ));
                }
                Ok((make_call(vec![args[0].clone(), idx_e]), Type::Vec(elem)))
            }
            "svstore_at" => {
                expect_n(3)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`svstore_at` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Vec(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svstore_at` index must be vec<u32>/vec<i32>, got '{idx_ty}'"),
                    ));
                }
                let (val_e, val_ty) =
                    self.check_and_inline_expr(&args[2], Some(Type::Vec(elem)))?;
                if val_ty != Type::Vec(elem) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`svstore_at` value mismatch: expected 'vec<{elem}>', got '{val_ty}'"
                        ),
                    ));
                }
                Ok((
                    make_call(vec![args[0].clone(), idx_e, val_e]),
                    Type::Scalar(ScalarType::U32),
                ))
            }
            "svatomic_add" => {
                expect_n(4)?;
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`svatomic_add` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                if !matches!(elem, ScalarType::U32 | ScalarType::I32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svatomic_add` requires shared<u32>/shared<i32>, got 'shared<{elem}>'"),
                    ));
                }
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Vec(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svatomic_add` index must be vec<u32>/vec<i32>, got '{idx_ty}'"),
                    ));
                }
                let (val_e, val_ty) =
                    self.check_and_inline_expr(&args[2], Some(Type::Vec(elem)))?;
                if val_ty != Type::Vec(elem) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svatomic_add` value mismatch: expected 'vec<{elem}>', got '{val_ty}'"),
                    ));
                }
                let (m_e, m_ty) = self.check_and_inline_expr(&args[3], Some(Type::Mask))?;
                if m_ty != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svatomic_add` 4th argument must be `mask`, got '{m_ty}'"),
                    ));
                }
                Ok((
                    make_call(vec![args[0].clone(), idx_e, val_e, m_e]),
                    Type::Vec(elem),
                ))
            }
            "mask_any" => {
                expect_n(1)?;
                let (a0, m) = self.check_and_inline_expr(&args[0], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`mask_any` expects `mask`, got '{m}'"),
                    ));
                }
                Ok((make_call(vec![a0]), Type::Scalar(ScalarType::Bool)))
            }
            "mask_count" => {
                expect_n(1)?;
                let (a0, m) = self.check_and_inline_expr(&args[0], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`mask_count` expects `mask`, got '{m}'"),
                    ));
                }
                Ok((make_call(vec![a0]), Type::Scalar(ScalarType::U32)))
            }
            "mask_prefix_count" => {
                expect_n(1)?;
                let (a0, m) = self.check_and_inline_expr(&args[0], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`mask_prefix_count` expects `mask`, got '{m}'"),
                    ));
                }
                Ok((make_call(vec![a0]), Type::Vec(ScalarType::U32)))
            }
            "wave_shuffle_xor" => {
                expect_n(2)?;
                let (a0, vty) = self.check_and_inline_expr(&args[0], None)?;
                if !matches!(
                    vty,
                    Type::Vec(ScalarType::F32 | ScalarType::U32 | ScalarType::I32)
                ) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`wave_shuffle_xor` expects vec<f32>/vec<u32>/vec<i32>, got '{vty}'"
                        ),
                    ));
                }
                let mask_val = self.eval_const_int(&args[1])?;
                let max_mask = (self.target.lane_width.max(32)) as i64;
                if !(0..max_mask).contains(&mask_val) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`wave_shuffle_xor` mask must be in 0..{}, got {mask_val}",
                            max_mask - 1
                        ),
                    ));
                }
                let mask_lit = Expr {
                    kind: ExprKind::IntLit(mask_val),
                    span: args[1].span,
                };
                Ok((make_call(vec![a0, mask_lit]), vty))
            }
            "splat" => {
                expect_n(1)?;
                let (a0, t) = self.check_and_inline_expr(&args[0], None)?;
                match t {
                    Type::Scalar(s) => Ok((make_call(vec![a0]), Type::Vec(s))),
                    _ => Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`splat` expects a scalar, got '{t}'"),
                    )),
                }
            }
            "mul_wide" => {
                expect_n(2)?;
                let (a0, a) =
                    self.check_and_inline_expr(&args[0], Some(Type::Scalar(ScalarType::U32)))?;
                let (a1, b) =
                    self.check_and_inline_expr(&args[1], Some(Type::Scalar(ScalarType::U32)))?;
                if a != Type::Scalar(ScalarType::U32) || b != Type::Scalar(ScalarType::U32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`mul_wide` expects (u32, u32), got ({a}, {b})"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), Type::Scalar(ScalarType::U64)))
            }
            "dot4_u8_i8" | "dot4_i8_i8" => {
                expect_n(3)?;
                let (a0, t0) = self.check_and_inline_expr(&args[0], Some(Type::Vec(ScalarType::U32)))?;
                let (a1, t1) = self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (a2, t2) = self.check_and_inline_expr(&args[2], Some(Type::Vec(ScalarType::I32)))?;
                let ok_pack = |t: Type| matches!(t, Type::Vec(ScalarType::U32 | ScalarType::I32));
                if !ok_pack(t0) || !ok_pack(t1) || t2 != Type::Vec(ScalarType::I32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`{name}` expects (vec<u32|i32>, vec<u32|i32>, vec<i32>), got ({t0}, {t1}, {t2})"),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2]), Type::Vec(ScalarType::I32)))
            }
            "pack_f16x2" => {
                expect_n(2)?;
                let (a0, t0) = self.check_and_inline_expr(&args[0], Some(Type::Vec(ScalarType::F32)))?;
                let (a1, t1) = self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::F32)))?;
                if t0 != Type::Vec(ScalarType::F32) || t1 != Type::Vec(ScalarType::F32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`pack_f16x2` expects (vec<f32>, vec<f32>), got ({t0}, {t1})"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), Type::Vec(ScalarType::U32)))
            }
            "splat_f16x2" => {
                expect_n(1)?;
                let (a0, t0) = self.check_and_inline_expr(&args[0], Some(Type::Vec(ScalarType::F32)))?;
                if t0 != Type::Vec(ScalarType::F32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`splat_f16x2` expects vec<f32>, got '{t0}'"),
                    ));
                }
                Ok((make_call(vec![a0]), Type::Vec(ScalarType::U32)))
            }
            "unpack_f16x2_lo" | "unpack_f16x2_hi" => {
                expect_n(1)?;
                let (a0, t0) = self.check_and_inline_expr(&args[0], Some(Type::Vec(ScalarType::U32)))?;
                if !matches!(t0, Type::Vec(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`{name}` expects vec<u32|i32>, got '{t0}'"),
                    ));
                }
                Ok((make_call(vec![a0]), Type::Vec(ScalarType::F32)))
            }
            "hfma2" | "hfma2_lo" | "hfma2_hi" => {
                expect_n(3)?;
                let (a0, t0) = self.check_and_inline_expr(&args[0], Some(Type::Vec(ScalarType::U32)))?;
                let (a1, t1) = self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (a2, t2) = self.check_and_inline_expr(&args[2], Some(Type::Vec(ScalarType::U32)))?;
                let ok_p = |t: Type| matches!(t, Type::Vec(ScalarType::U32 | ScalarType::I32));
                if !ok_p(t0) || !ok_p(t1) || !ok_p(t2) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`{name}` expects (vec<u32|i32>, vec<u32|i32>, vec<u32|i32>), got ({t0}, {t1}, {t2})"),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2]), Type::Vec(ScalarType::U32)))
            }
            "hmul2" | "hadd2" => {
                expect_n(2)?;
                let (a0, t0) = self.check_and_inline_expr(&args[0], Some(Type::Vec(ScalarType::U32)))?;
                let (a1, t1) = self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let ok_p = |t: Type| matches!(t, Type::Vec(ScalarType::U32 | ScalarType::I32));
                if !ok_p(t0) || !ok_p(t1) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`{name}` expects (vec<u32|i32>, vec<u32|i32>), got ({t0}, {t1})"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), Type::Vec(ScalarType::U32)))
            }
            "lut16_b8" => {
                expect_n(2)?;
                let (a0, t0) = self.check_and_inline_expr(&args[0], Some(Type::Vec(ScalarType::U32)))?;
                let (a1, t1) = self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let ok_pack = |t: Type| matches!(t, Type::Vec(ScalarType::U32 | ScalarType::I32));
                if !ok_pack(t0) || !ok_pack(t1) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`lut16_b8` expects (vec<u32|i32>, vec<u32|i32>), got ({t0}, {t1})"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), Type::Vec(ScalarType::U32)))
            }
            "vperm" => {
                expect_n(2)?;
                let (a0, t0) = self.check_and_inline_expr(&args[0], None)?;
                let (a1, t1) = self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let ok_src = matches!(t0, Type::Vec(ScalarType::U32 | ScalarType::I32 | ScalarType::F32));
                let ok_idx = matches!(t1, Type::Vec(ScalarType::U32 | ScalarType::I32));
                if !ok_src || !ok_idx {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vperm` expects (vec<u32|i32|f32>, vec<u32|i32>), got ({t0}, {t1})"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), t0))
            }
            "mul_hi" => {
                expect_n(2)?;
                let (a0, a) = self.check_and_inline_expr(&args[0], None)?;
                let (a1, b) = self.check_and_inline_expr(&args[1], Some(a))?;
                match (a, b) {
                    (Type::Scalar(ScalarType::U32), Type::Scalar(ScalarType::U32))
                    | (Type::Vec(ScalarType::U32), Type::Vec(ScalarType::U32)) => {
                        Ok((make_call(vec![a0, a1]), a))
                    }
                    _ => Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`mul_hi` expects (u32, u32) or (vec<u32>, vec<u32>), got ({a}, {b})"),
                    )),
                }
            }
            "byte_offset" => {
                expect_n(2)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`byte_offset` 1st argument must be `ptr<T>`, got '{p}'"),
                    ));
                };
                let (a1, off) =
                    self.check_and_inline_expr(&args[1], Some(Type::Scalar(ScalarType::U64)))?;
                if !matches!(off, Type::Scalar(s) if s.is_int()) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`byte_offset` 2nd argument must be integer, got '{off}'"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), Type::Ptr(elem)))
            }
            "is_null" => {
                expect_n(1)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                if !p.is_ptr() {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`is_null` expects `ptr<T>`, got '{p}'"),
                    ));
                }
                Ok((make_call(vec![a0]), Type::Scalar(ScalarType::Bool)))
            }
            "load" => {
                expect_n(1)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`load` expects `ptr<T>`, got '{p}'"),
                    ));
                };
                Ok((make_call(vec![a0]), Type::Scalar(elem.value_type())))
            }
            "store" => {
                expect_n(2)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`store` 1st argument must be `ptr<T>`, got '{p}'"),
                    ));
                };
                let val_ty = elem.value_type();
                let (a1, v) =
                    self.check_and_inline_expr(&args[1], Some(Type::Scalar(val_ty)))?;
                if v != Type::Scalar(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`store` value type mismatch: expected '{val_ty}', got '{v}'"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), Type::Scalar(ScalarType::U32)))
            }
            "vload" => {
                expect_n(1)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload` expects `ptr<T>`, got '{p}'"),
                    ));
                };
                Ok((make_call(vec![a0]), Type::Vec(elem.value_type())))
            }
            "vload_masked" => {
                expect_n(3)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload_masked` 1st arg must be `ptr<T>`, got '{p}'"),
                    ));
                };
                let val_ty = elem.value_type();
                let (a1, m) = self.check_and_inline_expr(&args[1], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload_masked` 2nd arg must be `mask`, got '{m}'"),
                    ));
                }
                let (a2, fb) =
                    self.check_and_inline_expr(&args[2], Some(Type::Scalar(val_ty)))?;
                if fb != Type::Scalar(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload_masked` fallback must be '{val_ty}', got '{fb}'"),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2]), Type::Vec(val_ty)))
            }
            "vstore" => {
                expect_n(2)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vstore` 1st arg must be `ptr<T>`, got '{p}'"),
                    ));
                };
                let val_ty = elem.value_type();
                let (a1, v) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(val_ty)))?;
                if v != Type::Vec(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vstore` value must be `vec<{val_ty}>`, got '{v}'"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), Type::Scalar(ScalarType::U32)))
            }
            "vstore_masked" => {
                expect_n(3)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vstore_masked` 1st arg must be `ptr<T>`, got '{p}'"),
                    ));
                };
                let val_ty = elem.value_type();
                let (a1, v) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(val_ty)))?;
                if v != Type::Vec(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vstore_masked` value must be `vec<{val_ty}>`, got '{v}'"),
                    ));
                }
                let (a2, m) = self.check_and_inline_expr(&args[2], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vstore_masked` 3rd arg must be `mask`, got '{m}'"),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2]), Type::Scalar(ScalarType::U32)))
            }
            "vgather_masked" => {
                expect_n(4)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather_masked` 1st arg must be `ptr<T>`, got '{p}'"),
                    ));
                };
                let val_ty = elem.value_type();
                let (a1, off) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if off != Type::Vec(ScalarType::U32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`vgather_masked` 2nd arg (byte offsets) must be `vec<u32>`, got '{off}'"
                        ),
                    ));
                }
                let (a2, m) = self.check_and_inline_expr(&args[2], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather_masked` 3rd arg must be `mask`, got '{m}'"),
                    ));
                }
                let (a3, fb) =
                    self.check_and_inline_expr(&args[3], Some(Type::Scalar(val_ty)))?;
                if fb != Type::Scalar(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather_masked` fallback must be '{val_ty}', got '{fb}'"),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2, a3]), Type::Vec(val_ty)))
            }
            "vscatter_masked" => {
                expect_n(4)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter_masked` 1st arg must be `ptr<T>`, got '{p}'"),
                    ));
                };
                let val_ty = elem.value_type();
                let (a1, off) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if off != Type::Vec(ScalarType::U32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`vscatter_masked` 2nd arg (byte offsets) must be `vec<u32>`, got '{off}'"
                        ),
                    ));
                }
                let (a2, v) =
                    self.check_and_inline_expr(&args[2], Some(Type::Vec(val_ty)))?;
                if v != Type::Vec(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter_masked` value must be `vec<{val_ty}>`, got '{v}'"),
                    ));
                }
                let (a3, m) = self.check_and_inline_expr(&args[3], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter_masked` 4th arg must be `mask`, got '{m}'"),
                    ));
                }
                Ok((
                    make_call(vec![a0, a1, a2, a3]),
                    Type::Scalar(ScalarType::U32),
                ))
            }
            "vgather_masked_wide" => {
                expect_n(5)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather_masked_wide` expects `ptr<T>`, got '{p}'"),
                    ));
                };
                let val_ty = elem.value_type();
                let (a1, lo_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (a2, hi_ty) =
                    self.check_and_inline_expr(&args[2], Some(Type::Vec(ScalarType::U32)))?;
                if lo_ty != Type::Vec(ScalarType::U32) || hi_ty != Type::Vec(ScalarType::U32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`vgather_masked_wide` offsets must be (vec<u32>, vec<u32>), got ({lo_ty}, {hi_ty})"
                        ),
                    ));
                }
                let (a3, m) = self.check_and_inline_expr(&args[3], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather_masked_wide` 4th arg must be `mask`, got '{m}'"),
                    ));
                }
                let (a4, f) = self.check_and_inline_expr(&args[4], Some(Type::Scalar(val_ty)))?;
                if f != Type::Scalar(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`vgather_masked_wide` fallback must match '{val_ty}', got '{f}'"
                        ),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2, a3, a4]), Type::Vec(val_ty)))
            }
            "vscatter_masked_wide" => {
                expect_n(5)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem) = p else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter_masked_wide` expects `ptr<T>`, got '{p}'"),
                    ));
                };
                let val_ty = elem.value_type();
                let (a1, lo_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                let (a2, hi_ty) =
                    self.check_and_inline_expr(&args[2], Some(Type::Vec(ScalarType::U32)))?;
                if lo_ty != Type::Vec(ScalarType::U32) || hi_ty != Type::Vec(ScalarType::U32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`vscatter_masked_wide` offsets must be (vec<u32>, vec<u32>), got ({lo_ty}, {hi_ty})"
                        ),
                    ));
                }
                let (a3, v) =
                    self.check_and_inline_expr(&args[3], Some(Type::Vec(val_ty)))?;
                if v != Type::Vec(val_ty) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter_masked_wide` value must be `vec<{val_ty}>`, got '{v}'"),
                    ));
                }
                let (a4, m) = self.check_and_inline_expr(&args[4], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter_masked_wide` 5th arg must be `mask`, got '{m}'"),
                    ));
                }
                Ok((
                    make_call(vec![a0, a1, a2, a3, a4]),
                    Type::Scalar(ScalarType::U32),
                ))
            }
            "vstore4" => {
                expect_n(5)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem @ (ScalarType::F32 | ScalarType::U32 | ScalarType::I32)) = p
                else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vstore4` expects ptr<f32/u32/i32>, got '{p}'"),
                    ));
                };
                let mut checked = vec![a0];
                for arg in &args[1..5] {
                    let (ae, aty) = self.check_and_inline_expr(arg, Some(Type::Vec(elem)))?;
                    if aty != Type::Vec(elem) {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("`vstore4` value must be `vec<{elem}>`, got '{aty}'"),
                        ));
                    }
                    checked.push(ae);
                }
                Ok((make_call(checked), Type::Scalar(ScalarType::U32)))
            }
            "vstore4_masked" => {
                expect_n(6)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem @ (ScalarType::F32 | ScalarType::U32 | ScalarType::I32)) = p
                else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vstore4_masked` expects ptr<f32/u32/i32>, got '{p}'"),
                    ));
                };
                let mut checked = vec![a0];
                for arg in &args[1..5] {
                    let (ae, aty) = self.check_and_inline_expr(arg, Some(Type::Vec(elem)))?;
                    if aty != Type::Vec(elem) {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("`vstore4_masked` value must be `vec<{elem}>`, got '{aty}'"),
                        ));
                    }
                    checked.push(ae);
                }
                let (am, mty) = self.check_and_inline_expr(&args[5], Some(Type::Mask))?;
                if mty != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vstore4_masked` 6th arg must be `mask`, got '{mty}'"),
                    ));
                }
                checked.push(am);
                Ok((make_call(checked), Type::Scalar(ScalarType::U32)))
            }
            "vscatter4_masked" => {
                expect_n(7)?;
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem @ (ScalarType::F32 | ScalarType::U32 | ScalarType::I32)) = p
                else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter4_masked` expects ptr<f32/u32/i32>, got '{p}'"),
                    ));
                };
                let (a1, oty) = self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if oty != Type::Vec(ScalarType::U32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter4_masked` 2nd arg (byte_off) must be `vec<u32>`, got '{oty}'"),
                    ));
                }
                let mut checked = vec![a0, a1];
                for arg in &args[2..6] {
                    let (ae, aty) = self.check_and_inline_expr(arg, Some(Type::Vec(elem)))?;
                    if aty != Type::Vec(elem) {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("`vscatter4_masked` value must be `vec<{elem}>`, got '{aty}'"),
                        ));
                    }
                    checked.push(ae);
                }
                let (am, mty) = self.check_and_inline_expr(&args[6], Some(Type::Mask))?;
                if mty != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vscatter4_masked` 7th arg must be `mask`, got '{mty}'"),
                    ));
                }
                checked.push(am);
                Ok((make_call(checked), Type::Scalar(ScalarType::U32)))
            }
            "fma" => {
                expect_n(3)?;
                let (a0, a) = self.check_and_inline_expr(&args[0], None)?;
                let (a1, b) = self.check_and_inline_expr(&args[1], Some(a))?;
                let (a2, c) = self.check_and_inline_expr(&args[2], Some(a))?;
                if a != b
                    || a != c
                    || !matches!(a, Type::Scalar(ScalarType::F32) | Type::Vec(ScalarType::F32))
                {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!(
                            "`fma` expects 3 matching f32 or vec<f32>, got ({a}, {b}, {c})"
                        ),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2]), a))
            }
            "min" | "max" => {
                expect_n(2)?;
                let (a0, a) = self.check_and_inline_expr(&args[0], None)?;
                let (a1, b) = self.check_and_inline_expr(&args[1], Some(a))?;
                if a != b {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`{name}` arguments must match, got ({a}, {b})"),
                    ));
                }
                Ok((make_call(vec![a0, a1]), a))
            }
            "sqrt" | "rsqrt" | "rcp" | "abs" | "exp2" | "exp" | "log2" | "tanh" | "sin" | "cos"
            | "floor" | "ceil" | "trunc" => {
                expect_n(1)?;
                let (a0, a) = self.check_and_inline_expr(&args[0], None)?;
                if !matches!(a, Type::Scalar(ScalarType::F32) | Type::Vec(ScalarType::F32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`{name}` expects f32 or vec<f32>, got '{a}'"),
                    ));
                }
                Ok((make_call(vec![a0]), a))
            }
            "bitcast_u32" => {
                expect_n(1)?;
                let (a0, a) = self.check_and_inline_expr(&args[0], None)?;
                let out_ty = match a {
                    Type::Scalar(ScalarType::F32) => Type::Scalar(ScalarType::U32),
                    Type::Vec(ScalarType::F32) => Type::Vec(ScalarType::U32),
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("`bitcast_u32` expects f32 or vec<f32>, got '{a}'"),
                        ));
                    }
                };
                Ok((make_call(vec![a0]), out_ty))
            }
            "bitcast_f32" => {
                expect_n(1)?;
                let (a0, a) = self.check_and_inline_expr(&args[0], None)?;
                let out_ty = match a {
                    Type::Scalar(ScalarType::U32) => Type::Scalar(ScalarType::F32),
                    Type::Vec(ScalarType::U32) => Type::Vec(ScalarType::F32),
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("`bitcast_f32` expects u32 or vec<u32>, got '{a}'"),
                        ));
                    }
                };
                Ok((make_call(vec![a0]), out_ty))
            }
            "select" => {
                expect_n(3)?;
                let (a0, m) = self.check_and_inline_expr(&args[0], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`select` 1st arg must be `mask`, got '{m}'"),
                    ));
                }
                let (a1, a) = self.check_and_inline_expr(&args[1], None)?;
                let (a2, b) = self.check_and_inline_expr(&args[2], Some(a))?;
                if a != b || !a.is_vec() {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`select` expects matching vec<T> arms, got ({a}, {b})"),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2]), a))
            }
            "reduce_sum" | "reduce_max" | "reduce_min" => {
                expect_n(1)?;
                let (a0, v) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Vec(elem @ (ScalarType::F32 | ScalarType::U32 | ScalarType::I32)) = v
                else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`{name}` expects `vec<f32>`, `vec<u32>`, or `vec<i32>`, got '{v}'"),
                    ));
                };
                Ok((make_call(vec![a0]), Type::Scalar(elem)))
            }
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("unknown function '{name}'"),
            )),
        }
    }

    /// Type-check a `vload4` / `vload4_masked` / `vgather4_masked` call in `let (a,b,c,d) = ...`.
    fn check_vload4_call(&mut self, expr: &Expr) -> Result<(Expr, ScalarType), LangError> {
        let sp = expr.span;
        let ExprKind::Call { name, args } = &expr.kind else {
            return Err(LangError::new(
                sp.line,
                sp.col,
                "4-tuple `let (a, b, c, d)` initializer must be `vload4`, `vload4_masked`, or `vgather4_masked`",
            ));
        };
        let make_call = |a: Vec<Expr>| Expr {
            kind: ExprKind::Call {
                name: name.clone(),
                args: a,
            },
            span: sp,
        };
        match name.as_str() {
            "vload4" => {
                if args.len() != 1 {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload4` expects 1 argument, got {}", args.len()),
                    ));
                }
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem @ (ScalarType::F32 | ScalarType::U32 | ScalarType::I32)) = p
                else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload4` expects ptr<f32/u32/i32>, got '{p}'"),
                    ));
                };
                Ok((make_call(vec![a0]), elem))
            }
            "vload4_masked" => {
                if args.len() != 3 {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload4_masked` expects 3 arguments, got {}", args.len()),
                    ));
                }
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem @ (ScalarType::F32 | ScalarType::U32 | ScalarType::I32)) = p
                else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload4_masked` expects ptr<f32/u32/i32>, got '{p}'"),
                    ));
                };
                let (a1, m) = self.check_and_inline_expr(&args[1], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload4_masked` 2nd arg must be `mask`, got '{m}'"),
                    ));
                }
                let (a2, fb) = self.check_and_inline_expr(&args[2], Some(Type::Scalar(elem)))?;
                if fb != Type::Scalar(elem) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vload4_masked` fallback must be '{elem}', got '{fb}'"),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2]), elem))
            }
            "vgather4_masked" => {
                if args.len() != 4 {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather4_masked` expects 4 arguments, got {}", args.len()),
                    ));
                }
                let (a0, p) = self.check_and_inline_expr(&args[0], None)?;
                let Type::Ptr(elem @ (ScalarType::F32 | ScalarType::U32 | ScalarType::I32)) = p
                else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather4_masked` expects ptr<f32/u32/i32>, got '{p}'"),
                    ));
                };
                let (a1, oty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if oty != Type::Vec(ScalarType::U32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather4_masked` 2nd arg must be `vec<u32>`, got '{oty}'"),
                    ));
                }
                let (a2, m) = self.check_and_inline_expr(&args[2], Some(Type::Mask))?;
                if m != Type::Mask {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather4_masked` 3rd arg must be `mask`, got '{m}'"),
                    ));
                }
                let (a3, fb) = self.check_and_inline_expr(&args[3], Some(Type::Scalar(elem)))?;
                if fb != Type::Scalar(elem) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`vgather4_masked` fallback must be '{elem}', got '{fb}'"),
                    ));
                }
                Ok((make_call(vec![a0, a1, a2, a3]), elem))
            }
            "svload4_at" => {
                if args.len() != 2 {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svload4_at` expects 2 arguments, got {}", args.len()),
                    ));
                }
                let ExprKind::Ident(ref bname) = args[0].kind else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        "`svload4_at` 1st argument must be a `shared` array name",
                    ));
                };
                let Some(&elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                if !matches!(elem, ScalarType::F32 | ScalarType::U32 | ScalarType::I32) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svload4_at` expects shared<f32/u32/i32>, got 'shared<{elem}>'"),
                    ));
                }
                let (idx_e, idx_ty) =
                    self.check_and_inline_expr(&args[1], Some(Type::Vec(ScalarType::U32)))?;
                if !matches!(idx_ty, Type::Vec(ScalarType::U32 | ScalarType::I32)) {
                    return Err(LangError::new(
                        sp.line,
                        sp.col,
                        format!("`svload4_at` index must be vec<u32>/vec<i32>, got '{idx_ty}'"),
                    ));
                }
                Ok((make_call(vec![args[0].clone(), idx_e]), elem))
            }
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("4-tuple `let` does not support `{name}` (use `vload4`, `vload4_masked`, `vgather4_masked`, or `svload4_at`)"),
            )),
        }
    }

    /// Expand a user-defined inline `fn` call, returning `(param_lets, checked_body, id)`.
    fn expand_fn_body(
        &mut self,
        fdecl: &FnDecl,
        args: &[Expr],
        sp: Span,
    ) -> Result<(Vec<Stmt>, Vec<Stmt>, u32), LangError> {
        if self.inline_stack.iter().any(|n| n == &fdecl.name) {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!(
                    "recursive inline function call to '{}' is not allowed",
                    fdecl.name
                ),
            ));
        }
        if self.inline_stack.len() >= 16 {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!(
                    "inline function call depth exceeded 16 while expanding '{}'",
                    fdecl.name
                ),
            ));
        }
        if args.len() != fdecl.params.len() {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!(
                    "function `{}` expects {} argument(s), got {}",
                    fdecl.name,
                    fdecl.params.len(),
                    args.len()
                ),
            ));
        }

        self.inline_counter += 1;
        let id = self.inline_counter;

        let mut init_rename: HashMap<String, String> = HashMap::new();
        let mut param_lets: Vec<Stmt> = Vec::new();
        let mut fn_scope: HashMap<String, (Type, bool)> = HashMap::new();
        let mut fn_shared_map: HashMap<String, ScalarType> = HashMap::new();

        // 1) Type-check caller arguments in the caller's scope (appending any nested pre-stmts in order).
        for (p, arg) in fdecl.params.iter().zip(args.iter()) {
            if let Type::Shared(req_elem) = p.ty {
                let ExprKind::Ident(ref bname) = arg.kind else {
                    return Err(LangError::new(
                        arg.span.line,
                        arg.span.col,
                        format!(
                            "parameter '{}' of `{}` expects a `shared<{req_elem}>` array name",
                            p.name, fdecl.name
                        ),
                    ));
                };
                let Some(&actual_elem) = self.shared_map.get(bname) else {
                    return Err(LangError::new(
                        arg.span.line,
                        arg.span.col,
                        format!("unknown `shared` array '{bname}'"),
                    ));
                };
                if actual_elem != req_elem {
                    return Err(LangError::new(
                        arg.span.line,
                        arg.span.col,
                        format!(
                            "argument '{}' to `{}` has type `shared<{actual_elem}>`, expected `shared<{req_elem}>`",
                            bname, fdecl.name
                        ),
                    ));
                }
                init_rename.insert(p.name.clone(), bname.clone());
                fn_shared_map.insert(bname.clone(), actual_elem);
            } else {
                let (checked_arg, aty) = self.check_and_inline_expr(arg, Some(p.ty))?;
                if aty != p.ty {
                    return Err(LangError::new(
                        arg.span.line,
                        arg.span.col,
                        format!(
                            "argument '{}' to `{}` type mismatch: expected '{}', got '{aty}'",
                            p.name, fdecl.name, p.ty
                        ),
                    ));
                }
                let mangled = format!("__fn{id}_{}", p.name);
                init_rename.insert(p.name.clone(), mangled.clone());
                fn_scope.insert(mangled.clone(), (p.ty, false));
                self.var_types.insert(mangled.clone(), p.ty);
                param_lets.push(Stmt {
                    kind: StmtKind::Let {
                        name: mangled,
                        mutable: false,
                        ty: Some(p.ty),
                        init: checked_arg,
                    },
                    span: arg.span,
                });
            }
        }

        // 2) Hygienically rename all params & locals in the fn body.
        let mut renamer = FnRenamer {
            id,
            seq: 0,
            scopes: vec![init_rename],
        };
        let renamed_body = renamer.rename_stmts(&fdecl.body);

        // 3) Check fn body in an isolated lexical scope with a fresh pending_pre_stmts queue.
        let saved_pre = std::mem::take(&mut self.pending_pre_stmts);
        let saved_scopes = std::mem::replace(&mut self.scopes, vec![fn_scope]);
        let saved_shared = std::mem::replace(&mut self.shared_map, fn_shared_map);
        let saved_ret = std::mem::replace(&mut self.in_fn_ret, Some(fdecl.ret_ty));
        self.inline_stack.push(fdecl.name.clone());

        let checked_res = self.check_block(&renamed_body);

        self.inline_stack.pop();
        self.in_fn_ret = saved_ret;
        self.shared_map = saved_shared;
        self.scopes = saved_scopes;
        self.pending_pre_stmts = saved_pre;

        let checked_body = checked_res?;
        Ok((param_lets, checked_body, id))
    }

    fn inline_void_fn_call(
        &mut self,
        fdecl: &FnDecl,
        args: &[Expr],
        sp: Span,
    ) -> Result<(), LangError> {
        let (param_lets, mut checked_body, _id) = self.expand_fn_body(fdecl, args, sp)?;
        // Truncate at first top-level `return;` (e.g. after `if const` early exit) and reject nested returns.
        if let Some(pos) = checked_body
            .iter()
            .position(|s| matches!(s.kind, StmtKind::Return(_)))
        {
            checked_body.truncate(pos);
        }
        if let Some(ret_sp) = stmts_contain_return(&checked_body) {
            return Err(LangError::new(
                ret_sp.line,
                ret_sp.col,
                "early `return` inside runtime control flow is not supported in inline `fn`",
            ));
        }
        let mut block_stmts = param_lets;
        block_stmts.extend(checked_body);
        self.pending_pre_stmts.push(Stmt {
            kind: StmtKind::Block(block_stmts),
            span: sp,
        });
        Ok(())
    }

    fn inline_value_fn_call(
        &mut self,
        fdecl: &FnDecl,
        args: &[Expr],
        sp: Span,
    ) -> Result<(Expr, Type), LangError> {
        let Some(ret_ty) = fdecl.ret_ty else {
            return Err(LangError::new(
                sp.line,
                sp.col,
                format!(
                    "function `{}` returns void and cannot be used as a value",
                    fdecl.name
                ),
            ));
        };
        let (param_lets, mut checked_body, id) = self.expand_fn_body(fdecl, args, sp)?;

        let Some(ret_pos) = checked_body
            .iter()
            .position(|s| matches!(s.kind, StmtKind::Return(_)))
        else {
            return Err(LangError::new(
                fdecl.span.line,
                fdecl.span.col,
                format!(
                    "function `{}` must end with a top-level `return <expr>;`",
                    fdecl.name
                ),
            ));
        };
        let ret_stmt = checked_body.remove(ret_pos);
        checked_body.truncate(ret_pos);

        if let Some(ret_sp) = stmts_contain_return(&checked_body) {
            return Err(LangError::new(
                ret_sp.line,
                ret_sp.col,
                "early `return` inside runtime control flow is not supported in inline `fn` (use `if const` or a `let mut` result variable)",
            ));
        }

        let StmtKind::Return(Some(ret_expr)) = ret_stmt.kind else {
            unreachable!();
        };

        // Allocate uninitialized result variable in caller scope and wrap fn body in
        // `StmtKind::Block` so all inner params/locals (including `ptr<T>` returns!) are
        // reclaimed immediately upon exit without any dead zero-init move.
        let res_name = format!("__fn_res_{id}");
        self.declare(&res_name, ret_ty, true);
        self.pending_pre_stmts.push(Stmt {
            kind: StmtKind::DeclUninit {
                name: res_name.clone(),
                ty: ret_ty,
            },
            span: sp,
        });
        let mut block_stmts = param_lets;
        block_stmts.extend(checked_body);
        block_stmts.push(Stmt {
            kind: StmtKind::Assign {
                name: res_name.clone(),
                value: ret_expr,
            },
            span: ret_stmt.span,
        });
        self.pending_pre_stmts.push(Stmt {
            kind: StmtKind::Block(block_stmts),
            span: sp,
        });
        Ok((
            Expr {
                kind: ExprKind::Ident(res_name),
                span: sp,
            },
            ret_ty,
        ))
    }
}

struct FnRenamer {
    id: u32,
    seq: u32,
    scopes: Vec<HashMap<String, String>>,
}

impl FnRenamer {
    fn lookup(&self, name: &str) -> Option<&str> {
        for sc in self.scopes.iter().rev() {
            if let Some(v) = sc.get(name) {
                return Some(v.as_str());
            }
        }
        None
    }

    fn bind_fresh(&mut self, name: &str) -> String {
        let s = self.seq;
        self.seq += 1;
        let mangled = format!("__fn{}_{name}_{s}", self.id);
        self.scopes
            .last_mut()
            .unwrap()
            .insert(name.to_owned(), mangled.clone());
        mangled
    }

    fn rename_block(&mut self, stmts: &[Stmt]) -> Vec<Stmt> {
        self.scopes.push(HashMap::new());
        let out = self.rename_stmts(stmts);
        self.scopes.pop();
        out
    }

    fn rename_stmts(&mut self, stmts: &[Stmt]) -> Vec<Stmt> {
        let mut out = Vec::with_capacity(stmts.len());
        for st in stmts {
            let kind = match &st.kind {
                StmtKind::Let {
                    name,
                    mutable,
                    ty,
                    init,
                } => {
                    let new_init = self.rename_expr(init);
                    let new_name = self.bind_fresh(name);
                    StmtKind::Let {
                        name: new_name,
                        mutable: *mutable,
                        ty: *ty,
                        init: new_init,
                    }
                }
                StmtKind::LetQuad {
                    names,
                    mutable,
                    elem_ty,
                    init,
                } => {
                    let new_init = self.rename_expr(init);
                    let new_names = [
                        self.bind_fresh(&names[0]),
                        self.bind_fresh(&names[1]),
                        self.bind_fresh(&names[2]),
                        self.bind_fresh(&names[3]),
                    ];
                    StmtKind::LetQuad {
                        names: new_names,
                        mutable: *mutable,
                        elem_ty: *elem_ty,
                        init: new_init,
                    }
                }
                StmtKind::Assign { name, value } => {
                    let new_name = self
                        .lookup(name)
                        .map(|s| s.to_owned())
                        .unwrap_or_else(|| name.clone());
                    let new_val = self.rename_expr(value);
                    StmtKind::Assign {
                        name: new_name,
                        value: new_val,
                    }
                }
                StmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => StmtKind::If {
                    cond: self.rename_expr(cond),
                    then_body: self.rename_block(then_body),
                    else_body: self.rename_block(else_body),
                },
                StmtKind::IfConst {
                    cond,
                    then_body,
                    else_body,
                } => StmtKind::IfConst {
                    cond: self.rename_expr(cond),
                    then_body: self.rename_block(then_body),
                    else_body: self.rename_block(else_body),
                },
                StmtKind::For {
                    var,
                    start,
                    end,
                    step,
                    unroll,
                    body,
                } => {
                    let nstart = self.rename_expr(start);
                    let nend = self.rename_expr(end);
                    let nstep = step.as_ref().map(|e| self.rename_expr(e));
                    let nunroll = match unroll {
                        UnrollHint::Factor(e) => UnrollHint::Factor(self.rename_expr(e)),
                        other => other.clone(),
                    };
                    self.scopes.push(HashMap::new());
                    let nvar = self.bind_fresh(var);
                    let nbody = self.rename_stmts(body);
                    self.scopes.pop();
                    StmtKind::For {
                        var: nvar,
                        start: nstart,
                        end: nend,
                        step: nstep,
                        unroll: nunroll,
                        body: nbody,
                    }
                }
                StmtKind::While { cond, body } => StmtKind::While {
                    cond: self.rename_expr(cond),
                    body: self.rename_block(body),
                },
                StmtKind::Expr(e) => StmtKind::Expr(self.rename_expr(e)),
                StmtKind::Asm(ab) => StmtKind::Asm(AsmBlock {
                    inputs: ab
                        .inputs
                        .iter()
                        .map(|n| {
                            self.lookup(n)
                                .map(|s| s.to_owned())
                                .unwrap_or_else(|| n.clone())
                        })
                        .collect(),
                    inouts: ab
                        .inouts
                        .iter()
                        .map(|n| {
                            self.lookup(n)
                                .map(|s| s.to_owned())
                                .unwrap_or_else(|| n.clone())
                        })
                        .collect(),
                    scratch_s: ab.scratch_s,
                    scratch_v: ab.scratch_v,
                    targets: ab
                        .targets
                        .iter()
                        .map(|(tag, body)| (tag.clone(), self.rename_asm_placeholders(body)))
                        .collect(),
                    fallback: ab.fallback.as_ref().map(|fb| self.rename_block(fb)),
                }),
                StmtKind::Shared(sd) => StmtKind::Shared(SharedDecl {
                    name: sd.name.clone(),
                    elem_ty: sd.elem_ty,
                    count_expr: self.rename_expr(&sd.count_expr),
                    span: sd.span,
                }),
                StmtKind::Block(inner) => StmtKind::Block(self.rename_block(inner)),
                StmtKind::DeclUninit { name, ty } => StmtKind::DeclUninit {
                    name: name.clone(),
                    ty: *ty,
                },
                StmtKind::Return(opt) => {
                    StmtKind::Return(opt.as_ref().map(|e| self.rename_expr(e)))
                }
            };
            out.push(Stmt {
                kind,
                span: st.span,
            });
        }
        out
    }

    fn rename_expr(&self, e: &Expr) -> Expr {
        let kind = match &e.kind {
            ExprKind::Ident(n) => {
                if let Some(m) = self.lookup(n) {
                    ExprKind::Ident(m.to_owned())
                } else {
                    ExprKind::Ident(n.clone())
                }
            }
            ExprKind::Unary { op, expr } => ExprKind::Unary {
                op: *op,
                expr: Box::new(self.rename_expr(expr)),
            },
            ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary {
                op: *op,
                lhs: Box::new(self.rename_expr(lhs)),
                rhs: Box::new(self.rename_expr(rhs)),
            },
            ExprKind::Cast { expr, ty } => ExprKind::Cast {
                expr: Box::new(self.rename_expr(expr)),
                ty: *ty,
            },
            ExprKind::Call { name, args } => ExprKind::Call {
                name: name.clone(),
                args: args.iter().map(|a| self.rename_expr(a)).collect(),
            },
            other => other.clone(),
        };
        Expr {
            kind,
            span: e.span,
        }
    }

    /// Replace `$(ident)` placeholders inside inline `@asm` bodies using current rename scopes.
    fn rename_asm_placeholders(&self, body: &str) -> String {
        let bytes = body.as_bytes();
        let mut out = String::with_capacity(body.len());
        let mut i = 0;
        while i < bytes.len() {
            if i + 2 < bytes.len() && bytes[i] == b'$' && bytes[i + 1] == b'(' {
                if let Some(close_rel) = body[i + 2..].find(')') {
                    let ident = &body[i + 2..i + 2 + close_rel];
                    out.push_str("$(");
                    if let Some(m) = self.lookup(ident) {
                        out.push_str(m);
                    } else {
                        out.push_str(ident);
                    }
                    out.push(')');
                    i += 2 + close_rel + 1;
                    continue;
                }
            }
            let ch = body[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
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
            StmtKind::LetQuad {
                names,
                mutable,
                elem_ty,
                init,
            } => {
                let new_init = subst_ident_expr(init, var, val);
                let res = StmtKind::LetQuad {
                    names: names.clone(),
                    mutable: *mutable,
                    elem_ty: *elem_ty,
                    init: new_init,
                };
                out.push(Stmt {
                    kind: res,
                    span: st.span,
                });
                if names.iter().any(|n| n == var) {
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
            StmtKind::DeclUninit { name, ty } => StmtKind::DeclUninit {
                name: name.clone(),
                ty: *ty,
            },
            StmtKind::Return(opt) => {
                StmtKind::Return(opt.as_ref().map(|e| subst_ident_expr(e, var, val)))
            }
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
        Arch::Gcn5Gfx90c => &["gfx90c", "gcn5", "vega", "gcn"],
        Arch::Rdna35Gfx1150 | Arch::Rdna35Gfx1151 | Arch::Rdna35Gfx1152 | Arch::Rdna35Gfx1153 => {
            &["gfx1150", "rdna35", "rdna"]
        }
        Arch::Rdna4Gfx1200 | Arch::Rdna4Gfx1201 => &["gfx1201", "rdna4", "rdna"],
        Arch::X86_64Avx512 => &["avx512", "x86_64_avx512", "x86_64"],
        Arch::X86_64Avx2 => &["avx2", "x86_64_avx2", "x86_64"],
        Arch::X86_64Baseline => &["x86_64"],
        Arch::NvTuringSm75 => &["sm75", "turing", "nvidia"],
    };
    for &p in prefs {
        if let Some((_, body)) = targets.iter().find(|(t, _)| t.eq_ignore_ascii_case(p)) {
            return Some(body.as_str());
        }
    }
    None
}
