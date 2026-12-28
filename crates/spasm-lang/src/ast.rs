//! AST and type definitions for `.spcl` (SPASM Common Language).

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    Bool,
}

impl ScalarType {
    pub const fn size_bytes(self) -> u32 {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 => 8,
        }
    }

    pub const fn is_half(self) -> bool {
        matches!(self, Self::F16 | Self::BF16)
    }

    /// Compute register value type when loading/storing through `ptr<self>`.
    /// Storage-only half formats (`f16`, `bf16`) automatically widen to/narrow from `f32`.
    pub const fn value_type(self) -> Self {
        match self {
            Self::F16 | Self::BF16 => Self::F32,
            other => other,
        }
    }

    pub const fn is_int(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::I8 | Self::U16 | Self::I16 | Self::U32 | Self::I32 | Self::U64 | Self::I64
        )
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    pub const fn is_64bit(self) -> bool {
        matches!(self, Self::U64 | Self::I64)
    }
}

impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::Bool => "bool",
        };
        f.write_str(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    Scalar(ScalarType),
    Ptr(ScalarType),
    Vec(ScalarType),
    Mask,
    Shared(ScalarType),
}

impl Type {
    pub const fn kernarg_size_align(self) -> Option<(u32, u32)> {
        match self {
            Self::Scalar(s) => {
                let sz = s.size_bytes();
                Some((sz, sz))
            }
            Self::Ptr(_) => Some((8, 8)),
            Self::Vec(_) | Self::Mask | Self::Shared(_) => None,
        }
    }

    pub const fn is_vec(self) -> bool {
        matches!(self, Self::Vec(_))
    }

    pub const fn is_ptr(self) -> bool {
        matches!(self, Self::Ptr(_))
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(s) => write!(f, "{s}"),
            Self::Ptr(s) => write!(f, "ptr<{s}>"),
            Self::Vec(s) => write!(f, "vec<{s}>"),
            Self::Mask => f.write_str("mask"),
            Self::Shared(s) => write!(f, "shared<{s}>"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: Option<Type>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub consts: Vec<ConstDecl>,
    pub fns: Vec<FnDecl>,
    pub kernel: KernelDecl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstType {
    Scalar(ScalarType),
    Str,
}

impl fmt::Display for ConstType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(s) => write!(f, "{s}"),
            Self::Str => f.write_str("str"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConstDecl {
    pub name: String,
    pub ty: ConstType,
    pub default_val: ConstVal,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConstVal {
    Int(i64),
    Float(f32),
    Bool(bool),
    Str(String),
}

#[derive(Debug, Clone)]
pub struct SharedDecl {
    pub name: String,
    pub elem_ty: ScalarType,
    pub count_expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct KernelDecl {
    pub name: String,
    pub waves: Option<Expr>,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: Type,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum UnrollHint {
    None,
    Full,
    Factor(Expr),
    Resolved(u32),
}

#[derive(Debug, Clone)]
pub enum StmtKind {
    Let {
        name: String,
        mutable: bool,
        ty: Option<Type>,
        init: Expr,
    },
    LetQuad {
        names: [String; 4],
        mutable: bool,
        elem_ty: Option<ScalarType>,
        init: Expr,
    },
    Assign {
        name: String,
        value: Expr,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    IfConst {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        step: Option<Expr>,
        unroll: UnrollHint,
        body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Expr(Expr),
    Asm(AsmBlock),
    Block(Vec<Stmt>),
    DeclUninit {
        name: String,
        ty: Type,
    },
    Shared(SharedDecl),
    Return(Option<Expr>),
}

#[derive(Debug, Clone)]
pub struct AsmBlock {
    pub inputs: Vec<String>,
    pub inouts: Vec<String>,
    pub scratch_s: u32,
    pub scratch_v: u32,
    pub targets: Vec<(String, String)>, // (target_tag, raw_asm_body)
    pub fallback: Option<Vec<Stmt>>,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    LogAnd,
    LogOr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    IntLit(i64),
    FloatLit(f32),
    BoolLit(bool),
    StrLit(String),
    Ident(String),
    Field {
        base: String,
        field: String,
    },
    Unary {
        op: UnOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Cast {
        expr: Box<Expr>,
        ty: Type,
    },
    Call {
        name: String,
        args: Vec<Expr>,
    },
}

pub(crate) fn used_idents_in_stmts(stmts: &[Stmt]) -> std::collections::HashSet<String> {
    fn visit_expr(e: &Expr, out: &mut std::collections::HashSet<String>) {
        match &e.kind {
            ExprKind::Ident(name) => {
                out.insert(name.clone());
            }
            ExprKind::Field { base, .. } => {
                out.insert(base.clone());
            }
            ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => visit_expr(expr, out),
            ExprKind::Binary { lhs, rhs, .. } => {
                visit_expr(lhs, out);
                visit_expr(rhs, out);
            }
            ExprKind::Call { args, .. } => {
                for a in args {
                    visit_expr(a, out);
                }
            }
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::StrLit(_) => {}
        }
    }
    fn visit_stmts(stmts: &[Stmt], out: &mut std::collections::HashSet<String>) {
        for s in stmts {
            match &s.kind {
                StmtKind::Let { init, .. }
                | StmtKind::LetQuad { init, .. }
                | StmtKind::Expr(init) => visit_expr(init, out),
                StmtKind::Assign { name, value } => {
                    out.insert(name.clone());
                    visit_expr(value, out);
                }
                StmtKind::If {
                    cond,
                    then_body,
                    else_body,
                }
                | StmtKind::IfConst {
                    cond,
                    then_body,
                    else_body,
                } => {
                    visit_expr(cond, out);
                    visit_stmts(then_body, out);
                    visit_stmts(else_body, out);
                }
                StmtKind::For {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    visit_expr(start, out);
                    visit_expr(end, out);
                    if let Some(st) = step {
                        visit_expr(st, out);
                    }
                    visit_stmts(body, out);
                }
                StmtKind::While { cond, body } => {
                    visit_expr(cond, out);
                    visit_stmts(body, out);
                }
                StmtKind::Asm(asm) => {
                    for n in &asm.inputs {
                        out.insert(n.clone());
                    }
                    for n in &asm.inouts {
                        out.insert(n.clone());
                    }
                    if let Some(fb) = &asm.fallback {
                        visit_stmts(fb, out);
                    }
                }
                StmtKind::Block(inner) => visit_stmts(inner, out),
                StmtKind::Shared(sd) => visit_expr(&sd.count_expr, out),
                StmtKind::Return(Some(e)) => visit_expr(e, out),
                StmtKind::Return(None) | StmtKind::DeclUninit { .. } => {}
            }
        }
    }
    let mut out = std::collections::HashSet::new();
    visit_stmts(stmts, &mut out);
    out
}
