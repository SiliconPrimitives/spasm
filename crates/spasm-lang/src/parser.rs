//! Recursive-descent parser for `.spcl` (SPASM Common Language).

use crate::ast::*;
use crate::lexer::{Lexer, TokKind, Token};
use crate::LangError;

pub fn parse_program(src: &str) -> Result<Program, LangError> {
    let mut lex = Lexer::new(src);
    let tokens = lex
        .tokenize_all()
        .map_err(|(sp, msg)| LangError::new(sp.line, sp.col, msg))?;
    let mut p = Parser { tokens, pos: 0 };
    p.parse_program()
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn cur(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_kind(&self, offset: usize) -> &TokKind {
        self.tokens
            .get(self.pos + offset)
            .map(|t| &t.kind)
            .unwrap_or(&TokKind::Eof)
    }

    fn bump(&mut self) -> Token {
        let tok = self.cur().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn err(&self, msg: impl Into<String>) -> LangError {
        let sp = self.cur().span;
        LangError::new(sp.line, sp.col, msg)
    }

    fn expect(&mut self, expected: &TokKind, label: &str) -> Result<Token, LangError> {
        if &self.cur().kind == expected {
            Ok(self.bump())
        } else {
            Err(self.err(format!("expected {label}, found {:?}", self.cur().kind)))
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Span), LangError> {
        match self.cur().kind.clone() {
            TokKind::Ident(s) => {
                let sp = self.cur().span;
                self.bump();
                Ok((s, sp))
            }
            _ => Err(self.err(format!("expected identifier, found {:?}", self.cur().kind))),
        }
    }

    fn parse_program(&mut self) -> Result<Program, LangError> {
        let mut consts = Vec::new();
        let mut fns = Vec::new();
        let mut kernel: Option<KernelDecl> = None;

        while self.cur().kind != TokKind::Eof {
            match self.cur().kind {
                TokKind::KwConst => consts.push(self.parse_const_decl()?),
                TokKind::KwFn => fns.push(self.parse_fn_decl()?),
                TokKind::AtWaves => {
                    if kernel.is_some() {
                        return Err(self.err("only one `kernel` definition per `.spcl` file is supported"));
                    }
                    self.bump();
                    self.expect(&TokKind::LParen, "'('")?;
                    let w = self.parse_expr()?;
                    self.expect(&TokKind::RParen, "')'")?;
                    if self.cur().kind != TokKind::KwKernel {
                        return Err(self.err("expected `kernel` after `@waves(...)`"));
                    }
                    kernel = Some(self.parse_kernel_decl(Some(w))?);
                }
                TokKind::KwKernel => {
                    if kernel.is_some() {
                        return Err(self.err("only one `kernel` definition per `.spcl` file is supported"));
                    }
                    kernel = Some(self.parse_kernel_decl(None)?);
                }
                _ => {
                    return Err(self.err(format!(
                        "expected `const`, `fn`, `@waves`, or `kernel` at top level, found {:?}",
                        self.cur().kind
                    )))
                }
            }
        }

        let kernel = kernel.ok_or_else(|| self.err("expected a `kernel <name>(...) { ... }` definition"))?;
        Ok(Program { consts, fns, kernel })
    }

    fn parse_fn_decl(&mut self) -> Result<FnDecl, LangError> {
        let sp = self.bump().span; // fn
        let (name, _) = self.expect_ident()?;
        self.expect(&TokKind::LParen, "'('")?;
        let mut params = Vec::new();
        while self.cur().kind != TokKind::RParen && self.cur().kind != TokKind::Eof {
            let (pname, psp) = self.expect_ident()?;
            self.expect(&TokKind::Colon, "':'")?;
            let ty = self.parse_type()?;
            params.push(Param {
                name: pname,
                ty,
                span: psp,
            });
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokKind::RParen, "')'")?;
        let ret_ty = if self.cur().kind == TokKind::Arrow {
            self.bump();
            Some(self.parse_type()?)
        } else {
            None
        };
        let body = self.parse_block()?;
        Ok(FnDecl {
            name,
            params,
            ret_ty,
            body,
            span: sp,
        })
    }

    fn parse_const_decl(&mut self) -> Result<ConstDecl, LangError> {
        let sp = self.bump().span; // const
        let (name, _) = self.expect_ident()?;
        self.expect(&TokKind::Colon, "':'")?;
        let ty = self.parse_const_type()?;
        self.expect(&TokKind::Eq, "'='")?;
        let default_val = self.parse_const_val()?;
        self.expect(&TokKind::Semi, "';'")?;
        Ok(ConstDecl {
            name,
            ty,
            default_val,
            span: sp,
        })
    }

    fn parse_const_type(&mut self) -> Result<ConstType, LangError> {
        if matches!(&self.cur().kind, TokKind::Ident(s) if s == "str") {
            self.bump();
            return Ok(ConstType::Str);
        }
        Ok(ConstType::Scalar(self.parse_scalar_type()?))
    }

    fn parse_const_val(&mut self) -> Result<ConstVal, LangError> {
        let neg = if self.cur().kind == TokKind::Minus {
            self.bump();
            true
        } else {
            false
        };
        match self.cur().kind.clone() {
            TokKind::Int(v) => {
                self.bump();
                Ok(ConstVal::Int(if neg { -v } else { v }))
            }
            TokKind::Float(v) => {
                self.bump();
                Ok(ConstVal::Float(if neg { -v } else { v }))
            }
            TokKind::KwTrue if !neg => {
                self.bump();
                Ok(ConstVal::Bool(true))
            }
            TokKind::KwFalse if !neg => {
                self.bump();
                Ok(ConstVal::Bool(false))
            }
            TokKind::Str(s) if !neg => {
                self.bump();
                Ok(ConstVal::Str(s))
            }
            _ => Err(self.err("expected constant literal")),
        }
    }

    fn parse_kernel_decl(&mut self, waves: Option<Expr>) -> Result<KernelDecl, LangError> {
        let sp = self.bump().span; // kernel
        let (name, _) = self.expect_ident()?;
        self.expect(&TokKind::LParen, "'('")?;
        let mut params = Vec::new();
        while self.cur().kind != TokKind::RParen && self.cur().kind != TokKind::Eof {
            let (pname, psp) = self.expect_ident()?;
            self.expect(&TokKind::Colon, "':'")?;
            let ty = self.parse_type()?;
            params.push(Param {
                name: pname,
                ty,
                span: psp,
            });
            if self.cur().kind == TokKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokKind::RParen, "')'")?;
        let body = self.parse_block()?;
        Ok(KernelDecl {
            name,
            waves,
            params,
            body,
            span: sp,
        })
    }

    fn parse_scalar_type(&mut self) -> Result<ScalarType, LangError> {
        let (name, sp) = self.expect_ident()?;
        match name.as_str() {
            "u8" => Ok(ScalarType::U8),
            "i8" => Ok(ScalarType::I8),
            "u16" => Ok(ScalarType::U16),
            "i16" => Ok(ScalarType::I16),
            "u32" => Ok(ScalarType::U32),
            "i32" => Ok(ScalarType::I32),
            "u64" => Ok(ScalarType::U64),
            "i64" => Ok(ScalarType::I64),
            "f16" => Ok(ScalarType::F16),
            "bf16" => Ok(ScalarType::BF16),
            "f32" => Ok(ScalarType::F32),
            "bool" => Ok(ScalarType::Bool),
            _ => Err(LangError::new(sp.line, sp.col, format!("unknown scalar type '{name}'"))),
        }
    }

    fn parse_type(&mut self) -> Result<Type, LangError> {
        if self.cur().kind == TokKind::KwShared {
            self.bump();
            self.expect(&TokKind::Lt, "'<'")?;
            let inner = self.parse_scalar_type()?;
            self.expect(&TokKind::Gt, "'>'")?;
            return Ok(Type::Shared(inner));
        }
        let (name, sp) = self.expect_ident()?;
        match name.as_str() {
            "ptr" => {
                self.expect(&TokKind::Lt, "'<'")?;
                let inner = self.parse_scalar_type()?;
                self.expect(&TokKind::Gt, "'>'")?;
                Ok(Type::Ptr(inner))
            }
            "vec" => {
                self.expect(&TokKind::Lt, "'<'")?;
                let inner = self.parse_scalar_type()?;
                self.expect(&TokKind::Gt, "'>'")?;
                Ok(Type::Vec(inner))
            }
            "mask" => Ok(Type::Mask),
            "u8" => Ok(Type::Scalar(ScalarType::U8)),
            "i8" => Ok(Type::Scalar(ScalarType::I8)),
            "u16" => Ok(Type::Scalar(ScalarType::U16)),
            "i16" => Ok(Type::Scalar(ScalarType::I16)),
            "u32" => Ok(Type::Scalar(ScalarType::U32)),
            "i32" => Ok(Type::Scalar(ScalarType::I32)),
            "u64" => Ok(Type::Scalar(ScalarType::U64)),
            "i64" => Ok(Type::Scalar(ScalarType::I64)),
            "f32" => Ok(Type::Scalar(ScalarType::F32)),
            "bool" => Ok(Type::Scalar(ScalarType::Bool)),
            _ => Err(LangError::new(sp.line, sp.col, format!("unknown type '{name}'"))),
        }
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, LangError> {
        self.expect(&TokKind::LBrace, "'{'")?;
        let mut stmts = Vec::new();
        while self.cur().kind != TokKind::RBrace && self.cur().kind != TokKind::Eof {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokKind::RBrace, "'}'")?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, LangError> {
        let sp = self.cur().span;
        match self.cur().kind {
            TokKind::KwLet => {
                self.bump();
                let mutable = if self.cur().kind == TokKind::KwMut {
                    self.bump();
                    true
                } else {
                    false
                };
                if self.cur().kind == TokKind::LParen {
                    self.bump();
                    let (n0, _) = self.expect_ident()?;
                    self.expect(&TokKind::Comma, "','")?;
                    let (n1, _) = self.expect_ident()?;
                    self.expect(&TokKind::Comma, "','")?;
                    let (n2, _) = self.expect_ident()?;
                    self.expect(&TokKind::Comma, "','")?;
                    let (n3, _) = self.expect_ident()?;
                    if self.cur().kind == TokKind::Comma {
                        self.bump();
                    }
                    self.expect(&TokKind::RParen, "')'")?;
                    self.expect(&TokKind::Eq, "'='")?;
                    let init = self.parse_expr()?;
                    self.expect(&TokKind::Semi, "';'")?;
                    return Ok(Stmt {
                        kind: StmtKind::LetQuad {
                            names: [n0, n1, n2, n3],
                            mutable,
                            elem_ty: None,
                            init,
                        },
                        span: sp,
                    });
                }
                let (name, _) = self.expect_ident()?;
                let ty = if self.cur().kind == TokKind::Colon {
                    self.bump();
                    Some(self.parse_type()?)
                } else {
                    None
                };
                self.expect(&TokKind::Eq, "'='")?;
                let init = self.parse_expr()?;
                self.expect(&TokKind::Semi, "';'")?;
                Ok(Stmt {
                    kind: StmtKind::Let {
                        name,
                        mutable,
                        ty,
                        init,
                    },
                    span: sp,
                })
            }
            TokKind::KwIf => {
                self.bump();
                let is_const = if self.cur().kind == TokKind::KwConst {
                    self.bump();
                    true
                } else {
                    false
                };
                let cond = self.parse_expr()?;
                let then_body = self.parse_block()?;
                let else_body = if self.cur().kind == TokKind::KwElse {
                    self.bump();
                    if self.cur().kind == TokKind::KwIf {
                        vec![self.parse_stmt()?]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Stmt {
                    kind: if is_const {
                        StmtKind::IfConst {
                            cond,
                            then_body,
                            else_body,
                        }
                    } else {
                        StmtKind::If {
                            cond,
                            then_body,
                            else_body,
                        }
                    },
                    span: sp,
                })
            }
            TokKind::AtUnroll => {
                self.bump();
                let unroll = if self.cur().kind == TokKind::LParen {
                    self.bump();
                    let factor = self.parse_expr()?;
                    self.expect(&TokKind::RParen, "')'")?;
                    UnrollHint::Factor(factor)
                } else {
                    UnrollHint::Full
                };
                self.expect(&TokKind::KwFor, "'for' after @unroll")?;
                let (var, _) = self.expect_ident()?;
                self.expect(&TokKind::KwIn, "'in'")?;
                let start = self.parse_expr()?;
                self.expect(&TokKind::DotDot, "'..'")?;
                let end = self.parse_expr()?;
                let step = if matches!(&self.cur().kind, TokKind::Ident(s) if s == "step") {
                    self.bump();
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                let body = self.parse_block()?;
                Ok(Stmt {
                    kind: StmtKind::For {
                        var,
                        start,
                        end,
                        step,
                        unroll,
                        body,
                    },
                    span: sp,
                })
            }
            TokKind::KwFor => {
                self.bump();
                let (var, _) = self.expect_ident()?;
                self.expect(&TokKind::KwIn, "'in'")?;
                let start = self.parse_expr()?;
                self.expect(&TokKind::DotDot, "'..'")?;
                let end = self.parse_expr()?;
                let step = if matches!(&self.cur().kind, TokKind::Ident(s) if s == "step") {
                    self.bump();
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                let body = self.parse_block()?;
                Ok(Stmt {
                    kind: StmtKind::For {
                        var,
                        start,
                        end,
                        step,
                        unroll: UnrollHint::None,
                        body,
                    },
                    span: sp,
                })
            }
            TokKind::KwWhile => {
                self.bump();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt {
                    kind: StmtKind::While { cond, body },
                    span: sp,
                })
            }
            TokKind::KwShared => {
                self.bump();
                let (name, _) = self.expect_ident()?;
                self.expect(&TokKind::Colon, "':'")?;
                self.expect(&TokKind::LBracket, "'['")?;
                let elem_ty = self.parse_scalar_type()?;
                self.expect(&TokKind::Semi, "';'")?;
                let count_expr = self.parse_expr()?;
                self.expect(&TokKind::RBracket, "']'")?;
                self.expect(&TokKind::Semi, "';'")?;
                Ok(Stmt {
                    kind: StmtKind::Shared(SharedDecl {
                        name,
                        elem_ty,
                        count_expr,
                        span: sp,
                    }),
                    span: sp,
                })
            }
            TokKind::KwReturn => {
                self.bump();
                let val = if self.cur().kind == TokKind::Semi {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(&TokKind::Semi, "';'")?;
                Ok(Stmt {
                    kind: StmtKind::Return(val),
                    span: sp,
                })
            }
            TokKind::AtAsm => self.parse_asm_block(),
            TokKind::Ident(_) if matches!(self.peek_kind(1), TokKind::Eq) => {
                let (name, _) = self.expect_ident()?;
                self.bump(); // '='
                let value = self.parse_expr()?;
                self.expect(&TokKind::Semi, "';'")?;
                Ok(Stmt {
                    kind: StmtKind::Assign { name, value },
                    span: sp,
                })
            }
            _ => {
                let e = self.parse_expr()?;
                self.expect(&TokKind::Semi, "';'")?;
                Ok(Stmt {
                    kind: StmtKind::Expr(e),
                    span: sp,
                })
            }
        }
    }

    fn parse_asm_block(&mut self) -> Result<Stmt, LangError> {
        let sp = self.bump().span; // @asm
        let mut inputs = Vec::new();
        let mut inouts = Vec::new();
        let mut scratch_s = 0u32;
        let mut scratch_v = 0u32;

        if self.cur().kind == TokKind::LParen {
            self.bump();
            while self.cur().kind != TokKind::RParen && self.cur().kind != TokKind::Eof {
                let (clause, csp) = if self.cur().kind == TokKind::KwIn {
                    let s = self.bump().span;
                    ("in".to_owned(), s)
                } else {
                    self.expect_ident()?
                };
                self.expect(&TokKind::LParen, "'('")?;
                match clause.as_str() {
                    "in" => {
                        while self.cur().kind != TokKind::RParen && self.cur().kind != TokKind::Eof {
                            let (v, _) = self.expect_ident()?;
                            inputs.push(v);
                            if self.cur().kind == TokKind::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    "inout" => {
                        while self.cur().kind != TokKind::RParen && self.cur().kind != TokKind::Eof {
                            let (v, _) = self.expect_ident()?;
                            inouts.push(v);
                            if self.cur().kind == TokKind::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    "scratch" => {
                        while self.cur().kind != TokKind::RParen && self.cur().kind != TokKind::Eof {
                            let (k, ksp) = self.expect_ident()?;
                            self.expect(&TokKind::Eq, "'='")?;
                            let n = match self.cur().kind {
                                TokKind::Int(v) if v >= 0 => {
                                    self.bump();
                                    v as u32
                                }
                                _ => return Err(self.err("expected non-negative integer for scratch count")),
                            };
                            match k.as_str() {
                                "s" => scratch_s = n,
                                "v" => scratch_v = n,
                                _ => {
                                    return Err(LangError::new(
                                        ksp.line,
                                        ksp.col,
                                        format!("unknown scratch class '{k}' (expected 's' or 'v')"),
                                    ))
                                }
                            }
                            if self.cur().kind == TokKind::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    _ => {
                        return Err(LangError::new(
                            csp.line,
                            csp.col,
                            format!("unknown @asm clause '{clause}' (expected 'in', 'inout', or 'scratch')"),
                        ))
                    }
                }
                self.expect(&TokKind::RParen, "')'")?;
                if self.cur().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokKind::RParen, "')'")?;
        }

        self.expect(&TokKind::LBrace, "'{'")?;
        let mut targets = Vec::new();
        let mut fallback = None;
        while self.cur().kind != TokKind::RBrace && self.cur().kind != TokKind::Eof {
            match self.cur().kind {
                TokKind::AtTarget => {
                    self.bump();
                    self.expect(&TokKind::LParen, "'('")?;
                    let (tname, _) = self.expect_ident()?;
                    self.expect(&TokKind::RParen, "')'")?;
                    let raw = match self.cur().kind.clone() {
                        TokKind::RawBlock(s) => {
                            self.bump();
                            s
                        }
                        _ => return Err(self.err("expected raw assembly '{ ... }' block after @target(...)")),
                    };
                    targets.push((tname, raw));
                }
                TokKind::AtFallback => {
                    self.bump();
                    fallback = Some(self.parse_block()?);
                }
                _ => {
                    return Err(self.err(format!(
                        "expected `@target(...)` or `@fallback` inside `@asm`, found {:?}",
                        self.cur().kind
                    )))
                }
            }
        }
        self.expect(&TokKind::RBrace, "'}'")?;

        Ok(Stmt {
            kind: StmtKind::Asm(AsmBlock {
                inputs,
                inouts,
                scratch_s,
                scratch_v,
                targets,
                fallback,
            }),
            span: sp,
        })
    }

    fn parse_expr(&mut self) -> Result<Expr, LangError> {
        self.parse_binop(1)
    }

    fn parse_binop(&mut self, min_prec: u8) -> Result<Expr, LangError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let Some((op, prec)) = self.cur_binop() else {
                break;
            };
            if prec < min_prec {
                break;
            }
            let sp = self.bump().span;
            let rhs = self.parse_binop(prec + 1)?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn cur_binop(&self) -> Option<(BinOp, u8)> {
        match self.cur().kind {
            TokKind::PipePipe => Some((BinOp::LogOr, 1)),
            TokKind::AmpAmp => Some((BinOp::LogAnd, 2)),
            TokKind::Pipe => Some((BinOp::BitOr, 3)),
            TokKind::Caret => Some((BinOp::BitXor, 4)),
            TokKind::Amp => Some((BinOp::BitAnd, 5)),
            TokKind::EqEq => Some((BinOp::Eq, 6)),
            TokKind::BangEq => Some((BinOp::Ne, 6)),
            TokKind::Lt => Some((BinOp::Lt, 7)),
            TokKind::Le => Some((BinOp::Le, 7)),
            TokKind::Gt => Some((BinOp::Gt, 7)),
            TokKind::Ge => Some((BinOp::Ge, 7)),
            TokKind::Shl => Some((BinOp::Shl, 8)),
            TokKind::Shr => Some((BinOp::Shr, 8)),
            TokKind::Plus => Some((BinOp::Add, 9)),
            TokKind::Minus => Some((BinOp::Sub, 9)),
            TokKind::Star => Some((BinOp::Mul, 10)),
            TokKind::Slash => Some((BinOp::Div, 10)),
            _ => None,
        }
    }

    fn parse_unary(&mut self) -> Result<Expr, LangError> {
        let sp = self.cur().span;
        match self.cur().kind {
            TokKind::Minus => {
                self.bump();
                let e = self.parse_unary()?;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnOp::Neg,
                        expr: Box::new(e),
                    },
                    span: sp,
                })
            }
            TokKind::Bang => {
                self.bump();
                let e = self.parse_unary()?;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnOp::Not,
                        expr: Box::new(e),
                    },
                    span: sp,
                })
            }
            _ => self.parse_cast(),
        }
    }

    fn parse_cast(&mut self) -> Result<Expr, LangError> {
        let mut expr = self.parse_primary()?;
        while self.cur().kind == TokKind::KwAs {
            let sp = self.bump().span;
            let ty = self.parse_type()?;
            expr = Expr {
                kind: ExprKind::Cast {
                    expr: Box::new(expr),
                    ty,
                },
                span: sp,
            };
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, LangError> {
        let sp = self.cur().span;
        match self.cur().kind.clone() {
            TokKind::Int(v) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::IntLit(v),
                    span: sp,
                })
            }
            TokKind::Float(v) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::FloatLit(v),
                    span: sp,
                })
            }
            TokKind::KwTrue => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::BoolLit(true),
                    span: sp,
                })
            }
            TokKind::KwFalse => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::BoolLit(false),
                    span: sp,
                })
            }
            TokKind::Str(s) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::StrLit(s),
                    span: sp,
                })
            }
            TokKind::LParen => {
                self.bump();
                let e = self.parse_expr()?;
                self.expect(&TokKind::RParen, "')'")?;
                Ok(e)
            }
            TokKind::Ident(name) => {
                self.bump();
                if self.cur().kind == TokKind::LParen {
                    self.bump();
                    let mut args = Vec::new();
                    while self.cur().kind != TokKind::RParen && self.cur().kind != TokKind::Eof {
                        args.push(self.parse_expr()?);
                        if self.cur().kind == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokKind::RParen, "')'")?;
                    Ok(Expr {
                        kind: ExprKind::Call { name, args },
                        span: sp,
                    })
                } else if self.cur().kind == TokKind::Dot {
                    self.bump();
                    let (field, _) = self.expect_ident()?;
                    Ok(Expr {
                        kind: ExprKind::Field { base: name, field },
                        span: sp,
                    })
                } else {
                    Ok(Expr {
                        kind: ExprKind::Ident(name),
                        span: sp,
                    })
                }
            }
            _ => Err(self.err(format!("unexpected token in expression: {:?}", self.cur().kind))),
        }
    }
}
