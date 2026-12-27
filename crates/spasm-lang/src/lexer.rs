//! Lexer for `.spcl` (SPASM Common Language), including raw `{ ... }` target-block capture.

use crate::ast::Span;

#[derive(Debug, Clone, PartialEq)]
pub enum TokKind {
    Ident(String),
    Int(i64),
    Float(f32),
    Str(String),
    RawBlock(String),
    // Keywords
    KwKernel,
    KwFn,
    KwConst,
    KwLet,
    KwMut,
    KwIf,
    KwElse,
    KwFor,
    KwIn,
    KwWhile,
    KwAs,
    KwTrue,
    KwFalse,
    KwReturn,
    KwShared,
    // At-directives
    AtAsm,
    AtTarget,
    AtFallback,
    AtUnroll,
    AtWaves,
    // Punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Semi,
    Dot,
    DotDot,
    Arrow,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Amp,
    AmpAmp,
    Pipe,
    PipePipe,
    Caret,
    Bang,
    Shl,
    Shr,
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokKind,
    pub span: Span,
}

pub struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn peek2(&self) -> Option<u8> {
        self.src.get(self.pos + 1).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.src.get(self.pos).copied()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'/') && self.peek2() == Some(b'/') {
                while let Some(b) = self.bump() {
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }
            if self.peek() == Some(b'/') && self.peek2() == Some(b'*') {
                self.bump();
                self.bump();
                while self.pos < self.src.len() {
                    if self.peek() == Some(b'*') && self.peek2() == Some(b'/') {
                        self.bump();
                        self.bump();
                        break;
                    }
                    self.bump();
                }
                continue;
            }
            break;
        }
    }

    /// Capture raw text inside a `{ ... }` block (used immediately after `@target(name)`).
    fn capture_raw_brace_block(&mut self) -> Result<Token, (Span, String)> {
        self.skip_ws_and_comments();
        let span = Span {
            line: self.line,
            col: self.col,
        };
        if self.peek() != Some(b'{') {
            return Err((span, "expected '{' to start @target raw assembly block".into()));
        }
        self.bump(); // consume '{'
        let start = self.pos;
        let mut depth = 1i32;
        while let Some(b) = self.peek() {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    let end = self.pos;
                    self.bump(); // consume closing '}'
                    let text = std::str::from_utf8(&self.src[start..end])
                        .map_err(|_| (span, "invalid UTF-8 in @target block".into()))?;
                    return Ok(Token {
                        kind: TokKind::RawBlock(text.to_owned()),
                        span,
                    });
                }
            }
            self.bump();
        }
        Err((span, "unterminated '{' in @target raw assembly block".into()))
    }

    pub fn tokenize_all(&mut self) -> Result<Vec<Token>, (Span, String)> {
        let mut out = Vec::new();
        loop {
            let tok = self.next_token()?;
            let is_eof = tok.kind == TokKind::Eof;
            let is_at_target = tok.kind == TokKind::AtTarget;
            out.push(tok);
            if is_eof {
                break;
            }
            // After `@target(ident)`, capture the following `{ ... }` verbatim as raw assembly.
            if is_at_target {
                let lp = self.next_token()?;
                out.push(lp);
                let name = self.next_token()?;
                out.push(name);
                let rp = self.next_token()?;
                out.push(rp);
                let raw = self.capture_raw_brace_block()?;
                out.push(raw);
            }
        }
        Ok(out)
    }

    fn next_token(&mut self) -> Result<Token, (Span, String)> {
        self.skip_ws_and_comments();
        let span = Span {
            line: self.line,
            col: self.col,
        };
        let Some(b) = self.peek() else {
            return Ok(Token {
                kind: TokKind::Eof,
                span,
            });
        };

        // `@asm`, `@target`, `@fallback`
        if b == b'@' {
            self.bump();
            let start = self.pos;
            while let Some(c) = self.peek() {
                if c.is_ascii_alphanumeric() || c == b'_' {
                    self.bump();
                } else {
                    break;
                }
            }
            let word = std::str::from_utf8(&self.src[start..self.pos]).unwrap_or("");
            let kind = match word {
                "asm" => TokKind::AtAsm,
                "target" => TokKind::AtTarget,
                "fallback" => TokKind::AtFallback,
                "unroll" => TokKind::AtUnroll,
                "waves" => TokKind::AtWaves,
                _ => return Err((span, format!("unknown directive '@{word}'"))),
            };
            return Ok(Token { kind, span });
        }

        // Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = self.pos;
            while let Some(c) = self.peek() {
                if c.is_ascii_alphanumeric() || c == b'_' {
                    self.bump();
                } else {
                    break;
                }
            }
            let word = std::str::from_utf8(&self.src[start..self.pos]).unwrap_or("");
            let kind = match word {
                "kernel" => TokKind::KwKernel,
                "fn" => TokKind::KwFn,
                "const" => TokKind::KwConst,
                "let" => TokKind::KwLet,
                "mut" => TokKind::KwMut,
                "if" => TokKind::KwIf,
                "else" => TokKind::KwElse,
                "for" => TokKind::KwFor,
                "in" => TokKind::KwIn,
                "while" => TokKind::KwWhile,
                "as" => TokKind::KwAs,
                "true" => TokKind::KwTrue,
                "false" => TokKind::KwFalse,
                "return" => TokKind::KwReturn,
                "shared" => TokKind::KwShared,
                _ => TokKind::Ident(word.to_owned()),
            };
            return Ok(Token { kind, span });
        }

        // String literal `"..."` (used in `const OP: str = "...";` and `if const OP == "..."`)
        if b == b'"' {
            self.bump();
            let mut s = String::new();
            while let Some(c) = self.peek() {
                if c == b'"' {
                    self.bump();
                    return Ok(Token {
                        kind: TokKind::Str(s),
                        span,
                    });
                }
                if c == b'\\' {
                    self.bump();
                    let Some(esc) = self.bump() else {
                        return Err((span, "unterminated string literal".into()));
                    };
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'n' => s.push('\n'),
                        b't' => s.push('\t'),
                        other => s.push(other as char),
                    }
                } else if c == b'\n' {
                    return Err((span, "unterminated string literal".into()));
                } else {
                    self.bump();
                    s.push(c as char);
                }
            }
            return Err((span, "unterminated string literal".into()));
        }

        // Numbers (decimal, hex, float)
        if b.is_ascii_digit() {
            let start = self.pos;
            if b == b'0' && matches!(self.peek2(), Some(b'x' | b'X')) {
                self.bump();
                self.bump();
                while let Some(c) = self.peek() {
                    if c.is_ascii_hexdigit() || c == b'_' {
                        self.bump();
                    } else {
                        break;
                    }
                }
                let raw = std::str::from_utf8(&self.src[start + 2..self.pos])
                    .unwrap_or("")
                    .replace('_', "");
                let val = u64::from_str_radix(&raw, 16)
                    .map_err(|_| (span, format!("invalid hex literal '0x{raw}'")))?;
                return Ok(Token {
                    kind: TokKind::Int(val as i64),
                    span,
                });
            }
            let mut is_float = false;
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() || c == b'_' {
                    self.bump();
                } else if c == b'.' && self.peek2() != Some(b'.') {
                    is_float = true;
                    self.bump();
                } else if matches!(c, b'e' | b'E') {
                    is_float = true;
                    self.bump();
                    if matches!(self.peek(), Some(b'+' | b'-')) {
                        self.bump();
                    }
                } else {
                    break;
                }
            }
            let raw = std::str::from_utf8(&self.src[start..self.pos])
                .unwrap_or("")
                .replace('_', "");
            if is_float {
                let v: f32 = raw
                    .parse()
                    .map_err(|_| (span, format!("invalid float literal '{raw}'")))?;
                return Ok(Token {
                    kind: TokKind::Float(v),
                    span,
                });
            }
            let v: i64 = raw
                .parse()
                .map_err(|_| (span, format!("invalid integer literal '{raw}'")))?;
            return Ok(Token {
                kind: TokKind::Int(v),
                span,
            });
        }

        // 2-char & 1-char operators
        self.bump();
        let kind = match (b, self.peek()) {
            (b'.', Some(b'.')) => {
                self.bump();
                TokKind::DotDot
            }
            (b'-', Some(b'>')) => {
                self.bump();
                TokKind::Arrow
            }
            (b'=', Some(b'=')) => {
                self.bump();
                TokKind::EqEq
            }
            (b'!', Some(b'=')) => {
                self.bump();
                TokKind::BangEq
            }
            (b'<', Some(b'=')) => {
                self.bump();
                TokKind::Le
            }
            (b'>', Some(b'=')) => {
                self.bump();
                TokKind::Ge
            }
            (b'<', Some(b'<')) => {
                self.bump();
                TokKind::Shl
            }
            (b'>', Some(b'>')) => {
                self.bump();
                TokKind::Shr
            }
            (b'&', Some(b'&')) => {
                self.bump();
                TokKind::AmpAmp
            }
            (b'|', Some(b'|')) => {
                self.bump();
                TokKind::PipePipe
            }
            (b'(', _) => TokKind::LParen,
            (b')', _) => TokKind::RParen,
            (b'{', _) => TokKind::LBrace,
            (b'}', _) => TokKind::RBrace,
            (b'[', _) => TokKind::LBracket,
            (b']', _) => TokKind::RBracket,
            (b',', _) => TokKind::Comma,
            (b':', _) => TokKind::Colon,
            (b';', _) => TokKind::Semi,
            (b'.', _) => TokKind::Dot,
            (b'=', _) => TokKind::Eq,
            (b'<', _) => TokKind::Lt,
            (b'>', _) => TokKind::Gt,
            (b'+', _) => TokKind::Plus,
            (b'-', _) => TokKind::Minus,
            (b'*', _) => TokKind::Star,
            (b'/', _) => TokKind::Slash,
            (b'&', _) => TokKind::Amp,
            (b'|', _) => TokKind::Pipe,
            (b'^', _) => TokKind::Caret,
            (b'!', _) => TokKind::Bang,
            _ => return Err((span, format!("unexpected character '{}'", b as char))),
        };
        Ok(Token { kind, span })
    }
}
