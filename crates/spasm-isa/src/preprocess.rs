//! Macro assembler preprocessor for `spasm` assembly sources.
//!
//! Supports:
//! - `.equ NAME, EXPR` / `.set NAME, EXPR` / `.undef NAME`
//! - `.include "path"` (via caller-supplied resolver)
//! - `.if EXPR` / `.ifdef NAME` / `.ifndef NAME` / `.elif EXPR` / `.else` / `.endif`
//! - `.macro NAME [p1[, p2[=default] ...]]` ... `.endm` (with `\param`, `\param()`, `\@`)
//! - `.rept COUNT` ... `.endr`
//! - `.for VAR, START, END[, STEP]` ... `.endr` (or `.endfor`)
//! - `.irp VAR, item1, item2, ...` ... `.endr`
//! - Inline integer expression evaluation `$(expr)` (and hex `$(expr:x)` / `$(expr:X)`)

use crate::asm::AsmError;
use std::borrow::Cow;
use std::collections::HashMap;

const MAX_INCLUDE_DEPTH: usize = 32;
const MAX_MACRO_DEPTH: usize = 64;
const MAX_LOOP_ITERS: i64 = 65536;

#[derive(Debug, Clone)]
struct MacroParam {
    name: String,
    default: Option<String>,
}

#[derive(Debug, Clone)]
struct MacroDef {
    params: Vec<MacroParam>,
    body: Vec<(usize, String)>,
}

#[derive(Debug, Clone, Copy)]
struct CondFrame {
    parent_active: bool,
    branch_taken: bool,
    cur_active: bool,
    saw_else: bool,
}

struct Preprocessor<'a, F> {
    symbols: HashMap<String, i64>,
    macros: HashMap<String, MacroDef>,
    resolver: &'a mut F,
    include_depth: usize,
    macro_depth: usize,
    macro_counter: u64,
    out: String,
}

/// Fast-path check: returns `true` if `source` contains any preprocessor syntax
/// (`$(`, or lines starting with a preprocessor directive).
pub(crate) fn needs_preprocessing(source: &str) -> bool {
    if source.contains("$(") {
        return true;
    }
    for line in source.lines() {
        let s = line.trim_start();
        if !s.starts_with('.') {
            continue;
        }
        let dir_end = s
            .find(|c: char| c.is_ascii_whitespace() || c == ';')
            .unwrap_or(s.len());
        let dir = &s[..dir_end];
        if dir.eq_ignore_ascii_case(".include")
            || dir.eq_ignore_ascii_case(".macro")
            || dir.eq_ignore_ascii_case(".endm")
            || dir.eq_ignore_ascii_case(".endmacro")
            || dir.eq_ignore_ascii_case(".rept")
            || dir.eq_ignore_ascii_case(".for")
            || dir.eq_ignore_ascii_case(".irp")
            || dir.eq_ignore_ascii_case(".endr")
            || dir.eq_ignore_ascii_case(".endrep")
            || dir.eq_ignore_ascii_case(".endfor")
            || dir.eq_ignore_ascii_case(".equ")
            || dir.eq_ignore_ascii_case(".set")
            || dir.eq_ignore_ascii_case(".undef")
            || dir.eq_ignore_ascii_case(".if")
            || dir.eq_ignore_ascii_case(".ifdef")
            || dir.eq_ignore_ascii_case(".ifndef")
            || dir.eq_ignore_ascii_case(".elif")
            || dir.eq_ignore_ascii_case(".else")
            || dir.eq_ignore_ascii_case(".endif")
        {
            return true;
        }
    }
    false
}

/// Preprocess `source` without an `.include` resolver.
pub fn preprocess(source: &str) -> Result<String, AsmError> {
    let mut no_inc = |path: &str| -> Result<String, String> {
        Err(format!(
            "cannot resolve .include \"{path}\": no include resolver registered"
        ))
    };
    preprocess_with_includes(source, &mut no_inc)
}

/// Preprocess `source` using a custom `.include` resolver callback.
pub fn preprocess_with_includes<F>(source: &str, mut resolver: F) -> Result<String, AsmError>
where
    F: FnMut(&str) -> Result<String, String>,
{
    match preprocess_cow(source, &mut resolver)? {
        Cow::Borrowed(s) => Ok(s.to_owned()),
        Cow::Owned(s) => Ok(s),
    }
}

pub(crate) fn preprocess_cow<'a, F>(
    source: &'a str,
    resolver: &mut F,
) -> Result<Cow<'a, str>, AsmError>
where
    F: FnMut(&str) -> Result<String, String>,
{
    if !needs_preprocessing(source) {
        return Ok(Cow::Borrowed(source));
    }
    let lines: Vec<(usize, String)> = source
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.to_owned()))
        .collect();
    let mut pp = Preprocessor {
        symbols: HashMap::new(),
        macros: HashMap::new(),
        resolver,
        include_depth: 0,
        macro_depth: 0,
        macro_counter: 0,
        out: String::with_capacity(source.len()),
    };
    pp.process_lines(&lines)?;
    Ok(Cow::Owned(pp.out))
}

fn strip_comment_respecting_quotes(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b';' if !in_quotes => return line[..i].trim(),
            _ => {}
        }
        i += 1;
    }
    line.trim()
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_valid_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && is_ident_start(b[0]) && b[1..].iter().all(|&c| is_ident_char(c))
}

/// Split comma-separated arguments while respecting `(...)`, `[...]`, and `"..."`.
fn split_args(s: &str) -> Vec<String> {
    let s = s.trim();
    if s.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut in_quotes = false;
    for (idx, ch) in s.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '(' if !in_quotes => paren += 1,
            ')' if !in_quotes => paren -= 1,
            '[' if !in_quotes => bracket += 1,
            ']' if !in_quotes => bracket -= 1,
            ',' if !in_quotes && paren == 0 && bracket == 0 => {
                out.push(s[start..idx].trim().to_owned());
                start = idx + 1;
            }
            _ => {}
        }
    }
    out.push(s[start..].trim().to_owned());
    out
}

/// Substitute `\param()`, `\param`, and `\@` in a single line.
fn substitute_params(line: &str, mapping: &[(&str, &str)], inv_id: Option<u64>) -> String {
    if !line.contains('\\') {
        return line.to_owned();
    }
    let mut out = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if let Some(id) = inv_id {
                if bytes.get(i + 1) == Some(&b'@') {
                    out.push_str(&id.to_string());
                    i += 2;
                    continue;
                }
            }
            let rest = &line[i + 1..];
            let mut matched = false;
            // Match longest parameter name first to avoid prefix collisions.
            let mut best: Option<(&str, &str, usize)> = None;
            for &(name, val) in mapping {
                if let Some(after) = rest.strip_prefix(name) {
                    if after.starts_with("()") {
                        let take = name.len() + 2;
                        if best.map_or(true, |b| name.len() > b.0.len()) {
                            best = Some((name, val, take));
                        }
                    } else if after
                        .as_bytes()
                        .first()
                        .map_or(true, |&c| !is_ident_char(c))
                    {
                        let take = name.len();
                        if best.map_or(true, |b| name.len() > b.0.len()) {
                            best = Some((name, val, take));
                        }
                    }
                }
            }
            if let Some((_, val, take)) = best {
                out.push_str(val);
                i += 1 + take;
                matched = true;
            }
            if matched {
                continue;
            }
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Recursive-descent integer expression evaluator.
struct ExprParser<'a> {
    src: &'a [u8],
    pos: usize,
    syms: &'a HashMap<String, i64>,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str, syms: &'a HashMap<String, i64>) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
            syms,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn eat_str(&mut self, tok: &[u8]) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(tok) {
            self.pos += tok.len();
            true
        } else {
            false
        }
    }

    fn parse_all(&mut self) -> Result<i64, String> {
        let v = self.parse_ternary()?;
        self.skip_ws();
        if self.pos < self.src.len() {
            let rem = std::str::from_utf8(&self.src[self.pos..]).unwrap_or("");
            return Err(format!("unexpected trailing tokens in expression: '{rem}'"));
        }
        Ok(v)
    }

    fn parse_ternary(&mut self) -> Result<i64, String> {
        let cond = self.parse_log_or()?;
        if self.eat_str(b"?") {
            let t = self.parse_ternary()?;
            if !self.eat_str(b":") {
                return Err("expected ':' in ternary expression".to_string());
            }
            let f = self.parse_ternary()?;
            Ok(if cond != 0 { t } else { f })
        } else {
            Ok(cond)
        }
    }

    fn parse_log_or(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_log_and()?;
        while self.eat_str(b"||") {
            let rhs = self.parse_log_and()?;
            lhs = i64::from(lhs != 0 || rhs != 0);
        }
        Ok(lhs)
    }

    fn parse_log_and(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_bit_or()?;
        while self.eat_str(b"&&") {
            let rhs = self.parse_bit_or()?;
            lhs = i64::from(lhs != 0 && rhs != 0);
        }
        Ok(lhs)
    }

    fn parse_bit_or(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_bit_xor()?;
        loop {
            self.skip_ws();
            if self.src[self.pos..].starts_with(b"|") && !self.src[self.pos..].starts_with(b"||") {
                self.pos += 1;
                let rhs = self.parse_bit_xor()?;
                lhs |= rhs;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_bit_xor(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_bit_and()?;
        while self.eat_str(b"^") {
            let rhs = self.parse_bit_and()?;
            lhs ^= rhs;
        }
        Ok(lhs)
    }

    fn parse_bit_and(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_eq()?;
        loop {
            self.skip_ws();
            if self.src[self.pos..].starts_with(b"&") && !self.src[self.pos..].starts_with(b"&&") {
                self.pos += 1;
                let rhs = self.parse_eq()?;
                lhs &= rhs;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_rel()?;
        loop {
            if self.eat_str(b"==") {
                let rhs = self.parse_rel()?;
                lhs = i64::from(lhs == rhs);
            } else if self.eat_str(b"!=") {
                let rhs = self.parse_rel()?;
                lhs = i64::from(lhs != rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_shift()?;
        loop {
            if self.eat_str(b"<=") {
                let rhs = self.parse_shift()?;
                lhs = i64::from(lhs <= rhs);
            } else if self.eat_str(b">=") {
                let rhs = self.parse_shift()?;
                lhs = i64::from(lhs >= rhs);
            } else {
                self.skip_ws();
                if self.src[self.pos..].starts_with(b"<")
                    && !self.src[self.pos..].starts_with(b"<<")
                {
                    self.pos += 1;
                    let rhs = self.parse_shift()?;
                    lhs = i64::from(lhs < rhs);
                } else if self.src[self.pos..].starts_with(b">")
                    && !self.src[self.pos..].starts_with(b">>")
                {
                    self.pos += 1;
                    let rhs = self.parse_shift()?;
                    lhs = i64::from(lhs > rhs);
                } else {
                    break;
                }
            }
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_add()?;
        loop {
            if self.eat_str(b"<<") {
                let rhs = self.parse_add()?;
                if !(0..64).contains(&rhs) {
                    return Err(format!("shift count out of range: {rhs}"));
                }
                lhs = lhs.wrapping_shl(rhs as u32);
            } else if self.eat_str(b">>") {
                let rhs = self.parse_add()?;
                if !(0..64).contains(&rhs) {
                    return Err(format!("shift count out of range: {rhs}"));
                }
                lhs = lhs.wrapping_shr(rhs as u32);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            if self.eat_str(b"+") {
                let rhs = self.parse_mul()?;
                lhs = lhs.wrapping_add(rhs);
            } else if self.eat_str(b"-") {
                let rhs = self.parse_mul()?;
                lhs = lhs.wrapping_sub(rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.eat_str(b"*") {
                let rhs = self.parse_unary()?;
                lhs = lhs.wrapping_mul(rhs);
            } else if self.eat_str(b"/") {
                let rhs = self.parse_unary()?;
                if rhs == 0 {
                    return Err("division by zero in expression".to_string());
                }
                lhs = lhs.wrapping_div(rhs);
            } else if self.eat_str(b"%") {
                let rhs = self.parse_unary()?;
                if rhs == 0 {
                    return Err("modulo by zero in expression".to_string());
                }
                lhs = lhs.wrapping_rem(rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i64, String> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(self.parse_unary()?.wrapping_neg())
            }
            Some(b'~') => {
                self.pos += 1;
                Ok(!self.parse_unary()?)
            }
            Some(b'!') => {
                self.pos += 1;
                Ok(i64::from(self.parse_unary()? == 0))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<i64, String> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_ternary()?;
                if !self.eat_str(b")") {
                    return Err("unclosed '(' in expression".to_string());
                }
                Ok(v)
            }
            Some(b) if b.is_ascii_digit() => {
                let start = self.pos;
                while self.pos < self.src.len()
                    && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let raw = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| "invalid UTF-8 in literal".to_string())?;
                let clean: String = raw.chars().filter(|&c| c != '_').collect();
                if let Some(hex) = clean
                    .strip_prefix("0x")
                    .or_else(|| clean.strip_prefix("0X"))
                {
                    u64::from_str_radix(hex, 16)
                        .map(|u| u as i64)
                        .map_err(|_| format!("invalid hex literal '{raw}'"))
                } else if let Some(bin) = clean
                    .strip_prefix("0b")
                    .or_else(|| clean.strip_prefix("0B"))
                {
                    u64::from_str_radix(bin, 2)
                        .map(|u| u as i64)
                        .map_err(|_| format!("invalid binary literal '{raw}'"))
                } else {
                    clean
                        .parse::<i64>()
                        .map_err(|_| format!("invalid integer literal '{raw}'"))
                }
            }
            Some(b) if is_ident_start(b) => {
                let start = self.pos;
                while self.pos < self.src.len() && is_ident_char(self.src[self.pos]) {
                    self.pos += 1;
                }
                let name = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| "invalid UTF-8 in identifier".to_string())?;
                self.syms
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!("undefined symbol '{name}' in expression"))
            }
            Some(b) => Err(format!("unexpected character '{}' in expression", b as char)),
            None => Err("unexpected end of expression".to_string()),
        }
    }
}

fn eval_expr(s: &str, syms: &HashMap<String, i64>) -> Result<i64, String> {
    ExprParser::new(s, syms).parse_all()
}

/// Expand all `$(expr)` and `$(expr:x)` / `$(expr:X)` occurrences in `line`.
fn expand_inline_exprs(line: &str, syms: &HashMap<String, i64>) -> Result<String, String> {
    if !line.contains("$(") {
        return Ok(line.to_owned());
    }
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'$' && bytes[i + 1] == b'(' {
            let expr_start = i + 2;
            let mut depth = 1i32;
            let mut j = expr_start;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                if depth > 0 {
                    j += 1;
                }
            }
            if depth != 0 {
                return Err("unclosed '$(' in expression".to_string());
            }
            let inner = &line[expr_start..j];
            // Optional `:x` / `:X` format suffix when not part of ternary `? :`.
            let (expr_str, fmt_mode) = if !inner.contains('?') {
                if let Some(base) = inner.strip_suffix(":x") {
                    (base, 'x')
                } else if let Some(base) = inner.strip_suffix(":X") {
                    (base, 'X')
                } else {
                    (inner, 'd')
                }
            } else {
                (inner, 'd')
            };
            let val = eval_expr(expr_str, syms)?;
            match fmt_mode {
                'x' => out.push_str(&format!("{:x}", val as u64)),
                'X' => out.push_str(&format!("{:X}", val as u64)),
                _ => out.push_str(&val.to_string()),
            }
            i = j + 1;
        } else {
            let ch = line[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

fn split_directive(s: &str) -> (&str, &str) {
    let end = s
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(s.len());
    (&s[..end], s[end..].trim())
}

fn is_loop_open(dir: &str) -> bool {
    dir.eq_ignore_ascii_case(".rept")
        || dir.eq_ignore_ascii_case(".for")
        || dir.eq_ignore_ascii_case(".irp")
}

fn is_loop_close(dir: &str) -> bool {
    dir.eq_ignore_ascii_case(".endr")
        || dir.eq_ignore_ascii_case(".endrep")
        || dir.eq_ignore_ascii_case(".endfor")
}

impl<'a, F> Preprocessor<'a, F>
where
    F: FnMut(&str) -> Result<String, String>,
{
    fn collect_block(
        lines: &[(usize, String)],
        start_idx: usize,
        open_line: usize,
        is_macro: bool,
    ) -> Result<(Vec<(usize, String)>, usize), AsmError> {
        let mut body = Vec::new();
        let mut depth = 1usize;
        let mut idx = start_idx;
        while idx < lines.len() {
            let (lno, ref raw) = lines[idx];
            let s = strip_comment_respecting_quotes(raw);
            if s.starts_with('.') {
                let (dir, _) = split_directive(s);
                if is_macro {
                    if dir.eq_ignore_ascii_case(".macro") {
                        depth += 1;
                    } else if dir.eq_ignore_ascii_case(".endm")
                        || dir.eq_ignore_ascii_case(".endmacro")
                    {
                        depth -= 1;
                        if depth == 0 {
                            return Ok((body, idx + 1));
                        }
                    }
                } else if is_loop_open(dir) {
                    depth += 1;
                } else if is_loop_close(dir) {
                    depth -= 1;
                    if depth == 0 {
                        return Ok((body, idx + 1));
                    }
                }
            }
            body.push((lno, raw.clone()));
            idx += 1;
        }
        let what = if is_macro {
            ".macro without matching .endm"
        } else {
            "loop (.rept/.for/.irp) without matching .endr/.endfor"
        };
        Err(AsmError::new(open_line, what))
    }

    fn process_lines(&mut self, lines: &[(usize, String)]) -> Result<(), AsmError> {
        let mut cond_stack: Vec<CondFrame> = Vec::new();
        let mut idx = 0usize;

        while idx < lines.len() {
            let (line_no, ref raw_line) = lines[idx];
            let stripped = strip_comment_respecting_quotes(raw_line);
            let active = cond_stack.last().map_or(true, |f| f.cur_active);

            if stripped.starts_with('.') {
                let (dir, rest) = split_directive(stripped);

                // Conditional directives are ALWAYS parsed to keep nesting balanced.
                if dir.eq_ignore_ascii_case(".if")
                    || dir.eq_ignore_ascii_case(".ifdef")
                    || dir.eq_ignore_ascii_case(".ifndef")
                {
                    let cond_val = if !active {
                        false
                    } else if dir.eq_ignore_ascii_case(".if") {
                        let exp = expand_inline_exprs(rest, &self.symbols)
                            .map_err(|e| AsmError::new(line_no, e))?;
                        eval_expr(&exp, &self.symbols)
                            .map_err(|e| AsmError::new(line_no, e))?
                            != 0
                    } else if dir.eq_ignore_ascii_case(".ifdef") {
                        self.symbols.contains_key(rest) || self.macros.contains_key(rest)
                    } else {
                        !self.symbols.contains_key(rest) && !self.macros.contains_key(rest)
                    };
                    cond_stack.push(CondFrame {
                        parent_active: active,
                        branch_taken: active && cond_val,
                        cur_active: active && cond_val,
                        saw_else: false,
                    });
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".elif") {
                    let top = cond_stack.last_mut().ok_or_else(|| {
                        AsmError::new(line_no, ".elif without matching .if")
                    })?;
                    if top.saw_else {
                        return Err(AsmError::new(line_no, ".elif after .else"));
                    }
                    if top.parent_active && !top.branch_taken {
                        let exp = expand_inline_exprs(rest, &self.symbols)
                            .map_err(|e| AsmError::new(line_no, e))?;
                        let cond_val = eval_expr(&exp, &self.symbols)
                            .map_err(|e| AsmError::new(line_no, e))?
                            != 0;
                        top.cur_active = cond_val;
                        if cond_val {
                            top.branch_taken = true;
                        }
                    } else {
                        top.cur_active = false;
                    }
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".else") {
                    let top = cond_stack.last_mut().ok_or_else(|| {
                        AsmError::new(line_no, ".else without matching .if")
                    })?;
                    if top.saw_else {
                        return Err(AsmError::new(line_no, "duplicate .else"));
                    }
                    top.saw_else = true;
                    top.cur_active = top.parent_active && !top.branch_taken;
                    top.branch_taken = true;
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".endif") {
                    if cond_stack.pop().is_none() {
                        return Err(AsmError::new(line_no, ".endif without matching .if"));
                    }
                    idx += 1;
                    continue;
                }

                if !active {
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".equ") || dir.eq_ignore_ascii_case(".set") {
                    let args = split_args(rest);
                    if args.len() != 2 {
                        return Err(AsmError::new(
                            line_no,
                            format!("{dir} expects `NAME, EXPR`"),
                        ));
                    }
                    let name = &args[0];
                    if !is_valid_ident(name) {
                        return Err(AsmError::new(
                            line_no,
                            format!("invalid symbol name '{name}'"),
                        ));
                    }
                    let exp = expand_inline_exprs(&args[1], &self.symbols)
                        .map_err(|e| AsmError::new(line_no, e))?;
                    let val =
                        eval_expr(&exp, &self.symbols).map_err(|e| AsmError::new(line_no, e))?;
                    self.symbols.insert(name.clone(), val);
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".undef") {
                    if !is_valid_ident(rest) {
                        return Err(AsmError::new(
                            line_no,
                            format!("invalid symbol name '{rest}'"),
                        ));
                    }
                    self.symbols.remove(rest);
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".include") {
                    let path = rest
                        .strip_prefix('"')
                        .and_then(|s| s.strip_suffix('"'))
                        .or_else(|| rest.strip_prefix('<').and_then(|s| s.strip_suffix('>')))
                        .ok_or_else(|| {
                            AsmError::new(line_no, ".include expects a quoted path \"...\"")
                        })?;
                    if self.include_depth >= MAX_INCLUDE_DEPTH {
                        return Err(AsmError::new(
                            line_no,
                            format!("maximum .include depth ({MAX_INCLUDE_DEPTH}) exceeded"),
                        ));
                    }
                    let inc_src = (self.resolver)(path).map_err(|e| {
                        AsmError::new(line_no, format!(".include \"{path}\" failed: {e}"))
                    })?;
                    let inc_lines: Vec<(usize, String)> = inc_src
                        .lines()
                        .enumerate()
                        .map(|(i, l)| (i + 1, l.to_owned()))
                        .collect();
                    self.include_depth += 1;
                    let res = self.process_lines(&inc_lines);
                    self.include_depth -= 1;
                    res?;
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".macro") {
                    let mut parts = rest.splitn(2, |c: char| c.is_ascii_whitespace() || c == ',');
                    let mname = parts.next().unwrap_or("").trim();
                    if !is_valid_ident(mname) {
                        return Err(AsmError::new(
                            line_no,
                            format!("invalid macro name '{mname}'"),
                        ));
                    }
                    let param_str = parts.next().unwrap_or("").trim().trim_start_matches(',');
                    let mut params = Vec::new();
                    if !param_str.is_empty() {
                        for raw_p in split_args(param_str) {
                            if raw_p.is_empty() {
                                continue;
                            }
                            let (pname, default) = if let Some(eq) = raw_p.find('=') {
                                (
                                    raw_p[..eq].trim().to_owned(),
                                    Some(raw_p[eq + 1..].trim().to_owned()),
                                )
                            } else {
                                (raw_p, None)
                            };
                            if !is_valid_ident(&pname) {
                                return Err(AsmError::new(
                                    line_no,
                                    format!("invalid macro parameter '{pname}'"),
                                ));
                            }
                            params.push(MacroParam {
                                name: pname,
                                default,
                            });
                        }
                    }
                    let (body, next_idx) = Self::collect_block(lines, idx + 1, line_no, true)?;
                    self.macros
                        .insert(mname.to_owned(), MacroDef { params, body });
                    idx = next_idx;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".endm") || dir.eq_ignore_ascii_case(".endmacro") {
                    return Err(AsmError::new(line_no, ".endm without matching .macro"));
                }

                if dir.eq_ignore_ascii_case(".rept") {
                    let exp = expand_inline_exprs(rest, &self.symbols)
                        .map_err(|e| AsmError::new(line_no, e))?;
                    let count =
                        eval_expr(&exp, &self.symbols).map_err(|e| AsmError::new(line_no, e))?;
                    if !(0..=MAX_LOOP_ITERS).contains(&count) {
                        return Err(AsmError::new(
                            line_no,
                            format!(".rept count {count} out of range (0..={MAX_LOOP_ITERS})"),
                        ));
                    }
                    let (body, next_idx) = Self::collect_block(lines, idx + 1, line_no, false)?;
                    for _ in 0..count {
                        self.process_lines(&body)?;
                    }
                    idx = next_idx;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".for") {
                    let args = split_args(rest);
                    if args.len() != 3 && args.len() != 4 {
                        return Err(AsmError::new(
                            line_no,
                            ".for expects `VAR, START, END[, STEP]`",
                        ));
                    }
                    let var = &args[0];
                    if !is_valid_ident(var) {
                        return Err(AsmError::new(
                            line_no,
                            format!("invalid .for variable name '{var}'"),
                        ));
                    }
                    let start_s = expand_inline_exprs(&args[1], &self.symbols)
                        .map_err(|e| AsmError::new(line_no, e))?;
                    let end_s = expand_inline_exprs(&args[2], &self.symbols)
                        .map_err(|e| AsmError::new(line_no, e))?;
                    let start =
                        eval_expr(&start_s, &self.symbols).map_err(|e| AsmError::new(line_no, e))?;
                    let end =
                        eval_expr(&end_s, &self.symbols).map_err(|e| AsmError::new(line_no, e))?;
                    let step = if args.len() == 4 {
                        let step_s = expand_inline_exprs(&args[3], &self.symbols)
                            .map_err(|e| AsmError::new(line_no, e))?;
                        eval_expr(&step_s, &self.symbols).map_err(|e| AsmError::new(line_no, e))?
                    } else {
                        1
                    };
                    if step == 0 {
                        return Err(AsmError::new(line_no, ".for step cannot be 0"));
                    }
                    let (body, next_idx) = Self::collect_block(lines, idx + 1, line_no, false)?;
                    let prev = self.symbols.get(var).copied();
                    let mut cur = start;
                    let mut iters = 0i64;
                    while (step > 0 && cur < end) || (step < 0 && cur > end) {
                        if iters >= MAX_LOOP_ITERS {
                            return Err(AsmError::new(
                                line_no,
                                format!(".for exceeded {MAX_LOOP_ITERS} iterations"),
                            ));
                        }
                        self.symbols.insert(var.clone(), cur);
                        self.process_lines(&body)?;
                        cur = cur.wrapping_add(step);
                        iters += 1;
                    }
                    match prev {
                        Some(v) => {
                            self.symbols.insert(var.clone(), v);
                        }
                        None => {
                            self.symbols.remove(var);
                        }
                    }
                    idx = next_idx;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".irp") {
                    let args = split_args(rest);
                    if args.is_empty() {
                        return Err(AsmError::new(
                            line_no,
                            ".irp expects `VAR, item1, item2, ...`",
                        ));
                    }
                    let var = &args[0];
                    if !is_valid_ident(var) {
                        return Err(AsmError::new(
                            line_no,
                            format!("invalid .irp variable name '{var}'"),
                        ));
                    }
                    let (body, next_idx) = Self::collect_block(lines, idx + 1, line_no, false)?;
                    for item in &args[1..] {
                        let exp_item = expand_inline_exprs(item, &self.symbols)
                            .map_err(|e| AsmError::new(line_no, e))?;
                        let map = [(var.as_str(), exp_item.as_str())];
                        let inst_body: Vec<(usize, String)> = body
                            .iter()
                            .map(|(lno, l)| (*lno, substitute_params(l, &map, None)))
                            .collect();
                        self.process_lines(&inst_body)?;
                    }
                    idx = next_idx;
                    continue;
                }

                if is_loop_close(dir) {
                    return Err(AsmError::new(
                        line_no,
                        format!("{dir} without matching .rept/.for/.irp"),
                    ));
                }

                // Assembler metadata directive (`.arch`, `.lds`, `.wave64`, etc.): expand `$(...)` and emit.
                let expanded = expand_inline_exprs(stripped, &self.symbols)
                    .map_err(|e| AsmError::new(line_no, e))?;
                self.out.push_str(&expanded);
                self.out.push('\n');
                idx += 1;
                continue;
            }

            if !active {
                idx += 1;
                continue;
            }

            if stripped.is_empty() {
                idx += 1;
                continue;
            }

            // Expand inline `$(...)` before checking for macro invocation or emitting.
            let expanded = expand_inline_exprs(stripped, &self.symbols)
                .map_err(|e| AsmError::new(line_no, e))?;

            // Separate optional leading `label:` so `lbl: my_macro a, b` works cleanly.
            let mut work = expanded.as_str();
            if let Some(colon) = work.find(':') {
                let after_is_colon = work.as_bytes().get(colon + 1) == Some(&b':');
                let prefix = work[..colon].trim();
                if !after_is_colon && !prefix.contains(char::is_whitespace) && is_valid_ident(prefix)
                {
                    let tail = work[colon + 1..].trim();
                    if tail.is_empty() {
                        self.out.push_str(work);
                        self.out.push('\n');
                        idx += 1;
                        continue;
                    }
                    // Check if tail is a macro invocation; if so, emit label first.
                    let first_tok = tail
                        .split(|c: char| c.is_ascii_whitespace())
                        .next()
                        .unwrap_or("");
                    if self.macros.contains_key(first_tok) {
                        self.out.push_str(prefix);
                        self.out.push_str(":\n");
                        work = tail;
                    }
                }
            }

            // Check for macro invocation.
            let tok_end = work
                .find(|c: char| c.is_ascii_whitespace())
                .unwrap_or(work.len());
            let first_tok = &work[..tok_end];
            if let Some(mdef) = self.macros.get(first_tok).cloned() {
                if self.macro_depth >= MAX_MACRO_DEPTH {
                    return Err(AsmError::new(
                        line_no,
                        format!("maximum macro expansion depth ({MAX_MACRO_DEPTH}) exceeded"),
                    ));
                }
                let raw_args = split_args(work[tok_end..].trim());
                if raw_args.len() > mdef.params.len() {
                    return Err(AsmError::new(
                        line_no,
                        format!(
                            "macro '{first_tok}' expects at most {} arg(s), got {}",
                            mdef.params.len(),
                            raw_args.len()
                        ),
                    ));
                }
                let mut bound: Vec<(&str, String)> = Vec::with_capacity(mdef.params.len());
                for (pi, p) in mdef.params.iter().enumerate() {
                    if let Some(a) = raw_args.get(pi) {
                        bound.push((p.name.as_str(), a.clone()));
                    } else if let Some(ref def) = p.default {
                        let exp_def = expand_inline_exprs(def, &self.symbols)
                            .map_err(|e| AsmError::new(line_no, e))?;
                        bound.push((p.name.as_str(), exp_def));
                    } else {
                        return Err(AsmError::new(
                            line_no,
                            format!(
                                "macro '{first_tok}' missing required argument '{}' (#{})",
                                p.name,
                                pi + 1
                            ),
                        ));
                    }
                }
                let map_refs: Vec<(&str, &str)> =
                    bound.iter().map(|(k, v)| (*k, v.as_str())).collect();
                self.macro_counter += 1;
                let inv_id = self.macro_counter;
                let inst_body: Vec<(usize, String)> = mdef
                    .body
                    .iter()
                    .map(|(lno, l)| (*lno, substitute_params(l, &map_refs, Some(inv_id))))
                    .collect();
                self.macro_depth += 1;
                let res = self.process_lines(&inst_body);
                self.macro_depth -= 1;
                res?;
                idx += 1;
                continue;
            }

            // Plain instruction/label line.
            self.out.push_str(work);
            self.out.push('\n');
            idx += 1;
        }

        if !cond_stack.is_empty() {
            return Err(AsmError::new(
                lines.last().map_or(0, |l| l.0),
                ".if without matching .endif",
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble_with_includes;

    #[test]
    fn expr_precedence_and_ternary() {
        let mut syms = HashMap::new();
        syms.insert("A".into(), 16);
        syms.insert("B".into(), 4);
        assert_eq!(eval_expr("A + B * 2", &syms).unwrap(), 24);
        assert_eq!(eval_expr("(A + B) << 1", &syms).unwrap(), 40);
        assert_eq!(eval_expr("A == 16 ? 100 : 200", &syms).unwrap(), 100);
        assert_eq!(eval_expr("A != 16 ? 100 : 200", &syms).unwrap(), 200);
        assert_eq!(eval_expr("0x10 | 0b0101", &syms).unwrap(), 21);
        assert_eq!(eval_expr("!0 && (1 || 0)", &syms).unwrap(), 1);
    }

    #[test]
    fn for_and_inline_exprs() {
        let src = r#"
.arch gfx1201
.equ BASE, 80
.lds $(1024 * 16)
.for i, 0, 4, 2
    v_dual_mov_b32 v$(BASE + i), 0 :: v_dual_mov_b32 v$(BASE + i + 1), 0
.endr
    s_endpgm
"#;
        let out = preprocess(src).unwrap();
        assert!(out.contains(".lds 16384\n"));
        assert!(out.contains("v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v81, 0\n"));
        assert!(out.contains("v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v83, 0\n"));
        assert!(!out.contains("v84"));
        let bc = crate::assemble(src, None).unwrap();
        assert!(!bc.is_empty());
    }

    #[test]
    fn macro_with_defaults_local_labels_and_token_paste() {
        let src = r#"
.arch gfx1201
.macro zero_pair r0, r1=1
lbl_\@:
    v_mov_b32 v\r0(), 0
    v_mov_b32 v\r1, 0
    s_branch lbl_\@
.endm
    zero_pair 4, 5
    zero_pair 6
    s_endpgm
"#;
        let out = preprocess(src).unwrap();
        assert!(out.contains("lbl_1:\n"));
        assert!(out.contains("v_mov_b32 v4, 0\n"));
        assert!(out.contains("v_mov_b32 v5, 0\n"));
        assert!(out.contains("lbl_2:\n"));
        assert!(out.contains("v_mov_b32 v6, 0\n"));
        assert!(out.contains("v_mov_b32 v1, 0\n"));
        let bc = crate::assemble(src, None).unwrap();
        assert!(!bc.is_empty());
    }

    #[test]
    fn conditionals_and_includes() {
        let inc_body = r#"
.macro emit_op dst, src
.if USE_BF16
    v_add_nc_u32 \dst, 0x7fff, \src
.else
    v_cvt_pk_rtz_f16_f32 \dst, \src, \src
.endif
.endm
"#;
        let src = r#"
.arch gfx1201
.equ USE_BF16, 1
.include "helpers.inc"
    emit_op v2, v3
.set USE_BF16, 0
    emit_op v4, v5
    s_endpgm
"#;
        let out = preprocess_with_includes(src, |p| {
            if p == "helpers.inc" {
                Ok(inc_body.to_owned())
            } else {
                Err(format!("unknown include {p}"))
            }
        })
        .unwrap();
        assert!(out.contains("v_add_nc_u32 v2, 0x7fff, v3\n"));
        assert!(out.contains("v_cvt_pk_rtz_f16_f32 v4, v5, v5\n"));

        let bc = assemble_with_includes(src, None, |p| {
            if p == "helpers.inc" {
                Ok(inc_body.to_owned())
            } else {
                Err(format!("unknown include {p}"))
            }
        })
        .unwrap();
        assert!(!bc.is_empty());
    }

    #[test]
    fn irp_and_nested_rept() {
        let src = r#"
.arch gfx1201
.irp reg, v16, v17, v18
    v_add_f32 \reg, \reg, v0
.endr
.rept 2
    s_nop 0
.endr
    s_endpgm
"#;
        let out = preprocess(src).unwrap();
        assert!(out.contains("v_add_f32 v16, v16, v0\n"));
        assert!(out.contains("v_add_f32 v17, v17, v0\n"));
        assert!(out.contains("v_add_f32 v18, v18, v0\n"));
        assert_eq!(out.matches("s_nop 0").count(), 2);
    }

    #[test]
    fn hex_format_and_register_ranges() {
        let src = r#"
.arch gfx1201
.equ ACC, 80
.for k, 0, 2
    v_wmma_f32_16x16x16_bf16 v[$(ACC + k*8):$(ACC + k*8 + 7)], v[40:47], v[16:23], v[$(ACC + k*8):$(ACC + k*8 + 7)]
.endr
    s_mov_b32 s4, 0x$(0x7fff:x)
    s_endpgm
"#;
        let out = preprocess(src).unwrap();
        assert!(out.contains("v[80:87], v[40:47], v[16:23], v[80:87]"));
        assert!(out.contains("v[88:95], v[40:47], v[16:23], v[88:95]"));
        assert!(out.contains("s_mov_b32 s4, 0x7fff"));
        let bc = crate::assemble(src, None).unwrap();
        assert!(!bc.is_empty());
    }
}
