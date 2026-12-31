//! Macro assembler preprocessor for `spasm` assembly sources.
//!
//! Supports:
//! - `.equ NAME, EXPR` / `.set NAME, EXPR` / `.setstr NAME, VALUE` / `.undef NAME`
//! - `.vreserve START[, COUNT]` / `.valloc NAME, COUNT[, align=1, min=0]` / `.vfree NAME` / `.vreset`
//! - `.sreserve START[, COUNT]` / `.salloc NAME, COUNT[, align=auto, min=0]` / `.sfree NAME` / `.sreset`
//! - `.include "path"` (supports `$(STR)` interpolation, include-relative with fallback) and `.once`
//! - `.if EXPR` / `.ifdef NAME` / `.ifndef NAME` / `.ifeqs A, B` / `.ifnes A, B`
//!   `.elif` (or `.elseif`) / `.elifdef` / `.elifndef` / `.elifeqs` / `.elifnes` / `.else` / `.endif`
//! - `.error "msg"` / `.warning "msg"`
//! - `.macro NAME [p1[, p2[=default] ...]]` ... `.endm` (with `\param`, `\param()`, `\@`, and `name=val` kwargs)
//! - `.rept COUNT` ... `.endr`
//! - `.for VAR, START, END[, STEP]` ... `.endr` (or `.endfor`)
//! - `.rfor VAR, ctr=SREG, limit=EXPR|SREG[, start=0, step=1, unroll=1, max=EXPR, guard=0]`
//!   `[.rinit ... .rbody] ... [.rstep ...] [.rfini ...] .endrfor` (runtime / partially-unrolled loop)
//! - `.irp VAR, item1, item2, ...` ... `.endr`
//! - Inline integer expression evaluation `$(expr)` (and hex `$(expr:x)` / `$(expr:X)`)
//! - Automatic `__GFX11__` / `__GFX12__` symbols defined on `.arch gfx11*` / `.arch gfx12*`
//! - Full source-location tracking (`file:line` + include/macro expansion stack traces)

use crate::asm::{AsmError, SourceLoc};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

const MAX_INCLUDE_DEPTH: usize = 32;
const MAX_MACRO_DEPTH: usize = 64;
const MAX_LOOP_ITERS: i64 = 65536;

#[derive(Debug, Clone)]
struct SourceLine {
    file: Option<String>,
    line: usize,
    text: String,
}

#[derive(Debug, Clone)]
pub(crate) struct ExpandedOrigin {
    pub file: Option<String>,
    pub line: usize,
    pub trace: Vec<SourceLoc>,
}

pub(crate) struct PreprocessOutput<'a> {
    pub text: Cow<'a, str>,
    pub line_map: Option<Vec<ExpandedOrigin>>,
    #[allow(dead_code)]
    pub warnings: Vec<AsmError>,
}

#[derive(Debug, Clone)]
struct MacroParam {
    name: String,
    default: Option<String>,
}

#[derive(Debug, Clone)]
struct MacroDef {
    params: Vec<MacroParam>,
    body: Vec<SourceLine>,
}

#[derive(Debug, Clone, Copy)]
struct CondFrame {
    parent_active: bool,
    branch_taken: bool,
    cur_active: bool,
    saw_else: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegKind {
    Vgpr,
    Sgpr,
}

struct Preprocessor<'a, F> {
    symbols: HashMap<String, i64>,
    str_symbols: HashMap<String, String>,
    macros: HashMap<String, MacroDef>,
    once_files: HashSet<String>,
    vgpr_used: [bool; 256],
    sgpr_used: [bool; 106],
    reg_allocs: HashMap<String, (RegKind, usize, usize)>,
    resolver: &'a mut F,
    cur_file: Option<String>,
    call_stack: Vec<SourceLoc>,
    include_depth: usize,
    macro_depth: usize,
    macro_counter: u64,
    rfor_counter: u64,
    arch_gen: Option<u8>,
    out: String,
    line_map: Vec<ExpandedOrigin>,
    warnings: Vec<AsmError>,
    emit_warnings_stderr: bool,
}

fn is_if_open(dir: &str) -> bool {
    dir.eq_ignore_ascii_case(".if")
        || dir.eq_ignore_ascii_case(".ifdef")
        || dir.eq_ignore_ascii_case(".ifndef")
        || dir.eq_ignore_ascii_case(".ifeqs")
        || dir.eq_ignore_ascii_case(".ifnes")
}

fn is_elif_dir(dir: &str) -> bool {
    dir.eq_ignore_ascii_case(".elif")
        || dir.eq_ignore_ascii_case(".elseif")
        || dir.eq_ignore_ascii_case(".elifdef")
        || dir.eq_ignore_ascii_case(".elseifdef")
        || dir.eq_ignore_ascii_case(".elifndef")
        || dir.eq_ignore_ascii_case(".elseifndef")
        || dir.eq_ignore_ascii_case(".elifeqs")
        || dir.eq_ignore_ascii_case(".elseifeqs")
        || dir.eq_ignore_ascii_case(".elifnes")
        || dir.eq_ignore_ascii_case(".elseifnes")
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
            || dir.eq_ignore_ascii_case(".once")
            || dir.eq_ignore_ascii_case(".error")
            || dir.eq_ignore_ascii_case(".warning")
            || dir.eq_ignore_ascii_case(".macro")
            || dir.eq_ignore_ascii_case(".endm")
            || dir.eq_ignore_ascii_case(".endmacro")
            || dir.eq_ignore_ascii_case(".rept")
            || dir.eq_ignore_ascii_case(".for")
            || dir.eq_ignore_ascii_case(".rfor")
            || dir.eq_ignore_ascii_case(".rinit")
            || dir.eq_ignore_ascii_case(".rbody")
            || dir.eq_ignore_ascii_case(".rstep")
            || dir.eq_ignore_ascii_case(".rfini")
            || dir.eq_ignore_ascii_case(".endrfor")
            || dir.eq_ignore_ascii_case(".irp")
            || dir.eq_ignore_ascii_case(".endr")
            || dir.eq_ignore_ascii_case(".endrep")
            || dir.eq_ignore_ascii_case(".endfor")
            || dir.eq_ignore_ascii_case(".equ")
            || dir.eq_ignore_ascii_case(".set")
            || dir.eq_ignore_ascii_case(".setstr")
            || dir.eq_ignore_ascii_case(".undef")
            || dir.eq_ignore_ascii_case(".vreserve")
            || dir.eq_ignore_ascii_case(".sreserve")
            || dir.eq_ignore_ascii_case(".valloc")
            || dir.eq_ignore_ascii_case(".salloc")
            || dir.eq_ignore_ascii_case(".vfree")
            || dir.eq_ignore_ascii_case(".sfree")
            || dir.eq_ignore_ascii_case(".vreset")
            || dir.eq_ignore_ascii_case(".sreset")
            || is_if_open(dir)
            || is_elif_dir(dir)
            || dir.eq_ignore_ascii_case(".else")
            || dir.eq_ignore_ascii_case(".endif")
        {
            return true;
        }
    }
    false
}

/// Parse comma- or semicolon-separated `KEY=VAL` (or bare `KEY` => `1`) define specifications.
pub fn parse_defines(spec: &str) -> Result<Vec<(String, String)>, AsmError> {
    let mut out = Vec::new();
    let bytes = spec.as_bytes();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut push_item = |raw: &str| -> Result<(), AsmError> {
        let item = raw.trim();
        if item.is_empty() {
            return Ok(());
        }
        let (k, v) = if let Some((lhs, rhs)) = item.split_once('=') {
            (lhs.trim(), rhs.trim())
        } else {
            (item, "1")
        };
        if !is_valid_ident(k) {
            return Err(AsmError::new(
                0,
                format!("invalid define name '{k}' in defines string"),
            ));
        }
        out.push((k.to_owned(), v.to_owned()));
        Ok(())
    };

    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' | b';' if !in_quotes => {
                push_item(&spec[start..idx])?;
                start = idx + 1;
            }
            _ => {}
        }
    }
    push_item(&spec[start..])?;
    Ok(out)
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
    preprocess_with_options(source, &[], &mut resolver)
}

/// Preprocess `source` with external `defines` (`(name, value)`) and an `.include` resolver.
pub fn preprocess_with_options<F>(
    source: &str,
    defines: &[(String, String)],
    mut resolver: F,
) -> Result<String, AsmError>
where
    F: FnMut(&str) -> Result<String, String>,
{
    match preprocess_with_map_and_defines(source, defines, &mut resolver)?.text {
        Cow::Borrowed(s) => Ok(s.to_owned()),
        Cow::Owned(s) => Ok(s),
    }
}

pub(crate) fn preprocess_with_map_and_defines<'a, F>(
    source: &'a str,
    defines: &[(String, String)],
    resolver: &mut F,
) -> Result<PreprocessOutput<'a>, AsmError>
where
    F: FnMut(&str) -> Result<String, String>,
{
    preprocess_internal(source, defines, resolver, true)
}

fn preprocess_internal<'a, F>(
    source: &'a str,
    defines: &[(String, String)],
    resolver: &mut F,
    emit_warnings_stderr: bool,
) -> Result<PreprocessOutput<'a>, AsmError>
where
    F: FnMut(&str) -> Result<String, String>,
{
    if defines.is_empty() && !needs_preprocessing(source) {
        return Ok(PreprocessOutput {
            text: Cow::Borrowed(source),
            line_map: None,
            warnings: Vec::new(),
        });
    }
    let lines: Vec<SourceLine> = source
        .lines()
        .enumerate()
        .map(|(i, l)| SourceLine {
            file: None,
            line: i + 1,
            text: l.to_owned(),
        })
        .collect();
    let mut pp = Preprocessor {
        symbols: HashMap::new(),
        str_symbols: HashMap::new(),
        macros: HashMap::new(),
        once_files: HashSet::new(),
        vgpr_used: [false; 256],
        sgpr_used: [false; 106],
        reg_allocs: HashMap::new(),
        resolver,
        cur_file: None,
        call_stack: Vec::new(),
        include_depth: 0,
        macro_depth: 0,
        macro_counter: 0,
        rfor_counter: 0,
        arch_gen: None,
        out: String::with_capacity(source.len()),
        line_map: Vec::with_capacity(lines.len()),
        warnings: Vec::new(),
        emit_warnings_stderr,
    };
    for (k, v) in defines {
        let trimmed = v.trim();
        let was_quoted =
            trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"');
        let unq = unquote_opt(trimmed);
        if !was_quoted {
            if let Ok(num) = ExprParser::new(unq, &pp.symbols).parse_all() {
                pp.str_symbols.remove(k);
                pp.symbols.insert(k.clone(), num);
                continue;
            }
        }
        pp.symbols.remove(k);
        pp.str_symbols.insert(k.clone(), unq.to_owned());
    }
    pp.process_lines(&lines)?;
    Ok(PreprocessOutput {
        text: Cow::Owned(pp.out),
        line_map: Some(pp.line_map),
        warnings: pp.warnings,
    })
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

fn unquote_opt(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn normalize_path(path: &str) -> String {
    let leading_slash = path.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(&last) = parts.last() {
                    if last != ".." {
                        parts.pop();
                        continue;
                    }
                }
                if !leading_slash {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let joined = parts.join("/");
    if leading_slash {
        format!("/{joined}")
    } else {
        joined
    }
}

fn join_relative_include(cur_file: Option<&str>, req: &str) -> Option<String> {
    if req.starts_with('/') {
        return None;
    }
    let cur = cur_file?;
    let slash = cur.rfind('/')?;
    let parent = &cur[..slash];
    let combined = format!("{parent}/{req}");
    Some(normalize_path(&combined))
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

/// Detect top-level keyword argument `name=value` (ignoring `==`, `!=`, `<=`, `>=`, and nested parens/brackets/quotes).
fn split_kwarg(arg: &str) -> Option<(&str, &str)> {
    let bytes = arg.as_bytes();
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b'(' if !in_quotes => paren += 1,
            b')' if !in_quotes => paren -= 1,
            b'[' if !in_quotes => bracket += 1,
            b']' if !in_quotes => bracket -= 1,
            b'=' if !in_quotes && paren == 0 && bracket == 0 => {
                let prev = if i > 0 { Some(bytes[i - 1]) } else { None };
                let next = bytes.get(i + 1).copied();
                if matches!(prev, Some(b'!' | b'<' | b'>' | b'=')) || next == Some(b'=') {
                    i += 1;
                    continue;
                }
                let lhs = arg[..i].trim();
                let rhs = arg[i + 1..].trim();
                if is_valid_ident(lhs) {
                    return Some((lhs, rhs));
                }
                return None;
            }
            _ => {}
        }
        i += 1;
    }
    None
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

fn is_amdgpu_reg_or_keyword(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "vcc"
            | "vcc_lo"
            | "vcc_hi"
            | "exec"
            | "exec_lo"
            | "exec_hi"
            | "scc"
            | "m0"
            | "null"
            | "off"
            | "clamp"
            | "dlc"
            | "glc"
            | "slc"
            | "nt"
            | "tfe"
            | "lwe"
            | "unorm"
            | "da"
            | "r128"
            | "a16"
            | "d16"
            | "shared_base"
            | "shared_limit"
            | "private_base"
            | "private_limit"
            | "execz"
            | "vccz"
    ) {
        return true;
    }
    let bytes = lower.as_bytes();
    if bytes.len() >= 2
        && matches!(bytes[0], b'v' | b's' | b'a')
        && bytes[1..].iter().all(u8::is_ascii_digit)
    {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("ttmp") {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    false
}

fn is_numeric_modifier_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "offset"
            | "offset0"
            | "offset1"
            | "row_xmask"
            | "row_shr"
            | "row_shl"
            | "row_ror"
            | "row_bcast"
            | "row_mask"
            | "bank_mask"
            | "bound_ctrl"
            | "fi"
            | "omod"
            | "dmask"
            | "waitcnt"
    )
}

fn resolve_bare_sym_token(tok: &str, syms: &HashMap<String, i64>) -> Option<String> {
    if let Some(rest) = tok.strip_prefix('-') {
        if is_valid_ident(rest) && !is_amdgpu_reg_or_keyword(rest) {
            if let Some(&v) = syms.get(rest) {
                return Some(v.wrapping_neg().to_string());
            }
        }
        return None;
    }
    if is_valid_ident(tok) && !is_amdgpu_reg_or_keyword(tok) {
        if let Some(&v) = syms.get(tok) {
            return Some(v.to_string());
        }
    }
    None
}

fn substitute_bare_symbols_in_directive(line: &str, syms: &HashMap<String, i64>) -> String {
    if syms.is_empty() {
        return line.to_owned();
    }
    let (dir, rest) = split_directive(line);
    if !matches!(
        dir.to_ascii_lowercase().as_str(),
        ".lds" | ".kernarg" | ".kernarg_size" | ".wg_dims" | ".tid_dims"
    ) {
        return line.to_owned();
    }
    if let Some(val) = resolve_bare_sym_token(rest, syms) {
        format!("{dir} {val}")
    } else {
        line.to_owned()
    }
}

fn substitute_bare_symbols_single_inst(inst: &str, syms: &HashMap<String, i64>) -> String {
    let inst = inst.trim();
    let Some(ws_idx) = inst.find(|c: char| c.is_ascii_whitespace()) else {
        return inst.to_owned();
    };
    let mnem = &inst[..ws_idx];
    let lower_mnem = mnem.to_ascii_lowercase();
    // Never replace branch target labels.
    if lower_mnem.contains("branch") || lower_mnem.starts_with("s_call") {
        return inst.to_owned();
    }
    let sep_end = inst[ws_idx..]
        .find(|c: char| !c.is_ascii_whitespace())
        .map_or(inst.len(), |off| ws_idx + off);
    let prefix = &inst[..sep_end];
    let rest = &inst[sep_end..];
    if rest.is_empty() {
        return inst.to_owned();
    }

    let mut out = String::with_capacity(inst.len());
    out.push_str(prefix);

    // Walk rest, splitting tokens by `,` and whitespace while preserving punctuation/spacing.
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    let mut changed = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            out.push(b as char);
            i += 1;
            continue;
        }
        // Read a contiguous non-whitespace, non-comma token (keeping balanced brackets/parens).
        let start = i;
        let mut depth = 0i32;
        while i < bytes.len() {
            match bytes[i] {
                b'(' | b'[' => {
                    depth += 1;
                    i += 1;
                }
                b')' | b']' => {
                    depth -= 1;
                    i += 1;
                }
                c if depth == 0 && (c.is_ascii_whitespace() || c == b',') => break,
                _ => i += 1,
            }
        }
        let tok = &rest[start..i];
        if let Some(colon) = tok.find(':') {
            let key = &tok[..colon];
            let val = &tok[colon + 1..];
            if is_numeric_modifier_key(key) {
                if let Some(rep) = resolve_bare_sym_token(val, syms) {
                    out.push_str(key);
                    out.push(':');
                    out.push_str(&rep);
                    changed = true;
                    continue;
                }
            }
            out.push_str(tok);
        } else if let Some(rep) = resolve_bare_sym_token(tok, syms) {
            out.push_str(&rep);
            changed = true;
        } else {
            out.push_str(tok);
        }
    }

    if changed {
        out
    } else {
        inst.to_owned()
    }
}

fn substitute_bare_symbols_in_inst(line: &str, syms: &HashMap<String, i64>) -> String {
    if syms.is_empty() {
        return line.to_owned();
    }
    if let Some((lhs, rhs)) = line.split_once("::") {
        let l = substitute_bare_symbols_single_inst(lhs, syms);
        let r = substitute_bare_symbols_single_inst(rhs, syms);
        format!("{l} :: {r}")
    } else {
        substitute_bare_symbols_single_inst(line, syms)
    }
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

/// Expand all `$(expr)`, `$(expr:x)` / `$(expr:X)`, and `$(STR_SYM)` occurrences in `line`.
fn expand_inline_exprs(
    line: &str,
    syms: &HashMap<String, i64>,
    str_syms: &HashMap<String, String>,
) -> Result<String, String> {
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
            let inner_trim = inner.trim();
            if let Some(sval) = str_syms.get(inner_trim) {
                out.push_str(sval);
                i = j + 1;
                continue;
            }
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

fn eval_str_eq(
    rest: &str,
    syms: &HashMap<String, i64>,
    str_syms: &HashMap<String, String>,
) -> Result<bool, String> {
    let args = split_args(rest);
    if args.len() != 2 {
        return Err(format!(
            "string conditional expects 2 comma-separated arguments, got {}",
            args.len()
        ));
    }
    let lhs = expand_inline_exprs(&args[0], syms, str_syms)?;
    let rhs = expand_inline_exprs(&args[1], syms, str_syms)?;
    Ok(unquote_opt(&lhs) == unquote_opt(&rhs))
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

fn is_sgpr_name(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 2 || !(b[0] == b's' || b[0] == b'S') {
        return false;
    }
    b[1..].iter().all(|c| c.is_ascii_digit()) && s[1..].parse::<u32>().is_ok_and(|n| n <= 127)
}

enum RforLimit {
    Const(i64),
    Sgpr(String),
}

struct RforSections {
    init: Vec<SourceLine>,
    body: Vec<SourceLine>,
    step: Vec<SourceLine>,
    fini: Vec<SourceLine>,
}

impl<'a, F> Preprocessor<'a, F>
where
    F: FnMut(&str) -> Result<String, String>,
{
    fn make_error(&self, src: &SourceLine, msg: impl Into<String>) -> AsmError {
        AsmError::with_origin(src.file.clone(), src.line, msg, self.call_stack.clone())
    }

    fn emit_line(&mut self, src: &SourceLine, text: &str) {
        self.out.push_str(text);
        self.out.push('\n');
        self.line_map.push(ExpandedOrigin {
            file: src.file.clone(),
            line: src.line,
            trace: self.call_stack.clone(),
        });
    }

    fn expand_inline(&self, s: &str) -> Result<String, String> {
        expand_inline_exprs(s, &self.symbols, &self.str_symbols)
    }

    fn eval_int(&self, src: &SourceLine, s: &str) -> Result<i64, AsmError> {
        let exp = self.expand_inline(s).map_err(|e| self.make_error(src, e))?;
        eval_expr(&exp, &self.symbols).map_err(|e| self.make_error(src, e))
    }

    fn handle_reg_reserve(
        &mut self,
        src: &SourceLine,
        kind: RegKind,
        rest: &str,
    ) -> Result<(), AsmError> {
        let dir = if kind == RegKind::Vgpr { ".vreserve" } else { ".sreserve" };
        let limit = if kind == RegKind::Vgpr { 256usize } else { 106usize };
        let args = split_args(rest);
        if args.is_empty() || args.len() > 2 {
            return Err(self.make_error(src, format!("{dir} expects `START[, COUNT]`")));
        }
        let start = self.eval_int(src, &args[0])?;
        let count = if args.len() == 2 {
            self.eval_int(src, &args[1])?
        } else {
            1
        };
        if start < 0 || count < 0 || (start as usize) + (count as usize) > limit {
            return Err(self.make_error(
                src,
                format!("{dir} range [{start}..{}) out of bounds (0..{limit})", start + count),
            ));
        }
        let table: &mut [bool] = match kind {
            RegKind::Vgpr => &mut self.vgpr_used,
            RegKind::Sgpr => &mut self.sgpr_used,
        };
        for r in (start as usize)..((start + count) as usize) {
            table[r] = true;
        }
        Ok(())
    }

    fn handle_reg_alloc(
        &mut self,
        src: &SourceLine,
        kind: RegKind,
        rest: &str,
    ) -> Result<(), AsmError> {
        let dir = if kind == RegKind::Vgpr { ".valloc" } else { ".salloc" };
        let limit = if kind == RegKind::Vgpr { 256usize } else { 106usize };
        let args = split_args(rest);
        if args.is_empty() {
            return Err(self.make_error(
                src,
                format!("{dir} expects `NAME[, COUNT[, align=ALIGN, min=MIN]]`"),
            ));
        }
        let name = args[0].clone();
        if !is_valid_ident(&name) {
            return Err(self.make_error(src, format!("invalid {dir} name '{name}'")));
        }
        if self.reg_allocs.contains_key(&name) {
            return Err(self.make_error(
                src,
                format!("{dir} '{name}' is already allocated (call .vfree/.sfree first)"),
            ));
        }
        let mut count_opt: Option<i64> = None;
        let mut align_opt: Option<i64> = None;
        let mut min_opt: Option<i64> = None;
        let mut saw_kw = false;
        let mut pos = 0usize;
        for a in &args[1..] {
            if let Some((k, v)) = split_kwarg(a) {
                saw_kw = true;
                let val = self.eval_int(src, v)?;
                match k.to_ascii_lowercase().as_str() {
                    "count" => count_opt = Some(val),
                    "align" => align_opt = Some(val),
                    "min" => min_opt = Some(val),
                    _ => {
                        return Err(self.make_error(
                            src,
                            format!("unknown {dir} argument '{k}' (expected count/align/min)"),
                        ));
                    }
                }
            } else {
                if saw_kw {
                    return Err(self.make_error(
                        src,
                        format!("{dir} positional argument cannot follow keyword argument"),
                    ));
                }
                let val = self.eval_int(src, a)?;
                match pos {
                    0 => count_opt = Some(val),
                    1 => align_opt = Some(val),
                    2 => min_opt = Some(val),
                    _ => return Err(self.make_error(src, format!("too many arguments to {dir}"))),
                }
                pos += 1;
            }
        }
        let count = count_opt.unwrap_or(1);
        if count <= 0 || (count as usize) > limit {
            return Err(self.make_error(src, format!("{dir} count {count} out of range (1..={limit})")));
        }
        let count_u = count as usize;
        let default_align = if kind == RegKind::Sgpr {
            if count_u >= 4 && count_u % 4 == 0 {
                4
            } else if count_u == 2 {
                2
            } else {
                1
            }
        } else {
            1
        };
        let align = align_opt.unwrap_or(default_align);
        if align <= 0 {
            return Err(self.make_error(src, format!("{dir} align must be > 0, got {align}")));
        }
        let align_u = align as usize;
        let min_r = min_opt.unwrap_or(0);
        if min_r < 0 || (min_r as usize) >= limit {
            return Err(self.make_error(src, format!("{dir} min {min_r} out of range")));
        }
        let mut base = ((min_r as usize) + align_u - 1) / align_u * align_u;
        let found = {
            let table: &[bool] = match kind {
                RegKind::Vgpr => &self.vgpr_used,
                RegKind::Sgpr => &self.sgpr_used,
            };
            let mut found = None;
            while base + count_u <= limit {
                if table[base..base + count_u].iter().all(|&used| !used) {
                    found = Some(base);
                    break;
                }
                base += align_u;
            }
            found
        };
        let base = found.ok_or_else(|| {
            self.make_error(
                src,
                format!("{dir} '{name}': no {count_u} contiguous free registers (align={align_u}, min={min_r})"),
            )
        })?;
        let table: &mut [bool] = match kind {
            RegKind::Vgpr => &mut self.vgpr_used,
            RegKind::Sgpr => &mut self.sgpr_used,
        };
        for r in base..base + count_u {
            table[r] = true;
        }
        self.reg_allocs.insert(name.clone(), (kind, base, count_u));
        self.symbols.insert(name, base as i64);
        Ok(())
    }

    fn handle_reg_free(
        &mut self,
        src: &SourceLine,
        kind: RegKind,
        rest: &str,
    ) -> Result<(), AsmError> {
        let dir = if kind == RegKind::Vgpr { ".vfree" } else { ".sfree" };
        let args = split_args(rest);
        if args.is_empty() {
            return Err(self.make_error(src, format!("{dir} expects `NAME[, NAME2, ...]`")));
        }
        for name in args {
            let Some(&(akind, base, count)) = self.reg_allocs.get(&name) else {
                return Err(self.make_error(
                    src,
                    format!("{dir}: '{name}' is not an active register allocation"),
                ));
            };
            if akind != kind {
                return Err(self.make_error(
                    src,
                    format!("{dir}: '{name}' was allocated with the opposite register class"),
                ));
            }
            let table: &mut [bool] = match kind {
                RegKind::Vgpr => &mut self.vgpr_used,
                RegKind::Sgpr => &mut self.sgpr_used,
            };
            for r in base..base + count {
                table[r] = false;
            }
            self.reg_allocs.remove(&name);
            self.symbols.remove(&name);
        }
        Ok(())
    }

    fn eval_cond(&self, src: &SourceLine, dir: &str, rest: &str) -> Result<bool, AsmError> {
        let lower = dir.to_ascii_lowercase();
        match lower.as_str() {
            ".if" | ".elif" | ".elseif" => {
                let exp = self
                    .expand_inline(rest)
                    .map_err(|e| self.make_error(src, e))?;
                let v = eval_expr(&exp, &self.symbols).map_err(|e| self.make_error(src, e))?;
                Ok(v != 0)
            }
            ".ifdef" | ".elifdef" | ".elseifdef" => Ok(self.symbols.contains_key(rest)
                || self.str_symbols.contains_key(rest)
                || self.macros.contains_key(rest)),
            ".ifndef" | ".elifndef" | ".elseifndef" => Ok(!self.symbols.contains_key(rest)
                && !self.str_symbols.contains_key(rest)
                && !self.macros.contains_key(rest)),
            ".ifeqs" | ".elifeqs" | ".elseifeqs" => {
                eval_str_eq(rest, &self.symbols, &self.str_symbols)
                    .map_err(|e| self.make_error(src, e))
            }
            ".ifnes" | ".elifnes" | ".elseifnes" => {
                eval_str_eq(rest, &self.symbols, &self.str_symbols)
                    .map(|eq| !eq)
                    .map_err(|e| self.make_error(src, e))
            }
            _ => Err(self.make_error(src, format!("unknown conditional directive '{dir}'"))),
        }
    }

    fn collect_block(
        &self,
        lines: &[SourceLine],
        start_idx: usize,
        open_src: &SourceLine,
        is_macro: bool,
    ) -> Result<(Vec<SourceLine>, usize), AsmError> {
        let mut body = Vec::new();
        let mut depth = 1usize;
        let mut idx = start_idx;
        while idx < lines.len() {
            let sl = &lines[idx];
            let s = strip_comment_respecting_quotes(&sl.text);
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
            body.push(sl.clone());
            idx += 1;
        }
        let what = if is_macro {
            ".macro without matching .endm"
        } else {
            "loop (.rept/.for/.irp) without matching .endr/.endfor"
        };
        Err(self.make_error(open_src, what))
    }

    fn s_add_mnemonic(&self) -> &'static str {
        if self.arch_gen == Some(11) {
            "s_add_u32"
        } else {
            "s_add_co_u32"
        }
    }

    fn collect_rfor_sections(
        &self,
        lines: &[SourceLine],
        start_idx: usize,
        open_src: &SourceLine,
    ) -> Result<(RforSections, usize), AsmError> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Sec {
            DefaultBody,
            Init,
            Body,
            Step,
            Fini,
        }
        let mut secs = RforSections {
            init: Vec::new(),
            body: Vec::new(),
            step: Vec::new(),
            fini: Vec::new(),
        };
        let mut cur = Sec::DefaultBody;
        let mut saw_init = false;
        let mut saw_body = false;
        let mut saw_step = false;
        let mut saw_fini = false;
        let mut depth = 1usize;
        let mut idx = start_idx;

        while idx < lines.len() {
            let sl = &lines[idx];
            let s = strip_comment_respecting_quotes(&sl.text);
            if s.starts_with('.') {
                let (dir, _) = split_directive(s);
                if dir.eq_ignore_ascii_case(".rfor") {
                    depth += 1;
                } else if dir.eq_ignore_ascii_case(".endrfor") {
                    depth -= 1;
                    if depth == 0 {
                        return Ok((secs, idx + 1));
                    }
                } else if depth == 1 {
                    if dir.eq_ignore_ascii_case(".rinit") {
                        if saw_init || saw_body || saw_step || saw_fini || !secs.body.is_empty() {
                            return Err(self.make_error(
                                sl,
                                ".rinit must appear at the start of .rfor before body/.rstep/.rfini",
                            ));
                        }
                        saw_init = true;
                        cur = Sec::Init;
                        idx += 1;
                        continue;
                    } else if dir.eq_ignore_ascii_case(".rbody") {
                        if saw_body || saw_step || saw_fini {
                            return Err(self.make_error(
                                sl,
                                "duplicate or misplaced .rbody inside .rfor",
                            ));
                        }
                        saw_body = true;
                        cur = Sec::Body;
                        idx += 1;
                        continue;
                    } else if dir.eq_ignore_ascii_case(".rstep") {
                        if saw_step || saw_fini {
                            return Err(self.make_error(
                                sl,
                                "duplicate or misplaced .rstep inside .rfor",
                            ));
                        }
                        saw_step = true;
                        cur = Sec::Step;
                        idx += 1;
                        continue;
                    } else if dir.eq_ignore_ascii_case(".rfini") {
                        if saw_fini {
                            return Err(self.make_error(sl, "duplicate .rfini inside .rfor"));
                        }
                        saw_fini = true;
                        cur = Sec::Fini;
                        idx += 1;
                        continue;
                    }
                }
            }
            match cur {
                Sec::DefaultBody | Sec::Body => secs.body.push(sl.clone()),
                Sec::Init => secs.init.push(sl.clone()),
                Sec::Step => secs.step.push(sl.clone()),
                Sec::Fini => secs.fini.push(sl.clone()),
            }
            idx += 1;
        }
        Err(self.make_error(open_src, ".rfor without matching .endrfor"))
    }

    fn process_lines(&mut self, lines: &[SourceLine]) -> Result<(), AsmError> {
        let mut cond_stack: Vec<CondFrame> = Vec::new();
        let mut idx = 0usize;

        while idx < lines.len() {
            let src_line = &lines[idx];
            let stripped = strip_comment_respecting_quotes(&src_line.text);
            let active = cond_stack.last().map_or(true, |f| f.cur_active);

            if stripped.starts_with('.') {
                let (dir, rest) = split_directive(stripped);

                // Conditional directives are ALWAYS parsed to keep nesting balanced.
                if is_if_open(dir) {
                    let cond_val = if !active {
                        false
                    } else {
                        self.eval_cond(src_line, dir, rest)?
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

                if is_elif_dir(dir) {
                    let (parent_active, branch_taken, saw_else) = {
                        let top = cond_stack.last().ok_or_else(|| {
                            self.make_error(src_line, format!("{dir} without matching .if"))
                        })?;
                        (top.parent_active, top.branch_taken, top.saw_else)
                    };
                    if saw_else {
                        return Err(self.make_error(src_line, format!("{dir} after .else")));
                    }
                    let cond_val = if parent_active && !branch_taken {
                        self.eval_cond(src_line, dir, rest)?
                    } else {
                        false
                    };
                    let top = cond_stack.last_mut().unwrap();
                    top.cur_active = cond_val;
                    if cond_val {
                        top.branch_taken = true;
                    }
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".else") {
                    let top = cond_stack.last_mut().ok_or_else(|| {
                        self.make_error(src_line, ".else without matching .if")
                    })?;
                    if top.saw_else {
                        return Err(self.make_error(src_line, "duplicate .else"));
                    }
                    top.saw_else = true;
                    top.cur_active = top.parent_active && !top.branch_taken;
                    top.branch_taken = true;
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".endif") {
                    if cond_stack.pop().is_none() {
                        return Err(self.make_error(src_line, ".endif without matching .if"));
                    }
                    idx += 1;
                    continue;
                }

                if !active {
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".once") {
                    if let Some(ref f) = self.cur_file {
                        self.once_files.insert(normalize_path(f));
                    }
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".error") {
                    let exp = self
                        .expand_inline(rest)
                        .map_err(|e| self.make_error(src_line, e))?;
                    let msg = unquote_opt(&exp);
                    let text = if msg.is_empty() {
                        ".error directive triggered".to_owned()
                    } else {
                        msg.to_owned()
                    };
                    return Err(self.make_error(src_line, text));
                }

                if dir.eq_ignore_ascii_case(".warning") {
                    let exp = self
                        .expand_inline(rest)
                        .map_err(|e| self.make_error(src_line, e))?;
                    let msg = unquote_opt(&exp);
                    let w = self.make_error(
                        src_line,
                        if msg.is_empty() {
                            ".warning directive".to_owned()
                        } else {
                            msg.to_owned()
                        },
                    );
                    if self.emit_warnings_stderr {
                        eprintln!("warning: {w}");
                    }
                    self.warnings.push(w);
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".equ") || dir.eq_ignore_ascii_case(".set") {
                    let args = split_args(rest);
                    if args.len() != 2 {
                        return Err(
                            self.make_error(src_line, format!("{dir} expects `NAME, EXPR`"))
                        );
                    }
                    let name = &args[0];
                    if !is_valid_ident(name) {
                        return Err(
                            self.make_error(src_line, format!("invalid symbol name '{name}'"))
                        );
                    }
                    let exp = self
                        .expand_inline(&args[1])
                        .map_err(|e| self.make_error(src_line, e))?;
                    let val = eval_expr(&exp, &self.symbols)
                        .map_err(|e| self.make_error(src_line, e))?;
                    self.symbols.insert(name.clone(), val);
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".setstr") {
                    let args = split_args(rest);
                    if args.len() != 2 {
                        return Err(
                            self.make_error(src_line, ".setstr expects `NAME, VALUE`")
                        );
                    }
                    let name = &args[0];
                    if !is_valid_ident(name) {
                        return Err(
                            self.make_error(src_line, format!("invalid string symbol name '{name}'"))
                        );
                    }
                    let exp = self
                        .expand_inline(&args[1])
                        .map_err(|e| self.make_error(src_line, e))?;
                    self.str_symbols
                        .insert(name.clone(), unquote_opt(&exp).to_owned());
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".undef") {
                    if !is_valid_ident(rest) {
                        return Err(
                            self.make_error(src_line, format!("invalid symbol name '{rest}'"))
                        );
                    }
                    self.symbols.remove(rest);
                    self.str_symbols.remove(rest);
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".vreserve") {
                    self.handle_reg_reserve(src_line, RegKind::Vgpr, rest)?;
                    idx += 1;
                    continue;
                }
                if dir.eq_ignore_ascii_case(".sreserve") {
                    self.handle_reg_reserve(src_line, RegKind::Sgpr, rest)?;
                    idx += 1;
                    continue;
                }
                if dir.eq_ignore_ascii_case(".valloc") {
                    self.handle_reg_alloc(src_line, RegKind::Vgpr, rest)?;
                    idx += 1;
                    continue;
                }
                if dir.eq_ignore_ascii_case(".salloc") {
                    self.handle_reg_alloc(src_line, RegKind::Sgpr, rest)?;
                    idx += 1;
                    continue;
                }
                if dir.eq_ignore_ascii_case(".vfree") {
                    self.handle_reg_free(src_line, RegKind::Vgpr, rest)?;
                    idx += 1;
                    continue;
                }
                if dir.eq_ignore_ascii_case(".sfree") {
                    self.handle_reg_free(src_line, RegKind::Sgpr, rest)?;
                    idx += 1;
                    continue;
                }
                if dir.eq_ignore_ascii_case(".vreset") {
                    self.vgpr_used = [false; 256];
                    self.reg_allocs.retain(|k, &mut (kind, _, _)| {
                        if kind == RegKind::Vgpr {
                            self.symbols.remove(k);
                            false
                        } else {
                            true
                        }
                    });
                    idx += 1;
                    continue;
                }
                if dir.eq_ignore_ascii_case(".sreset") {
                    self.sgpr_used = [false; 106];
                    self.reg_allocs.retain(|k, &mut (kind, _, _)| {
                        if kind == RegKind::Sgpr {
                            self.symbols.remove(k);
                            false
                        } else {
                            true
                        }
                    });
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".include") {
                    let inc_rest = self
                        .expand_inline(rest)
                        .map_err(|e| self.make_error(src_line, e))?;
                    let path = inc_rest
                        .strip_prefix('"')
                        .and_then(|s| s.strip_suffix('"'))
                        .or_else(|| inc_rest.strip_prefix('<').and_then(|s| s.strip_suffix('>')))
                        .ok_or_else(|| {
                            self.make_error(src_line, ".include expects a quoted path \"...\"")
                        })?;
                    if self.include_depth >= MAX_INCLUDE_DEPTH {
                        return Err(self.make_error(
                            src_line,
                            format!("maximum .include depth ({MAX_INCLUDE_DEPTH}) exceeded"),
                        ));
                    }

                    // Try include-relative path first (when inside an included file),
                    // then fall back to root-relative path.
                    let rel_cand = join_relative_include(self.cur_file.as_deref(), path);
                    let norm_req = normalize_path(path);

                    if let Some(ref cand) = rel_cand {
                        if self.once_files.contains(cand) {
                            idx += 1;
                            continue;
                        }
                    }
                    if self.once_files.contains(&norm_req) {
                        idx += 1;
                        continue;
                    }

                    let (resolved_path, inc_src) = if let Some(cand) = rel_cand {
                        if cand != path {
                            match (self.resolver)(&cand) {
                                Ok(src) => (cand, src),
                                Err(_) => {
                                    let src = (self.resolver)(path).map_err(|e| {
                                        self.make_error(
                                            src_line,
                                            format!(".include \"{path}\" failed: {e}"),
                                        )
                                    })?;
                                    (norm_req, src)
                                }
                            }
                        } else {
                            let src = (self.resolver)(path).map_err(|e| {
                                self.make_error(
                                    src_line,
                                    format!(".include \"{path}\" failed: {e}"),
                                )
                            })?;
                            (cand, src)
                        }
                    } else {
                        let src = (self.resolver)(path).map_err(|e| {
                            self.make_error(src_line, format!(".include \"{path}\" failed: {e}"))
                        })?;
                        (norm_req, src)
                    };

                    if self.once_files.contains(&resolved_path) {
                        idx += 1;
                        continue;
                    }

                    let inc_lines: Vec<SourceLine> = inc_src
                        .lines()
                        .enumerate()
                        .map(|(i, l)| SourceLine {
                            file: Some(resolved_path.clone()),
                            line: i + 1,
                            text: l.to_owned(),
                        })
                        .collect();

                    let prev_file = self.cur_file.replace(resolved_path);
                    self.call_stack.push(SourceLoc {
                        file: src_line.file.clone(),
                        line: src_line.line,
                        context: Some(format!("included \"{path}\"")),
                    });
                    self.include_depth += 1;
                    let res = self.process_lines(&inc_lines);
                    self.include_depth -= 1;
                    self.call_stack.pop();
                    self.cur_file = prev_file;
                    res?;
                    idx += 1;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".macro") {
                    let mut parts = rest.splitn(2, |c: char| c.is_ascii_whitespace() || c == ',');
                    let mname = parts.next().unwrap_or("").trim();
                    if !is_valid_ident(mname) {
                        return Err(
                            self.make_error(src_line, format!("invalid macro name '{mname}'"))
                        );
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
                                return Err(self.make_error(
                                    src_line,
                                    format!("invalid macro parameter '{pname}'"),
                                ));
                            }
                            params.push(MacroParam {
                                name: pname,
                                default,
                            });
                        }
                    }
                    let (body, next_idx) = self.collect_block(lines, idx + 1, src_line, true)?;
                    self.macros
                        .insert(mname.to_owned(), MacroDef { params, body });
                    idx = next_idx;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".endm") || dir.eq_ignore_ascii_case(".endmacro") {
                    return Err(self.make_error(src_line, ".endm without matching .macro"));
                }

                if dir.eq_ignore_ascii_case(".rept") {
                    let exp = self
                        .expand_inline(rest)
                        .map_err(|e| self.make_error(src_line, e))?;
                    let count = eval_expr(&exp, &self.symbols)
                        .map_err(|e| self.make_error(src_line, e))?;
                    if !(0..=MAX_LOOP_ITERS).contains(&count) {
                        return Err(self.make_error(
                            src_line,
                            format!(".rept count {count} out of range (0..={MAX_LOOP_ITERS})"),
                        ));
                    }
                    let (body, next_idx) = self.collect_block(lines, idx + 1, src_line, false)?;
                    for _ in 0..count {
                        self.process_lines(&body)?;
                    }
                    idx = next_idx;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".for") {
                    let args = split_args(rest);
                    if args.len() != 3 && args.len() != 4 {
                        return Err(
                            self.make_error(src_line, ".for expects `VAR, START, END[, STEP]`")
                        );
                    }
                    let var = &args[0];
                    if !is_valid_ident(var) {
                        return Err(self.make_error(
                            src_line,
                            format!("invalid .for variable name '{var}'"),
                        ));
                    }
                    let start_s = self
                        .expand_inline(&args[1])
                        .map_err(|e| self.make_error(src_line, e))?;
                    let end_s = self
                        .expand_inline(&args[2])
                        .map_err(|e| self.make_error(src_line, e))?;
                    let start = eval_expr(&start_s, &self.symbols)
                        .map_err(|e| self.make_error(src_line, e))?;
                    let end = eval_expr(&end_s, &self.symbols)
                        .map_err(|e| self.make_error(src_line, e))?;
                    let step = if args.len() == 4 {
                        let step_s = self
                            .expand_inline(&args[3])
                            .map_err(|e| self.make_error(src_line, e))?;
                        eval_expr(&step_s, &self.symbols)
                            .map_err(|e| self.make_error(src_line, e))?
                    } else {
                        1
                    };
                    if step == 0 {
                        return Err(self.make_error(src_line, ".for step cannot be 0"));
                    }
                    let (body, next_idx) = self.collect_block(lines, idx + 1, src_line, false)?;
                    let prev = self.symbols.get(var).copied();
                    let mut cur = start;
                    let mut iters = 0i64;
                    while (step > 0 && cur < end) || (step < 0 && cur > end) {
                        if iters >= MAX_LOOP_ITERS {
                            return Err(self.make_error(
                                src_line,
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
                        return Err(
                            self.make_error(src_line, ".irp expects `VAR, item1, item2, ...`")
                        );
                    }
                    let var = &args[0];
                    if !is_valid_ident(var) {
                        return Err(self.make_error(
                            src_line,
                            format!("invalid .irp variable name '{var}'"),
                        ));
                    }
                    let (body, next_idx) = self.collect_block(lines, idx + 1, src_line, false)?;
                    for item in &args[1..] {
                        let exp_item = self
                            .expand_inline(item)
                            .map_err(|e| self.make_error(src_line, e))?;
                        let map = [(var.as_str(), exp_item.as_str())];
                        let inst_body: Vec<SourceLine> = body
                            .iter()
                            .map(|sl| SourceLine {
                                file: sl.file.clone(),
                                line: sl.line,
                                text: substitute_params(&sl.text, &map, None),
                            })
                            .collect();
                        self.process_lines(&inst_body)?;
                    }
                    idx = next_idx;
                    continue;
                }

                if dir.eq_ignore_ascii_case(".rfor") {
                    let args = split_args(rest);
                    if args.len() < 3 {
                        return Err(self.make_error(
                            src_line,
                            ".rfor expects `VAR, ctr=SREG, limit=EXPR|SREG[, start=0, step=1, unroll=1, max=EXPR, guard=0]`",
                        ));
                    }
                    let var = &args[0];
                    if !is_valid_ident(var) {
                        return Err(self.make_error(
                            src_line,
                            format!("invalid .rfor variable name '{var}'"),
                        ));
                    }

                    // Parse remaining args: positional order (ctr, start, limit, step, unroll, max, guard) or kwargs.
                    let param_names = ["ctr", "start", "limit", "step", "unroll", "max", "guard"];
                    let mut slots: [Option<String>; 7] = Default::default();
                    let mut saw_kw = false;
                    let mut pos = 0usize;
                    for a in &args[1..] {
                        if let Some((k, v)) = split_kwarg(a) {
                            saw_kw = true;
                            let k_low = k.to_ascii_lowercase();
                            let pi = param_names
                                .iter()
                                .position(|&p| p == k_low)
                                .ok_or_else(|| {
                                    self.make_error(
                                        src_line,
                                        format!("unknown .rfor argument '{k}' (expected ctr/start/limit/step/unroll/max/guard)"),
                                    )
                                })?;
                            if slots[pi].is_some() {
                                return Err(self.make_error(
                                    src_line,
                                    format!(".rfor received duplicate argument '{k}'"),
                                ));
                            }
                            slots[pi] = Some(v.to_owned());
                        } else {
                            if saw_kw {
                                return Err(self.make_error(
                                    src_line,
                                    ".rfor positional argument cannot follow keyword argument",
                                ));
                            }
                            if pos >= param_names.len() {
                                return Err(self.make_error(src_line, "too many arguments to .rfor"));
                            }
                            slots[pos] = Some(a.clone());
                            pos += 1;
                        }
                    }

                    let ctr_raw = slots[0].as_deref().ok_or_else(|| {
                        self.make_error(src_line, ".rfor missing required `ctr` SGPR")
                    })?;
                    let ctr = self
                        .expand_inline(ctr_raw)
                        .map_err(|e| self.make_error(src_line, e))?;
                    let ctr = ctr.trim().to_ascii_lowercase();
                    if !is_sgpr_name(&ctr) {
                        return Err(self.make_error(
                            src_line,
                            format!(".rfor `ctr` must be an SGPR (e.g. s91), got '{ctr}'"),
                        ));
                    }

                    let start = match slots[1].as_deref() {
                        Some(s) => self.eval_int(src_line, s)?,
                        None => 0,
                    };

                    let lim_raw = slots[2].as_deref().ok_or_else(|| {
                        self.make_error(src_line, ".rfor missing required `limit`")
                    })?;
                    let lim_exp = self
                        .expand_inline(lim_raw)
                        .map_err(|e| self.make_error(src_line, e))?;
                    let lim_trim = lim_exp.trim();
                    let limit = if is_sgpr_name(lim_trim) {
                        RforLimit::Sgpr(lim_trim.to_ascii_lowercase())
                    } else {
                        RforLimit::Const(
                            eval_expr(lim_trim, &self.symbols)
                                .map_err(|e| self.make_error(src_line, e))?,
                        )
                    };

                    let step = match slots[3].as_deref() {
                        Some(s) => self.eval_int(src_line, s)?,
                        None => 1,
                    };
                    if step <= 0 {
                        return Err(self.make_error(
                            src_line,
                            format!(".rfor `step` must be > 0, got {step}"),
                        ));
                    }

                    let unroll = match slots[4].as_deref() {
                        Some(s) => self.eval_int(src_line, s)?,
                        None => 1,
                    };
                    if !(1..=MAX_LOOP_ITERS).contains(&unroll) {
                        return Err(self.make_error(
                            src_line,
                            format!(".rfor `unroll` {unroll} out of range (1..={MAX_LOOP_ITERS})"),
                        ));
                    }

                    let max_bound = match slots[5].as_deref() {
                        Some(s) => Some(self.eval_int(src_line, s)?),
                        None => None,
                    };

                    let guard = match slots[6].as_deref() {
                        Some(s) => self.eval_int(src_line, s)? != 0,
                        None => false,
                    };

                    let (secs, next_idx) =
                        self.collect_rfor_sections(lines, idx + 1, src_line)?;

                    let eff_total: Option<i64> = match (&limit, max_bound) {
                        (RforLimit::Const(lim), _) => {
                            if *lim <= start {
                                Some(0)
                            } else {
                                Some((*lim - start + step - 1) / step)
                            }
                        }
                        (RforLimit::Sgpr(_), Some(m)) => {
                            if m <= start {
                                Some(0)
                            } else {
                                Some((m - start + step - 1) / step)
                            }
                        }
                        (RforLimit::Sgpr(_), None) => None,
                    };

                    if eff_total == Some(0) {
                        idx = next_idx;
                        continue;
                    }

                    let need_runtime = match eff_total {
                        Some(tot) => unroll < tot,
                        None => true,
                    };

                    let prev = self.symbols.get(var).copied();
                    let s_add = self.s_add_mnemonic();

                    if !need_runtime {
                        let tot = eff_total.unwrap();
                        if tot > MAX_LOOP_ITERS {
                            return Err(self.make_error(
                                src_line,
                                format!(".rfor exceeded {MAX_LOOP_ITERS} unrolled iterations"),
                            ));
                        }
                        match &limit {
                            RforLimit::Const(_) => {
                                for u in 0..tot {
                                    self.symbols.insert(var.clone(), u);
                                    self.process_lines(&secs.body)?;
                                }
                            }
                            RforLimit::Sgpr(lim_reg) => {
                                self.rfor_counter += 1;
                                let id = self.rfor_counter;
                                let done_lbl = format!("__rfor_{id}_done");
                                if guard {
                                    self.emit_line(
                                        src_line,
                                        &format!("s_cmp_lt_u32 {start}, {lim_reg}"),
                                    );
                                    self.emit_line(
                                        src_line,
                                        &format!("s_cbranch_scc0 {done_lbl}"),
                                    );
                                }
                                for u in 0..tot {
                                    if u > 0 {
                                        let cur_val = start + u * step;
                                        self.emit_line(
                                            src_line,
                                            &format!("s_cmp_ge_u32 {cur_val}, {lim_reg}"),
                                        );
                                        self.emit_line(
                                            src_line,
                                            &format!("s_cbranch_scc1 {done_lbl}"),
                                        );
                                    }
                                    self.symbols.insert(var.clone(), u);
                                    self.process_lines(&secs.body)?;
                                }
                                if tot > 1 || guard {
                                    self.emit_line(src_line, &format!("{done_lbl}:"));
                                }
                            }
                        }
                    } else {
                        self.rfor_counter += 1;
                        let id = self.rfor_counter;
                        let loop_lbl = format!("__rfor_{id}_loop");
                        let done_lbl = format!("__rfor_{id}_done");
                        let exit_lbl = format!("__rfor_{id}_exit");

                        if guard {
                            if let RforLimit::Sgpr(lim_reg) = &limit {
                                self.emit_line(
                                    src_line,
                                    &format!("s_cmp_lt_u32 {start}, {lim_reg}"),
                                );
                                self.emit_line(
                                    src_line,
                                    &format!("s_cbranch_scc0 {exit_lbl}"),
                                );
                            }
                        }

                        if !secs.init.is_empty() {
                            self.process_lines(&secs.init)?;
                        }
                        self.emit_line(src_line, &format!("s_mov_b32 {ctr}, {start}"));
                        self.emit_line(src_line, &format!("{loop_lbl}:"));

                        let lim_str = match &limit {
                            RforLimit::Const(c) => c.to_string(),
                            RforLimit::Sgpr(r) => r.clone(),
                        };
                        let exact_const = match (&limit, eff_total) {
                            (RforLimit::Const(_), Some(tot)) => tot % unroll == 0,
                            _ => false,
                        };

                        if unroll == 1 || exact_const {
                            for u in 0..unroll {
                                self.symbols.insert(var.clone(), u);
                                self.process_lines(&secs.body)?;
                            }
                            match prev {
                                Some(v) => {
                                    self.symbols.insert(var.clone(), v);
                                }
                                None => {
                                    self.symbols.remove(var);
                                }
                            }
                            let stride = step * unroll;
                            self.emit_line(
                                src_line,
                                &format!("{s_add} {ctr}, {ctr}, {stride}"),
                            );
                            self.emit_line(
                                src_line,
                                &format!("s_cmp_lt_u32 {ctr}, {lim_str}"),
                            );
                            if secs.step.is_empty() {
                                self.emit_line(
                                    src_line,
                                    &format!("s_cbranch_scc1 {loop_lbl}"),
                                );
                            } else {
                                self.emit_line(
                                    src_line,
                                    &format!("s_cbranch_scc0 {done_lbl}"),
                                );
                                self.process_lines(&secs.step)?;
                                self.emit_line(src_line, &format!("s_branch {loop_lbl}"));
                                self.emit_line(src_line, &format!("{done_lbl}:"));
                            }
                        } else {
                            for u in 0..unroll {
                                self.symbols.insert(var.clone(), u);
                                self.process_lines(&secs.body)?;
                                self.emit_line(
                                    src_line,
                                    &format!("{s_add} {ctr}, {ctr}, {step}"),
                                );
                                self.emit_line(
                                    src_line,
                                    &format!("s_cmp_lt_u32 {ctr}, {lim_str}"),
                                );
                                self.emit_line(
                                    src_line,
                                    &format!("s_cbranch_scc0 {done_lbl}"),
                                );
                            }
                            match prev {
                                Some(v) => {
                                    self.symbols.insert(var.clone(), v);
                                }
                                None => {
                                    self.symbols.remove(var);
                                }
                            }
                            if !secs.step.is_empty() {
                                self.process_lines(&secs.step)?;
                            }
                            self.emit_line(src_line, &format!("s_branch {loop_lbl}"));
                            self.emit_line(src_line, &format!("{done_lbl}:"));
                        }

                        if !secs.fini.is_empty() {
                            self.process_lines(&secs.fini)?;
                        }
                        if guard && matches!(limit, RforLimit::Sgpr(_)) {
                            self.emit_line(src_line, &format!("{exit_lbl}:"));
                        }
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

                if dir.eq_ignore_ascii_case(".rinit")
                    || dir.eq_ignore_ascii_case(".rbody")
                    || dir.eq_ignore_ascii_case(".rstep")
                    || dir.eq_ignore_ascii_case(".rfini")
                    || dir.eq_ignore_ascii_case(".endrfor")
                {
                    return Err(
                        self.make_error(src_line, format!("{dir} without matching .rfor"))
                    );
                }

                if is_loop_close(dir) {
                    return Err(self.make_error(
                        src_line,
                        format!("{dir} without matching .rept/.for/.irp"),
                    ));
                }

                // Assembler metadata directive (`.arch`, `.lds`, `.wave64`, etc.):
                // expand `$(...)` and bare `.set` symbols on numeric directives, then emit.
                let expanded = self
                    .expand_inline(stripped)
                    .map_err(|e| self.make_error(src_line, e))?;
                let final_dir = substitute_bare_symbols_in_directive(&expanded, &self.symbols);
                if dir.eq_ignore_ascii_case(".arch") {
                    let arch_tok = final_dir[dir.len()..].trim().to_ascii_lowercase();
                    if arch_tok.starts_with("gfx11") {
                        self.arch_gen = Some(11);
                        self.symbols.insert("__GFX11__".to_owned(), 1);
                        self.symbols.remove("__GFX12__");
                        self.symbols.remove("__X86_64__");
                        self.symbols.remove("__AVX2__");
                        self.symbols.remove("__AVX512__");
                    } else if arch_tok.starts_with("gfx12") {
                        self.arch_gen = Some(12);
                        self.symbols.insert("__GFX12__".to_owned(), 1);
                        self.symbols.remove("__GFX11__");
                        self.symbols.remove("__X86_64__");
                        self.symbols.remove("__AVX2__");
                        self.symbols.remove("__AVX512__");
                    } else if arch_tok.starts_with("sm75") || arch_tok.starts_with("sm_75") || arch_tok == "turing" || arch_tok == "tu116" || arch_tok == "nv_sm75" {
                        self.arch_gen = None;
                        self.symbols.remove("__GFX11__");
                        self.symbols.remove("__GFX12__");
                        self.symbols.remove("__X86_64__");
                        self.symbols.remove("__AVX2__");
                        self.symbols.remove("__AVX512__");
                        self.symbols.insert("__NVIDIA__".to_owned(), 1);
                        self.symbols.insert("__SM75__".to_owned(), 1);
                    } else if arch_tok.starts_with("x86") || arch_tok == "amd64" || arch_tok == "avx2" || arch_tok == "avx512" {
                        self.arch_gen = None;
                        self.symbols.remove("__GFX11__");
                        self.symbols.remove("__GFX12__");
                        self.symbols.insert("__X86_64__".to_owned(), 1);
                        if arch_tok.contains("avx512") {
                            self.symbols.insert("__AVX2__".to_owned(), 1);
                            self.symbols.insert("__AVX512__".to_owned(), 1);
                        } else if arch_tok.contains("avx2") {
                            self.symbols.insert("__AVX2__".to_owned(), 1);
                            self.symbols.remove("__AVX512__");
                        } else {
                            self.symbols.remove("__AVX2__");
                            self.symbols.remove("__AVX512__");
                        }
                    }
                }
                self.emit_line(src_line, &final_dir);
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
            let expanded = self
                .expand_inline(stripped)
                .map_err(|e| self.make_error(src_line, e))?;

            // Separate optional leading `label:` so `lbl: my_macro a, b` works cleanly.
            let mut work = expanded.as_str();
            if let Some(colon) = work.find(':') {
                let after_is_colon = work.as_bytes().get(colon + 1) == Some(&b':');
                let prefix = work[..colon].trim();
                if !after_is_colon && !prefix.contains(char::is_whitespace) && is_valid_ident(prefix)
                {
                    let tail = work[colon + 1..].trim();
                    if tail.is_empty() {
                        self.emit_line(src_line, work);
                        idx += 1;
                        continue;
                    }
                    // Check if tail is a macro invocation; if so, emit label first.
                    let first_tok = tail
                        .split(|c: char| c.is_ascii_whitespace())
                        .next()
                        .unwrap_or("");
                    if self.macros.contains_key(first_tok) {
                        self.emit_line(src_line, &format!("{prefix}:"));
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
                    return Err(self.make_error(
                        src_line,
                        format!("maximum macro expansion depth ({MAX_MACRO_DEPTH}) exceeded"),
                    ));
                }
                let raw_args = split_args(work[tok_end..].trim());
                let mut slots: Vec<Option<String>> = vec![None; mdef.params.len()];
                let mut saw_kw = false;
                let mut pos_idx = 0usize;

                for arg in raw_args {
                    if let Some((k, v)) = split_kwarg(&arg) {
                        saw_kw = true;
                        let pi = mdef
                            .params
                            .iter()
                            .position(|p| p.name == k)
                            .ok_or_else(|| {
                                self.make_error(
                                    src_line,
                                    format!("macro '{first_tok}' has no parameter named '{k}'"),
                                )
                            })?;
                        if slots[pi].is_some() {
                            return Err(self.make_error(
                                src_line,
                                format!(
                                    "macro '{first_tok}' received duplicate argument for parameter '{k}'"
                                ),
                            ));
                        }
                        slots[pi] = Some(v.to_owned());
                    } else {
                        if saw_kw {
                            return Err(self.make_error(
                                src_line,
                                format!(
                                    "macro '{first_tok}': positional argument '{arg}' cannot follow keyword argument"
                                ),
                            ));
                        }
                        if pos_idx >= mdef.params.len() {
                            return Err(self.make_error(
                                src_line,
                                format!(
                                    "macro '{first_tok}' expects at most {} arg(s)",
                                    mdef.params.len()
                                ),
                            ));
                        }
                        slots[pos_idx] = Some(arg);
                        pos_idx += 1;
                    }
                }

                let mut bound: Vec<(&str, String)> = Vec::with_capacity(mdef.params.len());
                for (pi, p) in mdef.params.iter().enumerate() {
                    if let Some(val) = slots[pi].take() {
                        bound.push((p.name.as_str(), val));
                    } else if let Some(ref def) = p.default {
                        let exp_def = self
                            .expand_inline(def)
                            .map_err(|e| self.make_error(src_line, e))?;
                        bound.push((p.name.as_str(), exp_def));
                    } else {
                        return Err(self.make_error(
                            src_line,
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
                let inst_body: Vec<SourceLine> = mdef
                    .body
                    .iter()
                    .map(|sl| SourceLine {
                        file: sl.file.clone(),
                        line: sl.line,
                        text: substitute_params(&sl.text, &map_refs, Some(inv_id)),
                    })
                    .collect();

                self.call_stack.push(SourceLoc {
                    file: src_line.file.clone(),
                    line: src_line.line,
                    context: Some(format!("in macro '{first_tok}'")),
                });
                self.macro_depth += 1;
                let res = self.process_lines(&inst_body);
                self.macro_depth -= 1;
                self.call_stack.pop();
                res?;
                idx += 1;
                continue;
            }

            // Plain instruction/label line: resolve bare `.set` symbols in immediate/offset positions.
            let final_line = substitute_bare_symbols_in_inst(work, &self.symbols);
            self.emit_line(src_line, &final_line);
            idx += 1;
        }

        if !cond_stack.is_empty() {
            let fallback = SourceLine {
                file: self.cur_file.clone(),
                line: lines.last().map_or(0, |l| l.line),
                text: String::new(),
            };
            return Err(self.make_error(&fallback, ".if without matching .endif"));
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

    #[test]
    fn relative_includes_and_once_guard() {
        let common = r#"
.once
.macro COMMON_OP reg
    v_mov_b32 \reg, 1
.endm
    s_nop 0
"#;
        let child = r#"
.once
.include "common.inc"
.macro CHILD_OP reg
    COMMON_OP \reg
.endm
"#;
        let src = r#"
.arch gfx1201
.include "inc/child.inc"
.include "inc/common.inc"
.include "inc/child.inc"
    CHILD_OP v4
    s_endpgm
"#;
        let mut counts: HashMap<String, usize> = HashMap::new();
        let out = preprocess_with_includes(src, |p| {
            *counts.entry(p.to_owned()).or_insert(0) += 1;
            match p {
                "inc/child.inc" => Ok(child.to_owned()),
                "inc/common.inc" => Ok(common.to_owned()),
                _ => Err(format!("missing {p}")),
            }
        })
        .unwrap();
        // `s_nop 0` in common.inc must only be emitted once despite repeated includes.
        assert_eq!(out.matches("s_nop 0").count(), 1);
        assert!(out.contains("v_mov_b32 v4, 1\n"));
        assert_eq!(counts.get("inc/common.inc"), Some(&1));
        assert_eq!(counts.get("inc/child.inc"), Some(&1));
    }

    #[test]
    fn keyword_macro_arguments_and_errors() {
        let src = r#"
.arch gfx1201
.macro emit_cfg dst, a=1, b=2, c=3
    s_mov_b32 \dst, $(\a + \b * 10 + \c * 100)
.endm
    emit_cfg s4, c=7
    emit_cfg s5, 4, c=9, b=5
    s_endpgm
"#;
        let out = preprocess(src).unwrap();
        assert!(out.contains("s_mov_b32 s4, 721\n"));
        assert!(out.contains("s_mov_b32 s5, 954\n"));
        let bc = crate::assemble(src, None).unwrap();
        assert!(!bc.is_empty());

        let bad_kw = ".macro M a=1\n.endm\n M typo=2\n";
        let err = preprocess(bad_kw).unwrap_err();
        assert!(err.message.contains("no parameter named 'typo'"));

        let bad_pos = ".macro M a=1, b=2\n.endm\n M a=1, 2\n";
        let err = preprocess(bad_pos).unwrap_err();
        assert!(err.message.contains("cannot follow keyword argument"));
    }

    #[test]
    fn string_conditionals_and_elseif_alias() {
        let src = r#"
.arch gfx1201
.macro EMIT_TYPE dtype
.ifeqs \dtype, BF16
    s_mov_b32 s4, 1
.elseifeqs "\dtype", "F16"
    s_mov_b32 s4, 2
.elifnes \dtype, FP8
    s_mov_b32 s4, 3
.else
    s_mov_b32 s4, 4
.endif
.endm
    EMIT_TYPE BF16
    EMIT_TYPE F16
    EMIT_TYPE Q4_K
    EMIT_TYPE FP8
.set X, 2
.if X == 1
    s_mov_b32 s5, 10
.elseif X == 2
    s_mov_b32 s5, 20
.endif
    s_endpgm
"#;
        let out = preprocess(src).unwrap();
        assert!(out.contains("s_mov_b32 s4, 1\n"));
        assert!(out.contains("s_mov_b32 s4, 2\n"));
        assert!(out.contains("s_mov_b32 s4, 3\n"));
        assert!(out.contains("s_mov_b32 s4, 4\n"));
        assert!(out.contains("s_mov_b32 s5, 20\n"));
    }

    #[test]
    fn error_and_warning_directives() {
        let src_err = r#"
.arch gfx1201
.set D, 99
.if D == 128
    s_nop 0
.else
    .error "unsupported head_dim=$(D)"
.endif
"#;
        let err = preprocess(src_err).unwrap_err();
        assert_eq!(err.line, 7);
        assert_eq!(err.message, "unsupported head_dim=99");

        let src_warn = r#"
.arch gfx1201
.set V, 42
.warning "deprecated mode $(V)"
    s_endpgm
"#;
        let mut no_inc = |p: &str| Err(p.to_owned());
        let res = preprocess_internal(src_warn, &[], &mut no_inc, false).unwrap();
        assert_eq!(res.warnings.len(), 1);
        assert_eq!(res.warnings[0].line, 4);
        assert_eq!(res.warnings[0].message, "deprecated mode 42");
    }

    #[test]
    fn bare_set_symbols_in_immediates_offsets_and_directives() {
        let src = r#"
.arch gfx1201
.set MY_LDS, 7680
.set SB_BYTES, 144
.set OFF_QS, 16
.lds MY_LDS
.macro ADD_STEP stride
    s_add_co_u32 s16, s16, \stride
.endm
    ADD_STEP SB_BYTES
    v_add_nc_u32 v1, -OFF_QS, v2
    global_load_b128 v[4:7], v1, s[16:17] offset:OFF_QS scope:SCOPE_CU
    s_endpgm
"#;
        let out = preprocess(src).unwrap();
        assert!(out.contains(".lds 7680\n"));
        assert!(out.contains("s_add_co_u32 s16, s16, 144\n"));
        assert!(out.contains("v_add_nc_u32 v1, -16, v2\n"));
        assert!(out.contains("global_load_b128 v[4:7], v1, s[16:17] offset:16 scope:SCOPE_CU\n"));
        let bc = crate::assemble(src, None).unwrap();
        assert!(!bc.is_empty());
    }

    #[test]
    fn source_location_and_expansion_stack_trace() {
        let inc_body = "\
; line 1
.macro BAD_MACRO
    v_mov_b32 v0, 0
    v_nonexistent_op v1, v2
.endm
";
        let src = "\
.arch gfx1201
.include \"inc/bad.inc\"
    s_nop 0
    BAD_MACRO
    s_endpgm
";
        let err = assemble_with_includes(src, None, |p| {
            if p == "inc/bad.inc" {
                Ok(inc_body.to_owned())
            } else {
                Err(format!("missing {p}"))
            }
        })
        .unwrap_err();
        assert_eq!(err.file.as_deref(), Some("inc/bad.inc"));
        assert_eq!(err.line, 4);
        assert!(err.message.contains("v_nonexistent_op"));
        assert_eq!(err.trace.len(), 1);
        assert_eq!(err.trace[0].file, None);
        assert_eq!(err.trace[0].line, 4);
        assert_eq!(err.trace[0].context.as_deref(), Some("in macro 'BAD_MACRO'"));

        let formatted = err.format_with_root("kernels/test.spasm");
        assert!(formatted.contains("inc/bad.inc:4: unknown instruction 'v_nonexistent_op'"));
        assert!(formatted.contains("from kernels/test.spasm:4 (in macro 'BAD_MACRO')"));
    }

    #[test]
    fn rfor_rolled_partial_and_full_collapse_gfx11_and_gfx12() {
        // 1) GFX11 rolled (unroll=1) with dynamic SGPR limit and .rinit/.rstep/.rfini
        let src_r11 = r#"
.arch gfx1150
.ifdef __GFX11__
    s_nop 1
.endif
.rfor u, ctr=s91, start=0, limit=s84, step=32, unroll=1, max=256
.rinit
    s_mov_b64 s[86:87], s[6:7]
.rbody
    global_load_u16 v40, v6, s[6:7] offset:$(34 * u)
.rstep
    s_add_u32 s6, s6, 34
    s_addc_u32 s7, s7, 0
.rfini
    s_mov_b64 s[6:7], s[86:87]
.endrfor
    s_endpgm
"#;
        let out_r11 = preprocess(src_r11).unwrap();
        assert!(out_r11.contains("s_nop 1\n"));
        assert!(out_r11.contains("s_mov_b64 s[86:87], s[6:7]\n"));
        assert!(out_r11.contains("s_mov_b32 s91, 0\n"));
        assert!(out_r11.contains("s_add_u32 s91, s91, 32\n"));
        assert!(out_r11.contains("s_cmp_lt_u32 s91, s84\n"));
        assert!(out_r11.contains("s_mov_b64 s[6:7], s[86:87]\n"));
        assert!(!crate::assemble(src_r11, None).unwrap().is_empty());

        // 2) GFX12 partial unroll (unroll=2) with dynamic SGPR limit + guard=1
        let src_p12 = r#"
.arch gfx1201
.ifdef __GFX12__
    s_nop 2
.endif
.rfor u, ctr=s91, limit=s84, step=32, unroll=2, max=256, guard=1
.rinit
    s_mov_b64 s[86:87], s[6:7]
.rbody
    global_load_u16 v40, v6, s[6:7], offset:$(34 * u) scope:SCOPE_CU
.rstep
    s_add_co_u32 s6, s6, 68
    s_add_co_ci_u32 s7, s7, 0
.rfini
    s_mov_b64 s[6:7], s[86:87]
.endrfor
    s_endpgm
"#;
        let out_p12 = preprocess(src_p12).unwrap();
        assert!(out_p12.contains("s_nop 2\n"));
        assert!(out_p12.contains("s_cmp_lt_u32 0, s84\n"));
        assert!(out_p12.contains("offset:0 scope:SCOPE_CU\n"));
        assert!(out_p12.contains("offset:34 scope:SCOPE_CU\n"));
        assert_eq!(out_p12.matches("s_add_co_u32 s91, s91, 32").count(), 2);
        assert!(!crate::assemble(src_p12, None).unwrap().is_empty());

        // 3) Full compile-time collapse (unroll=8, step=32, max=256): omits init/ctr/step/fini!
        let src_full = r#"
.arch gfx1150
.rfor u, ctr=s91, limit=s84, step=32, unroll=8, max=256
.rinit
    s_mov_b64 s[86:87], s[6:7]
.rbody
    global_load_u16 v40, v6, s[6:7] offset:$(34 * u)
.rstep
    s_add_u32 s6, s6, 272
.rfini
    s_mov_b64 s[6:7], s[86:87]
.endrfor
    s_endpgm
"#;
        let out_full = preprocess(src_full).unwrap();
        assert!(!out_full.contains("s91"));
        assert!(!out_full.contains("s[86:87]"));
        assert!(!out_full.contains("272"));
        assert!(out_full.contains("offset:238\n"));
        assert_eq!(out_full.matches("s_cmp_ge_u32").count(), 7);
        assert!(!crate::assemble(src_full, None).unwrap().is_empty());

        // 4) Constant exact multiple (limit=4, step=1, unroll=2): single stride add, no mid-checks
        let src_const = r#"
.arch gfx1150
.rfor u, ctr=s42, limit=4, step=1, unroll=2
    v_mov_b32 v$(u), $(u)
.rstep
    s_nop 0
.endrfor
    s_endpgm
"#;
        let out_const = preprocess(src_const).unwrap();
        assert_eq!(out_const.matches("s_add_u32 s42, s42, 2").count(), 1);
        assert_eq!(out_const.matches("s_cmp_lt_u32 s42, 4").count(), 1);
        assert!(!crate::assemble(src_const, None).unwrap().is_empty());

        // 5) Constant non-multiple (limit=5, step=1, unroll=2): per-slot check avoids overshoot
        let src_nonmult = r#"
.arch gfx1150
.rfor u, ctr=s42, limit=5, step=1, unroll=2
    v_mov_b32 v$(u), $(u)
.endrfor
    s_endpgm
"#;
        let out_nonmult = preprocess(src_nonmult).unwrap();
        assert_eq!(out_nonmult.matches("s_add_u32 s42, s42, 1").count(), 2);
        assert_eq!(out_nonmult.matches("s_cmp_lt_u32 s42, 5").count(), 2);
        assert!(!crate::assemble(src_nonmult, None).unwrap().is_empty());
    }

    #[test]
    fn reg_allocator_and_setstr_dynamic_include() {
        let trait_inc = "\
.valloc q_qh, 8
.salloc q_msk, 1
.salloc q_pair, 2
.macro trait_op
    v_mov_b32 v$(q_qh), s$(q_msk)
    s_mov_b64 s[$(q_pair):$(q_pair+1)], s[0:1]
.endm
";
        let src = r#"
.arch gfx1150
.vreserve 0, 92
.sreserve 0, 45
.setstr QUANT, "q5_k"
.include "inc/quant/$(QUANT).inc"
    trait_op
.vfree q_qh
.valloc q_reused, 4
    v_mov_b32 v$(q_reused), 0
.vfree q_reused
.sfree q_msk, q_pair
    s_endpgm
"#;
        let out = preprocess_with_includes(src, |p| {
            if p == "inc/quant/q5_k.inc" {
                Ok(trait_inc.to_owned())
            } else {
                Err(format!("unexpected path {p}"))
            }
        })
        .unwrap();
        // v0..91 reserved -> q_qh gets v92..99; s0..44 reserved -> q_msk gets s45; q_pair (2-aligned) gets s46..47!
        assert!(out.contains("v_mov_b32 v92, s45\n"), "got:\n{out}");
        assert!(out.contains("s_mov_b64 s[46:47], s[0:1]\n"), "got:\n{out}");
        // After freeing q_qh (v92..99), q_reused gets v92!
        assert!(out.contains("v_mov_b32 v92, 0\n"), "got:\n{out}");

        // Double-alloc and free-unknown errors are caught cleanly.
        let bad_dup = ".valloc a, 2\n.valloc a, 2\n";
        assert!(preprocess(bad_dup).unwrap_err().message.contains("already allocated"));
        let bad_free = ".vfree nope\n";
        assert!(preprocess(bad_free).unwrap_err().message.contains("not an active"));
        let bad_cross = ".valloc a, 2\n.sfree a\n";
        assert!(preprocess(bad_cross).unwrap_err().message.contains("opposite register class"));
    }
}
