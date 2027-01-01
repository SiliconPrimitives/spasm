//! `SPPACK` (`SPPK` v1) compressed indexed kernel archive & target-chain overlay resolver.
//!
//! Zero external dependencies: includes a compact pure-Rust LZ4 block encoder/decoder.

use crate::asm::{assemble_with_options, AsmError};
use crate::preprocess::{parse_defines, preprocess_with_options};
use crate::Arch;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

const PACK_MAGIC: [u8; 4] = *b"SPPK";
const PACK_VERSION: u16 = 1;
const HEADER_SIZE: usize = 24;
const ENTRY_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum PackCodec {
    Raw = 0,
    Lz4 = 1,
}

impl PackCodec {
    fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::Raw),
            1 => Some(Self::Lz4),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackError(pub String);

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PackError {}

// ============================================================================
// Pure-Rust LZ4 block codec (standard LZ4 block format, zero external crates)
// ============================================================================

const LZ4_MIN_MATCH: usize = 4;
const LZ4_HASH_LOG: usize = 12;
const LZ4_HASH_SIZE: usize = 1 << LZ4_HASH_LOG;
const LZ4_MAX_DISTANCE: usize = 65535;
const LZ4_LAST_LITERALS: usize = 5;
const LZ4_MF_LIMIT: usize = 12;

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn lz4_hash(v: u32) -> usize {
    (v.wrapping_mul(2654435761) >> (32 - LZ4_HASH_LOG)) as usize
}

/// Compress a single block using the standard LZ4 block format.
pub fn lz4_compress_block(src: &[u8]) -> Vec<u8> {
    let len = src.len();
    let mut out = Vec::with_capacity(len);
    if len == 0 {
        return out;
    }

    let mut hash_table = [0u32; LZ4_HASH_SIZE];
    let mut anchor = 0usize;
    let mf_limit = len.saturating_sub(LZ4_MF_LIMIT);
    let match_limit = len.saturating_sub(LZ4_LAST_LITERALS);

    if len >= LZ4_MF_LIMIT {
        hash_table[lz4_hash(read_u32_le(src, 0))] = 0;
        let mut ip = 1usize;

        while ip <= mf_limit {
            let h = lz4_hash(read_u32_le(src, ip));
            let ref_pos = hash_table[h] as usize;
            hash_table[h] = ip as u32;

            if ip > ref_pos
                && ip - ref_pos <= LZ4_MAX_DISTANCE
                && read_u32_le(src, ref_pos) == read_u32_le(src, ip)
            {
                let mut mlen = LZ4_MIN_MATCH;
                while ip + mlen < match_limit && src[ref_pos + mlen] == src[ip + mlen] {
                    mlen += 1;
                }

                let lit_len = ip - anchor;
                let match_extra = mlen - LZ4_MIN_MATCH;
                let token = ((lit_len.min(15) as u8) << 4) | (match_extra.min(15) as u8);
                out.push(token);

                if lit_len >= 15 {
                    let mut rem = lit_len - 15;
                    while rem >= 255 {
                        out.push(255);
                        rem -= 255;
                    }
                    out.push(rem as u8);
                }
                out.extend_from_slice(&src[anchor..ip]);

                let dist = (ip - ref_pos) as u16;
                out.extend_from_slice(&dist.to_le_bytes());

                if match_extra >= 15 {
                    let mut rem = match_extra - 15;
                    while rem >= 255 {
                        out.push(255);
                        rem -= 255;
                    }
                    out.push(rem as u8);
                }

                ip += mlen;
                anchor = ip;
                if ip <= mf_limit {
                    let prev = ip - 2;
                    hash_table[lz4_hash(read_u32_le(src, prev))] = prev as u32;
                }
                continue;
            }
            ip += 1;
        }
    }

    // Emit final literals
    let lit_len = len - anchor;
    let token = (lit_len.min(15) as u8) << 4;
    out.push(token);
    if lit_len >= 15 {
        let mut rem = lit_len - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(&src[anchor..len]);
    out
}

/// Decompress a standard LZ4 block into an exact `raw_len`-byte buffer.
pub fn lz4_decompress_block(src: &[u8], raw_len: usize) -> Result<Vec<u8>, PackError> {
    let mut out = Vec::with_capacity(raw_len);
    let mut ip = 0usize;

    while ip < src.len() {
        let token = src[ip];
        ip += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if ip >= src.len() {
                    return Err(PackError("truncated LZ4 literal length".into()));
                }
                let b = src[ip] as usize;
                ip += 1;
                lit_len = lit_len
                    .checked_add(b)
                    .ok_or_else(|| PackError("LZ4 literal length overflow".into()))?;
                if b != 255 {
                    break;
                }
            }
        }

        if ip + lit_len > src.len() {
            return Err(PackError("truncated LZ4 literal payload".into()));
        }
        if out.len() + lit_len > raw_len {
            return Err(PackError("LZ4 output exceeds raw_len".into()));
        }
        out.extend_from_slice(&src[ip..ip + lit_len]);
        ip += lit_len;

        if ip >= src.len() {
            break;
        }

        if ip + 2 > src.len() {
            return Err(PackError("truncated LZ4 match offset".into()));
        }
        let dist = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
        ip += 2;
        if dist == 0 || dist > out.len() {
            return Err(PackError("invalid LZ4 match offset".into()));
        }

        let mut mlen = (token & 0x0F) as usize + LZ4_MIN_MATCH;
        if (token & 0x0F) == 15 {
            loop {
                if ip >= src.len() {
                    return Err(PackError("truncated LZ4 match length".into()));
                }
                let b = src[ip] as usize;
                ip += 1;
                mlen = mlen
                    .checked_add(b)
                    .ok_or_else(|| PackError("LZ4 match length overflow".into()))?;
                if b != 255 {
                    break;
                }
            }
        }

        if out.len() + mlen > raw_len {
            return Err(PackError("LZ4 match exceeds raw_len".into()));
        }
        let start = out.len() - dist;
        for i in 0..mlen {
            let b = out[start + i];
            out.push(b);
        }
    }

    if out.len() != raw_len {
        return Err(PackError(format!(
            "LZ4 size mismatch: decoded {}, expected {raw_len}",
            out.len()
        )));
    }
    Ok(out)
}

// ============================================================================
// SPPACK container & directory overlay resolver
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct MemEntry {
    path_off: usize,
    path_len: usize,
    data_off: usize,
    stored_len: usize,
    raw_len: usize,
}

struct MemPack {
    bytes: Vec<u8>,
    codec: PackCodec,
    strings_off: usize,
    payload_off: usize,
    entries: Vec<MemEntry>,
}

impl MemPack {
    fn from_bytes(bytes: Vec<u8>) -> Result<Self, PackError> {
        if bytes.len() < HEADER_SIZE {
            return Err(PackError("SPPACK buffer too small".into()));
        }
        if bytes[0..4] != PACK_MAGIC {
            return Err(PackError("invalid SPPACK magic".into()));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != PACK_VERSION {
            return Err(PackError(format!("unsupported SPPACK version {version}")));
        }
        let codec_raw = u16::from_le_bytes([bytes[6], bytes[7]]);
        let codec = PackCodec::from_u16(codec_raw)
            .ok_or_else(|| PackError(format!("unsupported SPPACK codec {codec_raw}")))?;
        let entry_count = read_u32_le(&bytes, 8) as usize;
        let strings_off = read_u32_le(&bytes, 12) as usize;
        let strings_size = read_u32_le(&bytes, 16) as usize;
        let payload_off = read_u32_le(&bytes, 20) as usize;

        let table_end = HEADER_SIZE
            .checked_add(entry_count.saturating_mul(ENTRY_SIZE))
            .ok_or_else(|| PackError("SPPACK entry table overflow".into()))?;
        let strings_end = strings_off
            .checked_add(strings_size)
            .ok_or_else(|| PackError("SPPACK string pool overflow".into()))?;
        if table_end > strings_off || strings_end > payload_off || payload_off > bytes.len() {
            return Err(PackError("corrupt SPPACK section offsets".into()));
        }

        let mut entries = Vec::with_capacity(entry_count);
        let mut prev_path: Option<&str> = None;
        for i in 0..entry_count {
            let off = HEADER_SIZE + i * ENTRY_SIZE;
            let path_off = read_u32_le(&bytes, off) as usize;
            let data_off = read_u32_le(&bytes, off + 4) as usize;
            let stored_len = read_u32_le(&bytes, off + 8) as usize;
            let raw_len = read_u32_le(&bytes, off + 12) as usize;

            if path_off >= strings_size {
                return Err(PackError("SPPACK entry path_off out of bounds".into()));
            }
            let str_slice = &bytes[strings_off + path_off..strings_end];
            let nul_pos = str_slice
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| PackError("SPPACK path missing NUL terminator".into()))?;
            let path_str = std::str::from_utf8(&str_slice[..nul_pos])
                .map_err(|_| PackError("SPPACK path is not valid UTF-8".into()))?;
            if let Some(prev) = prev_path {
                if path_str < prev {
                    return Err(PackError("SPPACK entry table is not sorted".into()));
                }
            }
            prev_path = Some(path_str);

            let data_end = payload_off
                .checked_add(data_off)
                .and_then(|v| v.checked_add(stored_len))
                .ok_or_else(|| PackError("SPPACK payload offset overflow".into()))?;
            if data_end > bytes.len() {
                return Err(PackError("SPPACK entry payload out of bounds".into()));
            }
            if codec == PackCodec::Raw && stored_len != raw_len {
                return Err(PackError("SPPACK raw entry stored_len != raw_len".into()));
            }

            entries.push(MemEntry {
                path_off,
                path_len: nul_pos,
                data_off,
                stored_len,
                raw_len,
            });
        }

        Ok(Self {
            bytes,
            codec,
            strings_off,
            payload_off,
            entries,
        })
    }

    #[inline]
    fn entry_path(&self, e: &MemEntry) -> &str {
        let start = self.strings_off + e.path_off;
        // Validated as UTF-8 in `from_bytes`.
        std::str::from_utf8(&self.bytes[start..start + e.path_len]).unwrap()
    }

    fn get_exact(&self, path: &str) -> Result<Option<String>, PackError> {
        let idx = match self
            .entries
            .binary_search_by(|e| self.entry_path(e).cmp(path))
        {
            Ok(i) => i,
            Err(_) => return Ok(None),
        };
        let e = self.entries[idx];
        let slice = &self.bytes[self.payload_off + e.data_off
            ..self.payload_off + e.data_off + e.stored_len];
        let raw = match self.codec {
            PackCodec::Raw => slice.to_vec(),
            PackCodec::Lz4 => {
                if e.stored_len == e.raw_len {
                    slice.to_vec()
                } else {
                    lz4_decompress_block(slice, e.raw_len)?
                }
            }
        };
        String::from_utf8(raw)
            .map(Some)
            .map_err(|_| PackError(format!("SPPACK entry '{path}' is not valid UTF-8")))
    }

    fn list_paths(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|e| self.entry_path(e).to_owned())
            .collect()
    }
}

fn normalize_logical_path(path: &str) -> String {
    let s = path.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for seg in s.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(&last) = parts.last() {
                    if last != ".." {
                        parts.pop();
                        continue;
                    }
                }
                parts.push("..");
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

/// Strip `;` comments (outside double quotes) and trailing spaces while preserving exact line numbers.
fn strip_comments_preserve_lines(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let bytes = line.as_bytes();
        let mut in_quotes = false;
        let mut cut = bytes.len();
        for (i, &b) in bytes.iter().enumerate() {
            match b {
                b'"' => in_quotes = !in_quotes,
                b';' if !in_quotes => {
                    cut = i;
                    break;
                }
                _ => {}
            }
        }
        let trimmed = line[..cut].trim_end();
        out.push_str(trimmed);
        out.push('\n');
    }
    out
}

fn collect_files_recursive(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), PackError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| PackError(format!("failed to read '{}': {e}", dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| PackError(format!("read_dir error: {e}")))?;
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(root, &path, out)?;
        } else if path.is_file() {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if ext.eq_ignore_ascii_case("spasm")
                || ext.eq_ignore_ascii_case("inc")
                || ext.eq_ignore_ascii_case("spcl")
            {
                let rel = path
                    .strip_prefix(root)
                    .map_err(|e| PackError(format!("strip_prefix error: {e}")))?;
                let rel_str = normalize_logical_path(&rel.to_string_lossy());
                out.push((rel_str, path));
            }
        }
    }
    Ok(())
}

/// Kernel archive backed either by an in-memory `SPPK` blob or a live filesystem directory.
pub struct Pack(PackInner);

enum PackInner {
    Memory(MemPack),
    Dir(PathBuf),
}

impl Pack {
    /// Open an in-memory `SPPK` v1 archive.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, PackError> {
        Ok(Self(PackInner::Memory(MemPack::from_bytes(bytes)?)))
    }

    /// Open a directory on disk as a live `Pack` (useful for dev hot-reload).
    pub fn from_dir(dir: impl Into<PathBuf>) -> Result<Self, PackError> {
        let dir = dir.into();
        if !dir.is_dir() {
            return Err(PackError(format!(
                "kernel pack directory '{}' does not exist",
                dir.display()
            )));
        }
        Ok(Self(PackInner::Dir(dir)))
    }

    /// Pack all `.spasm`, `.spcl`, and `.inc` files under `dir` into an `SPPK` v1 byte vector.
    pub fn pack_dir(
        dir: &Path,
        codec: PackCodec,
        strip_comments: bool,
    ) -> Result<Vec<u8>, PackError> {
        if !dir.is_dir() {
            return Err(PackError(format!(
                "directory '{}' does not exist",
                dir.display()
            )));
        }
        let mut files = Vec::new();
        collect_files_recursive(dir, dir, &mut files)?;
        files.sort_by(|a, b| a.0.cmp(&b.0));

        let mut strings = Vec::new();
        let mut payload = Vec::new();
        let mut raw_entries: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(files.len());

        for (rel_path, full_path) in &files {
            let mut text = fs::read_to_string(full_path)
                .map_err(|e| PackError(format!("failed to read '{}': {e}", full_path.display())))?;
            // Never strip `;` comments on `.spcl` files (`;` is a statement terminator in SPCL).
            if strip_comments && !rel_path.ends_with(".spcl") {
                text = strip_comments_preserve_lines(&text);
            }
            let raw_bytes = text.as_bytes();
            let stored = match codec {
                PackCodec::Raw => raw_bytes.to_vec(),
                PackCodec::Lz4 => {
                    let c = lz4_compress_block(raw_bytes);
                    if c.len() < raw_bytes.len() {
                        c
                    } else {
                        raw_bytes.to_vec()
                    }
                }
            };

            let path_off = strings.len() as u32;
            strings.extend_from_slice(rel_path.as_bytes());
            strings.push(0);

            let data_off = payload.len() as u32;
            payload.extend_from_slice(&stored);

            raw_entries.push((
                path_off,
                data_off,
                stored.len() as u32,
                raw_bytes.len() as u32,
            ));
        }

        let entry_count = raw_entries.len() as u32;
        let strings_off = (HEADER_SIZE + raw_entries.len() * ENTRY_SIZE) as u32;
        let strings_size = strings.len() as u32;
        let payload_off = strings_off + strings_size;

        let mut out = Vec::with_capacity(payload_off as usize + payload.len());
        out.extend_from_slice(&PACK_MAGIC);
        out.extend_from_slice(&PACK_VERSION.to_le_bytes());
        out.extend_from_slice(&(codec as u16).to_le_bytes());
        out.extend_from_slice(&entry_count.to_le_bytes());
        out.extend_from_slice(&strings_off.to_le_bytes());
        out.extend_from_slice(&strings_size.to_le_bytes());
        out.extend_from_slice(&payload_off.to_le_bytes());

        for (path_off, data_off, stored_len, raw_len) in raw_entries {
            out.extend_from_slice(&path_off.to_le_bytes());
            out.extend_from_slice(&data_off.to_le_bytes());
            out.extend_from_slice(&stored_len.to_le_bytes());
            out.extend_from_slice(&raw_len.to_le_bytes());
        }
        out.extend_from_slice(&strings);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Look up an exact normalized path inside this pack.
    pub fn get_exact(&self, path: &str) -> Result<Option<String>, PackError> {
        let norm = normalize_logical_path(path);
        match &self.0 {
            PackInner::Memory(m) => m.get_exact(&norm),
            PackInner::Dir(root) => {
                if norm.starts_with("..") {
                    return Ok(None);
                }
                let p = root.join(&norm);
                if p.is_file() {
                    fs::read_to_string(&p)
                        .map(Some)
                        .map_err(|e| PackError(format!("failed to read '{}': {e}", p.display())))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Resolve `logical_path` across an overlay `chain` (most-specific first), falling back to exact `logical_path`.
    /// Returns `(resolved_path, source_text)`.
    pub fn resolve_for_chain(
        &self,
        logical_path: &str,
        chain: &[&str],
    ) -> Result<Option<(String, String)>, PackError> {
        let norm = normalize_logical_path(logical_path);
        for prefix in chain {
            let candidate = format!("{prefix}/{norm}");
            if let Some(src) = self.get_exact(&candidate)? {
                return Ok(Some((candidate, src)));
            }
        }
        if let Some(src) = self.get_exact(&norm)? {
            return Ok(Some((norm, src)));
        }
        Ok(None)
    }

    /// Resolve `logical_path` using `arch`'s target overlay chain.
    pub fn resolve_for_arch(
        &self,
        logical_path: &str,
        arch: Arch,
    ) -> Result<Option<(String, String)>, PackError> {
        self.resolve_for_chain(logical_path, arch.target_chain())
    }

    /// List all entries in a memory pack (or recursively in a directory pack).
    pub fn list_paths(&self) -> Result<Vec<String>, PackError> {
        match &self.0 {
            PackInner::Memory(m) => Ok(m.list_paths()),
            PackInner::Dir(root) => {
                let mut files = Vec::new();
                collect_files_recursive(root, root, &mut files)?;
                files.sort_by(|a, b| a.0.cmp(&b.0));
                Ok(files.into_iter().map(|(p, _)| p).collect())
            }
        }
    }

    /// Preprocess a source string using this pack (with optional `arch` overlay) for `.include` resolution.
    pub fn preprocess_source(
        &self,
        source: &str,
        arch: Option<Arch>,
        defines_spec: Option<&str>,
    ) -> Result<String, AsmError> {
        let defs = build_effective_defines(arch, defines_spec)?;
        let chain: &[&str] = arch.map_or(&[], Arch::target_chain);
        preprocess_with_options(source, &defs, |inc_path| {
            self.resolve_for_chain(inc_path, chain)
                .map_err(|e| e.0)?
                .map(|(_, s)| s)
                .ok_or_else(|| format!("include '{inc_path}' not found in pack"))
        })
    }

    /// Assemble a standalone source string using this pack (with optional `arch` overlay) for `.include` resolution.
    pub fn assemble_source(
        &self,
        source: &str,
        default_arch: Option<Arch>,
        defines_spec: Option<&str>,
    ) -> Result<Vec<u8>, AsmError> {
        let defs = build_effective_defines(default_arch, defines_spec)?;
        let chain: &[&str] = default_arch.map_or(&[], Arch::target_chain);
        assemble_with_options(source, default_arch, &defs, |inc_path| {
            self.resolve_for_chain(inc_path, chain)
                .map_err(|e| e.0)?
                .map(|(_, s)| s)
                .ok_or_else(|| format!("include '{inc_path}' not found in pack"))
        })
    }

    /// Resolve `name` inside this pack for `arch`, preprocess with `defines_spec`, and assemble to bytecode.
    pub fn assemble_kernel(
        &self,
        arch: Arch,
        name: &str,
        defines_spec: Option<&str>,
    ) -> Result<Vec<u8>, AsmError> {
        let (resolved, src) = self
            .resolve_for_arch(name, arch)
            .map_err(|e| AsmError::new(0, e.0))?
            .ok_or_else(|| {
                AsmError::new(
                    0,
                    format!(
                        "kernel '{name}' not found in pack for target '{}' (chain: {})",
                        arch.model(),
                        arch.target_chain_str()
                    ),
                )
            })?;
        let defs = build_effective_defines(Some(arch), defines_spec)?;
        let chain = arch.target_chain();
        let parent_dir = resolved.rfind('/').map(|idx| resolved[..idx].to_owned());
        assemble_with_options(&src, Some(arch), &defs, |inc_path| {
            // 1) Try target overlay chain (so `arch/ops.inc` / `arch/tuning.inc` pick the closest match)
            if let Some((_, s)) = self.resolve_for_chain(inc_path, chain).map_err(|e| e.0)? {
                return Ok(s);
            }
            // 2) Try relative to the resolved kernel's own directory
            if let Some(ref pdir) = parent_dir {
                let rel = format!("{pdir}/{inc_path}");
                if let Some(s) = self.get_exact(&rel).map_err(|e| e.0)? {
                    return Ok(s);
                }
            }
            Err(format!("include '{inc_path}' not found in pack"))
        })
        .map_err(|mut err| {
            if err.file.is_none() {
                err.file = Some(resolved);
            }
            err
        })
    }
}

/// Combine auto-injected target defines (`SPASM_VENDOR`, `SPASM_FAMILY`, `SPASM_UARCH`, `SPASM_MODEL`,
/// plus numeric hardware capability flags `SPASM_HAS_*`, `SPASM_IS_*`, `SPASM_NATIVE_W`, `SPASM_LDS_BYTES`)
/// with user-supplied `defines_spec` (`"KEY=VAL,KEY2=VAL2"`). User defines override defaults.
pub fn build_effective_defines(
    arch: Option<Arch>,
    defines_spec: Option<&str>,
) -> Result<Vec<(String, String)>, AsmError> {
    let mut defs = Vec::new();
    if let Some(a) = arch {
        for (k, v) in a.default_defines() {
            defs.push((k.to_owned(), format!("\"{v}\"")));
        }
        for (k, v) in a.capability_defines() {
            defs.push((k.to_owned(), v));
        }
    }
    if let Some(spec) = defines_spec {
        defs.extend(parse_defines(spec)?);
    }
    Ok(defs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_roundtrip_various() {
        let cases: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"a".to_vec(),
            b"hello world".to_vec(),
            b"v_fma_f32 v0, v1, v2, v0\n".repeat(200),
            (0..4096u32).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect(),
        ];
        for src in cases {
            let comp = lz4_compress_block(&src);
            let dec = lz4_decompress_block(&comp, src.len()).unwrap();
            assert_eq!(dec, src);
        }
    }

    #[test]
    fn pack_overlay_and_defines_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("spasm_pack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("amd/rdna/rdna35/gfx1150/arch")).unwrap();
        fs::create_dir_all(tmp.join("amd/rdna/rdna35/arch")).unwrap();
        fs::create_dir_all(tmp.join("amd/rdna")).unwrap();

        fs::write(
            tmp.join("amd/rdna/rdna35/arch/tuning.inc"),
            ".ifndef VAL\n.equ VAL, 10\n.endif\n",
        )
        .unwrap();
        fs::write(
            tmp.join("amd/rdna/rdna35/gfx1150/arch/tuning.inc"),
            ".equ VAL, 42\n.include \"amd/rdna/rdna35/arch/tuning.inc\"\n",
        )
        .unwrap();
        fs::write(
            tmp.join("amd/rdna/test_k.spasm"),
            ".include \"arch/tuning.inc\"\n\
             .ifeqs \"$(SPASM_UARCH)\", \"rdna35\"\n\
             .arch gfx1150\n\
             .else\n\
             .arch gfx1201\n\
             .endif\n\
             v_mov_b32 v0, $(VAL + EXTRA)\n\
             s_endpgm\n",
        )
        .unwrap();

        let blob = Pack::pack_dir(&tmp, PackCodec::Lz4, true).unwrap();
        let pack = Pack::from_bytes(blob).unwrap();

        // gfx1150 picks gfx1150/arch/tuning.inc (VAL=42) + EXTRA=5 => 47
        let bc1150 = pack
            .assemble_kernel(Arch::Rdna35Gfx1150, "test_k.spasm", Some("EXTRA=5"))
            .unwrap();
        let dis1150 = crate::disassemble_bytecode(&bc1150).unwrap();
        assert!(dis1150.contains("47"), "got:\n{dis1150}");

        // gfx1151 falls back to rdna35/arch/tuning.inc (VAL=10) + EXTRA=5 => 15
        let bc1151 = pack
            .assemble_kernel(Arch::Rdna35Gfx1151, "test_k.spasm", Some("EXTRA=5"))
            .unwrap();
        let dis1151 = crate::disassemble_bytecode(&bc1151).unwrap();
        assert!(dis1151.contains("15"), "got:\n{dis1151}");

        // Verify capability defines are injected into .spasm preprocessing
        let gcn5_defs = build_effective_defines(Some(Arch::Gcn5Gfx90c), None).unwrap();
        assert!(gcn5_defs.iter().any(|(k, v)| k == "SPASM_HAS_DOT4" && v == "0"));
        assert!(gcn5_defs.iter().any(|(k, v)| k == "SPASM_HAS_FP16_2X" && v == "1"));
        assert!(gcn5_defs.iter().any(|(k, v)| k == "SPASM_NATIVE_W" && v == "64"));
        let sm75_defs = build_effective_defines(Some(Arch::NvTuringSm75), None).unwrap();
        assert!(sm75_defs.iter().any(|(k, v)| k == "SPASM_HAS_DOT4" && v == "1"));
        assert!(sm75_defs.iter().any(|(k, v)| k == "SPASM_HAS_UNALIGNED_VEC4" && v == "0"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
