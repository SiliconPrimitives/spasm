//! `spasm-lang` — compiler for `.spcl` (SPASM Common Language).
//!
//! Lowers portable, explicit-SIMD `.spcl` kernels (with optional inline `@asm` handovers)
//! directly to readable target `.spasm` assembly and `SPASM` bytecode for AMD RDNA GPUs
//! (`gfx1150`..`gfx1153`, `gfx1200`..`gfx1201`) and x86-64 CPUs (`x86_64`, `x86_64_avx2`,
//! `x86_64_avx512`). Zero external dependencies.

pub mod ast;
pub mod ir;
pub mod lexer;
pub mod lower_nv;
pub mod lower_rdna;
pub mod lower_x86_64;
pub mod opt;
pub mod parser;
pub mod regalloc;
pub mod typeck;

use spasm_isa::{assemble_with_options, build_effective_defines, parse_defines, Arch, Pack};
use std::collections::HashSet;
use std::fmt;

#[derive(Debug, Clone)]
pub struct LangError {
    pub line: usize,
    pub col: usize,
    pub message: String,
}

impl LangError {
    pub fn new(line: usize, col: usize, msg: impl Into<String>) -> Self {
        Self {
            line,
            col,
            message: msg.into(),
        }
    }
}

impl fmt::Display for LangError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 && self.col > 0 {
            write!(f, "{}:{}: {}", self.line, self.col, self.message)
        } else if self.line > 0 {
            write!(f, "line {}: {}", self.line, self.message)
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for LangError {}

/// Expand top-level `include "path";` directives recursively with automatic include-once
/// deduplication and cycle detection.
///
/// `resolve` maps `(current_file_opt, raw_include_path)` -> `(canonical_key, source_text)`.
pub fn expand_includes<F>(
    root_name: Option<&str>,
    src: &str,
    mut resolve: F,
) -> Result<String, LangError>
where
    F: FnMut(Option<&str>, &str) -> Result<(String, String), String>,
{
    fn recurse<F>(
        cur_file: Option<&str>,
        src: &str,
        resolve: &mut F,
        seen: &mut HashSet<String>,
        stack: &mut Vec<String>,
        out: &mut String,
    ) -> Result<(), LangError>
    where
        F: FnMut(Option<&str>, &str) -> Result<(String, String), String>,
    {
        let mut in_block_comment = false;
        for (idx, line) in src.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();
            if in_block_comment {
                out.push_str(line);
                out.push('\n');
                if trimmed.contains("*/") {
                    in_block_comment = false;
                }
                continue;
            }
            if trimmed.starts_with("/*") && !trimmed.contains("*/") {
                in_block_comment = true;
                out.push_str(line);
                out.push('\n');
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("include") {
                if rest.starts_with(|c: char| c.is_ascii_whitespace() || c == '"') {
                    let rest = rest.trim_start();
                    // Strip trailing `// ...` comment if present outside quotes
                    if let Some(after_q) = rest.strip_prefix('"') {
                        if let Some(end_q) = after_q.find('"') {
                            let inc_path = &after_q[..end_q];
                            let after_str = after_q[end_q + 1..].trim_start();
                            if !after_str.starts_with(';') {
                                return Err(LangError::new(
                                    line_no,
                                    1,
                                    "expected `;` after `include \"...\"`",
                                ));
                            }
                            let (canon, inc_src) =
                                resolve(cur_file, inc_path).map_err(|msg| {
                                    LangError::new(
                                        line_no,
                                        1,
                                        format!("failed to include '{inc_path}': {msg}"),
                                    )
                                })?;
                            if stack.iter().any(|s| s == &canon) {
                                return Err(LangError::new(
                                    line_no,
                                    1,
                                    format!("cyclic include detected for '{inc_path}'"),
                                ));
                            }
                            if seen.insert(canon.clone()) {
                                stack.push(canon.clone());
                                recurse(Some(&canon), &inc_src, resolve, seen, stack, out)?;
                                stack.pop();
                            }
                            continue;
                        }
                    }
                    return Err(LangError::new(
                        line_no,
                        1,
                        "expected `include \"path/to/file.spcl\";`",
                    ));
                }
            }
            out.push_str(line);
            out.push('\n');
        }
        Ok(())
    }

    let mut seen = HashSet::new();
    let mut stack = Vec::new();
    if let Some(r) = root_name {
        seen.insert(r.to_owned());
        stack.push(r.to_owned());
    }
    let mut out = String::with_capacity(src.len());
    recurse(root_name, src, &mut resolve, &mut seen, &mut stack, &mut out)?;
    Ok(out)
}

/// Normalize a POSIX-style relative path inside a pack (resolving `.` and `..`).
fn normalize_pack_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

/// Compile a `.spcl` source string to target `.spasm` assembly text for `arch`,
/// resolving any top-level `include "path";` directives via `resolve`.
pub fn compile_to_spasm_with_includes<F>(
    root_name: Option<&str>,
    src: &str,
    arch: Arch,
    defines: &[(String, String)],
    resolve: F,
) -> Result<String, LangError>
where
    F: FnMut(Option<&str>, &str) -> Result<(String, String), String>,
{
    let expanded = expand_includes(root_name, src, resolve)?;
    let prog = parser::parse_program(&expanded)?;
    let target = typeck::TargetProps::for_arch(arch);
    let checked = typeck::check_program(&prog, target, defines)?;
    if arch.is_x86_64() {
        lower_x86_64::lower_to_x86_64(&checked, arch)
    } else if arch.is_rdna35() || arch.is_rdna4() || arch.is_gcn5() {
        lower_rdna::lower_to_rdna(&checked, arch)
    } else if arch.is_nvidia() {
        lower_nv::lower_to_nv(&checked, arch)
    } else {
        Err(LangError::new(
            0,
            0,
            format!("unsupported target architecture '{}'", arch.model()),
        ))
    }
}

/// Compile a `.spcl` source string to target `.spasm` assembly text for `arch`.
pub fn compile_to_spasm(
    src: &str,
    arch: Arch,
    defines: &[(String, String)],
) -> Result<String, LangError> {
    compile_to_spasm_with_includes(None, src, arch, defines, |_, p| {
        Err(format!("no include resolver configured for '{p}'"))
    })
}

/// Compile a `.spcl` source string all the way to `SPASM` bytecode for `arch`,
/// resolving any top-level `include "path";` directives via `resolve`.
pub fn compile_to_bytecode_with_includes<F>(
    root_name: Option<&str>,
    src: &str,
    arch: Arch,
    defines: &[(String, String)],
    resolve: F,
) -> Result<Vec<u8>, LangError>
where
    F: FnMut(Option<&str>, &str) -> Result<(String, String), String>,
{
    let asm_src = compile_to_spasm_with_includes(root_name, src, arch, defines, resolve)?;
    let mut eff_defs = build_effective_defines(Some(arch), None)
        .map_err(|e| LangError::new(0, 0, e.to_string()))?;
    eff_defs.extend(defines.iter().cloned());
    assemble_with_options(&asm_src, Some(arch), &eff_defs, |inc| {
        Err(format!("unexpected include '{inc}' in compiled .spcl"))
    })
    .map_err(|e| {
        LangError::new(
            e.line,
            0,
            format!("assembled .spcl error: {e}\n--- generated .spasm ---\n{asm_src}"),
        )
    })
}

/// Compile a `.spcl` source string all the way to `SPASM` bytecode for `arch`.
pub fn compile_to_bytecode(
    src: &str,
    arch: Arch,
    defines: &[(String, String)],
) -> Result<Vec<u8>, LangError> {
    compile_to_bytecode_with_includes(None, src, arch, defines, |_, p| {
        Err(format!("no include resolver configured for '{p}'"))
    })
}

/// Resolve and compile a kernel from a `Pack` for `arch`, supporting both `.spasm` and `.spcl`.
///
/// Resolution order at every overlay level in `arch.target_chain()`:
/// - If `name` already ends with `.spasm` or `.spcl`, looks up that exact extension across the chain.
/// - Otherwise (extensionless stem like `"rms_norm"`), prefers `<dir>/<name>.spasm` over
///   `<dir>/<name>.spcl` at the same overlay level, so a hand-rolled target `.spasm` cleanly
///   shadows a portable `.spcl` fallback!
pub fn compile_pack_kernel(
    pack: &Pack,
    arch: Arch,
    name: &str,
    defines_spec: Option<&str>,
) -> Result<Vec<u8>, LangError> {
    let (resolved, src) = resolve_pack_kernel(pack, arch, name)?;
    if resolved.ends_with(".spcl") {
        let defs = match defines_spec {
            Some(s) if !s.trim().is_empty() => {
                parse_defines(s).map_err(|e| LangError::new(0, 0, e.to_string()))?
            }
            _ => Vec::new(),
        };
        compile_to_bytecode_with_includes(
            Some(&resolved),
            &src,
            arch,
            &defs,
            |cur_file, inc_path| {
                let mut candidates = Vec::new();
                if let Some(cur) = cur_file {
                    if let Some((dir, _)) = cur.rsplit_once('/') {
                        candidates.push(normalize_pack_path(&format!("{dir}/{inc_path}")));
                    }
                }
                candidates.push(normalize_pack_path(&format!("common/{inc_path}")));
                candidates.push(normalize_pack_path(inc_path));
                for cand in &candidates {
                    if let Some(text) = pack.get_exact(cand).map_err(|e| e.to_string())? {
                        return Ok((cand.clone(), text));
                    }
                }
                Err(format!(
                    "not found in pack (tried: {})",
                    candidates.join(", ")
                ))
            },
        )
        .map_err(|e| LangError::new(e.line, e.col, format!("{resolved}: {}", e.message)))
    } else {
        pack.assemble_kernel(arch, &resolved, defines_spec)
            .map_err(|e| LangError::new(e.line, 0, e.to_string()))
    }
}

/// Resolve `(resolved_path, source_text)` for `name` in `pack` for `arch`, preferring `.spasm`
/// over `.spcl` at each overlay level when `name` has no extension.
pub fn resolve_pack_kernel(
    pack: &Pack,
    arch: Arch,
    name: &str,
) -> Result<(String, String), LangError> {
    if name.ends_with(".spasm") || name.ends_with(".spcl") {
        return pack
            .resolve_for_arch(name, arch)
            .map_err(|e| LangError::new(0, 0, e.to_string()))?
            .ok_or_else(|| {
                LangError::new(
                    0,
                    0,
                    format!(
                        "kernel '{name}' not found in pack for '{}' (chain: {})",
                        arch.model(),
                        arch.target_chain_str()
                    ),
                )
            });
    }
    let spasm_name = format!("{name}.spasm");
    let spcl_name = format!("{name}.spcl");
    for prefix in arch.target_chain() {
        let cand_spasm = format!("{prefix}/{spasm_name}");
        if let Some(src) = pack
            .get_exact(&cand_spasm)
            .map_err(|e| LangError::new(0, 0, e.to_string()))?
        {
            return Ok((cand_spasm, src));
        }
        let cand_spcl = format!("{prefix}/{spcl_name}");
        if let Some(src) = pack
            .get_exact(&cand_spcl)
            .map_err(|e| LangError::new(0, 0, e.to_string()))?
        {
            return Ok((cand_spcl, src));
        }
    }
    if let Some(src) = pack
        .get_exact(&spasm_name)
        .map_err(|e| LangError::new(0, 0, e.to_string()))?
    {
        return Ok((spasm_name, src));
    }
    if let Some(src) = pack
        .get_exact(&spcl_name)
        .map_err(|e| LangError::new(0, 0, e.to_string()))?
    {
        return Ok((spcl_name, src));
    }
    Err(LangError::new(
        0,
        0,
        format!(
            "kernel '{name}' (.spasm/.spcl) not found in pack for '{}' (chain: {})",
            arch.model(),
            arch.target_chain_str()
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RMS_NORM_SPCL: &str = r#"
        const HAS_WEIGHT: bool = false;

        kernel rms_norm(
            x: ptr<f32>,
            w: ptr<f32>,
            out: ptr<f32>,
            d: u32,
            eps: f32,
        ) {
            let row = gid.x;
            let row_off = mul_wide(row, d);
            let rx = x + row_off;
            let ro = out + row_off;

            let mut acc = splat(0.0);
            for i in 0..d step W {
                let m = (i + lane_id()) < d;
                let v = vload_masked(rx + i, m, 0.0);
                acc = fma(v, v, acc);
            }

            let sum = reduce_sum(acc);
            let inv_rms = rsqrt(sum / (d as f32) + eps);
            let vscale = splat(inv_rms);

            for i in 0..d step W {
                let m = (i + lane_id()) < d;
                let mut v = vload_masked(rx + i, m, 0.0) * vscale;
                if const HAS_WEIGHT {
                    v = v * vload_masked(w + i, m, 1.0);
                }
                vstore_masked(ro + i, v, m);
            }
        }
    "#;

    const FMA_TILE_SPCL: &str = r#"
        kernel fma_tile(
            a: ptr<f32>,
            b: ptr<f32>,
            out: ptr<f32>,
            n: u32,
            alpha: f32,
        ) {
            let base = gid.x * 64;
            let va = splat(alpha);
            for k in 0..64 step W {
                let idx = base + k;
                let m = (idx + lane_id()) < n;
                let x = vload_masked(a + idx, m, 0.0);
                let y = vload_masked(b + idx, m, 0.0);
                vstore_masked(out + idx, fma(x, va, y), m);
            }
        }
    "#;

    const ASM_HANDOVER_SPCL: &str = r#"
        kernel dot_handover(
            a: ptr<f32>,
            b: ptr<f32>,
            out: ptr<f32>,
            n: u32,
        ) {
            let row = gid.x;
            let off = mul_wide(row, n);
            let pa = a + off;
            let pb = b + off;

            let mut acc = splat(0.0);
            for i in 0..n step W {
                let m = (i + lane_id()) < n;
                let x = vload_masked(pa + i, m, 0.0);
                let y = vload_masked(pb + i, m, 0.0);
                @asm(in(x, y), inout(acc), scratch(s=1, v=1)) {
                    @target(rdna) {
                        v_fma_f32 $(acc), $(x), $(y), $(acc)
                    }
                    @target(avx512) {
                        vfmadd231ps $(acc), $(x), $(y)
                    }
                    @fallback {
                        acc = fma(x, y, acc);
                    }
                }
            }
            let total = reduce_sum(acc);
            store(out + row, total);
        }
    "#;

    #[test]
    fn compiles_rms_norm_for_all_four_targets() {
        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::NvTuringSm75,
        ] {
            for defs in [vec![], vec![("HAS_WEIGHT".to_owned(), "1".to_owned())]] {
                let bc = compile_to_bytecode(RMS_NORM_SPCL, arch, &defs)
                    .unwrap_or_else(|e| panic!("failed for {}: {e}", arch.model()));
                assert!(!bc.is_empty());
            }
        }
    }

    #[test]
    fn compiles_fma_tile_and_handover_for_all_targets() {
        for src in [FMA_TILE_SPCL, ASM_HANDOVER_SPCL] {
            for arch in [
                Arch::Rdna35Gfx1150,
                Arch::Rdna4Gfx1201,
                Arch::X86_64Avx512,
                Arch::X86_64Avx2,
                Arch::NvTuringSm75,
            ] {
                let bc = compile_to_bytecode(src, arch, &[])
                    .unwrap_or_else(|e| panic!("failed for {}: {e}", arch.model()));
                assert!(!bc.is_empty());
            }
        }
    }

    #[test]
    fn rejects_mask_in_uniform_if() {
        let bad = r#"
            kernel bad(n: u32) {
                let m = lane_id() < n;
                if m {
                    return;
                }
            }
        "#;
        let err = compile_to_spasm(bad, Arch::Rdna35Gfx1150, &[]).unwrap_err();
        assert!(err.message.contains("uniform `bool`"), "got: {}", err.message);
    }

    #[test]
    fn rejects_immutable_assign() {
        let bad = r#"
            kernel bad(n: u32) {
                let x = n;
                x = 1;
            }
        "#;
        let err = compile_to_spasm(bad, Arch::X86_64Avx512, &[]).unwrap_err();
        assert!(err.message.contains("immutable"), "got: {}", err.message);
    }

    #[test]
    fn builtin_capability_consts_branch_cleanly_across_targets() {
        let src = r#"
            @waves(2)
            kernel cap_probe(inp: ptr<u32>, out: ptr<u32>) {
                let mut mask: u32 = 0;
                if const IS_GPU { mask = mask | 1; }
                if const IS_CPU { mask = mask | 2; }
                if const HAS_DOT4 { mask = mask | 4; }
                if const HAS_FP16_2X { mask = mask | 8; }
                if const HAS_WMMA { mask = mask | 16; }
                if const HAS_LUT16_B8 { mask = mask | 32; }
                if const HAS_VPERM { mask = mask | 64; }
                if const HAS_UNALIGNED_VEC4 { mask = mask | 128; }
                if const NATIVE_W == 64 && W == 64 && LDS_BYTES == 65536 { mask = mask | 256; }
                if const NATIVE_W == 32 && W == 32 { mask = mask | 512; }
                if const NATIVE_W == 16 && W == 16 { mask = mask | 1024; }
                if const NATIVE_W == 8 && W == 8 { mask = mask | 2048; }
                let x = vload(inp);
                let mut y = x ^ splat(mask);
                if const HAS_DOT4 {
                    y = dot4_u8_i8(x, y, splat(0 as i32)) as vec<u32>;
                } else if const HAS_FP16_2X {
                    y = hfma2(x, y, splat(0));
                }
                vstore(out, y);
            }
        "#;
        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::NvTuringSm75,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::X86_64Baseline,
        ] {
            let asm = compile_to_spasm(src, arch, &[])
                .unwrap_or_else(|e| panic!("cap_probe asm failed for {}: {e}", arch.model()));
            let bc = compile_to_bytecode(src, arch, &[])
                .unwrap_or_else(|e| panic!("cap_probe bc failed for {}: {e}", arch.model()));
            assert!(!bc.is_empty());
            if arch.is_gcn5() {
                assert!(asm.contains("v_pk_fma_f16"), "GCN5 should take HAS_FP16_2X branch:\n{asm}");
                assert!(!asm.contains("v_dot4"), "GCN5 should not take HAS_DOT4 branch:\n{asm}");
                assert!(asm.contains("0x1c9") || asm.contains("457"), "GCN5 cap mask mismatch:\n{asm}");
            } else if arch.is_rdna35() || arch.is_rdna4() {
                assert!(asm.contains("v_dot4_i32_iu8"), "RDNA should take HAS_DOT4 branch:\n{asm}");
            } else if arch.is_nvidia() {
                assert!(asm.contains("IDP4A.U8.S8"), "Turing should take HAS_DOT4 branch:\n{asm}");
            } else if arch == Arch::X86_64Avx512 {
                assert!(asm.contains("vpdpbusd"), "AVX-512 should take HAS_DOT4 branch:\n{asm}");
            }
        }
    }

    #[test]
    fn rejects_shadowing_builtin_cap_const() {
        let bad = r#"
            const HAS_DOT4: bool = true;
            kernel bad(p: ptr<u32>) {
                store(p, 0);
            }
        "#;
        let err = compile_to_spasm(bad, Arch::Gcn5Gfx90c, &[]).unwrap_err();
        assert!(err.message.contains("shadows built-in"), "got: {}", err.message);
    }

    #[test]
    fn explicit_unroll_and_deferred_wait_load() {
        let src = r#"
            kernel fma_unrolled(a: ptr<f32>, b: ptr<f32>, out: ptr<f32>, n: u32, alpha: f32) {
                let base = gid.x * 64;
                let va = splat(alpha);
                @unroll for k in 0..64 step W {
                    let idx = base + k;
                    let m = (idx + lane_id()) < n;
                    let x = vload_masked(a + idx, m, 0.0);
                    let y = vload_masked(b + idx, m, 0.0);
                    vstore_masked(out + idx, fma(x, va, y), m);
                }
            }
        "#;
        let rdna = compile_to_spasm(src, Arch::Rdna35Gfx1150, &[]).unwrap();
        // Full unroll of 0..64 step 32 -> 2 straight-line chunks, ZERO loop branches!
        assert!(!rdna.contains(".L_for_"), "expected branchless unroll:\n{rdna}");
        // 4 global_load_b32 total (2 per chunk), but deferred wait_load emits ONLY 2 vmcnt(0) (1 per chunk)!
        let loads = rdna.matches("global_load_b32").count();
        let waits = rdna.matches("s_waitcnt vmcnt(0)").count();
        assert_eq!(loads, 4, "expected 4 loads:\n{rdna}");
        assert_eq!(waits, 2, "expected 2 batched wait_loads (1 per pair), got {waits}:\n{rdna}");

        // Must assemble cleanly on all 4 targets (including 8x unroll on AVX2 without exhausting ymm!)
        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::NvTuringSm75,
        ] {
            let bc = compile_to_bytecode(src, arch, &[]).unwrap();
            assert!(!bc.is_empty());
        }
    }

    #[test]
    fn rejects_full_unroll_on_runtime_bound() {
        let bad = r#"
            kernel bad(n: u32) {
                @unroll for i in 0..n step W {
                    let _m = (i + lane_id()) < n;
                }
            }
        "#;
        let err = compile_to_spasm(bad, Arch::Rdna35Gfx1150, &[]).unwrap_err();
        assert!(err.message.contains("compile-time constant"), "got: {}", err.message);
    }

    #[test]
    fn inline_fn_with_shared_ptr_nested_and_void_all_targets() {
        let src = r#"
            fn row_ptr(base: ptr<f32>, row: u32, stride: u32) -> ptr<f32> {
                return base + mul_wide(row, stride);
            }

            fn square(x: vec<f32>) -> vec<f32> {
                return x * x;
            }

            fn gelu(x: vec<f32>) -> vec<f32> {
                let k0 = splat(0.7978845608);
                let k1 = splat(0.044715);
                let half = splat(0.5);
                let one = splat(1.0);
                let inner = k0 * fma(k1, x * square(x), x);
                return half * x * (one + tanh(inner));
            }

            fn wg_reduce_sum(acc: vec<f32>, buf: shared<f32>) -> f32 {
                let wsum = reduce_sum(acc);
                if const NUM_WAVES == 1 {
                    return wsum;
                }
                sstore(buf, wave_id(), wsum);
                barrier();
                let mut total = 0.0;
                @unroll for w in 0..NUM_WAVES {
                    total = total + sload(buf, w);
                }
                barrier();
                return total;
            }

            fn store_row_scale(dst: ptr<f32>, idx: u32, val: f32) {
                store(dst + idx, val);
            }

            @waves(4)
            kernel fn_combo(x: ptr<f32>, out: ptr<f32>, sums: ptr<f32>, n: u32) {
                shared partial: [f32; 4];
                let row = gid.x;
                let rx = row_ptr(x, row, n);
                let ro = row_ptr(out, row, n);
                let wid = wave_id();
                let mut acc = splat(0.0);
                let stride = NUM_WAVES * W;
                let start = wid * W;
                for i in start..n step stride {
                    let m = (i + lane_id()) < n;
                    let v = gelu(vload_masked(rx + i, m, 0.0));
                    vstore_masked(ro + i, v, m);
                    acc = acc + select(m, v, splat(0.0));
                }
                let s = wg_reduce_sum(acc, partial);
                if wid == 0 {
                    store_row_scale(sums, row, s);
                }
            }
        "#;
        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::NvTuringSm75,
        ] {
            let bc = compile_to_bytecode(src, arch, &[])
                .unwrap_or_else(|e| panic!("failed for {}: {e}", arch.model()));
            assert!(!bc.is_empty());
        }
    }

    #[test]
    fn inline_fn_error_checks() {
        let recursive = r#"
            fn a(x: u32) -> u32 { return b(x); }
            fn b(x: u32) -> u32 { return a(x); }
            kernel k(n: u32) { let _v = a(n); }
        "#;
        let err = compile_to_spasm(recursive, Arch::Rdna35Gfx1150, &[]).unwrap_err();
        assert!(err.message.contains("recursive"), "got: {}", err.message);

        let void_in_expr = r#"
            fn noop(x: u32) { let _y = x; }
            kernel k(n: u32) { let _v = noop(n); }
        "#;
        let err = compile_to_spasm(void_in_expr, Arch::X86_64Avx512, &[]).unwrap_err();
        assert!(err.message.contains("void"), "got: {}", err.message);

        let wrong_shared = r#"
            fn take_f32(b: shared<f32>) -> f32 { return sload(b, 0); }
            kernel k(out: ptr<f32>) {
                shared ints: [u32; 4];
                store(out, take_f32(ints));
            }
        "#;
        let err = compile_to_spasm(wrong_shared, Arch::Rdna35Gfx1150, &[]).unwrap_err();
        assert!(err.message.contains("shared<f32>"), "got: {}", err.message);

        let shadow_builtin = r#"
            fn fma(a: f32) -> f32 { return a; }
            kernel k(n: u32) { return; }
        "#;
        let err = compile_to_spasm(shadow_builtin, Arch::Rdna35Gfx1150, &[]).unwrap_err();
        assert!(err.message.contains("shadows built-in"), "got: {}", err.message);

        let early_runtime_ret = r#"
            fn bad_ret(x: u32) -> u32 {
                if x == 0 {
                    return 1;
                }
                return x;
            }
            kernel k(out: ptr<u32>, n: u32) { store(out, bad_ret(n)); }
        "#;
        let err = compile_to_spasm(early_runtime_ret, Arch::Rdna35Gfx1150, &[]).unwrap_err();
        assert!(err.message.contains("early `return`"), "got: {}", err.message);
    }

    #[test]
    fn spcl_includes_diamond_once_and_cycle_detection() {
        let base_h = "fn double(x: vec<f32>) -> vec<f32> { return x + x; }\n";
        let a_h = "include \"base.spcl\";\nfn quad(x: vec<f32>) -> vec<f32> { return double(double(x)); }\n";
        let b_h = "include \"base.spcl\";\nfn plus_double(x: vec<f32>) -> vec<f32> { return x + double(x); }\n";
        let main = r#"
            include "a.spcl";
            include "b.spcl";
            kernel k(x: ptr<f32>, out: ptr<f32>, n: u32) {
                let m = lane_id() < n;
                let v = vload_masked(x, m, 0.0);
                vstore_masked(out, quad(v) + plus_double(v), m);
            }
        "#;
        let resolver = |_: Option<&str>, path: &str| -> Result<(String, String), String> {
            match path {
                "base.spcl" => Ok(("base.spcl".to_owned(), base_h.to_owned())),
                "a.spcl" => Ok(("a.spcl".to_owned(), a_h.to_owned())),
                "b.spcl" => Ok(("b.spcl".to_owned(), b_h.to_owned())),
                other => Err(format!("not found: {other}")),
            }
        };
        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::NvTuringSm75,
        ] {
            let bc = compile_to_bytecode_with_includes(Some("main.spcl"), main, arch, &[], resolver)
                .unwrap();
            assert!(!bc.is_empty());
        }

        // Cycle check
        let cyc_err = compile_to_spasm_with_includes(
            Some("a.spcl"),
            "include \"b.spcl\";\nkernel k(n: u32) { return; }\n",
            Arch::Rdna35Gfx1150,
            &[],
            |_, p| match p {
                "a.spcl" => Ok(("a.spcl".to_owned(), "include \"b.spcl\";\n".to_owned())),
                "b.spcl" => Ok(("b.spcl".to_owned(), "include \"a.spcl\";\n".to_owned())),
                _ => Err("missing".to_owned()),
            },
        )
        .unwrap_err();
        assert!(cyc_err.message.contains("cyclic"), "got: {}", cyc_err.message);
    }

    #[test]
    fn str_const_is_null_and_rounding_all_targets() {
        let src = r#"
            const OP: str = "floor";
            kernel k(x: ptr<f32>, opt_add: ptr<f32>, out: ptr<f32>, n: u32) {
                let m = lane_id() < n;
                let v = vload_masked(x, m, 0.0);
                let mut y = v;
                if const OP == "floor" {
                    y = floor(v);
                } else if const OP == "ceil" {
                    y = ceil(v);
                } else {
                    y = trunc(v);
                }
                if !is_null(opt_add) {
                    y = y + vload_masked(opt_add, m, 0.0);
                }
                vstore_masked(out, y, m);
            }
        "#;
        for op in ["floor", "ceil", "trunc"] {
            let defs = vec![("OP".to_owned(), op.to_owned())];
            for arch in [
                Arch::Rdna35Gfx1150,
                Arch::Rdna4Gfx1201,
                Arch::X86_64Avx512,
                Arch::X86_64Avx2,
                Arch::NvTuringSm75,
            ] {
                let bc = compile_to_bytecode(src, arch, &defs)
                    .unwrap_or_else(|e| panic!("failed op={op} arch={}: {e}", arch.model()));
                assert!(!bc.is_empty());
            }
        }
    }

    #[test]
    fn u16_i16_vector_ops_all_targets() {
        let src = r#"
            kernel copy_16(a: ptr<u16>, b: ptr<i16>, out_u: ptr<u16>, out_i: ptr<i16>, n: u32) {
                let idx = gid.x * W;
                let i0 = splat(idx) + lane_id();
                let m = i0 < splat(n);
                let u = vload_masked(a + idx, m, 0 as u16);
                vstore_masked(out_u + idx, u, m);
                let s = vgather_masked(b, i0 * splat(2), m, 0 as i16);
                vscatter_masked(out_i, i0 * splat(2), s, m);
            }
        "#;
        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::NvTuringSm75,
        ] {
            let bc = compile_to_bytecode(src, arch, &[])
                .unwrap_or_else(|e| panic!("failed u16/i16 arch={}: {e}", arch.model()));
            assert!(!bc.is_empty());
        }
    }

    #[test]
    fn u8_i8_and_mul_hi_all_targets() {
        let src = r#"
            kernel k(a: ptr<u8>, b: ptr<i8>, out_u: ptr<u8>, out_i: ptr<i8>, n: u32, recip: u32) {
                let q0 = mul_hi(gid.x, recip);
                let idx = (gid.x + q0 - q0) * W;
                let i0 = splat(idx) + lane_id();
                let m = i0 < splat(n);
                let qv = mul_hi(i0, splat(recip));
                let u = vload_masked(a + idx, m, 0 as u8);
                vstore_masked(out_u + idx, u, m);
                let s = vgather_masked(b, i0 + (qv - qv), m, 0 as i8);
                vscatter_masked(out_i, i0, s, m);
            }
        "#;
        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::NvTuringSm75,
        ] {
            let bc = compile_to_bytecode(src, arch, &[])
                .unwrap_or_else(|e| panic!("failed u8/i8/mul_hi arch={}: {e}", arch.model()));
            assert!(!bc.is_empty());
        }
    }

    #[test]
    fn svload4_svstore4_all_targets() {
        let src = r#"
            kernel test_sv4(out_p: ptr<f32>) {
                shared sm: [f32; 256];
                let l = lane_id();
                let idx = l << splat(2);
                let lf = l as vec<f32>;
                svstore4_at(sm, idx, lf, lf + splat(1.0), lf + splat(2.0), lf + splat(3.0));
                barrier();
                let (a, b, c, d) = svload4_at(sm, ((l & splat(15)) << splat(2)) + splat(64));
                vstore(out_p, (a + b) + (c + d));
            }
        "#;
        let nv = compile_to_spasm(src, Arch::NvTuringSm75, &[]).unwrap();
        assert!(nv.contains("STS.128"), "expected STS.128 in:\n{nv}");
        assert!(nv.contains("LDS.128"), "expected LDS.128 in:\n{nv}");
        let rdna = compile_to_spasm(src, Arch::Rdna35Gfx1150, &[]).unwrap();
        assert!(rdna.contains("ds_store_b128"), "expected ds_store_b128 in:\n{rdna}");
        assert!(rdna.contains("ds_load_b128"), "expected ds_load_b128 in:\n{rdna}");

        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::NvTuringSm75,
        ] {
            let bc = compile_to_bytecode(src, arch, &[])
                .unwrap_or_else(|e| panic!("failed svload4/svstore4 arch={}: {e}", arch.model()));
            assert!(!bc.is_empty());
        }
    }

    #[test]
    fn nv_sm75_lowering_folds_select_lop3_iadd3_exp_neg() {
        let src = r#"
            kernel test_folds(a_p: ptr<u32>, b_p: ptr<u32>, c_p: ptr<f32>, out_u: ptr<u32>, out_f: ptr<f32>) {
                let a = vload(a_p);
                let b = vload(b_p);
                let x = vload(c_p);
                let l = lane_id();
                // 3-input LOP3: (a & 0x0f0f0f0f) | b -> single LOP3 ..., 0xea
                let m = (a & splat(0x0f0f0f0f)) | b;
                // 3-input IADD3: (a + b) + l -> single IADD3 with 3 non-RZ regs
                let s = (a + b) + l;
                // Folded pred compare + predicate-inverted SEL: select(a == 0, 99, s)
                let sel = select(a == splat(0), splat(99), s);
                vstore(out_u, m + sel);
                // Folded exp(-x) -> FMUL ..., 0xbfb8aa3b + MUFU.EX2
                vstore(out_f, exp(-x));
            }
        "#;
        let nv = compile_to_spasm(src, Arch::NvTuringSm75, &[]).unwrap();
        assert!(nv.contains("0xea"), "expected 3-input LOP3 0xea in:\n{nv}");
        assert!(nv.contains("0xbfb8aa3b"), "expected folded exp(-x) in:\n{nv}");
        assert!(
            !nv.contains("SEL R") || !nv.contains(", RZ, 1, !P0"),
            "expected folded select compare with zero 0/1 materialization in:\n{nv}"
        );
        assert!(nv.contains("!P0"), "expected predicate-inverted SEL in:\n{nv}");
        let bc = compile_to_bytecode(src, Arch::NvTuringSm75, &[]).unwrap();
        assert!(!bc.is_empty());
    }

    #[test]
    fn packed_f16x2_ops_all_targets() {
        let src = r#"
            kernel test_f16x2(a_p: ptr<f32>, b_p: ptr<f32>, out_p: ptr<f32>) {
                let a = vload(a_p);
                let b = vload(b_p);
                let p0 = pack_f16x2(a, b);
                let p1 = splat_f16x2(a);
                let m = hmul2(p0, p1);
                let acc = hadd2(m, p0);
                let r0 = hfma2(p0, p1, acc);
                let r1 = hfma2_lo(p0, p1, r0);
                let r2 = hfma2_hi(p0, p1, r1);
                let out = unpack_f16x2_lo(r2) + unpack_f16x2_hi(r2);
                vstore(out_p, out);
            }
        "#;
        let nv = compile_to_spasm(src, Arch::NvTuringSm75, &[]).unwrap();
        assert!(nv.contains("HFMA2"), "expected HFMA2 in:\n{nv}");
        assert!(nv.contains(".H0_H0"), "expected .H0_H0 swizzle in:\n{nv}");
        assert!(nv.contains(".H1_H1"), "expected .H1_H1 swizzle in:\n{nv}");
        assert!(nv.contains("HMUL2"), "expected HMUL2 in:\n{nv}");
        assert!(nv.contains("HADD2"), "expected HADD2 in:\n{nv}");
        let rdna = compile_to_spasm(src, Arch::Rdna35Gfx1150, &[]).unwrap();
        assert!(rdna.contains("v_pk_fma_f16"), "expected v_pk_fma_f16 in:\n{rdna}");
        assert!(rdna.contains("v_cvt_pk_rtz_f16_f32"), "expected v_cvt_pk_rtz_f16_f32 in:\n{rdna}");

        for arch in [
            Arch::Gcn5Gfx90c,
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
            Arch::NvTuringSm75,
        ] {
            let bc = compile_to_bytecode(src, arch, &[])
                .unwrap_or_else(|e| panic!("failed f16x2 arch={}: {e}", arch.model()));
            assert!(!bc.is_empty());
        }
    }

    #[test]
    fn amd_elides_statically_all_true_masks() {
        let src = r#"
            @waves(2)
            kernel test_all_true(a: ptr<f32>, b: ptr<f16>, out: ptr<f32>) {
                let l = lane_id();
                let m_all = l < splat(W);
                let (x0, x1, x2, x3) = vgather4_masked(a, l << splat(4), m_all, 0.0);
                let h = vgather_masked(b, l << splat(1), m_all, 1.0);
                vscatter_masked(out, l << splat(2), ((x0 + x1) + (x2 + x3)) + h, m_all);
            }
        "#;
        let gcn = compile_to_spasm(src, Arch::Gcn5Gfx90c, &[]).unwrap();
        assert!(!gcn.contains("s_and_saveexec"), "expected all-true mask elision on gfx90c:\n{gcn}");
        let rdna = compile_to_spasm(src, Arch::Rdna35Gfx1150, &[]).unwrap();
        assert!(!rdna.contains("s_and_saveexec"), "expected all-true mask elision on gfx1150:\n{rdna}");

        // Partial mask (l < 32 on Wave64, including @waves(1) half-wave) MUST still guard EXEC!
        let partial = r#"
            kernel test_partial(a: ptr<f32>, out: ptr<f32>) {
                let l = lane_id();
                let m = l < splat(32);
                let x = vgather_masked(a, l << splat(2), m, 0.0);
                vscatter_masked(out, l << splat(2), x, m);
            }
        "#;
        let gcn_p = compile_to_spasm(partial, Arch::Gcn5Gfx90c, &[]).unwrap();
        assert!(gcn_p.contains("s_and_saveexec_b64"), "expected EXEC mask for l<32 on Wave64:\n{gcn_p}");
        let rdna_p = compile_to_spasm(partial, Arch::Rdna35Gfx1150, &[]).unwrap();
        assert!(!rdna_p.contains("s_and_saveexec"), "expected all-true mask elision for l<32 on Wave32:\n{rdna_p}");
    }

    #[test]
    fn amd_caches_consecutive_lds_vaddr_shift() {
        let src = r#"
            @waves(2)
            kernel test_lds_cache(out: ptr<f32>) {
                shared sm: [f32; 512];
                let l = lane_id();
                let base = l * splat(4);
                svstore_at(sm, base, splat(1.0));
                svstore_at(sm, base + splat(1), splat(2.0));
                svstore_at(sm, base + splat(2), splat(3.0));
                svstore_at(sm, base + splat(3), splat(4.0));
                barrier();
                let (a0, a1, a2, a3) = svload4_at(sm, base);
                let (b0, b1, b2, b3) = svload4_at(sm, base + splat(16));
                vstore(out, ((a0 + a1) + (a2 + a3)) + ((b0 + b1) + (b2 + b3)));
            }
        "#;
        let gcn = compile_to_spasm(src, Arch::Gcn5Gfx90c, &[]).unwrap();
        let shifts = gcn.matches("v_lshlrev_b32 v3, 2,").count();
        // 1 shift for the 4 consecutive stores + 1 shift after barrier for the 2 consecutive loads = 2 total!
        assert_eq!(shifts, 2, "expected 2 cached LDS vaddr shifts (was 6 uncached) in:\n{gcn}");
    }
}
