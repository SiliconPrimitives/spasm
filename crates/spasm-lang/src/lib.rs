//! `spasm-lang` — compiler for `.spcl` (SPASM Common Language).
//!
//! Lowers portable, explicit-SIMD `.spcl` kernels (with optional inline `@asm` handovers)
//! directly to readable target `.spasm` assembly and `SPASM` bytecode for AMD RDNA GPUs
//! (`gfx1150`..`gfx1153`, `gfx1200`..`gfx1201`) and x86-64 CPUs (`x86_64`, `x86_64_avx2`,
//! `x86_64_avx512`). Zero external dependencies.

pub mod ast;
pub mod lexer;
pub mod lower_rdna;
pub mod lower_x86_64;
pub mod parser;
pub mod typeck;

use spasm_isa::{assemble_with_options, build_effective_defines, parse_defines, Arch, Pack};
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

/// Compile a `.spcl` source string to target `.spasm` assembly text for `arch`.
pub fn compile_to_spasm(
    src: &str,
    arch: Arch,
    defines: &[(String, String)],
) -> Result<String, LangError> {
    let prog = parser::parse_program(src)?;
    let target = typeck::TargetProps::for_arch(arch);
    let checked = typeck::check_program(&prog, target, defines)?;
    if arch.is_x86_64() {
        lower_x86_64::lower_to_x86_64(&checked, arch)
    } else if arch.is_rdna35() || arch.is_rdna4() {
        lower_rdna::lower_to_rdna(&checked, arch)
    } else {
        Err(LangError::new(
            0,
            0,
            format!("unsupported target architecture '{}'", arch.model()),
        ))
    }
}

/// Compile a `.spcl` source string all the way to `SPASM` bytecode for `arch`.
pub fn compile_to_bytecode(
    src: &str,
    arch: Arch,
    defines: &[(String, String)],
) -> Result<Vec<u8>, LangError> {
    let asm_src = compile_to_spasm(src, arch, defines)?;
    let mut eff_defs = build_effective_defines(Some(arch), None)
        .map_err(|e| LangError::new(0, 0, e.to_string()))?;
    eff_defs.extend(defines.iter().cloned());
    assemble_with_options(&asm_src, Some(arch), &eff_defs, |inc| {
        Err(format!("unexpected include '{inc}' in compiled .spcl"))
    })
    .map_err(|e| LangError::new(e.line, 0, format!("assembled .spcl error: {e}\n--- generated .spasm ---\n{asm_src}")))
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
        compile_to_bytecode(&src, arch, &defs).map_err(|e| {
            LangError::new(e.line, e.col, format!("{resolved}: {}", e.message))
        })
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
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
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
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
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
            Arch::Rdna35Gfx1150,
            Arch::Rdna4Gfx1201,
            Arch::X86_64Avx512,
            Arch::X86_64Avx2,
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
}
