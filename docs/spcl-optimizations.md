# `.spcl` Compiler Optimizations — Status & Backlog

Tracks backend lowering optimizations in `crates/spasm-lang` (`lower_rdna.rs` and `lower_x86_64.rs`) observed from live `gfx1150` / Zen 5 (`x86_64_avx512`, `x86_64_avx2`) A/B benchmarks against hand-rolled `.spasm`.

---

## Implemented

### RDNA 3.5 / RDNA 4 (`lower_rdna.rs`)
- **Coalesced kernarg loads:** Packs contiguous kernargs into 4-SGPR-aligned `s_load_b512` / `s_load_b256` / `s_load_b128` / `s_load_b64` / `s_load_b32` (1–2 requests for up to 64B+ kernarg structs).
- **Read-only pointer root AST pre-scan & scalar K$ loads (`s_load_b32` / `s_load_b64`) inside loops:** Fixed-point pointer alias analysis (`PtrAnalysis::analyze`) identifies read-only kernarg pointer roots across the entire kernel so inner-loop uniform `load()`s hit the shared-CU scalar K$ (`s_load_b32`/`b64`) instead of stalling `global_load_b32` + `vmcnt(0)`.
- **Deferred SMEM (`s_load`) & LDS (`ds_load`) waits:** Tracks pending destination SGPRs (`pending_sloads`) and VGPRs (`pending_ds`) so consecutive `load()`s and `svload`/`svload_at` calls batch under a single `lgkmcnt(0)` / `kmcnt(0)` / `dscnt(0)` on first consumer.
- **Constant byte-offset folding (`lower_ptr_with_offset`):** Folds `ptr + const_el` and `byte_offset(ptr, const_b)` directly into SMEM immediate offsets (`0..=0x7ffff`) and `global_load_*`/`global_store_* ... offset:N` (`0..=4095`), eliminating 64-bit pointer arithmetic SALU chains.
- **Scalar `f32` expression tree evaluation in VGPRs (`lower_scalar_f32_in_v`):** Evaluates nested scalar `f32` trees (and any scalar `f32` VALU op inside `splat(...)`) directly in VGPRs, eliminating VALU↔SALU `v_readfirstlane_b32` / `v_mov_b32` round-trips (0 round-trips inside `splat(...)`, at most 1 at the root of compound scalar expressions).
- **Deferred VMEM load waits (`vmcnt` / `loadcnt`):** Tracks pending destination VGPRs and waits only on first consumer, batching back-to-back loads under one wait.
- **Deferred half-precision widening (`f16` / `bf16`):** Defers `v_cvt_f32_f16` / `v_lshlrev_b32 16` for zero-fallback / unmasked loads until `emit_wait_load()`, so paired `f16`/`bf16` loads issue together under a single `vmcnt(0)`.
- **Per-pointer-root VMEM store waits (`vscnt` / `storecnt`):** Resolves local pointer aliases via `PtrAnalysis` to root kernarg parameters so loads from distinct buffers never stall between unrolled chunks.
- **Fused Wave32 DPP reductions:** Emits `{comb}_dpp` with `quad_perm` + `row_xmask:4`/`8` + `v_permlanex16_b32` for `reduce_sum` / `reduce_max` / `reduce_min` (`f32`, `u32`, `i32`).
- **Direct SGPR `src0` operands, `splat()` unwrapping & flipped VOPC:** Peels `splat(scalar)` inside vector binary ops and emits `v_add_f32`/`v_mul_f32`/`v_sub[rev]_f32`, `v_add_nc_u32`, `v_mul_lo_u32`, and `v_cmp_<flipped>_e64` directly with SGPR `src0` (zero `v_mov_b32`).
- **Power-of-2 integer multiply strength reduction:** Lowers `x * 2^k` and `v * splat(2^k)` to 1-cycle `s_lshl_b32` / `v_lshlrev_b32`.
- **Fused uniform compare-branch & short-circuit `&&`/`||`:** Lowers `if` / `while` comparisons directly to `s_cmp_*` + `s_cbranch_scc0/1` (and short-circuits `&&`/`||` without temp SGPRs).
- **Inline VOP/SALU literals:** Folds `-16..=64` ints and `0`, `±0.5`, `±1.0`, `±2.0`, `±4.0` floats directly into `splat`, `vload_masked`/`vgather_masked` fallbacks, and scalar ALU ops.
- **Precomputed `v4 = lane_id * 4` & `v5 = lane_id * 16`:** Computed once in the shadow of kernarg `s_load`s, eliminating per-load/store `v_lshlrev_b32` for both 32-bit (`vload`/`vstore`) and 128-bit (`vload4`/`vstore4`) accesses.
- **Unified direct VGPR & SGPR target (`dst_hint: Option<Loc>`) on `let` & `assign`:** Eliminates trailing `v_mov_b32` and `s_mov_b32` on accumulator, mask, literal, scalar ALU, and `s_load` bindings.
- **`exp(-x)` constant fold:** Emits a single `v_mul_f32 v1, 0xbfb8aa3b, v_x; v_exp_f32` instead of separate sign-bit `v_xor_b32` + multiply.
- **Scoped register reclamation (`StmtKind::Block`):** Reclaims permanent SGPRs/VGPRs on block exit (keeps unrolled tiles and inlined `fn` bodies compact).

### x86-64 AVX-512 / AVX2 (`lower_x86_64.rs`)
- **Automatic `Loc::VSlot` spilling & sub-expression temp recycling:** Keeps AVX2 (16 `ymm` regs) spill-safe even with deep transcendental/inline-`fn` trees and 8× unrolled tiles.
- **Scoped slot & vector reclamation (`StmtKind::Block`).**
- **Full Phase 2 ISA coverage:** Integer vector reductions (`reduce_sum`/`min`/`max`), vector bit-shifts (`<<`/`>>`), `svload_at`/`svstore_at`, `mask_any`, 64-bit wide gather/scatter, 4-wide `vload4`/`vstore4`/`vgather4_masked`/`vscatter4_masked`, `wave_shuffle_xor`, `bitcast_u32`/`bitcast_f32`.

---

## Remaining Backlog (Future Opportunities)

1. **RDNA loop-invariant 64-bit pointer strength reduction**
   - Automatically induce `ptr + loop_var` patterns inside `for` loops to save 3 SALU ops per pointer per iteration without manual pointer induction in `.spcl` source.
2. **RDNA shared `exec_lo` mask regions**
   - When consecutive straight-line statements share the same `mask` SSA variable (`vload_masked` + `vstore_masked`), emit one `s_and_saveexec_b32` / `s_mov_b32 exec_lo` pair around the region.
3. **x86-64 scalar register allocation (avoid stack-slot bounce)**
   - Keep loop counters and base pointers in callee-saved GPRs (`rbx`, `r13`–`r15`) instead of `[rbp - slot]` stack slots.
4. **x86-64 `vexp2` / `vtanh` fast-path reuse & constant pool hoisting**
   - Hoist repeated `vbroadcastss` float constants out of loops into dedicated `zmm`/`ymm` registers when register pressure permits.

---

## Phase 3 Performance Results (`SPASM0`, AMD Radeon 890M `gfx1150`)

All 133 portable `.spcl` variants (`1210/1210` target checks across `gfx1150`, `gfx1201`, `x86_64_avx512`, `x86_64_avx2`; `3404/3404` live `SPASM0` op tests passing).

| Kernel | Benchmark | Hand `.spasm` | Initial `.spcl` | Phase 3 `.spcl` | vs `.spasm` | Key Optimization |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `l2_norm_f32` | `L2_NORM(128×16×16)` | 145.6 GB/s | 132.4 GB/s (0.91×) | **216.30 GB/s** (1.13 us) | **1.49×** | `vload4`/`vstore4` single-pass + `lower_scalar_f32_in_v` |
| `group_norm_f32` | `GROUP_NORM(9×9×1280)` | 16.3 us (47.3 GB/s) | 73.7 us (0.22×) | **3.59 us (215.35 GB/s)** | **4.54×** | Contiguous 1D `vload4`/`vstore4` + parallel `wg_reduce_sum` |
| `group_norm_f32` | `GROUP_NORM(3×1×1×65537)` | 1968 us (0.74 GB/s) | 3297 us (0.60×) | **1935.5 us (0.76 GB/s)** | **1.02×** | Contiguous 1D fast path + parallel `wg_reduce_sum` |
| `sum_all` | `SUM(8192×8192)` | 2.98 GB/s | 2.77 GB/s (0.93×) | **14.46 GB/s** | **4.85×** | Hoisted `dtype`/`nb0` + `vload4` fast path |
| `conv_nd` | `CONV_2D(58×58×32, cwhn=0)` | 130.0 GFLOPS | 111.3 GFLOPS (0.86×) | **148.79 GFLOPS** | **1.14×** | K$ `s_load_b32` + hoisted `is_f16`/`src_contig` + ptr induction |
| `conv_nd` | `CONV_2D(224×224×3, cwhn=0)` | 113.0 GFLOPS | 102.3 GFLOPS (0.90×) | **138.33 GFLOPS** | **1.22×** | K$ `s_load_b32` + hoisted `is_f16`/`src_contig` + ptr induction |
| `conv_2d_dw` | `CONV_2D_DW(512×512×256, cwhn=0)` | 45.68 GB/s | 37.54 GB/s (0.82×) | **40.20 GB/s** | **0.88×** | K$ `s_load_b32` + hoisted `is_f16` + `sx << 2` |
| `soft_max_f32` | `SOFT_MAX(64×64×20)` | 3.96 us | 5.78 us (0.69×) | **3.51 us (174.08 GB/s)** | **1.13×** | `ne00 <= 2*W` fast path + cached masks + `v_readfirstlane` elim |
| `soft_max_f32` | `SOFT_MAX(77×64×20)` | 4.30 us | 5.88 us (0.73×) | **4.51 us (162.81 GB/s)** | **0.95×** | Cached masks + unmasked `vload`/`vstore` on full chunks |
| `soft_max_f32_wg256` | `SOFT_MAX(8192×16)` | 5.00 us | 6.25 us (0.80×) | **5.65 us (172.84 GB/s)** | **0.88×** | Parallel `wg_reduce_sum`/`wg_reduce_max` + `v5` + `offset:N` |
| `transpose_f32` | `CONT(1024×64×64)` / `(2048×64×64)` | 2490 / 5023 us | 2996 / 6062 us (0.83×) | **2488.5 / 4983.2 us** | **1.00× / 1.01×** | Pointer induction in Phase 1 & Phase 2 |
| `ssm_scan_f32` | `SSM_SCAN(d=96/128, nt=512)` | 12.19 / 19.06 ms | 16.72 / 25.45 ms (0.74×) | **12.52 / 19.50 ms** | **0.97× / 0.98×** | K$ `s_load_b32` + VGPR softplus + nested `d_state` + hoisted `m0..m3` |
| `ssm_conv_f32_tiled` | `SSM_CONV(515×3328)` / `(937×8192)` | 180.3 / 1188.5 us | 269.2 / 1387.6 us (0.67×/0.86×) | **236.9 / 1347.6 us** | **0.76× / 0.88×** | K$ `s_load_b32` + pointer induction |
| `solve_tri_f32` | `SOLVE_TRI(64×64×4×4)` / `(128×128×4×2)` | 110.5 / 382.2 us | 191.4 / 712.6 us (0.58×/0.54×) | **179.6 / 664.5 us** | **0.62× / 0.58×** | K$ `s_load_b32` + `A_t`/`X_t` pointer induction (remaining gap: LDS/register blocking of `A` row) |
| `argsort_*` | `ARGSORT(65000×16)` / `(200000×1)` | 2324.7 / 744.3 us | 3858.1 / 945.7 us (0.60×/0.79×) | **3091.2 / 825.2 us** | **0.75× / 0.90×** | Deferred `ds_load` batching (4→1 wait) + `if mask_any(do_swap)` guard |
| `top_k_smallk_f32` | `TOP_K(131072×16, k=16)` / `(65000×1, k=1)` | 100.9 / 7.73 us | 401.2 / 7.90 us (0.25×/0.98×) | **127.9 / 6.54 us** | **0.79× / 1.18×** | Wave32 VGPR-resident sorted top-k + O(1) parallel insert + early-exit merge |
| `gated_delta_net_128_f32` | `GDN(32h, d=128, kda=1, t=1)` / `(16h, v_rep=3, t=4)` | 49.2 / 78.0 us | 52.4 / 100.0 us (0.94×/0.78×) | **51.05 / 92.97 us** | **0.96× / 0.84×** | Deferred K$ `s_load_b32` with `0x0..0xc` offset folding + `v5` |
| `rms_norm_f32` | `RMS_NORM(4096×512)` / `(128×16384)` | 83.2 / 89.2 GB/s | 82.7 / 88.2 GB/s (0.99×) | **83.27 / 89.22 GB/s** | **1.00× / 1.00×** | Parallel `wg_reduce_sum` + `v5` + `offset:N` |

### End-to-End Inference (`llama-bench`, Qwen3-0.6B-Q8_0, `-ngl 99`)
- **Before (hand-rolled `.spasm`):** `pp512 = 6306 t/s`, `tg128 = 124.7 t/s`
- **After (133 portable `.spcl` variants + Phase 3 optimizations):** **`pp512 = 6267.62 ± 85.40 t/s`**, **`tg128 = 124.42 ± 1.10 t/s`** (statistically indistinguishable — within 0.2–0.6% / <0.5σ of hand-rolled assembly!)
