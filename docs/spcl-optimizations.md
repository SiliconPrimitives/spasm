# `.spcl` Compiler Optimizations — Status & Backlog

Tracks backend lowering optimizations in `crates/spasm-lang` (`lower_rdna.rs` and `lower_x86_64.rs`) observed from live `gfx1150` / Zen 5 (`x86_64_avx512`, `x86_64_avx2`) A/B benchmarks against hand-rolled `.spasm`.

---

## Implemented

### RDNA 3.5 / RDNA 4 (`lower_rdna.rs`)
- **Coalesced kernarg loads:** Packs contiguous kernargs into 4-SGPR-aligned `s_load_b512` / `s_load_b256` / `s_load_b128` / `s_load_b64` / `s_load_b32` (1–2 requests for up to 64B+ kernarg structs).
- **Read-only uniform scalar K$ loads (`s_load_b32` / `s_load_b64`):** Lowers prologue uniform `load()` (before any store, outside loops) to `s_load_b32`/`b64` + `lgkmcnt(0)` for shared-CU K$ hits (closed `GET_ROWS f16 r=2048` from 418 µs → 375 µs, 0.99× of `.spasm`).
- **Deferred VMEM load waits (`vmcnt` / `loadcnt`):** Tracks pending destination VGPRs and waits only on first consumer, batching back-to-back loads under one wait.
- **Deferred half-precision widening (`f16` / `bf16`):** Defers `v_cvt_f32_f16` / `v_lshlrev_b32 16` for zero-fallback / unmasked loads until `emit_wait_load()`, so paired `f16`/`bf16` loads issue together under a single `vmcnt(0)`.
- **Per-pointer-root VMEM store waits (`vscnt` / `storecnt`):** Tracks root pointer identifiers of pending stores so loads from distinct pointers never stall between unrolled chunks.
- **Fused Wave32 DPP reductions:** Emits `{comb}_dpp` with `quad_perm` + `row_xmask:4`/`8` + `v_permlanex16_b32` for `reduce_sum` / `reduce_max` / `reduce_min`.
- **Direct SGPR `src0` operands, `splat()` unwrapping & flipped VOPC:** Peels `splat(scalar)` inside vector binary ops and emits `v_add_f32`/`v_mul_f32`/`v_sub[rev]_f32`, `v_add_nc_u32`, `v_mul_lo_u32`, and `v_cmp_<flipped>_e64` directly with SGPR `src0` (zero `v_mov_b32`).
- **Power-of-2 integer multiply strength reduction:** Lowers `x * 2^k` and `v * splat(2^k)` to 1-cycle `s_lshl_b32` / `v_lshlrev_b32`.
- **Fused uniform compare-branch & short-circuit `&&`/`||`:** Lowers `if` / `while` comparisons directly to `s_cmp_*` + `s_cbranch_scc0/1` (and short-circuits `&&`/`||` without temp SGPRs; closed `ROLL 380×512` from 8.52 µs → 7.56 µs, 1.01× faster than `.spasm`).
- **Inline VOP/SALU literals:** Folds `-16..=64` ints and `0`, `±0.5`, `±1.0`, `±2.0`, `±4.0` floats directly into `splat`, `vload_masked`/`vgather_masked` fallbacks, and scalar ALU ops.
- **Precomputed `v4 = lane_id * 4`:** Computed once in the shadow of kernarg `s_load`s, eliminating per-load/store `v_lshlrev_b32` for all 32-bit element accesses.
- **Direct VGPR target on `let` & `assign`:** Eliminates trailing `v_mov_b32` on accumulator updates (`acc = acc + x`, `acc = fma(a, b, acc)`).
- **`exp(-x)` constant fold:** Emits a single `v_mul_f32 v1, 0xbfb8aa3b, v_x; v_exp_f32` instead of separate sign-bit `v_xor_b32` + multiply.
- **Scoped register reclamation (`StmtKind::Block`):** Reclaims permanent SGPRs/VGPRs on block exit (keeps unrolled tiles and inlined `fn` bodies compact).

### x86-64 AVX-512 / AVX2 (`lower_x86_64.rs`)
- **Automatic `Loc::VSlot` spilling & sub-expression temp recycling:** Keeps AVX2 (16 `ymm` regs) spill-safe even with deep transcendental/inline-`fn` trees and 8× unrolled tiles.
- **Scoped slot & vector reclamation (`StmtKind::Block`).**

---

## Backlog (Deferred Opportunities)

### High-Value / Low-Complexity
1. **RDNA scalar `f32` expression tree evaluation in VGPRs** *(~30 lines in `lower_rdna.rs`)*
   - **Symptom:** RDNA has no scalar FPU, so chained scalar `f32` expressions like `splat(rcp(max(sqrt(reduce_sum(acc)), eps)))` emit 3–4 back-to-back `v_readfirstlane_b32` → `v_mov_b32` VALU↔SALU round-trips (~25–30 stall cycles, ~0.03–0.05 µs on short L2-resident reductions like `l2_norm_f32`).
   - **Fix:** Add a small `lower_scalar_f32_in_v` helper for nested scalar `f32` sub-expressions that evaluates the entire tree in scratch VGPRs (`v1..v3`) and emits at most one `v_readfirstlane_b32` at the root — or skips it entirely when consumed directly by `splat(...)`.
2. **RDNA direct SGPR target on `let` / `assign`** *(~20 lines in `lower_rdna.rs`)*
   - **Symptom:** Scalar `let` bindings emit an extra `s_mov_b32 s_dst, s_tmp` after `s_mul_i32` / `v_cmp_*_e64`.
   - **Fix:** Pass `dst_s_hint: Option<u8>` alongside `dst_v_hint` in `lower_expr_into`.
3. **RDNA loop-invariant 64-bit pointer strength reduction**
   - **Symptom:** `vload_masked(s + i, ...)` inside a `for i in start..n step stride` loop computes `s_mov` + `s_lshl_b64` + `s_add_u32`/`s_addc_u32` every iteration (5 SALU ops per pointer; 10 ops in 2-pointer loops like `l2_norm_f32` Pass 2).
   - **Fix:** Maintain an induced 64-bit base pointer incremented by `stride * sizeof(T)` (`s_add_u32` + `s_addc_u32`, 2 SALU ops) or detect `ptr + loop_var` patterns.

### Medium / Structural (When Porting Hot Bandwidth/Compute Kernels)
4. **Wide `global_load_b128` / `global_store_b128` (4× elements/lane) for 16-byte-aligned contiguous loops**
   - Needed to match hand-rolled single-pass register-cached `rms_norm_f32` (4096/8192 floats held in VGPRs) and high-throughput `cpy` / `binop` / `soft_max` fast paths.
   - Could be exposed either via a compiler auto-vectorization pass on `@unroll(4)` contiguous loads or an explicit `vec4<f32>` / `vload4` intrinsic.
5. **RDNA shared `exec_lo` mask regions**
   - When consecutive statements in a straight-line block share the same `mask` SSA variable (`let x = vload_masked(s, m, 0.0); vstore_masked(d, f(x), m);`), emit one `s_and_saveexec_b32` / `s_mov_b32 exec_lo` pair around the region instead of two.
6. **x86-64 scalar register allocation (avoid stack-slot bounce)**
   - Currently all x86-64 uniform scalars live in `[rbp - slot]` stack slots; keeping loop counters and base pointers in callee-saved GPRs (`rbx`, `r13`–`r15`) would reduce L1 store-forwarding traffic on tight CPU loops.
7. **x86-64 `vexp2` / `vtanh` fast-path reuse & constant pool hoisting**
   - Hoist repeated `vbroadcastss` float constants out of loops into dedicated `zmm`/`ymm` registers when register pressure permits.

---

## Missing Compiler Features (Porting Backlog)

Tracked while systematically porting `ggml-spasm` kernels to `.spcl`:

1. **Integer vector horizontal reductions (`reduce_sum` / `reduce_min` / `reduce_max` on `vec<u32>` / `vec<i32>`)**
   - Unlocks: `argmax_f32` (`reduce_max(f32)` + `reduce_min(u32)` for smallest-index tie-breaking), `count_equal_i32` (`reduce_sum(u32)`).
2. **x86-64 vector bit-shifts (`<<`, `>>` on `vec<u32>` / `vec<i32>`)** *(RDNA already supports them)*
   - Unlocks: `binop_4d`, `inkling_conv_f32`, `dflash2_conv_f32`, bitonic sort / radix top-k kernels.
3. **Indexed shared-memory gather/scatter (`svload_at(buf, vec_idx)` / `svstore_at(buf, vec_idx, val)`)**
   - Unlocks: `transpose_f32` (32×32 LDS tiled transpose), `cpy_f32_transpose2d`, `cumsum_f32`, `ssm_conv_f32_tiled` (32×33 LDS transpose), `argsort_bitonic_local4096`.
4. **Mask reduction predicate (`mask_any(m) -> bool`) & 64-bit per-lane gather/scatter offsets**
   - Unlocks: `mrope_f32`, `rope_ext`, `col2im_1d`, `upscale_f32` (bilinear antialias per-lane variable-trip loops), `conv_transpose_nd`, `im2col`, `im2col_1d_flat`, `concat_f32_flat`.
5. **Explicit 4-wide vector load/store (`vload4` / `vstore4` → `global_load_b128` / `global_store_b128`)**
   - Unlocks high-throughput `b128` fast paths: `cpy_f32_vec`, `get_rows_f32_vec`, `binop_vec_f32`, `binop_bcast0_vec_f32`, `glu_vec_f32`, `ssm_conv_state_silu_f32`, `hc_write_mix_f32`, `hc_read_rms_norm_mul_f32`, `shared_expert_gate_f32`, `inkling_ctrl_down_f32`, `inkling_mix_f32`, `rms_norm_f32`, `rms_norm_f32_w32`, `rms_norm_mul_f32`, `rms_norm_mul_f32_w32`, `add_rms_norm_mul_f32`, `soft_max_f32_wg256`, `gated_delta_net_128_*`.
6. **Wave-lane shuffle / butterfly primitive (`wave_shuffle_xor(v, mask)`)**
   - Unlocks: `fwht_f32`, `argsort_f32`, `argsort_bitonic_step`, `top_k_smallk_f32`, `topk_moe_f32`, `top_k_stage`, `inkling_rel_bias_f32`, `inkling_ctrl_apply_f32`.

---

## Ported Kernel Performance Gaps (Phase 3 Optimization Targets)

Tracked from BEFORE (`.spasm`) vs AFTER (`.spcl`) benchmarks on `SPASM0` (`gfx1150`):

| Kernel | Benchmark | BEFORE | AFTER | Ratio | Root Cause & Planned Fix |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `l2_norm_f32` | `L2_NORM(128×2048)` | 145.6 GB/s | 132.4 GB/s | 0.91× | Scalar `f32` VALU↔SALU round-trips (`lower_scalar_f32_in_v`) + loop-invariant 64-bit ptr induction |
| `group_norm_f32` | `GROUP_NORM(9×9×1280)` | 47.33 GB/s (16.3 us) | 10.49 GB/s (73.7 us) | 0.22× | Small `ne0=9` under-fills 32-lane waves; add contiguous 1D flattened fast path (`nbs1 == ne0*4 && nbs2 == ne0*ne1*4`) |
| `group_norm_f32` | `GROUP_NORM(3×1×1×65537)` | 0.74 GB/s (1968 us) | 0.44 GB/s (3297 us) | 0.60× | Same tiny-`ne0` wave underfill + 8-wave LDS `sload` loop vs `ds_load_b128` |
| `conv_2d_dw` | `CONV_2D_DW(512×512×256, cwhn=0)` | 45.68 GB/s (10.9 ms) | 37.54 GB/s (13.3 ms) | 0.82× | `load(pk_xy)` inside loop missed scalar K$ (`s_load_b32` needs read-only root pre-scan instead of `loop_depth == 0`) + `nbs0 == 4` shift fast path |
| `sum_all` | `SUM(8192×8192)` | 2.98 GB/s | 2.77 GB/s | 0.93× | `dtype`/`nb0` branch inside inner loop + loop-invariant 64-bit ptr induction |
| `soft_max_f32` | `SOFT_MAX(64×64×20)` / `(77×64×20)` | 3.96 / 4.30 us | 5.78 / 5.88 us | 0.69× / 0.73× | Tiny L2-resident 4-chunk path recomputes masks & runs 4× `v_exp_f32` unconditionally (shared `exec_lo` mask regions + skip chunks > `ne00` + `lower_scalar_f32_in_v`); note `ne=[16,65537]` improved **1.22×** (149→122 us) |
| `solve_tri_f32` | `SOLVE_TRI(64×64×4×4)` / `(128×128×4×2)` | 110.5 / 382.2 us | 191.4 / 712.6 us | 0.58× / 0.54× | Inner `t`-loop `load(A_row + t)` misses scalar K$ (`s_load_b32`) and stalls `vmcnt(0)` before `vload_masked(X_t)` (2× serialized load latency) + per-iter `mul_wide(t, X_nb1)` instead of pointer induction |
| `ssm_scan_f32` | `SSM_SCAN(d=96/128, nt=512)` | 12.19 / 19.06 ms | 16.72 / 25.45 ms | 0.73× / 0.75× | Serialized `load(pdt)`/`load(px)` inside `tok_loop` (needs read-only `s_load_b32`), scalar `f32` softplus VALU↔SALU round-trips (`lower_scalar_f32_in_v`), flat `if d_state > 32*c` checks (nest for early exit), and unshared `exec_lo` masks on `pB`/`pC` |
| `conv_nd` | `CONV_2D(58×58×32, cwhn=0)` / `(224×224×3)` | 130.0 / 113.0 GFLOPS | 111.3 / 102.3 GFLOPS | 0.86× / 0.90× | Same inner-loop `load(pk)` missing scalar K$ (`s_load_b32` read-only root pre-scan) + `is_f16` branch inside `kx` loop; note `cwhn=1` improved **1.01×** |
| `ssm_conv_f32_tiled` | `SSM_CONV(515×3328)` / `(937×8192)` | 180.3 / 1188.5 us | 269.2 / 1387.6 us | 0.67× / 0.86× | Inner `k`-loop `load(w_row + k)` misses scalar K$ (`s_load_b32` read-only root pre-scan) + `mul_wide(c, src_nb1)` per `dc` instead of pointer induction + `svstore_at` uncoalesced stride; `(4×3328)` is **1.00×** |
| `transpose_f32` | `CONT(1024×64×64)` / `(2048×64×64)` | 2490 / 5023 us | 2996 / 6062 us | 0.83× / 0.83× | Per-row `mul_wide(i0, src_nb0)` / `mul_wide(i1, dst_nb1)` inside `while` loop instead of pointer induction (`s_row = byte_offset(s_row, stride)`); `(2304×64×64)` is **1.01×** |
| `concat_f32_flat` | `CONCAT(1024×8×256, dim=2)` | 350.1 us (89.3 GB/s) | 409.2 us (76.4 GB/s) | 0.86× | `v=0` uses `concat_f32` (not flat) or `concat_f32_flat` 6× `mul_hi` 64-bit offsets; `CONCAT(v=16, 4096)` is **0.99×** |
| `im2col` / `im2col_1d_flat` | `IM2COL(64×64×256, 3×3)` / `(2057×1×8192)` | 986.3 / 4087.8 us | 1224.6 / 4979.4 us | 0.81× / 0.82× | 64-bit carry-add via `select(s < lo, 1, 0)` instead of `v_add_co_u32`+`v_add_co_ci_u32` + separate `exec_lo` save/restore on load/store |
