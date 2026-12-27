# `.spcl` Compiler Optimizations — Status & Backlog

Tracks backend lowering optimizations in `crates/spasm-lang` (`lower_rdna.rs` and `lower_x86_64.rs`) observed from live `gfx1150` / Zen 5 (`x86_64_avx512`, `x86_64_avx2`) A/B benchmarks against hand-rolled `.spasm`.

---

## Implemented

### RDNA 3.5 / RDNA 4 (`lower_rdna.rs`)
- **Coalesced kernarg loads:** Packs contiguous kernargs into 4-SGPR-aligned `s_load_b256` / `s_load_b128` / `s_load_b64` / `s_load_b32` (reduces kernarg fetch requests from 4–12 down to 1–3).
- **Deferred VMEM load waits (`vmcnt` / `loadcnt`):** Tracks pending destination VGPRs and waits only on first consumer, batching back-to-back loads under one wait.
- **Deferred half-precision widening (`f16` / `bf16`):** Defers `v_cvt_f32_f16` / `v_lshlrev_b32 16` for zero-fallback / unmasked loads until `emit_wait_load()`, so paired `f16`/`bf16` loads issue together under a single `vmcnt(0)`.
- **Per-pointer-root VMEM store waits (`vscnt` / `storecnt`):** Tracks root pointer identifiers of pending stores so loads from distinct pointers never stall between unrolled chunks.
- **Fused Wave32 DPP reductions:** Emits `{comb}_dpp` with `quad_perm` + `row_xmask:4`/`8` + `v_permlanex16_b32` for `reduce_sum` / `reduce_max` / `reduce_min`.
- **Direct SGPR `src0` operands & flipped VOPC:** Emits `v_add_nc_u32 dst, s, v`, `v_mul_lo_u32 dst, s, v`, and `v_cmp_<flipped>_e64 s_dst, s, v` without intermediate `v_mov_b32`.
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
4. **RDNA `s_load_b512` for ≥64-byte kernargs**
   - **Fix:** Add `rem >= 16 && (r % 4 == 0)` arm in kernarg coalescing (1 load instead of 2 `s_load_b256`s for 64B+ kernarg structs like `glu_ext`, `rms_norm_back`).
5. **RDNA scalar K$ (`s_load_b32` / `s_load_b64`) for read-only uniform `load()`**
   - **Symptom:** Index lookups shared across many workgroups (e.g., `get_rows_b16` loading `row_src_idx` from `ptr_idx`) emit `global_load_b32` + `s_waitcnt vmcnt(0)` + `v_readfirstlane_b32` instead of `s_load_b32` + `s_waitcnt lgkmcnt(0)` (~11% gap on `GET_ROWS f16 r=2048`: `371 -> 418 us`).
   - **Fix:** Emit `s_load_b32`/`s_load_b64` + `emit_wait_km()` when no store has been issued in the kernel yet (or via a `readonly` / `sload_global` hint).
6. **RDNA power-of-2 integer multiply strength reduction & scalar compare-branch fusion**
   - **Symptom:** `idx * splat(4)` in `vgather_masked`/`vscatter_masked` emits `v_mov_b32 + v_mul_lo_u32` (4-cycle MUL) instead of `v_lshlrev_b32 2` (1-cycle VALU); uniform `if a < b` emits `s_cmp + s_cselect 1,0 + s_cmp_eq 0 + s_cbranch_scc1` (4 SALU) instead of `s_cmp + s_cbranch_scc0` (2 SALU) — adds ~0.6–0.8 µs on short L2-resident kernels like `roll_f32`.
   - **Fix:** Strength-reduce `mul` by power-of-2 literal to shift; lower `if <cmp>` directly to `s_cmp_*` + `s_cbranch_scc0/1`.

### Medium / Structural (When Porting Hot Bandwidth/Compute Kernels)
7. **Wide `global_load_b128` / `global_store_b128` (4× elements/lane) for 16-byte-aligned contiguous loops**
   - Needed to match hand-rolled single-pass register-cached `rms_norm_f32` (4096/8192 floats held in VGPRs) and high-throughput `cpy` / `binop` / `soft_max` fast paths.
   - Could be exposed either via a compiler auto-vectorization pass on `@unroll(4)` contiguous loads or an explicit `vec4<f32>` / `vload4` intrinsic.
8. **RDNA shared `exec_lo` mask regions**
   - When consecutive statements in a straight-line block share the same `mask` SSA variable (`let x = vload_masked(s, m, 0.0); vstore_masked(d, f(x), m);`), emit one `s_and_saveexec_b32` / `s_mov_b32 exec_lo` pair around the region instead of two.
9. **x86-64 scalar register allocation (avoid stack-slot bounce)**
   - Currently all x86-64 uniform scalars live in `[rbp - slot]` stack slots; keeping loop counters and base pointers in callee-saved GPRs (`rbx`, `r13`–`r15`) would reduce L1 store-forwarding traffic on tight CPU loops.
10. **x86-64 `vexp2` / `vtanh` fast-path reuse & constant pool hoisting**
    - Hoist repeated `vbroadcastss` float constants out of loops into dedicated `zmm`/`ymm` registers when register pressure permits.
