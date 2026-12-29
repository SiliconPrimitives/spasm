# `.spcl` Compiler Optimizations — Status & Backlog

Tracks shared middle-end optimizations (`ir.rs`, `opt.rs`, `regalloc.rs`) and target lowering (`lower_rdna.rs`, `lower_x86_64.rs`) in `crates/spasm-lang`, validated against live `gfx1150` (`SPASM0`) and Zen 5 AVX-512 (`SPASM1`) hardware.

---

## Implemented

### Shared Middle-End (`ir.rs`, `opt.rs`, `regalloc.rs`)
- **Typed block-parameter SSA IR (`ir.rs`):** Shared target-independent representation between `typeck` and all backends (`x86_64`, `x86_64_avx2`, `x86_64_avx512`, `gfx1150..gfx1153`, `gfx1200..gfx1201`), with SSA invariant verification (`IrModule::verify`).
- **Target-independent SSA optimizer (`opt.rs`, run to fixpoint):**
  - Copy propagation, trivial block-parameter elimination, constant folding, algebraic identities, power-of-2 multiply strength reduction, and chained pointer-offset folding / reassociation (`PtrAdd`/`ByteOffset`).
  - Fixed-point pointer alias & read-only root analysis (`PtrAliasInfo`).
  - Induction-variable strength reduction (**IVSR**) for both affine scalar multiplies and pointer loop striding (with deduplication across reassociated offsets).
  - Loop-invariant code motion (**LICM**) into synthesized loop preheaders.
  - Dominator-tree global value numbering / common subexpression elimination (**GVN/CSE**).
  - Dead instruction and dead block-parameter/edge-argument elimination (**DCE**).
- **Shared multi-width linear-scan register allocator (`regalloc.rs`):**
  - Exact backward CFG liveness + loop-depth-weighted spill priority.
  - Loop-carried register coalescing (eliminates inner-loop accumulator & IV register copies) + copy/FMA/ALU affinity hints.
  - Multi-width & alignment-aware allocation (`(1, 1)` for 32-bit regs & x86 GPR/ZMM, `(2, 2)` for RDNA even-aligned 64-bit SGPR pairs, `(4, 1)` for RDNA contiguous 4-VGPR `b128` quads).
  - Two-pass interference-free spill-slot coloring + cycle-breaking parallel-copy resolver (`resolve_parallel_copies`).

### x86-64 AVX-512 / AVX2 / Baseline (`lower_x86_64.rs`)
- **Register-allocated GPRs & SIMD vectors:** 11 allocatable GPRs (`rbx`, `rsi`, `rdi`, `r8..r15`) + 28 `zmm` (AVX-512) / 12 `ymm` (AVX2) vector registers, eliminating stack-slot bouncing on loop counters, pointers, and accumulators.
- **Immediate ALU & compare-branch fusion:** Folds `imm32` scalar operands and fuses single-use comparisons into `cmp`/`test` + `jcc` directly.
- **`[reg + disp32]` addressing-mode folding & single-instruction memory-operand FMA:** Folds constant-offset `PtrAdd`/`ByteOffset` directly into loads/stores and folds single-use `vload` into `vfmadd231ps zmm, zmm, [reg + disp]`.
- **Single-instruction 8-bit `vload` & `vstore`:** Emits `vpmovsxbd` / `vpmovzxbd` for 8-bit `vload` and `vpmovdb [reg + disp], zmm` for 8-bit `vstore` on AVX-512.
- **Portable 4-way 8-bit dot-accumulate (`dot4_u8_i8`, `dot4_i8_i8`):** Lowers to single-instruction AVX-512 VNNI `vpdpbusd` (with direct `[reg + disp]` memory-operand folding and in-place accumulator coalescing), exact non-saturating split `vpmaddubsw`/`vpmaddwd` on AVX2, and `v_dot4_i32_iu8`/`v_dot4_i32_i8` on RDNA.
- **Portable 16-entry byte LUT (`lut16_b8`), cross-lane `vperm`, & hardware `svload_at` (`vpermd`):** Lowers `lut16_b8` to single-instruction `vpshufb` (64 bytes/insn on AVX-512, 32 bytes/insn on AVX2) and `v_readlane_b32`+`v_perm_b32`+`v_bfi_b32` on RDNA; lowers `vperm` to `vpermd` on AVX-512/AVX2 and `ds_bpermute_b32` on RDNA; lowers `svload_at` on `<=16`-entry shared LUTs to single-instruction `vpermd` on AVX-512 (`vpermd` / `2× vpermd + vblendvps` on AVX2), eliminating scalar gather loops.
- **Arbitrary-mask register `wave_shuffle_xor`:** Covers all masks `1..15` on AVX-512 and `1..7` on AVX2 using 1–2 single-cycle register shuffles (`vshuff32x4`/`vperm2f128` + `vshufps`), eliminating the scalar stack fallback for non-power-of-2 masks.
- **AVX-512 direct GPR broadcast, zero-idiom `dot4`, scalar `f32` `Load`/`Splat` folds, & straight-line peephole (`peephole_x86_body`):** Emits single-instruction `vpbroadcastd zmm{k1}, r32` and `vmovups zmm{k1}, [reg + disp]` for `Select(mask, Splat/VLoad, ...)`; emits `vpxord` zero-idiom for `dot4` with `splat(0)` accumulators (freeing 1 ZMM); folds `Load -> Splat`, `Load -> ScalarF32Bin`, and `ScalarF32Bin -> Splat` (`vbroadcastss zmm, xmm0`) without stack round-trips; hoists `exp2`/`exp`/`tanh` polynomial constants into provably unused prologue vector registers; drops redundant self-moves and spill store->reload / reload->self-store pairs and forwards just-spilled 32-bit GPRs directly into AVX-512 `vpbroadcastd` (including across `kmovw`); plus `0 - x -> -x` algebraic negation in `opt.rs`.
- **Full Phase 2 ISA coverage:** Integer vector reductions (`reduce_sum`/`min`/`max`), vector bit-shifts (`<<`/`>>`), `svload_at`/`svstore_at`, `mask_any`, 64-bit wide gather/scatter, 4-wide `vload4`/`vstore4`/`vgather4_masked`/`vscatter4_masked`, `wave_shuffle_xor`, `bitcast_u32`/`bitcast_f32`.

### RDNA 3.5 / RDNA 4 (`lower_rdna.rs`)
- **Shared SSA IR + multi-width linear scan:** Real live-range reuse across 32-bit SGPRs, even-aligned 64-bit SGPR pointer/u64 pairs, single VGPRs, and contiguous 4-VGPR `b128` quads — with adaptive coalesced kernarg preloading (`s_load_b512`..`s_load_b32`) so large kernels never spill SGPRs.
- **Zero-copy `Quad`/`Extract`, `Ptr->Ptr Cast`, `Bitcast`, and `Splat` SGPR-`src0` folding:** Peels `Splat(scalar)` directly into VOP2/VOP3/VOPC `src0` (respecting VOP3's 1-constant-bus limit) and keeps `vload4`/`vstore4` quads contiguous with zero `v_mov_b32` copies.
- **Read-only scalar K$ loads (`s_load_b32` / `s_load_b64`):** Uses shared `opt::PtrAliasInfo` so read-only uniform `load()`s hit K$ with `0..=0x7ffff` immediate offset folding and deferred `kmcnt`/`lgkmcnt` waits.
- **Immediate `offset:N` addressing folding:** Folds constant byte offsets into `global_load_*`/`global_store_*` (`0..=4095`) and `s_load_*` (`0..=0x7ffff`), plus 2-instruction in-place 64-bit constant pointer strides (`s_add` + `s_addc`).
- **Deferred waits & widening:** Deferred `vmcnt`/`loadcnt`, `lgkmcnt`/`kmcnt`, `dscnt`, deferred `f16`/`bf16` widening, and per-pointer-root `vscnt`/`storecnt` via `PtrAliasInfo`.
- **Fused Wave32 DPP reductions, fused compare-branch, inline literals, `exp(-x)` fold, and precomputed `v1 = lane_id * 4` / `v2 = lane_id * 16`.**

---

## Remaining Backlog (Future Opportunities)

1. **RDNA shared `exec_lo` mask regions**
   - When consecutive straight-line instructions share the same `mask` SSA value (`vload_masked` + `vstore_masked`), emit one `s_and_saveexec_b32` / `s_mov_b32 exec_lo` pair around the region.
2. **RDNA SGPR-to-VGPR-lane spill fallback (`v_writelane_b32` / `v_readlane_b32`)**
   - If a future massive kernel still needs SGPR spills after adaptive kernarg unloading, spill cold SGPRs into 1-cycle VGPR lanes (32 slots per VGPR, zero memory traffic).
3. **x86-64 online weight repacking (`Q4_K_8x8` / `Q5_K_8x8`)**
   - Dense `Q4_K`/`Q5_K`/`IQ4_XS` `pp32` is now at `90.5%` (`17.07` vs `18.86 t/s`, the sole remaining gap across all 4 benchmarked models); the remaining ~9.5% gap vs `llama.cpp` CPU on dense `27B` `UD-Q4_K_XL` `pp32` comes from `llama.cpp`'s load-time `Q4_K_8x8` weight repacking.
4. **RDNA scalar `f32` VALU chain keeping**
   - Keep multi-op scalar `f32` chains (e.g. `rsqrt(reduce_sum(x) * inv_n + eps) * scale`) in a single VGPR until the final consumer or `splat` to save `v_readfirstlane_b32` + `v_mov_b32` pairs.

---

## Benchmarks

### Portable CPU Backend (`SPASM1` x86-64 AVX-512 vs `llama.cpp` CPU — Ryzen AI 9 HX 370, 12C/24T)
Model: `Qwen3-0.6B-Q8_0` (`-fa 1 -p 128 -n 32`, 100% portable `.spcl` kernels, 26/26 `test-backend-ops` passing including 3,102/3,102 `MUL_MAT`):

| Configuration | `pp128` (t/s) | `tg32` (t/s) | Notes |
| :--- | ---: | ---: | :--- |
| Initial `.spcl` fallbacks (old AST backend, 24T) | 30.39 | 18.41 | Naive per-elem loops + stack-slot bounce |
| Quick wins (`vpmovsxbd`, spin-wait pool 12T, tiled `mm_basic_tiled.spcl`) | 256.12 | 71.73 | Before SSA IR |
| **Shared SSA IR + Optimizer + RegAlloc + Mem-FMA (`lower_x86_64.rs`, 12T)** | **484.65 ± 1.43** | **87.59 ± 0.14** | +15.9× pp128 / +4.76× tg32; 0 inner-loop spills |
| **+ Portable `dot4_u8_i8` (`vpdpbusd`) + Merge-Masked `Select` + `fa_gen` D=128 fast path** | **604.34 ± 6.33** | **87.14 ± 0.14** | **+19.9× pp128 (up to 723.6 GFLOPS on `Q8_0` `MUL_MAT`, +8.5% faster than `llama.cpp` CPU's 666.8 GFLOPS!); `pp512` 503.6 t/s (+68%); 92.8% of `llama.cpp` `tg32`** |
| `llama.cpp` CPU (`-ngl 0 -t 12`, hand-tuned VNNI) | 690–757 | 93.5–95.4 | Reference |

#### Large-Model Portable `.spcl` CPU Sweep (`SPASM1` 12T vs Pure `llama.cpp` CPU 12T, `-fa 1 -p 32 -n 8`)
With `lut16_b8` (`vpshufb`), `vperm` (`vpermd`) register-only `IQ4_XS`/`NVFP4` unpacks, 8-column tile-packed SoA `Q8_K` (`quantize_q8_k` + K-superblock-outer `BM=4×BN=16` zero-`vpmulld` `mm_q8_k_vnni`), zero-ZMM-spill tile-packed `Q8_1` (`quantize_q8_1` + `mm_q8_1_vnni` with `IS_TILED=0` 2-row VNNI decode), `col_panel=64` L1 blocking, 2-row register-resident AVX-512 `gated_delta_net_128_f32.spcl`, dense CPU `gate+up+SwiGLU` decode fusion (`N < 8`), and host-bucketed CPU expert-grouped `MUL_MAT_ID` (`mm_q8_k_mmi_grp` + `mm_q8_1_mmi_grp`) with `cnt==1` 4-row `B`-reuse and fused MoE `gate+up+SwiGLU` (`IS_SWIGLU=1`), covering **14 quantized formats** (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `NVFP4`, `IQ4_NL`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `MXFP4`):

- **Isolated `MUL_MAT(4096×14336)` (`SPASM1` `.spcl` vs pure `llama.cpp` CPU):**
  - **`n=8`:** `Q2_K` **762.4** (+68.4% vs 452.8), `Q6_K` **713.9** (+82.4% vs 391.4), `Q8_0` **693.3** (+4.4%), `Q4_K` **652.1** (+36.1% vs 479.2), `Q5_K` **608.8** (+34.2% vs 453.5), `Q3_K` **594.0** (+42.0% vs 418.3), `Q4_0` **545.8** (95.0% vs 574.7), `IQ4_NL` **505.8**, `Q5_0` **482.0** (+5.9% vs 455.0), `NVFP4` **480.2** (+47.0% vs 326.6), `Q4_1` **473.3** (+24.1% vs 381.4), `MXFP4` **468.8** (+11.0% vs 422.4), `Q5_1` **432.2** (+34.9% vs 320.4), `IQ4_XS` **427.5** (93.7% vs 456.0) GFLOPS
  - **`n=32`:** `Q4_K` **831.2** GFLOPS (up from 544.7 GFLOPS, +52.6%)
  - **`n=1`:** `Q2_K` **471.2**, `Q4_K` **362.9**, `Q3_K` **318.5**, `IQ4_XS` **282.0**, `Q5_K` **272.4**, `Q6_K` **255.6**, `NVFP4` **228.0**, `MXFP4` **219.8**, `Q4_0` **186.9** GFLOPS

| Model (12T, `-fa 1`) | Active Size | Initial (`pp32` / `tg8`) | Final `SPASM1` (`pp32` / `tg8`) | Total Speedup | `llama.cpp` CPU (`pp32` / `tg8`) | % of CPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Inkling-2-Mini-UD-Q4_K_M` (`NVFP4`+`Q8_0` MoE) | 4.06 GB | 1.45 / 1.31 | **45.17 / 12.27** | **31.2× / 9.4×** | 34.66 / 12.46 | **130.3% / 98.5%** |
| `Qwen4-35B-A3B-UD-Q4_K_M` (56B MoE + 30 GDN) | 3.19 GB | 14.60 / 8.78 | **79.33 / 16.80** | **5.4× / 1.91×** | 69.26 / 15.29 | **114.5% / 109.9%** |
| `Qwen3.8-27B-UD-Q4_K_XL` (27B K/IQ4 + 48 GDN) | 16.6 GB | 0.43 / 0.39 | **17.07 / 4.08** | **39.7× / 10.5×** | 18.86 / 3.88 | **90.5% / 105.2%** |
| `Swift-Qwen3.8-27B-Q8_0` (27B Q8_0 + 48 GDN) | 27.0 GB | 11.05 / 2.27 | **15.72 / 2.55** | **1.42× / 1.12×** | 13.70 / 2.53 | **114.7% / 100.8%** |

Geometric mean across all 4 models vs pure `llama.cpp` CPU: **`111.6%` on `pp32` (+11.6% faster)** and **`103.5%` on `tg8` (+3.5% faster)** — beating `llama.cpp` CPU on 6 of 8 cells with 100% portable `.spcl` kernels and zero weight repacking.

### RDNA 3.5 GPU Backend (`SPASM0`, AMD Radeon 890M `gfx1150`)
All `2,070/2,070` kernel checks passing across `gfx1150`, `gfx1201`, `x86_64_avx512`, `x86_64_avx2`; `4,749/4,749` `SPASM1` and `2,244/2,244` `SPASM0` `MUL_MAT` + `MUL_MAT_ID` tests passing, plus `98/98` `GATED_DELTA_NET` on both `SPASM1` and `SPASM0` and 25/25 live `SPASM0` op suites passing (`FLASH_ATTN_EXT`, `RMS_NORM`, `NORM`, `L2_NORM`, `GROUP_NORM`, `SOFT_MAX`, `ROPE`, `ADD`, `SUB`, `MUL`, `DIV`, `EXP`, `CPY`, `SET_ROWS`, `GET_ROWS`, `TOP_K`, `ARGSORT`, `GATED_DELTA_NET`, `CONV_2D`, `IM2COL`, `SOLVE_TRI`, `SSM_SCAN`, `SSM_CONV`, `CONCAT`, `UPSCALE`):

- **`Qwen3-0.6B-Q8_0` (`-fa 1 -p 128 -n 32`):**
  - Pre-IR AST RDNA backend: `5328.22 ± 109.24 t/s` pp128 / `126.50 ± 0.36 t/s` tg32
  - **Shared SSA IR RDNA backend:** **`5241.47 ± 145.35 t/s` pp128 / `124.98 ± 0.81 t/s` tg32** (within ~1% noise band, zero SGPR/VGPR spills)
- **Key `.spcl` op micro-benchmarks (`SPASM0`, `gfx1150`):**
  - `GROUP_NORM(9×9×1280)`: **3.61 us (213.73 GB/s)** (~4.5× hand `.spasm`)
  - `L2_NORM(128×16×16)`: **1.20 us (202.89 GB/s)** (~1.4× hand `.spasm`)
  - `GATED_DELTA_NET(32h, d=128, kda=1, t=1)`: **52.39 us**; `(16h, v_rep=3, t=4)`: **93.23 us** (`n_pend=4`: **82.05 us**)
