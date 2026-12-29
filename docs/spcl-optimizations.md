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
- **Portable 16-entry byte LUT (`lut16_b8`) & hardware `svload_at` (`vpermd`):** Lowers `lut16_b8` to single-instruction `vpshufb` (64 bytes/insn on AVX-512, 32 bytes/insn on AVX2) and `v_readlane_b32`+`v_perm_b32`+`v_bfi_b32` on RDNA; lowers `svload_at` on `<=16`-entry shared LUTs to single-instruction `vpermd` on AVX-512 (`vpermd` / `2× vpermd + vblendvps` on AVX2), eliminating scalar gather loops.
- **AVX-512 direct GPR broadcast & merge-masked `Select` folding:** Emits single-instruction `vpbroadcastd zmm{k1}, r32` and `vmovups zmm{k1}, [reg + disp]` directly for `Select(mask, Splat/VLoad, ...)` with zero temp ZMMs; plus `0 - x -> -x` algebraic negation in `opt.rs`.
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
3. **x86-64 large-N cache-blocking, MoE expert-grouped `MUL_MAT_ID` prefill, & `vexp2`/`vtanh` hoisting**
   - For large dense models (`16+ GB`) at `N > 8` (`pp32`+), `BN=8` re-streams `A` from DRAM `N/8` times; cache-blocking `M`-panels across `N` (or increasing `BN`) and expert-grouped batching in `op_mul_mat_id_portable` will close the remaining `pp32` gap on `27B–56B` models.
   - Hoist repeated transcendental polynomial constants into dedicated `zmm` registers out of loops; add `Q4_0` VNNI lowering.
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
With `lut16_b8` (`vpshufb`), `vpermd` `svload_at`, gather-free `dequant.spcl`, and zero-spill `mm_q8_1_tiled_vnni` + branchless vector-bias `mm_q8_1_{k,iq}` across `Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ4_NL`/`NVFP4`:

- **Isolated `MUL_MAT(4096×14336, n=8)` (`SPASM1` `.spcl` vs `llama.cpp` CPU):**
  - `Q8_0`: **693.3** vs 664.2 GFLOPS (**+4.4%**)
  - `Q4_K`: **544.7** vs 483.2 GFLOPS (**+12.7%**)
  - `Q5_K`: **516.1** vs 456.2 GFLOPS (**+13.1%**)
  - `Q6_K`: **549.0** vs 380.2 GFLOPS (**+44.4%**)
  - `NVFP4`: **513.9** vs 324.3 GFLOPS (**+58.5%**)
  - `Q3_K`: **562.8 GFLOPS**; `IQ4_NL`: **505.8 GFLOPS**; `IQ4_XS`: **393.7** vs 453.6 GFLOPS (86.8%)

| Model (12T, `-fa 1`) | Active Size | Before (`pp32` / `tg8`) | After `SPASM1` (`pp32` / `tg8`) | Speedup | `llama.cpp` CPU (`pp32` / `tg8`) | % of CPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Inkling-2-Mini-UD-Q4_K_M` (`NVFP4` MoE) | 4.06 GB | 1.45 / 1.31 | **25.27 / 12.49** | **17.4× / 9.5×** | 34.66 / 12.46 | **72.9% / 100.2%** |
| `Qwen4-35B-A3B-UD-Q4_K_M` (MoE + 30 GDN) | 3.19 GB | 14.60 / 8.78 | **43.01 / 15.26** | **2.9× / 1.7×** | 69.26 / 15.29 | **62.1% / 99.8%** |
| `Qwen3.8-27B-UD-Q4_K_XL` (Dense K/IQ4 + 48 GDN) | 16.6 GB | 0.43 / 0.39 | **9.28 / 2.31** | **21.6× / 5.9×** | 18.86 / 3.88 | **49.2% / 59.5%** |
| `Swift-Qwen3.8-27B-Q8_0` (Dense Q8_0 + 48 GDN) | 27.0 GB | 11.05 / 2.27 | **11.94 / 2.30** | **1.08× / 1.01×** | 13.70 / 2.53 | **87.2% / 90.9%** |

### RDNA 3.5 GPU Backend (`SPASM0`, AMD Radeon 890M `gfx1150`)
All `1,822/1,822` kernel checks passing across `gfx1150`, `gfx1201`, `x86_64_avx512`, `x86_64_avx2`; 25/25 live `SPASM0` op suites passing (`FLASH_ATTN_EXT`, `RMS_NORM`, `NORM`, `L2_NORM`, `GROUP_NORM`, `SOFT_MAX`, `ROPE`, `ADD`, `SUB`, `MUL`, `DIV`, `EXP`, `CPY`, `SET_ROWS`, `GET_ROWS`, `TOP_K`, `ARGSORT`, `GATED_DELTA_NET`, `CONV_2D`, `IM2COL`, `SOLVE_TRI`, `SSM_SCAN`, `SSM_CONV`, `CONCAT`, `UPSCALE`):

- **`Qwen3-0.6B-Q8_0` (`-fa 1 -p 128 -n 32`):**
  - Pre-IR AST RDNA backend: `5328.22 ± 109.24 t/s` pp128 / `126.50 ± 0.36 t/s` tg32
  - **Shared SSA IR RDNA backend:** **`5241.47 ± 145.35 t/s` pp128 / `124.98 ± 0.81 t/s` tg32** (within ~1% noise band, zero SGPR/VGPR spills)
- **Key `.spcl` op micro-benchmarks (`SPASM0`, `gfx1150`):**
  - `GROUP_NORM(9×9×1280)`: **3.61 us (213.73 GB/s)** (~4.5× hand `.spasm`)
  - `L2_NORM(128×16×16)`: **1.20 us (202.89 GB/s)** (~1.4× hand `.spasm`)
  - `GATED_DELTA_NET(32h, d=128, kda=1, t=1)`: **52.39 us**; `(16h, v_rep=3, t=4)`: **93.23 us** (`n_pend=4`: **82.05 us**)
