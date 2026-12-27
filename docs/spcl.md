# `.spcl` — SPASM Common Language Reference (v0.1)

`.spcl` (*SPASM Common Language*) is a minimal, explicit-SIMD portable kernel language that sits cleanly **on top of** `spasm-isa` (`crates/spasm-lang`). Every `.spcl` file lowers directly to readable target `.spasm` assembly and `SPASM` bytecode for AMD RDNA GPUs (`gfx1150`–`gfx1153`, `gfx1200`–`gfx1201`) and x86-64 CPUs (`x86_64`, `x86_64_avx2`, `x86_64_avx512`).

---

## Execution Model

Every kernel describes the work of **one workgroup** (one Wave32 on RDNA, one SIMD vector width on CPU):

| Target | Built-in `W` | Vector register | Mask representation |
|---|---|---|---|
| `gfx1150`–`gfx1153` (RDNA 3.5), `gfx1200`–`gfx1201` (RDNA 4) | `32` | 32-lane VGPR (`vN`) | 32-bit SGPR bitmask (`sN` / `exec_lo`) |
| `x86_64_avx512` | `16` | 512-bit `zmmN` | 16-bit opmask (`k1`) |
| `x86_64_avx2` | `8` | 256-bit `ymmN` | 256-bit lane mask (`ymmN` + `vmaskmovps`) |
| `x86_64` | `4` | 128-bit `xmmN` | 128-bit lane mask (`xmmN`) |

- **Uniform vs. per-lane values are distinguished in the type system:**
  - Scalars (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`, `f32`, `bool`) and pointers (`ptr<T>`) are **uniform** across the workgroup.
  - Storage-only half formats (`ptr<f16>`, `ptr<bf16>`) scale pointer arithmetic by `2` bytes and automatically widen to `f32`/`vec<f32>` on load and narrow (IEEE RNE) on store.
  - `vec<T>` holds `W` lanes of `T`.
  - `mask` holds `W` per-lane booleans.
- **Control flow (`if`, `for`, `while`) is strictly uniform** (`bool`). Using a `mask` in `if` is a compile-time type error — use `select(m, a, b)`, `vload_masked`, or `vstore_masked` instead.
- **Kernarg layout** matches standard C-struct natural alignment (exact same binary struct on GPU and CPU).

---

## Syntax Overview

```rust
// Compile-time constants (overridable via `-D KEY=VAL` or `spasm_kernel_load_pack` defines)
const HAS_WEIGHT: bool = false;

kernel rms_norm(
    x: ptr<f32>,
    w: ptr<f32>,
    out: ptr<f32>,
    d: u32,
    eps: f32,
) {
    let row = gid.x;
    let row_off = mul_wide(row, d);   // u32 * u32 -> u64 (never overflows 4B elements)
    let rx = x + row_off;             // pointer + integer scales by sizeof(T)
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
```

### Target-Independent Host Grids & Explicit Unrolling
For elementwise kernels where the host dispatches a fixed grid across GPU and CPU without querying `W`, iterate a fixed tile size (`64` is divisible by `W = 32, 16, 8, 4`) with explicit `@unroll`:

```rust
let base = gid.x * 64;
@unroll for k in 0..64 step W {
    let idx = base + k;
    let m = (idx + lane_id()) < n;
    ...
}
```

- Loops are **rolled by default** (zero surprises in `spasm emit`).
- `@unroll` fully unrolls a constant-bound `for` loop (compile error if bounds are runtime).
- `@unroll(N)` (where `N` may be a `const` overridable via `-D`) partially unrolls runtime-bound loops with a rolled remainder tail, and collapses to full unroll when constant `trips <= N`.
- `@unroll(1)` explicitly forces a rolled loop.

### Inline Helper Functions (`fn`)
Reusable helpers can be defined at top level with `fn` and are hygienically inlined at compile time (zero call overhead, full register reclamation on exit):

```rust
fn row_ptr(base: ptr<f32>, row: u32, stride: u32) -> ptr<f32> {
    return base + mul_wide(row, stride);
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
```

- Supports scalar, `ptr<T>`, `vec<T>`, `mask`, and `shared<T>` parameters, plus typed or void (`fn foo(...) { ... }`) returns.
- `shared<T>` parameters alias the caller's `shared` array with zero runtime overhead.
- Recursive calls and early `return` inside runtime control flow are compile-time errors (`if const { return ...; }` is supported).
- Shared helper libraries can be pulled in with top-level `include "inc/helpers.spcl";` (automatic include-once deduplication and cycle detection; resolved relative to the current file, `-I` search paths, or inside `SPPACK` archives).
- Compile-time string constants (`const OP: str = "scale";`) can be overridden via `-D OP=silu` and compared in `if const OP == "silu"` / `!=` (zero runtime cost; string constants cannot be used in runtime expressions).

---

## Built-in Constants, Identifiers, and Functions

| Built-in | Type / Signature | Semantics |
|---|---|---|
| `W` | `const u32` | Target lane width (`32`, `16`, `8`, or `4`) |
| `NUM_WAVES` | `const u32` | Waves per workgroup (`N` from `@waves(N)` on GPU; always `1` on CPU) |
| `wave_id()` | `u32` | Uniform wave index `0..NUM_WAVES-1` (`0` on CPU) |
| `gid.x`, `gid.y`, `gid.z` | `u32` | Workgroup coordinates (automatically sets `.wg_dims` on RDNA) |
| `gdim.x`, `gdim.y` | `u32` | Grid dimensions (CPU targets; on RDNA pass via kernarg) |
| `lane_id()` | `vec<u32>` | Per-lane index `[0, 1, ..., W - 1]` |
| `splat(s)` | `(T) -> vec<T>` | Broadcast uniform scalar to all `W` lanes |
| `mul_wide(a, b)` | `(u32, u32) -> u64` | Full 64-bit unsigned product |
| `p + idx` | `(ptr<T>, int) -> ptr<T>` | Element-scaled pointer offset (`idx * sizeof(T)`) |
| `byte_offset(p, bytes)` | `(ptr<T>, int) -> ptr<T>` | Raw byte pointer offset (for packed/quantized structs) |
| `is_null(p)` | `(ptr<T>) -> bool` | Uniform null-pointer check (`p == 0`) for optional bias/mask/add buffers |
| `load(p)` | `(ptr<T>) -> T` | Uniform scalar load |
| `store(p, s)` | `(ptr<T>, T)` | Uniform scalar store (guaranteed once-per-workgroup; lane-0 masked on RDNA) |
| `vload(p)` | `(ptr<T>) -> vec<T>` | Contiguous `W`-lane vector load |
| `vload_masked(p, m, fallback)` | `(ptr<T>, mask, T) -> vec<T>` | Fault-safe masked load; inactive lanes receive `fallback` |
| `vstore(p, v)` | `(ptr<T>, vec<T>)` | Contiguous `W`-lane vector store |
| `vstore_masked(p, v, m)` | `(ptr<T>, vec<T>, mask)` | Fault-safe masked vector store |
| `vgather_masked(p, byte_offs, m, fallback)` | `(ptr<T>, vec<u32>, mask, T) -> vec<T>` | Fault-safe per-lane byte-offset gather (`global_load` on RDNA, masked lane loop on CPU) |
| `vscatter_masked(p, byte_offs, v, m)` | `(ptr<T>, vec<u32>, vec<T>, mask)` | Fault-safe per-lane byte-offset scatter |
| `fma(a, b, c)` | `a * b + c` | Fused multiply-add (`f32` or `vec<f32>`) |
| `min(a, b)`, `max(a, b)` | `(T, T) -> T` | Scalar or vector min/max |
| `sqrt(x)`, `rsqrt(x)`, `rcp(x)`, `abs(x)` | `f32` or `vec<f32>` | Square root, reciprocal sqrt, reciprocal, absolute value |
| `floor(x)`, `ceil(x)`, `trunc(x)` | `f32` or `vec<f32>` | Hardware rounding (`v_floor/ceil/trunc_f32` on RDNA; `vrndscaleps`/`vroundps` on x86-64) |
| `exp2(x)`, `exp(x)`, `log2(x)`, `tanh(x)`, `sin(x)`, `cos(x)` | `f32` or `vec<f32>` | Transcendental math (hardware VOP1 on RDNA; branchless minimax SIMD on x86-64) |
| `select(m, a, b)` | `(mask, vec<T>, vec<T>) -> vec<T>` | Per-lane ternary (`m ? a : b`) |
| `reduce_sum(v)`, `reduce_max(v)`, `reduce_min(v)` | `(vec<f32>) -> f32` | Horizontal cross-lane reduction to uniform `f32` |
| `shared buf: [T; N];` | declaration | Workgroup shared array (`f32`/`u32`/`i32`): hardware LDS (`.lds`) on RDNA, L1 stack on CPU |
| `sload(buf, idx)` / `sstore(buf, idx, val)` | scalar shared | Uniform per-wave load/store in `shared` (`sstore` is lane-0 masked on RDNA) |
| `svload(buf, idx)` / `svstore(buf, idx, v)` | vector shared | Contiguous `W`-lane load/store at `buf[idx + lane_id()]` |
| `barrier()` | workgroup sync | `s_barrier` (RDNA 3.5) / `s_barrier_signal/wait -1` (RDNA 4) after DS wait; no-op on CPU |

---

## Two-Level Handover to Hand-Rolled `.spasm`

### 1. Whole-Kernel Override via `SPPACK`
When loading an extensionless kernel stem (e.g. `spasm_kernel_load_pack(dev, pack, "rms_norm", ...)`), SPASM checks every directory in the device's `target_chain` and prefers `<dir>/<name>.spasm` over `<dir>/<name>.spcl` at the same overlay level:

```text
kernels/
├── common/rms_norm.spcl               # portable baseline for all GPU & CPU targets
├── amd/rdna/rdna35/rms_norm.spasm     # optional hand-rolled RDNA 3.5 override
└── cpu/x86_64/avx512/rms_norm.spasm   # optional hand-rolled AVX-512 override
```

### 2. Block-Level Inline `@asm` Handover
Keep the portable loop, bounds checks, and reductions in `.spcl`, and drop to hand-rolled assembly only for a hot inner step:

```rust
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
```

- **Target matching order (most specific wins):**
  - RDNA 3.5: `gfx1150` → `rdna35` → `rdna` → `@fallback`
  - RDNA 4: `gfx1201` → `rdna4` → `rdna` → `@fallback`
  - AVX-512: `avx512` → `x86_64_avx512` → `x86_64` → `@fallback`
  - AVX2: `avx2` → `x86_64_avx2` → `x86_64` → `@fallback`
- **Placeholders:**
  - `$(var)` expands to the compiler-allocated register for every variable listed in `in(...)` / `inout(...)`.
  - `$(s0)..$(sN)` and `$(v0)..$(vM)` expand to compiler-allocated scratch scalar/vector registers guaranteed not to collide with any live variable.
  - `$(CONST)` expands to any `const` value (including `$(W)`).

---

## CLI Workflow

```sh
# Inspect the exact `.spasm` assembly emitted for any target
spasm emit kernel.spcl --arch gfx1150
spasm emit kernel.spcl --arch x86_64_avx512 -D HAS_WEIGHT=1

# Compile `.spcl` directly to bytecode (.spmb) or check & disassemble
spasm asm kernel.spcl --arch gfx1201 -o kernel.spmb
spasm check kernel.spcl --arch x86_64_avx512

# Pack mixed `.spcl` + `.spasm` + `.inc` trees into an LZ4 SPPACK archive
spasm pack ./kernels -o kernels.sppk
```
