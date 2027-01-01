<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/spasm-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="images/spasm-logo-light.svg">
  <img alt="spasm" src="images/spasm-logo-light.svg">
</picture>

Silicon Primitives Assembler: a zero-dependency Rust GPU & CPU assembler, disassembler, portable kernel compiler, compute runtime, and C ABI.

No ROCm, HIP, CUDA, LLVM, Vulkan, or external Rust crate dependencies are required at build or runtime.

## Supported Architectures

- **AMD GCN 5 (Vega / Renoir)** — `gfx90c` (Wave64, Linux `/dev/kfd`)
- **AMD RDNA 3.5** — `gfx1150`, `gfx1151`, `gfx1152`, `gfx1153` (Wave32, Linux `/dev/kfd`)
- **AMD RDNA 4** — `gfx1200`, `gfx1201` (Wave32, Linux `/dev/kfd`)
- **NVIDIA Turing** — `sm75` (Warp32 native SASS, Linux `/dev/nvidiactl` & `/dev/nvidia-uvm`)
- **x86-64 CPU** — `x86_64` (baseline), `x86_64_avx2` (AVX2/FMA/F16C), `x86_64_avx512` (AVX-512F/BW/DQ/VL/VNNI/BF16; W^X JIT & workgroup thread pool)

## Common Language (`.spcl`) & Assembly Handover

`spasm` includes **`.spcl`** (*SPASM Common Language*), a minimal, explicit-SIMD portable kernel language that compiles directly to readable target `.spasm` assembly and machine code across all supported GPUs and CPUs, with built-in compile-time hardware capability constants (`NATIVE_W`, `LDS_BYTES`, `HAS_DOT4`, `HAS_FP16_2X`, `HAS_WMMA`, etc.).

When you need microarchitectural control, `.spcl` provides a **well-defined handover to hand-rolled `.spasm` assembly** at two granularities without changing host dispatch code:

- **Inline `@asm` blocks** inside `.spcl` functions/kernels with explicit target guards, typed inputs/inouts, and declared scratch registers—letting you drop into raw ISA for an inner loop while keeping portable prologue, addressing, and epilogue code in `.spcl`.
- **Whole-kernel `SPPACK` overrides**, where dropping a hand-rolled `.spasm` file into a target-specific overlay directory (`common/` → `vendor/family/uarch/model/`) seamlessly overrides the portable `.spcl` kernel under the same kernel name and kernarg ABI.

See [`docs/spcl.md`](docs/spcl.md) for the full language and handover reference.

## Workspace Layout

- `crates/spasm-isa` - Native encoders, assemblers, and disassemblers for AMD GCN 5 (`gfx90c`), RDNA 3.5 (`gfx1150`–`gfx1153`), RDNA 4 (`gfx1200`/`gfx1201`), NVIDIA Turing (`sm75` SASS), and x86-64 (`x86_64`, `x86_64_avx2`, `x86_64_avx512`); macro preprocessor (`.include`, `.macro`, `.for`, `.rfor`, `.if`/`.setstr`, `-D KEY=VAL` defines, `SPASM_*` capability defines); `SPPACK` (`SPPK` v1) LZ4-compressed kernel archive with hierarchical target overlays; flat bytecode format; and machine-code lowering.
- `crates/spasm-lang` - Compiler for `.spcl` (*SPASM Common Language*) lowering to `.spasm` assembly and bytecode across all GPU and CPU targets, with inline `@asm` handovers and `SPPACK` whole-kernel `.spasm` overrides.
- `crates/spasm-runtime` - Linux `/dev/kfd` AMD GPU runtime (PM4/AQL/SDMA), Linux `/dev/nvidiactl` + `/dev/nvidia-uvm` NVIDIA Turing compute/DMA runtime, host x86-64 W^X JIT loader and multi-core workgroup thread pool (`CpuQueue`), unified semantic memory management (`Device`, `DeviceVisible`, `HostCoherent`, `HostCached`), command-buffer replay, and timeline events.
- `crates/spasm-capi` - Slim, zero-exposed-struct C11 ABI library (`libspasm.so` and `libspasm.a`) with 100% opaque handles defined in `include/spasm/spasm.h`.
- `crates/spasm-cli` - Command-line assembler, `.spcl` compiler, preprocessor, disassembler, verifier, and `SPPACK` archiver (`spasm`).
- `examples/` - Standalone C and `.spasm` examples (`proof_of_life`, `vector_add`, `gemv_f16`, `run_asm`, `bench_async`).
- `tools/gen_rdna35_isa.py`, `tools/gen_rdna4_isa.py` - Scripts used to generate RDNA 3.5 and RDNA 4 ISA tables from AMD's official XML specifications.

## Requirements

- Rust toolchain (`cargo`, edition 2021)
- For AMD GPU execution: Linux with `amdgpu`, supported GCN 5 / RDNA 3.5 / RDNA 4 hardware, and read/write access to `/dev/kfd` (usually `render` or `video` group).
- For NVIDIA GPU execution: Linux with the NVIDIA kernel driver (`nvidia`, `nvidia_uvm`), supported Turing (`sm75`) hardware, and access to `/dev/nvidiactl`, `/dev/nvidia*`, and `/dev/nvidia-uvm`.
- For CPU execution and ISA/compiler tests (`spasm-isa`, `spasm-lang`): no GPU is required.

## Building

```sh
cargo build --release
```

Outputs in `target/release/`:
- `spasm` - CLI binary
- `libspasm.so` / `libspasm.a` - C ABI library

Run the ISA unit tests (no GPU required):

```sh
cargo test -p spasm-isa
```

## CLI Usage

```sh
# Inspect the `.spasm` emitted from a portable `.spcl` kernel
./target/release/spasm emit kernel.spcl --arch x86_64_avx512 -D HAS_WEIGHT=1

# Assemble `.spasm` or `.spcl` source to flat bytecode (.spmb)
./target/release/spasm asm examples/vector_add.spasm -o vector_add.spmb --arch gfx1201 -D TILE_N=64

# Pack a kernel directory tree into an LZ4-compressed SPPACK archive (.sppk)
./target/release/spasm pack ./kernels -o kernels.sppk

# Disassemble bytecode back to assembly
./target/release/spasm disasm vector_add.spmb

# Assemble, lower to machine words, report VGPR/LDS usage, and print disassembly
./target/release/spasm check examples/vector_add.spasm
```

Supported assembly directives:

- `.arch gfx90c|gfx1150|gfx1151|gfx1152|gfx1153|gfx1200|gfx1201|sm75|x86_64|x86_64_avx2|x86_64_avx512`
- `.lds <bytes>`
- `.kernarg <bytes>` (alias: `.kernarg_size`)
- `.wg_dims 1|2|3`
- `.tid_dims 1|2|3`
- `.wave32` (default) / `.wave64`
- `.wgp_mode`

## C API Example

The single C11 header lives at `include/spasm/spasm.h` (zero exposed structs; 100% opaque handles and fixed-width 32-bit enums). Compile and link an example against the built shared library:

```sh
cc -O2 -Iinclude examples/run_asm.c \
   -Ltarget/release -Wl,-rpath,$PWD/target/release -lspasm -lm \
   -o run_asm
```

Typical runtime flow in C:

1. `spasm_ctx_create(&ctx)` to discover devices.
2. Query devices with `spasm_ctx_device_count`, `spasm_ctx_device_get_str` (`SPASM_PROP_VENDOR`, `SPASM_PROP_FAMILY`, `SPASM_PROP_UARCH`, `SPASM_PROP_MODEL`, `SPASM_PROP_TARGET_CHAIN`, `SPASM_PROP_PCI_BUS_ID`), and `spasm_ctx_device_get_u64` (`SPASM_PROP_COMPUTE_UNITS`, `SPASM_PROP_VRAM_BYTES`, `SPASM_PROP_AVAIL_VRAM_BYTES`, `SPASM_PROP_HAS_DISPLAY`, `SPASM_PROP_IS_UNIFIED_MEM`).
3. `spasm_device_open(ctx, index, &dev)` and `spasm_queue_create(dev, SPASM_QUEUE_COMPUTE, &queue)` (or `SPASM_QUEUE_COPY` for DMA copies via `spasm_queue_copy`).
4. Allocate buffers with `spasm_buffer_alloc` (`SPASM_MEM_DEVICE`, `SPASM_MEM_DEVICE_VISIBLE`, `SPASM_MEM_HOST_COHERENT`, `SPASM_MEM_HOST_CACHED`).
5. Load kernels directly from a compressed `SPPACK` archive or directory via `spasm_pack_open_mem` / `spasm_pack_open_dir` + `spasm_kernel_load_pack(dev, pack, name, defines, &kernel)` — or assemble standalone source with `spasm_assemble` + `spasm_kernel_load`.
6. Dispatch kernels by workgroup count (`groups_x/y/z`) via `spasm_queue_dispatch` (`SPASM_DISPATCH_NONE`, `SPASM_DISPATCH_NO_BARRIER`, `SPASM_DISPATCH_DEFER_DOORBELL`), and synchronize with `spasm_queue_flush` / `spasm_queue_sync` or GPU timeline events (`spasm_event_*`).

## License

Licensed under either of Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)) or MIT license ([LICENSE-MIT](LICENSE-MIT)) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
