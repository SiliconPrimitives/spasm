<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/spasm-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="images/spasm-logo-light.svg">
  <img alt="spasm" src="images/spasm-logo-light.svg">
</picture>

Silicon Primitives Assembler: a zero-dependency Rust GPU & CPU assembler, disassembler, compute runtime, and C ABI supporting AMD RDNA 3.5 (`gfx1150`–`gfx1153`), RDNA4 (`gfx1200` / `gfx1201`), and host x86-64 (`x86_64`, `x86_64_avx2`, `x86_64_avx512`).

No ROCm, HIP, LLVM, Vulkan, or external Rust crate dependencies are required at build or runtime.

## Workspace Layout

- `crates/spasm-isa` - RDNA 3.5 (`gfx1150`–`gfx1153`), RDNA4 (`gfx1200`/`gfx1201`), and x86-64 (scalar + AVX2/FMA/F16C + AVX-512F/BW/DQ/VL/VNNI/BF16) encoders/assemblers/disassemblers, macro preprocessor (`.include`, `.macro`, `.for`, `.rfor`, `.if`/`.setstr`, external `-D KEY=VAL` defines), `SPPACK` (`SPPK` v1) LZ4-compressed kernel archive with hierarchical target overlays, flat bytecode format, and machine-code lowering.
- `crates/spasm-lang` - Compiler for `.spcl` (*SPASM Common Language*): a minimal, explicit-SIMD portable kernel language that lowers directly to readable `.spasm` assembly and bytecode across AMD RDNA GPUs and x86-64 CPUs, with inline `@asm` handovers and `SPPACK` whole-kernel `.spasm` overrides (see `docs/spcl.md`).
- `crates/spasm-runtime` - Linux `/dev/kfd` GPU topology discovery & PM4/AQL/SDMA runtime, plus host x86-64 W^X JIT loader and zero-dependency multi-core workgroup thread pool (`CpuQueue`), unified semantic memory management (`Device`, `DeviceVisible`, `HostCoherent`, `HostCached`), command-buffer replay, and timeline events.
- `crates/spasm-capi` - Slim, zero-exposed-struct C11 ABI library (`libspasm.so` and `libspasm.a`) with 100% opaque handles defined in `include/spasm/spasm.h`.
- `crates/spasm-cli` - Command-line assembler, preprocessor, disassembler, verifier, and `SPPACK` archiver (`spasm`).
- `examples/` - Standalone C and `.spasm` examples (`proof_of_life`, `vector_add`, `gemv_f16`, `run_asm`, `bench_async`).
- `tools/gen_rdna35_isa.py`, `tools/gen_rdna4_isa.py` - Scripts used to generate RDNA 3.5 and RDNA4 ISA tables from AMD's official XML specifications.

## Requirements

- Rust toolchain (`cargo`, edition 2021)
- For GPU execution: Linux with `amdgpu`, RDNA 3.5 (`gfx1150`–`gfx1153`) or RDNA4 (`gfx1200`/`gfx1201`) hardware, and read/write access to `/dev/kfd` (usually membership in the `render` or `video` group). The assembler/disassembler and `spasm-isa` tests do not require a GPU.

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

- `.arch gfx1150|gfx1151|gfx1152|gfx1153|gfx1200|gfx1201|x86_64|x86_64_avx2|x86_64_avx512`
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
