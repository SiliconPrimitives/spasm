<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/spasm-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="images/spasm-logo-light.svg">
  <img alt="spasm" src="images/spasm-logo-light.svg">
</picture>

Silicon Primitives Assembler: a zero-dependency Rust RDNA 3.5 (`gfx1150`–`gfx1153`) and RDNA4 (`gfx1200` / `gfx1201`) GPU assembler, disassembler, Linux `/dev/kfd` user-mode compute runtime, and C ABI.

No ROCm, HIP, LLVM, Vulkan, or external Rust crate dependencies are required at build or runtime.

## Workspace Layout

- `crates/spasm-isa` - RDNA 3.5 (`gfx1150`–`gfx1153`) and RDNA4 (`gfx1200`/`gfx1201`) instruction tables, text assembler, disassembler, flat bytecode format, and machine-code lowering (SOP, SMEM, VOP1/2/3/3P/VOPD/VOPC, DPP, DS/VDS, FLAT/GLOBAL/SCRATCH, MUBUF/MTBUF/VBUFFER, MIMG/VIMAGE/VSAMPLE, WMMA).
- `crates/spasm-runtime` - Linux `/dev/kfd` topology discovery, GPU memory management (host-coherent GTT, CPU-mapped public VRAM, device-local VRAM), kernel descriptor generation, and user-mode PM4 / AQL compute queues + hardware SDMA queues with GPU timeline events.
- `crates/spasm-capi` - C11 ABI library (`libspasm.so` and `libspasm.a`) with opaque handles defined in `include/spasm/spasm.h` and programmatic emitters in `include/spasm/rdna35.h` and `include/spasm/rdna4.h`.
- `crates/spasm-cli` - Command-line assembler, disassembler, and verifier (`spasm`).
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
# Assemble text source to flat bytecode (.spmb)
./target/release/spasm asm examples/vector_add.spasm -o vector_add.spmb --arch gfx1201

# Disassemble bytecode back to RDNA4 assembly
./target/release/spasm disasm vector_add.spmb

# Assemble, lower to machine words, report VGPR/LDS usage, and print disassembly
./target/release/spasm check examples/vector_add.spasm
```

Supported assembly directives:

- `.arch gfx1150|gfx1151|gfx1152|gfx1153|gfx1200|gfx1201`
- `.lds <bytes>`
- `.kernarg <bytes>` (alias: `.kernarg_size`)
- `.wg_dims 1|2|3`
- `.tid_dims 1|2|3`
- `.wave32` (default) / `.wave64`
- `.wgp_mode`

## C API Example

Headers live under `include/` (`<spasm/spasm.h>`, `<spasm/rdna4.h>`). Compile and link an example against the built shared library:

```sh
cc -O2 -Iinclude examples/run_asm.c \
   -Ltarget/release -Wl,-rpath,$PWD/target/release -lspasm -lm \
   -o run_asm
```

Typical runtime flow in C:

1. `spasm_ctx_create(&ctx)` to discover `/dev/kfd` devices.
2. Query devices (`spasm_ctx_device_count`, `spasm_ctx_device_arch`, `spasm_ctx_device_has_display`, `spasm_ctx_device_vram_bytes`, `spasm_ctx_device_pci_bus_id`, `spasm_ctx_device_cu_count`).
3. `spasm_device_open(ctx, index, &dev)` and `spasm_queue_create(dev, &queue)`.
4. Allocate buffers with `spasm_buffer_alloc` or `spasm_buffer_alloc_ex` (`SPASM_MEM_HOST_COHERENT`, `SPASM_MEM_VRAM_PUBLIC`, `SPASM_MEM_VRAM_LOCAL`).
5. Assemble source with `spasm_assemble` (or emit programmatically via `spasm_builder_*`), then load onto the device with `spasm_kernel_load`.
6. Dispatch kernels via `spasm_queue_dispatch`, `spasm_queue_dispatch_ex` (`SPASM_DISPATCH_NO_BARRIER`, `SPASM_DISPATCH_DEFER_DOORBELL`), or `spasm_queue_dispatch_sync`, and synchronize with `spasm_queue_flush` / `spasm_queue_sync`.

## License

Licensed under either of Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)) or MIT license ([LICENSE-MIT](LICENSE-MIT)) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
