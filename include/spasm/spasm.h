#ifndef SPASM_SPASM_H
#define SPASM_SPASM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SemVer version macros (ABI compatibility follows major version). */
#define SPASM_VERSION_MAJOR 0
#define SPASM_VERSION_MINOR 1
#define SPASM_VERSION_PATCH 0

/* 100% opaque handles — POSIX-clean naming (no *_t suffix). */
typedef struct spasm_ctx spasm_ctx;
typedef struct spasm_device spasm_device;
typedef struct spasm_queue spasm_queue;
typedef struct spasm_cmdbuf spasm_cmdbuf;
typedef struct spasm_event spasm_event;
typedef struct spasm_buffer spasm_buffer;
typedef struct spasm_builder spasm_builder;
typedef struct spasm_bytecode spasm_bytecode;
typedef struct spasm_kernel spasm_kernel;
typedef struct spasm_text spasm_text;

/* Named 32-bit enums (sentinel locks width to 32-bit across compilers/flags). */
typedef enum spasm_status {
    SPASM_OK = 0,
    SPASM_ERR_INVALID_ARG = -1,
    SPASM_ERR_NO_DEVICE = -2,
    SPASM_ERR_OS = -3,
    SPASM_ERR_TIMEOUT = -4,
    SPASM_ERR_OUT_OF_MEMORY = -5,
    SPASM_ERR_UNSUPPORTED = -6,
    SPASM_ERR_INTERNAL = -7,
    SPASM_STATUS_FORCE_I32 = 0x7FFFFFFF
} spasm_status;

/* Target GPU architectures. */
typedef enum spasm_arch {
    SPASM_ARCH_UNKNOWN = 0,
    SPASM_ARCH_RDNA35_GFX1150 = 110500,
    SPASM_ARCH_RDNA35_GFX1151 = 110501,
    SPASM_ARCH_RDNA35_GFX1152 = 110502,
    SPASM_ARCH_RDNA35_GFX1153 = 110503,
    SPASM_ARCH_RDNA4_GFX1200 = 120000,
    SPASM_ARCH_RDNA4_GFX1201 = 120001,
    SPASM_ARCH_FORCE_U32 = 0x7FFFFFFF
} spasm_arch;

/* GPU buffer memory placement. */
typedef enum spasm_mem_kind {
    SPASM_MEM_HOST_COHERENT = 0, /* CPU-mapped coherent uncached GTT (system RAM) */
    SPASM_MEM_VRAM_PUBLIC = 1,   /* CPU-mapped public VRAM (APUs spill to GPU-cached GTT) */
    SPASM_MEM_VRAM_LOCAL = 2,    /* Device-local VRAM (APUs spill to GPU-cached GTT) */
    SPASM_MEM_GTT_CACHED = 3,    /* CPU-mapped GPU L2-cached GTT (shared APU RAM) */
    SPASM_MEM_KIND_FORCE_U32 = 0x7FFFFFFF
} spasm_mem_kind;

/* Optional custom host allocator callbacks (all 3 may be NULL for default). */
typedef void *(*spasm_alloc_fn)(size_t size, size_t align, void *user_data);
typedef void *(*spasm_realloc_fn)(void *ptr, size_t old_size, size_t new_size,
                                  size_t align, void *user_data);
typedef void (*spasm_free_fn)(void *ptr, size_t size, size_t align,
                              void *user_data);

/* Library version & error diagnostics. */
void spasm_version(uint32_t *major, uint32_t *minor, uint32_t *patch);
const char *spasm_last_error(void);

/* Context lifecycle (discovers KFD topology, opens /dev/kfd). */
spasm_status spasm_ctx_create(spasm_ctx **out);
spasm_status spasm_ctx_create_with_allocator(spasm_alloc_fn alloc_fn,
                                             spasm_realloc_fn realloc_fn,
                                             spasm_free_fn free_fn,
                                             void *user_data,
                                             spasm_ctx **out);
void spasm_ctx_destroy(spasm_ctx *ctx);

/* Device enumeration & properties (opaque queries, zero exposed structs). */
uint32_t spasm_ctx_device_count(const spasm_ctx *ctx);
spasm_status spasm_ctx_device_arch(const spasm_ctx *ctx, uint32_t index,
                                   spasm_arch *out);
spasm_status spasm_ctx_device_render_minor(const spasm_ctx *ctx, uint32_t index,
                                           uint32_t *out);
spasm_status spasm_ctx_device_has_display(const spasm_ctx *ctx, uint32_t index,
                                          uint32_t *out);
spasm_status spasm_ctx_device_vram_bytes(const spasm_ctx *ctx, uint32_t index,
                                         uint64_t *out);
spasm_status spasm_ctx_device_available_vram_bytes(const spasm_ctx *ctx,
                                                   uint32_t index,
                                                   uint64_t *out);
spasm_status spasm_ctx_device_pci_bus_id(const spasm_ctx *ctx, uint32_t index,
                                         char *buf, size_t buf_size);
spasm_status spasm_ctx_device_cu_count(const spasm_ctx *ctx, uint32_t index,
                                       uint32_t *out);

spasm_status spasm_device_open(spasm_ctx *ctx, uint32_t index,
                               spasm_device **out);
void spasm_device_close(spasm_device *dev);
/* Synchronous linear DMA copy between GPU-accessible VAs using hardware SDMA engine. */
spasm_status spasm_device_dma_copy(spasm_device *dev, uint64_t dst_va,
                                   uint64_t src_va, size_t size,
                                   uint32_t timeout_ms);
/* Async linear DMA copy on hardware SDMA engine with optional GPU-side wait/signal events. */
spasm_status spasm_device_dma_copy_async(spasm_device *dev, uint64_t dst_va,
                                         uint64_t src_va, size_t size,
                                         spasm_event *wait_event,
                                         spasm_event *signal_event);
/* Wait for all previously submitted async SDMA copies on `dev` to finish. */
spasm_status spasm_device_dma_sync(spasm_device *dev, uint32_t timeout_ms);

/* Device-backed GPU timeline events (zero-CPU-stall PM4 / SDMA synchronization). */
spasm_status spasm_event_create(spasm_device *dev, spasm_event **out);
void spasm_event_destroy(spasm_event *event);
spasm_status spasm_event_sync(spasm_event *event, uint32_t timeout_ms);
spasm_status spasm_event_query(const spasm_event *event, uint32_t *out_complete);

/* Device queues (native GFX11.5/GFX12 PM4 or HSA AQL compute queue). */
spasm_status spasm_queue_create(spasm_device *dev, spasm_queue **out);
void spasm_queue_destroy(spasm_queue *queue);

/* Submit an empty barrier packet and wait for GPU completion. */
spasm_status spasm_queue_barrier_sync(spasm_queue *queue, uint32_t timeout_ms,
                                      uint64_t *out_rptr);
/* Wait for all previously enqueued async dispatches on `queue` to finish. */
spasm_status spasm_queue_sync(spasm_queue *queue, uint32_t timeout_ms);
/* Ring the hardware doorbell for any deferred batched packets on `queue`. */
spasm_status spasm_queue_flush(spasm_queue *queue);
/* Record / wait on a GPU timeline event on `queue` (GPU-side on PM4, no host stall). */
spasm_status spasm_queue_record_event(spasm_queue *queue, spasm_event *event);
spasm_status spasm_queue_wait_event(spasm_queue *queue, spasm_event *event);

/* PM4 command-buffer tee-capture & single-doorbell replay (no-op/unsupported on AQL). */
spasm_status spasm_queue_capture_begin(spasm_queue *queue);
spasm_status spasm_queue_capture_end(spasm_queue *queue, spasm_cmdbuf **out);
spasm_status spasm_queue_replay(spasm_queue *queue, const spasm_cmdbuf *cmdbuf);
uint32_t spasm_cmdbuf_dispatch_count(const spasm_cmdbuf *cmdbuf);
void spasm_cmdbuf_destroy(spasm_cmdbuf *cmdbuf);

/* GPU memory buffer (host-coherent GTT, public VRAM, or device-local VRAM). */
spasm_status spasm_buffer_alloc(spasm_device *dev, size_t size,
                                spasm_buffer **out);
spasm_status spasm_buffer_alloc_ex(spasm_device *dev, size_t size,
                                   spasm_mem_kind mem_kind, spasm_buffer **out);
void spasm_buffer_free(spasm_buffer *buf);
void *spasm_buffer_host_ptr(spasm_buffer *buf);
uint64_t spasm_buffer_gpu_va(const spasm_buffer *buf);
size_t spasm_buffer_size(const spasm_buffer *buf);
spasm_status spasm_buffer_upload(spasm_buffer *buf, size_t offset,
                                 const void *src, size_t size);
spasm_status spasm_buffer_download(const spasm_buffer *buf, size_t offset,
                                   void *dst, size_t size);
spasm_status spasm_buffer_memset(spasm_buffer *buf, size_t offset,
                                 uint8_t value, size_t size);

/* Programmatic kernel builder -> flat bytecode -> device kernel.
 * Architecture-specific emitters live in <spasm/<arch>.h> (e.g. <spasm/rdna4.h>).
 */
spasm_status spasm_builder_create(spasm_ctx *ctx, spasm_arch arch,
                                  spasm_builder **out);
void spasm_builder_destroy(spasm_builder *builder);
spasm_status spasm_builder_set_lds_bytes(spasm_builder *builder,
                                         uint32_t lds_bytes);
spasm_status spasm_builder_create_label(spasm_builder *builder,
                                        uint32_t *out_label);
spasm_status spasm_builder_bind_label(spasm_builder *builder, uint32_t label);
spasm_status spasm_builder_finalize(spasm_builder *builder,
                                    spasm_bytecode **out);

void spasm_bytecode_destroy(spasm_bytecode *bc);
const uint8_t *spasm_bytecode_data(const spasm_bytecode *bc);
size_t spasm_bytecode_size(const spasm_bytecode *bc);

/* Optional callback for resolving `.include "path"` directives from memory or disk.
 * Return 0 on success and set `*out_src` and `*out_len` (0 means NUL-terminated).
 * Return non-zero if the requested path cannot be found.
 */
typedef int (*spasm_include_fn)(const char *path, const char **out_src,
                                size_t *out_len, void *user_data);

/* Preprocess macro-assembler directives (`.include`, `.macro`, `.for`, `.rept`,
 * `.irp`, `.equ`/`.set`, `.if`, `$(expr)`) into expanded assembly text.
 * `include_fn` may be NULL if no `.include` directives are used.
 */
spasm_status spasm_preprocess(spasm_ctx *ctx, const char *source,
                              size_t source_len, spasm_include_fn include_fn,
                              void *user_data, spasm_text **out);

/* Assemble text source into flat bytecode.
 * `default_arch` may be SPASM_ARCH_UNKNOWN if `.arch` is specified in source.
 * `source_len` may be 0 to treat `source` as a NUL-terminated C string.
 */
spasm_status spasm_assemble(spasm_ctx *ctx, spasm_arch default_arch,
                            const char *source, size_t source_len,
                            spasm_bytecode **out);

/* Assemble text source with an optional `.include` resolver callback. */
spasm_status spasm_assemble_with_includes(spasm_ctx *ctx,
                                          spasm_arch default_arch,
                                          const char *source, size_t source_len,
                                          spasm_include_fn include_fn,
                                          void *user_data,
                                          spasm_bytecode **out);

/* Disassemble bytecode into native architecture assembly text. */
spasm_status spasm_bytecode_disassemble(spasm_ctx *ctx, const uint8_t *bytecode,
                                        size_t bytecode_size, spasm_text **out);
const char *spasm_text_cstr(const spasm_text *text);
void spasm_text_destroy(spasm_text *text);

/* Load bytecode onto device (lowers to native machine code + kernel descriptor). */
spasm_status spasm_kernel_load(spasm_device *dev, const uint8_t *bytecode,
                               size_t bytecode_size, spasm_kernel **out);
void spasm_kernel_unload(spasm_kernel *kernel);

/* Dispatch behavior flags for `spasm_queue_dispatch_ex`. */
typedef enum spasm_dispatch_flags {
    SPASM_DISPATCH_NONE = 0,
    /* Allow concurrent execution with prior in-flight dispatches (omits AQL barrier & fences). */
    SPASM_DISPATCH_NO_BARRIER = 1,
    /* Defer MMIO doorbell ring until `spasm_queue_flush`, `spasm_queue_sync`, or batch limit. */
    SPASM_DISPATCH_DEFER_DOORBELL = 2,
    SPASM_DISPATCH_FLAGS_FORCE_U32 = 0x7FFFFFFF
} spasm_dispatch_flags;

/* Enqueue a kernel dispatch asynchronously on an AQL queue (zero syscalls).
 * Call `spasm_queue_sync` when host visibility is required.
 */
spasm_status spasm_queue_dispatch(spasm_queue *queue, spasm_kernel *kernel,
                                  uint32_t grid_x, uint32_t grid_y,
                                  uint32_t grid_z, uint16_t workgroup_x,
                                  uint16_t workgroup_y, uint16_t workgroup_z,
                                  uint32_t dynamic_lds_bytes,
                                  const void *kernarg, size_t kernarg_size);

/* Extended async dispatch accepting `spasm_dispatch_flags` bitmask. */
spasm_status spasm_queue_dispatch_ex(spasm_queue *queue, spasm_kernel *kernel,
                                     uint32_t grid_x, uint32_t grid_y,
                                     uint32_t grid_z, uint16_t workgroup_x,
                                     uint16_t workgroup_y,
                                     uint16_t workgroup_z,
                                     uint32_t dynamic_lds_bytes,
                                     const void *kernarg, size_t kernarg_size,
                                     uint32_t flags);

/* Dispatch kernel synchronously on an AQL queue. */
spasm_status spasm_queue_dispatch_sync(spasm_queue *queue,
                                       spasm_kernel *kernel,
                                       uint32_t grid_x, uint32_t grid_y,
                                       uint32_t grid_z,
                                       uint16_t workgroup_x,
                                       uint16_t workgroup_y,
                                       uint16_t workgroup_z,
                                       const void *kernarg,
                                       size_t kernarg_size,
                                       uint32_t timeout_ms);

#ifdef __cplusplus
}
#endif

#endif /* SPASM_SPASM_H */
