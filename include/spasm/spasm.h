#ifndef SPASM_H
#define SPASM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef SPASM_BUILD_SHARED
#    define SPASM_API __declspec(dllexport)
#  else
#    define SPASM_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  define SPASM_API __attribute__((visibility("default")))
#else
#  define SPASM_API
#endif

/* =========================================================================
 * Opaque handles (zero exposed structs for strict forward ABI stability)
 * ========================================================================= */
typedef struct spasm_ctx      spasm_ctx;
typedef struct spasm_device   spasm_device;
typedef struct spasm_queue    spasm_queue;
typedef struct spasm_cmdbuf   spasm_cmdbuf;
typedef struct spasm_event    spasm_event;
typedef struct spasm_buffer   spasm_buffer;
typedef struct spasm_pack     spasm_pack;
typedef struct spasm_bytecode spasm_bytecode;
typedef struct spasm_kernel   spasm_kernel;
typedef struct spasm_text     spasm_text;

/* =========================================================================
 * Fixed-width enums
 * ========================================================================= */
typedef enum spasm_status {
    SPASM_OK                  =  0,
    SPASM_ERR_INVALID_ARG     = -1,
    SPASM_ERR_NO_DEVICE       = -2,
    SPASM_ERR_OS              = -3,
    SPASM_ERR_TIMEOUT         = -4,
    SPASM_ERR_OUT_OF_MEMORY   = -5,
    SPASM_ERR_UNSUPPORTED     = -6,
    SPASM_ERR_INTERNAL        = -7,
    SPASM_STATUS_FORCE_I32    = 0x7FFFFFFF
} spasm_status;

/* Semantic memory placement (portable across AMD, NVIDIA, Intel). */
typedef enum spasm_mem_kind {
    SPASM_MEM_DEVICE          = 0, /* Fast device-local VRAM (UMA -> GPU-cached unified RAM) */
    SPASM_MEM_DEVICE_VISIBLE  = 1, /* CPU-mappable VRAM (ReBAR) or GPU-cached unified RAM */
    SPASM_MEM_HOST_COHERENT   = 2, /* Pinned coherent/uncached system RAM (staging, sync) */
    SPASM_MEM_HOST_CACHED     = 3, /* CPU+GPU cached shared RAM (APU GTT-cached / USM shared) */
    SPASM_MEM_KIND_FORCE_U32  = 0x7FFFFFFF
} spasm_mem_kind;

/* Hardware queue class. */
typedef enum spasm_queue_kind {
    SPASM_QUEUE_COMPUTE        = 0, /* Compute queue (shader dispatches) */
    SPASM_QUEUE_COPY           = 1, /* Dedicated DMA/copy engine (SDMA / BCS / copy stream) */
    SPASM_QUEUE_KIND_FORCE_U32 = 0x7FFFFFFF
} spasm_queue_kind;

/* Flags bitmask for spasm_queue_dispatch(). */
typedef enum spasm_dispatch_flags {
    SPASM_DISPATCH_NONE            = 0,
    SPASM_DISPATCH_NO_BARRIER      = 1, /* Allow concurrent execution with prior dispatches */
    SPASM_DISPATCH_DEFER_DOORBELL  = 2, /* Defer submission until queue_flush / queue_sync */
    SPASM_DISPATCH_FLAGS_FORCE_U32 = 0x7FFFFFFF
} spasm_dispatch_flags;

/* Device property keys for spasm_ctx_device_get_str() / _get_u64(). */
typedef enum spasm_prop {
    /* String properties */
    SPASM_PROP_VENDOR             = 0x0001, /* e.g. "amd", "nvidia", "intel" */
    SPASM_PROP_FAMILY             = 0x0002, /* e.g. "rdna", "cdna", "hopper", "xe" */
    SPASM_PROP_UARCH              = 0x0003, /* e.g. "rdna35", "rdna4", "sm90a", "xe2_hpg" */
    SPASM_PROP_MODEL              = 0x0004, /* e.g. "gfx1150", "gfx1201", "gb202" */
    SPASM_PROP_NAME               = 0x0005, /* Human-readable GPU name */
    SPASM_PROP_PCI_BUS_ID         = 0x0006, /* Lowercase "domain:bus:dev.fn" */
    SPASM_PROP_TARGET_CHAIN       = 0x0007, /* ':'-separated overlay search chain */

    /* Unsigned 64-bit integer properties */
    SPASM_PROP_COMPUTE_UNITS      = 0x0101, /* AMD CU / NVIDIA SM / Intel Xe-core */
    SPASM_PROP_VRAM_BYTES         = 0x0102, /* Total device memory in bytes */
    SPASM_PROP_AVAIL_VRAM_BYTES   = 0x0103, /* Live available device memory in bytes */
    SPASM_PROP_SHARED_MEM_BYTES   = 0x0104, /* Max workgroup shared mem (LDS/SLM/SMEM) */
    SPASM_PROP_L2_BYTES           = 0x0105, /* L2/MALL cache size in bytes (0 if unknown) */
    SPASM_PROP_SUBGROUP_MIN       = 0x0106, /* Min wave/warp/SIMD width */
    SPASM_PROP_SUBGROUP_MAX       = 0x0107, /* Max wave/warp/SIMD width */
    SPASM_PROP_IS_UNIFIED_MEM     = 0x0108, /* 1 on APU/iGPU/UMA, 0 on discrete */
    SPASM_PROP_HAS_DISPLAY        = 0x0109, /* 1 if driving a connected display, 0 otherwise */
    SPASM_PROP_DRM_RENDER_MINOR   = 0x010A, /* Linux DRM renderD minor (ERR_UNSUPPORTED if N/A) */
    SPASM_PROP_FORCE_U32          = 0x7FFFFFFF
} spasm_prop;

/* =========================================================================
 * Diagnostics
 * ========================================================================= */
SPASM_API void        spasm_version(uint32_t *major, uint32_t *minor, uint32_t *patch);
SPASM_API const char *spasm_last_error(void);

/* =========================================================================
 * Context & Device Discovery
 * ========================================================================= */
typedef void *(*spasm_alloc_fn)(size_t size, size_t align, void *user_data);
typedef void *(*spasm_realloc_fn)(void *ptr, size_t old_size, size_t new_size,
                                  size_t align, void *user_data);
typedef void  (*spasm_free_fn)(void *ptr, size_t size, size_t align, void *user_data);

SPASM_API spasm_status spasm_ctx_create(spasm_ctx **out);
SPASM_API spasm_status spasm_ctx_create_with_allocator(spasm_alloc_fn alloc_fn,
                                                       spasm_realloc_fn realloc_fn,
                                                       spasm_free_fn free_fn,
                                                       void *user_data,
                                                       spasm_ctx **out);
SPASM_API void         spasm_ctx_destroy(spasm_ctx *ctx);
SPASM_API uint32_t     spasm_ctx_device_count(const spasm_ctx *ctx);
SPASM_API spasm_status spasm_ctx_device_get_u64(const spasm_ctx *ctx, uint32_t idx,
                                                spasm_prop prop, uint64_t *out);
SPASM_API spasm_status spasm_ctx_device_get_str(const spasm_ctx *ctx, uint32_t idx,
                                                spasm_prop prop, char *buf, size_t cap);
SPASM_API spasm_status spasm_device_open(spasm_ctx *ctx, uint32_t idx, spasm_device **out);
SPASM_API void         spasm_device_close(spasm_device *dev);

/* =========================================================================
 * Buffers
 * ========================================================================= */
SPASM_API spasm_status spasm_buffer_alloc(spasm_device *dev, size_t size,
                                          spasm_mem_kind kind, spasm_buffer **out);
SPASM_API void         spasm_buffer_free(spasm_buffer *buf);
SPASM_API void        *spasm_buffer_host_ptr(spasm_buffer *buf);
SPASM_API uint64_t     spasm_buffer_gpu_va(const spasm_buffer *buf);
SPASM_API size_t       spasm_buffer_size(const spasm_buffer *buf);
SPASM_API spasm_status spasm_buffer_upload(spasm_buffer *buf, size_t offset,
                                           const void *src, size_t size);
SPASM_API spasm_status spasm_buffer_download(spasm_buffer *buf, size_t offset,
                                             void *dst, size_t size);
SPASM_API spasm_status spasm_buffer_memset(spasm_buffer *buf, size_t offset,
                                           uint8_t value, size_t size);

/* =========================================================================
 * Events (GPU timeline synchronization)
 * ========================================================================= */
SPASM_API spasm_status spasm_event_create(spasm_device *dev, spasm_event **out);
SPASM_API void         spasm_event_destroy(spasm_event *event);
SPASM_API spasm_status spasm_event_sync(spasm_event *event, uint32_t timeout_ms);
SPASM_API spasm_status spasm_event_query(const spasm_event *event, uint32_t *out_complete);

/* =========================================================================
 * Queues, Dispatch, Copy & Command-Buffer Replay
 * ========================================================================= */
SPASM_API spasm_status spasm_queue_create(spasm_device *dev, spasm_queue_kind kind,
                                          spasm_queue **out);
SPASM_API void         spasm_queue_destroy(spasm_queue *q);

/* Enqueue a compute kernel dispatch.
 * `groups_x/y/z` are workgroup counts (NOT total threads).
 * `wg_x/y/z` are threads per workgroup.
 * `shared_mem_bytes` is dynamic workgroup shared memory added to the kernel's static LDS.
 * `flags` is a bitmask of `spasm_dispatch_flags`. */
SPASM_API spasm_status spasm_queue_dispatch(spasm_queue *q, spasm_kernel *kernel,
                                            uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                                            uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
                                            uint32_t shared_mem_bytes,
                                            const void *kernarg, size_t kernarg_size,
                                            uint32_t flags);

/* Enqueue an asynchronous linear copy on a copy queue (`SPASM_QUEUE_COPY`). */
SPASM_API spasm_status spasm_queue_copy(spasm_queue *q, uint64_t dst_va, uint64_t src_va,
                                        size_t size);

SPASM_API spasm_status spasm_queue_record_event(spasm_queue *q, spasm_event *event);
SPASM_API spasm_status spasm_queue_wait_event(spasm_queue *q, spasm_event *event);
SPASM_API spasm_status spasm_queue_flush(spasm_queue *q);
SPASM_API spasm_status spasm_queue_sync(spasm_queue *q, uint32_t timeout_ms);

SPASM_API spasm_status spasm_queue_capture_begin(spasm_queue *q);
SPASM_API spasm_status spasm_queue_capture_end(spasm_queue *q, spasm_cmdbuf **out);
SPASM_API spasm_status spasm_queue_replay(spasm_queue *q, const spasm_cmdbuf *cmdbuf);
SPASM_API uint32_t     spasm_cmdbuf_dispatch_count(const spasm_cmdbuf *cmdbuf);
SPASM_API void         spasm_cmdbuf_destroy(spasm_cmdbuf *cmdbuf);

/* =========================================================================
 * Kernel Packs & Dynamic Compilation
 * ========================================================================= */
SPASM_API spasm_status spasm_pack_open_mem(spasm_ctx *ctx, const uint8_t *data, size_t size,
                                           spasm_pack **out);
SPASM_API spasm_status spasm_pack_open_dir(spasm_ctx *ctx, const char *dir_path,
                                           spasm_pack **out);
SPASM_API spasm_status spasm_pack_read(spasm_ctx *ctx, const spasm_pack *pack,
                                       const char *target, const char *name,
                                       spasm_text **out);
SPASM_API void         spasm_pack_close(spasm_pack *pack);

/* Resolve `name` via `dev`'s target chain (vendor/family/uarch/model), unpack,
 * preprocess with optional `defines` (e.g. "QUANT=q4_k,GQA=8,HAS_BIAS=1"),
 * assemble for `dev`, and load onto `dev`. */
SPASM_API spasm_status spasm_kernel_load_pack(spasm_device *dev, const spasm_pack *pack,
                                              const char *name, const char *defines,
                                              spasm_kernel **out);

/* =========================================================================
 * Low-level Standalone Assembler / Preprocessor / Loader
 * ========================================================================= */
SPASM_API spasm_status   spasm_assemble(spasm_ctx *ctx, const char *target,
                                        const char *src, size_t len, const char *defines,
                                        const spasm_pack *include_pack,
                                        spasm_bytecode **out);
SPASM_API spasm_status   spasm_preprocess(spasm_ctx *ctx, const char *target,
                                          const char *src, size_t len, const char *defines,
                                          const spasm_pack *include_pack,
                                          spasm_text **out);
SPASM_API spasm_status   spasm_disassemble(spasm_ctx *ctx, const uint8_t *bc, size_t bc_len,
                                           spasm_text **out);
SPASM_API const uint8_t *spasm_bytecode_data(const spasm_bytecode *bc);
SPASM_API size_t         spasm_bytecode_size(const spasm_bytecode *bc);
SPASM_API void           spasm_bytecode_destroy(spasm_bytecode *bc);
SPASM_API const char    *spasm_text_cstr(const spasm_text *text);
SPASM_API void           spasm_text_destroy(spasm_text *text);
SPASM_API spasm_status   spasm_kernel_load(spasm_device *dev, const uint8_t *bc, size_t bc_len,
                                           spasm_kernel **out);
SPASM_API void           spasm_kernel_unload(spasm_kernel *kernel);

#ifdef __cplusplus
}
#endif

#endif /* SPASM_H */
