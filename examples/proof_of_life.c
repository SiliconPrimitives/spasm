#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <spasm/spasm.h>

struct alloc_stats {
    uint64_t allocs;
    uint64_t frees;
    uint64_t bytes_live;
};

static void *test_alloc(size_t size, size_t align, void *user_data) {
    struct alloc_stats *st = (struct alloc_stats *)user_data;
    size_t a = align < sizeof(void *) ? sizeof(void *) : align;
    size_t padded = (size + a - 1) & ~(a - 1);
    void *p = aligned_alloc(a, padded ? padded : a);
    if (p) {
        st->allocs++;
        st->bytes_live += size;
    }
    return p;
}

static void test_free(void *ptr, size_t size, size_t align, void *user_data) {
    (void)align;
    struct alloc_stats *st = (struct alloc_stats *)user_data;
    if (ptr) {
        st->frees++;
        st->bytes_live -= size;
        free(ptr);
    }
}

#define CHECK(expr)                                                            \
    do {                                                                       \
        spasm_status _st = (expr);                                             \
        if (_st != SPASM_OK) {                                                 \
            fprintf(stderr, "FAIL %s -> %d (%s)\n", #expr, (int)_st,           \
                    spasm_last_error());                                       \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static const char *MAGIC_WRITE_RDNA4 =
    ".arch gfx1201\n"
    "s_load_b64       s[2:3], s[0:1], 0x0 scope:SCOPE_SYS\n"
    "s_wait_kmcnt     0\n"
    "v_mov_b32        v2, 0\n"
    "v_mov_b32        v1, 0xCAFEBABE\n"
    "global_store_b32 v2, v1, s[2:3] offset:0 scope:SCOPE_SYS\n"
    "v_mov_b32        v1, 0x1337C0DE\n"
    "global_store_b32 v2, v1, s[2:3] offset:4 scope:SCOPE_SYS\n"
    "s_wait_storecnt  0\n"
    "s_endpgm\n";

static const char *MAGIC_WRITE_RDNA35 =
    ".arch gfx1150\n"
    "s_load_b64       s[2:3], s[0:1], 0x0 glc\n"
    "s_waitcnt        lgkmcnt(0)\n"
    "v_mov_b32        v2, 0\n"
    "v_mov_b32        v1, 0xCAFEBABE\n"
    "global_store_b32 v2, v1, s[2:3] offset:0 glc\n"
    "v_mov_b32        v1, 0x1337C0DE\n"
    "global_store_b32 v2, v1, s[2:3] offset:4 glc\n"
    "s_waitcnt_vscnt  null, 0\n"
    "s_endpgm\n";

int main(void) {
    uint32_t maj = 0, min = 0, pat = 0;
    spasm_version(&maj, &min, &pat);
    printf("spasm C ABI proof-of-life (v%u.%u.%u)\n", maj, min, pat);

    /* Verify named C enums are locked to 32-bit width. */
    _Static_assert(sizeof(spasm_status) == 4, "spasm_status must be 32-bit");
    _Static_assert(sizeof(spasm_mem_kind) == 4, "spasm_mem_kind must be 32-bit");
    _Static_assert(sizeof(spasm_queue_kind) == 4, "spasm_queue_kind must be 32-bit");
    _Static_assert(sizeof(spasm_prop) == 4, "spasm_prop must be 32-bit");

    struct alloc_stats stats = {0, 0, 0};
    spasm_ctx *ctx = NULL;
    CHECK(spasm_ctx_create_with_allocator(test_alloc, NULL, test_free, &stats,
                                          &ctx));

    uint32_t count = spasm_ctx_device_count(ctx);
    printf("Discovered %u KFD GPU(s):\n", count);

    int32_t target_idx = -1;
    char target_uarch[32] = {0};
    for (uint32_t i = 0; i < count; i++) {
        char model[32] = {0}, uarch[32] = {0}, chain[128] = {0};
        uint64_t minor = 0, has_disp = 0, cus = 0, vram = 0;
        CHECK(spasm_ctx_device_get_str(ctx, i, SPASM_PROP_MODEL, model, sizeof(model)));
        CHECK(spasm_ctx_device_get_str(ctx, i, SPASM_PROP_UARCH, uarch, sizeof(uarch)));
        CHECK(spasm_ctx_device_get_str(ctx, i, SPASM_PROP_TARGET_CHAIN, chain, sizeof(chain)));
        CHECK(spasm_ctx_device_get_u64(ctx, i, SPASM_PROP_DRM_RENDER_MINOR, &minor));
        CHECK(spasm_ctx_device_get_u64(ctx, i, SPASM_PROP_HAS_DISPLAY, &has_disp));
        CHECK(spasm_ctx_device_get_u64(ctx, i, SPASM_PROP_VRAM_BYTES, &vram));
        CHECK(spasm_ctx_device_get_u64(ctx, i, SPASM_PROP_COMPUTE_UNITS, &cus));
        printf("  [%u] model=%s uarch=%s renderD%lu cus=%lu vram=%.2f GiB display=%s\n",
               i, model, uarch, (unsigned long)minor, (unsigned long)cus,
               (double)vram / (1024.0 * 1024.0 * 1024.0),
               has_disp ? "YES" : "NO (headless)");
        printf("       chain=%s\n", chain);
        if (!has_disp && target_idx < 0) {
            target_idx = (int32_t)i;
            snprintf(target_uarch, sizeof(target_uarch), "%s", uarch);
        }
    }
    if (target_idx < 0 && count > 0) {
        target_idx = 0;
        CHECK(spasm_ctx_device_get_str(ctx, 0, SPASM_PROP_UARCH, target_uarch, sizeof(target_uarch)));
    }
    if (target_idx < 0) {
        fprintf(stderr, "No GPU found!\n");
        spasm_ctx_destroy(ctx);
        return 1;
    }

    spasm_device *dev = NULL;
    CHECK(spasm_device_open(ctx, (uint32_t)target_idx, &dev));
    spasm_queue *queue = NULL;
    CHECK(spasm_queue_create(dev, SPASM_QUEUE_COMPUTE, &queue));

    spasm_buffer *out_buf = NULL;
    CHECK(spasm_buffer_alloc(dev, 4096, SPASM_MEM_HOST_COHERENT, &out_buf));
    uint32_t *host_out = (uint32_t *)spasm_buffer_host_ptr(out_buf);
    memset(host_out, 0, 64);
    uint64_t out_va = spasm_buffer_gpu_va(out_buf);

    const char *src = (strcmp(target_uarch, "rdna35") == 0) ? MAGIC_WRITE_RDNA35 : MAGIC_WRITE_RDNA4;
    spasm_bytecode *bc = NULL;
    CHECK(spasm_assemble(ctx, NULL, src, 0, NULL, NULL, &bc));
    printf("Assembled %s memory-write bytecode (%zu bytes).\n",
           target_uarch, spasm_bytecode_size(bc));

    spasm_kernel *kernel = NULL;
    CHECK(spasm_kernel_load(dev, spasm_bytecode_data(bc),
                            spasm_bytecode_size(bc), &kernel));

    CHECK(spasm_queue_dispatch(queue, kernel, 1, 1, 1, 32, 1, 1, 0,
                               &out_va, sizeof(out_va), SPASM_DISPATCH_NONE));
    CHECK(spasm_queue_sync(queue, 2000));

    printf("GPU wrote: out[0]=0x%08X out[1]=0x%08X out[2]=0x%08X\n",
           host_out[0], host_out[1], host_out[2]);
    if (host_out[0] != 0xCAFEBABEu || host_out[1] != 0x1337C0DEu ||
        host_out[2] != 0u) {
        fprintf(stderr, "FAIL: unexpected GPU memory output!\n");
        return 1;
    }

    spasm_kernel_unload(kernel);
    spasm_bytecode_destroy(bc);
    spasm_buffer_free(out_buf);
    spasm_queue_destroy(queue);
    spasm_device_close(dev);
    spasm_ctx_destroy(ctx);

    printf("Custom allocator stats: allocs=%lu frees=%lu bytes_live=%lu\n",
           (unsigned long)stats.allocs, (unsigned long)stats.frees,
           (unsigned long)stats.bytes_live);
    if (stats.allocs == 0 || stats.allocs != stats.frees ||
        stats.bytes_live != 0) {
        fprintf(stderr, "FAIL: allocator mismatch!\n");
        return 1;
    }

    printf("ALL CHECKS PASSED.\n");
    return 0;
}
