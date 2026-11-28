#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <spasm/spasm.h>
#include <spasm/rdna4.h>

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

int main(void) {
    uint32_t maj = 0, min = 0, pat = 0;
    spasm_version(&maj, &min, &pat);
    printf("spasm C ABI proof-of-life (v%u.%u.%u)\n", maj, min, pat);

    /* Verify named C enums are locked to 32-bit width. */
    _Static_assert(sizeof(spasm_status) == 4, "spasm_status must be 32-bit");
    _Static_assert(sizeof(spasm_arch) == 4, "spasm_arch must be 32-bit");
    _Static_assert(sizeof(spasm_rdna4_scope) == 4,
                   "spasm_rdna4_scope must be 32-bit");

    struct alloc_stats stats = {0, 0, 0};
    spasm_ctx *ctx = NULL;
    CHECK(spasm_ctx_create_with_allocator(test_alloc, NULL, test_free, &stats,
                                          &ctx));

    uint32_t count = spasm_ctx_device_count(ctx);
    printf("Discovered %u KFD GPU(s):\n", count);

    int32_t secondary_idx = -1;
    for (uint32_t i = 0; i < count; i++) {
        spasm_arch arch = SPASM_ARCH_UNKNOWN;
        uint32_t minor = 0, has_disp = 0, cus = 0;
        uint64_t vram = 0;
        CHECK(spasm_ctx_device_arch(ctx, i, &arch));
        CHECK(spasm_ctx_device_render_minor(ctx, i, &minor));
        CHECK(spasm_ctx_device_has_display(ctx, i, &has_disp));
        CHECK(spasm_ctx_device_vram_bytes(ctx, i, &vram));
        CHECK(spasm_ctx_device_cu_count(ctx, i, &cus));
        printf("  [%u] arch=gfx%u renderD%u cus=%u vram=%.2f GiB display=%s\n",
               i, (unsigned)arch, minor, cus,
               (double)vram / (1024.0 * 1024.0 * 1024.0),
               has_disp ? "YES (skipping)" : "NO (headless)");
        if (!has_disp && secondary_idx < 0) {
            secondary_idx = (int32_t)i;
        }
    }

    if (secondary_idx < 0) {
        fprintf(stderr, "Refusing to run: no headless secondary GPU found!\n");
        spasm_ctx_destroy(ctx);
        return 1;
    }

    printf("Selecting headless secondary GPU index %d\n", secondary_idx);

    spasm_device *dev = NULL;
    CHECK(spasm_device_open(ctx, (uint32_t)secondary_idx, &dev));

    spasm_queue *queue = NULL;
    CHECK(spasm_queue_create(dev, &queue));

    uint64_t rptr = 0;
    CHECK(spasm_queue_barrier_sync(queue, 2000, &rptr));
    printf("Step 1 PASS: AQL barrier packet completed by GPU.\n");

    /* Allocate zeroed GPU buffer and pass its GPU VA via kernarg. */
    spasm_buffer *out_buf = NULL;
    CHECK(spasm_buffer_alloc(dev, 4096, &out_buf));
    uint32_t *host_out = (uint32_t *)spasm_buffer_host_ptr(out_buf);
    memset(host_out, 0, 64);
    uint64_t out_va = spasm_buffer_gpu_va(out_buf);

    /*
     * Build RDNA4 (gfx1201) kernel:
     *   s_load_b64       s[2:3], s[0:1], 0x0       ; s[2:3] = kernarg[0] (out_va)
     *   s_wait_kmcnt     0
     *   v_mov_b32_e32    v2, 0                     ; byte offset 0
     *   v_mov_b32_e32    v1, 0xCAFEBABE
     *   global_store_b32 v2, v1, s[2:3] offset:0 scope:SCOPE_SYS
     *   v_mov_b32_e32    v1, 0x1337C0DE
     *   global_store_b32 v2, v1, s[2:3] offset:4 scope:SCOPE_SYS
     *   s_wait_storecnt  0
     *   s_endpgm
     */
    spasm_builder *builder = NULL;
    CHECK(spasm_builder_create(ctx, SPASM_ARCH_RDNA4_GFX1201, &builder));
    CHECK(spasm_rdna4_s_load_b64(builder, 2, 0, 0, SPASM_RDNA4_SCOPE_SYS));
    CHECK(spasm_rdna4_s_wait_kmcnt(builder, 0));
    CHECK(spasm_rdna4_v_mov_b32_imm(builder, 2, 0));
    CHECK(spasm_rdna4_v_mov_b32_imm(builder, 1, 0xCAFEBABEu));
    CHECK(spasm_rdna4_global_store_b32(builder, 2, 1, 2, 0,
                                       SPASM_RDNA4_SCOPE_SYS));
    CHECK(spasm_rdna4_v_mov_b32_imm(builder, 1, 0x1337C0DEu));
    CHECK(spasm_rdna4_global_store_b32(builder, 2, 1, 2, 4,
                                       SPASM_RDNA4_SCOPE_SYS));
    CHECK(spasm_rdna4_s_wait_storecnt(builder, 0));
    CHECK(spasm_rdna4_s_endpgm(builder));

    spasm_bytecode *bc = NULL;
    CHECK(spasm_builder_finalize(builder, &bc));
    printf("Built RDNA4 memory-write bytecode (%zu bytes).\n",
           spasm_bytecode_size(bc));

    spasm_kernel *kernel = NULL;
    CHECK(spasm_kernel_load(dev, spasm_bytecode_data(bc),
                            spasm_bytecode_size(bc), &kernel));

    CHECK(spasm_queue_dispatch_sync(queue, kernel, 32, 1, 1, 32, 1, 1, &out_va,
                                    sizeof(out_va), 2000));

    printf("GPU wrote: out[0]=0x%08X out[1]=0x%08X out[2]=0x%08X\n",
           host_out[0], host_out[1], host_out[2]);
    if (host_out[0] != 0xCAFEBABEu || host_out[1] != 0x1337C0DEu ||
        host_out[2] != 0u) {
        fprintf(stderr, "FAIL: unexpected GPU memory output!\n");
        return 1;
    }
    printf("Step 2 PASS: RDNA4 kernel read kernarg and wrote verified magic "
           "values to GPU memory!\n");

    spasm_kernel_unload(kernel);
    spasm_bytecode_destroy(bc);
    spasm_builder_destroy(builder);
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
