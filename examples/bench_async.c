#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <spasm/spasm.h>

#define CHECK(expr)                                                            \
    do {                                                                       \
        spasm_status _st = (expr);                                             \
        if (_st != SPASM_OK) {                                                 \
            fprintf(stderr, "FAIL %s -> %d (%s)\n", #expr, (int)_st,           \
                    spasm_last_error());                                       \
            return 1;                                                          \
        }                                                                      \
    } while (0)

struct vecadd_kernarg {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t n;
    uint32_t pad;
};

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* In-place accumulate: c[i] = c[i] + a[i] (reuses vector_add.spasm!) */
static const char *VECADD_SRC =
    ".arch gfx1201\n"
    "s_load_b128        s[4:7], s[0:1], 0x0 scope:SCOPE_SYS\n"
    "s_load_b128        s[8:11], s[0:1], 0x10 scope:SCOPE_SYS\n"
    "s_wait_kmcnt       0\n"
    "v_mad_u32_u24      v1, ttmp9, 64, v0\n"
    "v_mov_b32          v2, s10\n"
    "v_cmp_lt_u32       vcc_lo, v1, v2\n"
    "s_and_saveexec_b32 s3, vcc_lo\n"
    "s_cbranch_execz    done\n"
    "v_lshlrev_b32      v2, 2, v1\n"
    "global_load_b32    v3, v2, s[4:5] scope:SCOPE_DEV\n"
    "global_load_b32    v4, v2, s[6:7] scope:SCOPE_DEV\n"
    "s_wait_loadcnt     0\n"
    "v_add_f32          v5, v3, v4\n"
    "global_store_b32   v2, v5, s[8:9] scope:SCOPE_DEV\n"
    "s_wait_storecnt    0\n"
    "done:\n"
    "s_endpgm\n";

int main(void) {
    _Static_assert(sizeof(spasm_mem_kind) == 4, "spasm_mem_kind must be 32-bit");

    spasm_ctx *ctx = NULL;
    CHECK(spasm_ctx_create(&ctx));

    int32_t dev_idx = -1;
    for (uint32_t i = 0; i < spasm_ctx_device_count(ctx); i++) {
        uint64_t has_disp = 1;
        CHECK(spasm_ctx_device_get_u64(ctx, i, SPASM_PROP_HAS_DISPLAY, &has_disp));
        if (!has_disp) {
            dev_idx = (int32_t)i;
            break;
        }
    }
    if (dev_idx < 0) {
        fprintf(stderr, "No headless secondary GPU found!\n");
        spasm_ctx_destroy(ctx);
        return 1;
    }

    char pci_id[32] = {0};
    uint64_t total_vram = 0, avail_vram = 0;
    CHECK(spasm_ctx_device_get_str(ctx, (uint32_t)dev_idx, SPASM_PROP_PCI_BUS_ID,
                                   pci_id, sizeof(pci_id)));
    CHECK(spasm_ctx_device_get_u64(ctx, (uint32_t)dev_idx, SPASM_PROP_VRAM_BYTES,
                                   &total_vram));
    CHECK(spasm_ctx_device_get_u64(ctx, (uint32_t)dev_idx, SPASM_PROP_AVAIL_VRAM_BYTES,
                                   &avail_vram));
    printf("Secondary GPU [%d] PCI=%s VRAM=%.2f/%.2f GiB available\n", dev_idx,
           pci_id, (double)avail_vram / (1024.0 * 1024.0 * 1024.0),
           (double)total_vram / (1024.0 * 1024.0 * 1024.0));

    spasm_device *dev = NULL;
    CHECK(spasm_device_open(ctx, (uint32_t)dev_idx, &dev));
    spasm_queue *queue = NULL;
    CHECK(spasm_queue_create(dev, SPASM_QUEUE_COMPUTE, &queue));

    spasm_bytecode *bc = NULL;
    CHECK(spasm_assemble(ctx, NULL, VECADD_SRC, 0, NULL, NULL, &bc));
    spasm_kernel *kernel = NULL;
    CHECK(spasm_kernel_load(dev, spasm_bytecode_data(bc),
                            spasm_bytecode_size(bc), &kernel));

    /* Allocate in device-visible VRAM (Resizable BAR)! */
    const uint32_t N = 4096;
    const size_t BYTES = N * sizeof(float);
    spasm_buffer *buf_a = NULL, *buf_acc = NULL;
    CHECK(spasm_buffer_alloc(dev, BYTES, SPASM_MEM_DEVICE_VISIBLE, &buf_a));
    CHECK(spasm_buffer_alloc(dev, BYTES, SPASM_MEM_DEVICE_VISIBLE, &buf_acc));

    float host_a[4096];
    float host_out[4096];
    for (uint32_t i = 0; i < N; i++) {
        host_a[i] = 1.0f + (float)(i & 15) * 0.25f;
    }
    CHECK(spasm_buffer_upload(buf_a, 0, host_a, BYTES));
    CHECK(spasm_buffer_memset(buf_acc, 0, 0, BYTES));

    struct vecadd_kernarg args = {
        .ptr_a = spasm_buffer_gpu_va(buf_acc),
        .ptr_b = spasm_buffer_gpu_va(buf_a),
        .ptr_c = spasm_buffer_gpu_va(buf_acc),
        .n = N,
        .pad = 0,
    };

    /* Warmup 1 dispatch */
    CHECK(spasm_queue_dispatch(queue, kernel, N / 64, 1, 1, 64, 1, 1, 0, &args,
                               sizeof(args), SPASM_DISPATCH_NONE));
    CHECK(spasm_queue_sync(queue, 2000));
    CHECK(spasm_buffer_memset(buf_acc, 0, 0, BYTES));

    /* Dispatch 500 back-to-back async kernels (simulating 1 LLM token pass)! */
    const uint32_t ITERS = 500;
    double t0 = now_us();
    for (uint32_t it = 0; it < ITERS; it++) {
        CHECK(spasm_queue_dispatch(queue, kernel, N / 64, 1, 1, 64, 1, 1, 0, &args,
                                   sizeof(args), SPASM_DISPATCH_NONE));
    }
    double t_submit = now_us();
    CHECK(spasm_queue_sync(queue, 5000));
    double t_done = now_us();

    CHECK(spasm_buffer_download(buf_acc, 0, host_out, BYTES));
    uint32_t errors = 0;
    for (uint32_t i = 0; i < N; i++) {
        float expected = host_a[i] * (float)ITERS;
        if (fabsf(host_out[i] - expected) > 1e-2f) {
            if (errors < 4) {
                fprintf(stderr, "Mismatch at [%u]: got %f expected %f\n", i,
                        host_out[i], expected);
            }
            errors++;
        }
    }

    spasm_buffer_free(buf_acc);
    spasm_buffer_free(buf_a);
    spasm_kernel_unload(kernel);
    spasm_bytecode_destroy(bc);
    spasm_queue_destroy(queue);
    spasm_device_close(dev);
    spasm_ctx_destroy(ctx);

    if (errors != 0) {
        fprintf(stderr, "FAIL: %u mismatches!\n", errors);
        return 1;
    }

    printf("PASS: %u async VRAM dispatches verified!\n", ITERS);
    printf("  CPU submit time : %.1f us (%.2f us/dispatch)\n", t_submit - t0,
           (t_submit - t0) / ITERS);
    printf("  End-to-end time : %.1f us (%.2f us/dispatch)\n", t_done - t0,
           (t_done - t0) / ITERS);
    return 0;
}
