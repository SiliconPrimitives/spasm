#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
    "global_load_b32    v3, v2, s[4:5] scope:SCOPE_SYS\n"
    "global_load_b32    v4, v2, s[6:7] scope:SCOPE_SYS\n"
    "s_wait_loadcnt     0\n"
    "v_add_f32          v5, v3, v4\n"
    "global_store_b32   v2, v5, s[8:9] scope:SCOPE_SYS\n"
    "s_wait_storecnt    0\n"
    "done:\n"
    "s_endpgm\n";

int main(void) {
    spasm_ctx *ctx = NULL;
    CHECK(spasm_ctx_create(&ctx));

    /* Explicitly pick the headless secondary GPU (skip display GPU). */
    uint32_t count = spasm_ctx_device_count(ctx);
    int32_t dev_idx = -1;
    for (uint32_t i = 0; i < count; i++) {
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

    uint64_t minor = 0;
    CHECK(spasm_ctx_device_get_u64(ctx, (uint32_t)dev_idx, SPASM_PROP_DRM_RENDER_MINOR, &minor));
    printf("Running FP32 vector_add on headless secondary GPU (renderD%lu)\n",
           (unsigned long)minor);

    spasm_device *dev = NULL;
    CHECK(spasm_device_open(ctx, (uint32_t)dev_idx, &dev));
    spasm_queue *queue = NULL;
    CHECK(spasm_queue_create(dev, SPASM_QUEUE_COMPUTE, &queue));

    /* Non-multiple of workgroup size (64) to exercise bounds-check branch + EXEC masking. */
    const uint32_t N = 1000;
    const uint32_t ALLOC_ELEMS = 1024;
    const size_t BYTES = ALLOC_ELEMS * sizeof(float);

    spasm_buffer *buf_a = NULL, *buf_b = NULL, *buf_c = NULL;
    CHECK(spasm_buffer_alloc(dev, BYTES, SPASM_MEM_HOST_COHERENT, &buf_a));
    CHECK(spasm_buffer_alloc(dev, BYTES, SPASM_MEM_HOST_COHERENT, &buf_b));
    CHECK(spasm_buffer_alloc(dev, BYTES, SPASM_MEM_HOST_COHERENT, &buf_c));

    float *a = (float *)spasm_buffer_host_ptr(buf_a);
    float *b = (float *)spasm_buffer_host_ptr(buf_b);
    float *c = (float *)spasm_buffer_host_ptr(buf_c);
    for (uint32_t i = 0; i < ALLOC_ELEMS; i++) {
        a[i] = (float)i * 1.5f;
        b[i] = (float)(ALLOC_ELEMS - i) * 0.25f;
        c[i] = 999.0f; /* Sentinel: must remain untouched for i >= N */
    }

    spasm_bytecode *bc = NULL;
    CHECK(spasm_assemble(ctx, NULL, VECADD_SRC, 0, NULL, NULL, &bc));

    /* Disassemble our assembled machine code! */
    spasm_text *disasm = NULL;
    CHECK(spasm_disassemble(ctx, spasm_bytecode_data(bc),
                            spasm_bytecode_size(bc), &disasm));
    printf("\n--- Disassembled RDNA4 (gfx1201) vector_add ---\n%s",
           spasm_text_cstr(disasm));
    printf("-----------------------------------------------\n");

    spasm_kernel *kernel = NULL;
    CHECK(spasm_kernel_load(dev, spasm_bytecode_data(bc),
                            spasm_bytecode_size(bc), &kernel));

    struct vecadd_kernarg args = {
        .ptr_a = spasm_buffer_gpu_va(buf_a),
        .ptr_b = spasm_buffer_gpu_va(buf_b),
        .ptr_c = spasm_buffer_gpu_va(buf_c),
        .n = N,
        .pad = 0,
    };
    CHECK(spasm_queue_dispatch(queue, kernel, ALLOC_ELEMS / 64, 1, 1, 64, 1, 1,
                               0, &args, sizeof(args), SPASM_DISPATCH_NONE));
    CHECK(spasm_queue_sync(queue, 2000));

    uint32_t errors = 0;
    for (uint32_t i = 0; i < ALLOC_ELEMS; i++) {
        float expected = (i < N) ? (a[i] + b[i]) : 999.0f;
        if (fabsf(c[i] - expected) > 1e-5f) {
            if (errors < 8) {
                fprintf(stderr, "Mismatch at [%u]: got %f, expected %f\n", i,
                        c[i], expected);
            }
            errors++;
        }
    }

    spasm_kernel_unload(kernel);
    spasm_text_destroy(disasm);
    spasm_bytecode_destroy(bc);
    spasm_buffer_free(buf_c);
    spasm_buffer_free(buf_b);
    spasm_buffer_free(buf_a);
    spasm_queue_destroy(queue);
    spasm_device_close(dev);
    spasm_ctx_destroy(ctx);

    if (errors != 0) {
        fprintf(stderr, "FAIL: %u mismatches!\n", errors);
        return 1;
    }
    printf("PASS: All %u active FP32 additions + %u OOB guard elements "
           "verified on secondary RDNA4 GPU!\n",
           N, ALLOC_ELEMS - N);
    return 0;
}
