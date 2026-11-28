#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <spasm/spasm.h>
#include <spasm/rdna4.h>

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

int main(void) {
    spasm_ctx *ctx = NULL;
    CHECK(spasm_ctx_create(&ctx));

    /* Explicitly pick the headless secondary GPU (skip display GPU). */
    uint32_t count = spasm_ctx_device_count(ctx);
    int32_t dev_idx = -1;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t has_disp = 1;
        CHECK(spasm_ctx_device_has_display(ctx, i, &has_disp));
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

    uint32_t minor = 0;
    CHECK(spasm_ctx_device_render_minor(ctx, (uint32_t)dev_idx, &minor));
    printf("Running FP32 vector_add on headless secondary GPU (renderD%u)\n",
           minor);

    spasm_device *dev = NULL;
    CHECK(spasm_device_open(ctx, (uint32_t)dev_idx, &dev));
    spasm_queue *queue = NULL;
    CHECK(spasm_queue_create(dev, &queue));

    /* Non-multiple of workgroup size (64) to exercise bounds-check branch + EXEC masking. */
    const uint32_t N = 1000;
    const uint32_t ALLOC_ELEMS = 1024;
    const size_t BYTES = ALLOC_ELEMS * sizeof(float);

    spasm_buffer *buf_a = NULL, *buf_b = NULL, *buf_c = NULL;
    CHECK(spasm_buffer_alloc(dev, BYTES, &buf_a));
    CHECK(spasm_buffer_alloc(dev, BYTES, &buf_b));
    CHECK(spasm_buffer_alloc(dev, BYTES, &buf_c));

    float *a = (float *)spasm_buffer_host_ptr(buf_a);
    float *b = (float *)spasm_buffer_host_ptr(buf_b);
    float *c = (float *)spasm_buffer_host_ptr(buf_c);
    for (uint32_t i = 0; i < ALLOC_ELEMS; i++) {
        a[i] = (float)i * 1.5f;
        b[i] = (float)(ALLOC_ELEMS - i) * 0.25f;
        c[i] = 999.0f; /* Sentinel: must remain untouched for i >= N */
    }

    /*
     * Build RDNA4 (gfx1201) FP32 vector_add kernel:
     *   s[0:1] = kernarg_ptr, ttmp9 = workgroup_id_x, v0 = workitem_id_x (0..63)
     */
    spasm_builder *bld = NULL;
    CHECK(spasm_builder_create(ctx, SPASM_ARCH_RDNA4_GFX1201, &bld));
    uint32_t l_done = 0;
    CHECK(spasm_builder_create_label(bld, &l_done));

    CHECK(spasm_rdna4_s_load_b128(bld, 4, 0, 0, SPASM_RDNA4_SCOPE_SYS));
    CHECK(spasm_rdna4_s_load_b128(bld, 8, 0, 16, SPASM_RDNA4_SCOPE_SYS));
    CHECK(spasm_rdna4_s_wait_kmcnt(bld, 0));

    /* v1 = workgroup_id_x * 64 + workitem_id_x */
    CHECK(spasm_rdna4_v_mad_u32_u24(bld, 1, SPASM_RDNA4_SRC_TTMP9,
                                    spasm_rdna4_i(64), spasm_rdna4_v(0)));
    /* vcc_lo = (v1 < n) */
    CHECK(spasm_rdna4_v_mov_b32(bld, 2, spasm_rdna4_s(10)));
    CHECK(spasm_rdna4_v_cmp_lt_u32(bld, spasm_rdna4_v(1), 2));
    CHECK(spasm_rdna4_s_and_saveexec_b32(bld, 3, SPASM_RDNA4_SRC_VCC_LO));
    CHECK(spasm_rdna4_s_cbranch_execz(bld, l_done));

    /* byte offset = v1 << 2 */
    CHECK(spasm_rdna4_v_lshlrev_b32(bld, 2, spasm_rdna4_i(2), 1));
    CHECK(spasm_rdna4_global_load_b32(bld, 3, 2, 4, 0, SPASM_RDNA4_SCOPE_SYS));
    CHECK(spasm_rdna4_global_load_b32(bld, 4, 2, 6, 0, SPASM_RDNA4_SCOPE_SYS));
    CHECK(spasm_rdna4_s_wait_loadcnt(bld, 0));

    /* v5 = a[i] + b[i] */
    CHECK(spasm_rdna4_v_add_f32(bld, 5, spasm_rdna4_v(3), 4));
    CHECK(spasm_rdna4_global_store_b32(bld, 2, 5, 8, 0, SPASM_RDNA4_SCOPE_SYS));
    CHECK(spasm_rdna4_s_wait_storecnt(bld, 0));

    CHECK(spasm_builder_bind_label(bld, l_done));
    CHECK(spasm_rdna4_s_endpgm(bld));

    spasm_bytecode *bc = NULL;
    CHECK(spasm_builder_finalize(bld, &bc));

    /* Disassemble our own generated RDNA4 machine code! */
    spasm_text *disasm = NULL;
    CHECK(spasm_bytecode_disassemble(ctx, spasm_bytecode_data(bc),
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
    CHECK(spasm_queue_dispatch_sync(queue, kernel, ALLOC_ELEMS, 1, 1, 64, 1, 1,
                                    &args, sizeof(args), 2000));

    /* Verify all 1000 active elements AND all 24 OOB guard elements! */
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
    spasm_builder_destroy(bld);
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
