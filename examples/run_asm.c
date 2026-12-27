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

static char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t n = fread(buf, 1, (size_t)sz, f);
    buf[n] = '\0';
    fclose(f);
    *out_len = n;
    return buf;
}

int main(int argc, char **argv) {
    const char *src_path = argc > 1 ? argv[1] : "examples/vector_add.spasm";
    size_t src_len = 0;
    char *src = read_file(src_path, &src_len);
    if (!src) {
        return 1;
    }

    /* Notice: runtime-only C code only needs <spasm/spasm.h> — no arch header! */
    spasm_ctx *ctx = NULL;
    CHECK(spasm_ctx_create(&ctx));

    spasm_bytecode *bc = NULL;
    CHECK(spasm_assemble(ctx, NULL, src, src_len, NULL, NULL, &bc));
    free(src);
    printf("Assembled %s -> %zu bytes bytecode.\n", src_path,
           spasm_bytecode_size(bc));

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
        spasm_bytecode_destroy(bc);
        spasm_ctx_destroy(ctx);
        return 1;
    }

    spasm_device *dev = NULL;
    CHECK(spasm_device_open(ctx, (uint32_t)dev_idx, &dev));
    spasm_queue *queue = NULL;
    CHECK(spasm_queue_create(dev, SPASM_QUEUE_COMPUTE, &queue));

    spasm_kernel *kernel = NULL;
    CHECK(spasm_kernel_load(dev, spasm_bytecode_data(bc),
                            spasm_bytecode_size(bc), &kernel));

    const uint32_t N = 1000;
    const uint32_t ALLOC_ELEMS = 1024;
    spasm_buffer *buf_a = NULL, *buf_b = NULL, *buf_c = NULL;
    CHECK(spasm_buffer_alloc(dev, ALLOC_ELEMS * sizeof(float), SPASM_MEM_HOST_COHERENT, &buf_a));
    CHECK(spasm_buffer_alloc(dev, ALLOC_ELEMS * sizeof(float), SPASM_MEM_HOST_COHERENT, &buf_b));
    CHECK(spasm_buffer_alloc(dev, ALLOC_ELEMS * sizeof(float), SPASM_MEM_HOST_COHERENT, &buf_c));

    float *a = (float *)spasm_buffer_host_ptr(buf_a);
    float *b = (float *)spasm_buffer_host_ptr(buf_b);
    float *c = (float *)spasm_buffer_host_ptr(buf_c);
    for (uint32_t i = 0; i < ALLOC_ELEMS; i++) {
        a[i] = (float)i * 2.0f + 1.0f;
        b[i] = (float)i * 0.5f;
        c[i] = -1.0f;
    }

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
        float expected = (i < N) ? (a[i] + b[i]) : -1.0f;
        if (fabsf(c[i] - expected) > 1e-5f) {
            errors++;
        }
    }

    spasm_buffer_free(buf_c);
    spasm_buffer_free(buf_b);
    spasm_buffer_free(buf_a);
    spasm_kernel_unload(kernel);
    spasm_queue_destroy(queue);
    spasm_device_close(dev);
    spasm_bytecode_destroy(bc);
    spasm_ctx_destroy(ctx);

    if (errors != 0) {
        fprintf(stderr, "FAIL: %u mismatches!\n", errors);
        return 1;
    }
    printf("PASS: %s assembled, loaded, and verified on secondary RDNA4 GPU!\n",
           src_path);
    return 0;
}
