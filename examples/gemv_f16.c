#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

struct gemv_kernarg {
    uint64_t ptr_w;
    uint64_t ptr_x;
    uint64_t ptr_y;
    uint32_t k_bytes;
    uint32_t pad;
};

/* Minimal IEEE-754 f32 <-> f16 helpers for normal test values. */
static uint16_t f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x03FFu;
    if (exp <= 0) {
        return (uint16_t)sign;
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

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
    size_t n = fread(buf, 1, (size_t)sz, f);
    buf[n] = '\0';
    fclose(f);
    *out_len = n;
    return buf;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

int main(void) {
    size_t src_len = 0;
    char *src = read_file("examples/gemv_f16.spasm", &src_len);
    if (!src) {
        return 1;
    }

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
        free(src);
        spasm_ctx_destroy(ctx);
        return 1;
    }

    spasm_bytecode *bc = NULL;
    CHECK(spasm_assemble(ctx, NULL, src, src_len, NULL, NULL, &bc));
    free(src);

    spasm_device *dev = NULL;
    CHECK(spasm_device_open(ctx, (uint32_t)dev_idx, &dev));
    spasm_queue *queue = NULL;
    CHECK(spasm_queue_create(dev, SPASM_QUEUE_COMPUTE, &queue));
    spasm_kernel *kernel = NULL;
    CHECK(spasm_kernel_load(dev, spasm_bytecode_data(bc),
                            spasm_bytecode_size(bc), &kernel));

    /* LLM-sized projection: M=4096 rows x K=4096 cols (32 MiB FP16 weight matrix in VRAM!) */
    const uint32_t M = 4096;
    const uint32_t K = 4096;
    const size_t W_BYTES = (size_t)M * K * sizeof(uint16_t);
    const size_t X_BYTES = (size_t)K * sizeof(uint16_t);
    const size_t Y_BYTES = (size_t)M * sizeof(float);

    uint16_t *w_h = (uint16_t *)malloc(W_BYTES);
    uint16_t *x_h = (uint16_t *)malloc(X_BYTES);
    float *y_h = (float *)malloc(Y_BYTES);

    for (uint32_t k = 0; k < K; k++) {
        x_h[k] = f32_to_f16(((float)((k % 17) - 8)) * 0.125f);
    }
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t k = 0; k < K; k++) {
            float v = ((float)(((m * 7 + k * 3) % 13) - 6)) * 0.0625f;
            w_h[(size_t)m * K + k] = f32_to_f16(v);
        }
    }

    spasm_buffer *buf_w = NULL, *buf_x = NULL, *buf_y = NULL;
    CHECK(spasm_buffer_alloc(dev, W_BYTES, SPASM_MEM_DEVICE_VISIBLE, &buf_w));
    CHECK(spasm_buffer_alloc(dev, X_BYTES, SPASM_MEM_DEVICE_VISIBLE, &buf_x));
    CHECK(spasm_buffer_alloc(dev, Y_BYTES, SPASM_MEM_DEVICE_VISIBLE, &buf_y));

    CHECK(spasm_buffer_upload(buf_w, 0, w_h, W_BYTES));
    CHECK(spasm_buffer_upload(buf_x, 0, x_h, X_BYTES));
    CHECK(spasm_buffer_memset(buf_y, 0, 0, Y_BYTES));

    struct gemv_kernarg args = {
        .ptr_w = spasm_buffer_gpu_va(buf_w),
        .ptr_x = spasm_buffer_gpu_va(buf_x),
        .ptr_y = spasm_buffer_gpu_va(buf_y),
        .k_bytes = K * 2,
        .pad = 0,
    };

    /* Warmup */
    CHECK(spasm_queue_dispatch(queue, kernel, M, 1, 1, 32, 1, 1, 0, &args,
                               sizeof(args), SPASM_DISPATCH_NONE));
    CHECK(spasm_queue_sync(queue, 5000));

    /* Benchmark 20 runs */
    const int RUNS = 20;
    double t0 = now_us();
    for (int r = 0; r < RUNS; r++) {
        CHECK(spasm_queue_dispatch(queue, kernel, M, 1, 1, 32, 1, 1, 0,
                                   &args, sizeof(args), SPASM_DISPATCH_NONE));
    }
    CHECK(spasm_queue_sync(queue, 5000));
    double elapsed_us = (now_us() - t0) / RUNS;
    double bw_gbs = ((double)(W_BYTES + X_BYTES + Y_BYTES) / 1e9) / (elapsed_us * 1e-6);

    CHECK(spasm_buffer_download(buf_y, 0, y_h, Y_BYTES));

    /* Verify every output row against FP32 CPU reference! */
    float max_err = 0.0f;
    for (uint32_t m = 0; m < M; m++) {
        float ref = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            ref += f16_to_f32(w_h[(size_t)m * K + k]) * f16_to_f32(x_h[k]);
        }
        float err = fabsf(y_h[m] - ref);
        if (err > max_err) {
            max_err = err;
        }
    }

    spasm_buffer_free(buf_y);
    spasm_buffer_free(buf_x);
    spasm_buffer_free(buf_w);
    spasm_kernel_unload(kernel);
    spasm_queue_destroy(queue);
    spasm_device_close(dev);
    spasm_bytecode_destroy(bc);
    spasm_ctx_destroy(ctx);
    free(y_h);
    free(x_h);
    free(w_h);

    printf("FP16 GEMV [%u x %u] on secondary RDNA4 GPU (v_dot2_f32_f16 + ds_swizzle_b32):\n",
           M, K);
    printf("  max_abs_err = %.6f\n", max_err);
    printf("  avg latency = %.1f us  (effective VRAM BW = %.1f GB/s)\n",
           elapsed_us, bw_gbs);
    if (max_err > 1e-2f) {
        fprintf(stderr, "FAIL: max_abs_err too large!\n");
        return 1;
    }
    printf("PASS!\n");
    return 0;
}
