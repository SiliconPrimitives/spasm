#define _POSIX_C_SOURCE 200809L

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <spasm/spasm.h>

#include "kernels_embed.h"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SPASM_MAX_DEVICES 16
#define SPASM_BUFFER_ALIGN 256u
#define SPASM_SYNC_TIMEOUT_MS 30000u
#define SPASM_RING_FLUSH_THRESHOLD 16384u

/* ========================================================================= */
/* Kernarg layouts (must match ggml-spasm/kernels .spasm files)              */
/* ========================================================================= */

struct ka_mul_mat {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t r2_shift;
    uint32_t m;
    uint32_t n;
};

struct ka_binary {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t n;
    uint32_t nb_a;
    uint32_t nb_b;
    uint32_t nb_c;
    uint32_t nb_a1;
    uint32_t nb_b1;
    uint32_t nb_c1;
    uint32_t nb_a2;
    uint32_t nb_b2;
    uint32_t nb_c2;
};

struct ka_dma_copy {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n_u32;
    uint32_t pad[3];
};

struct ka_scale {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    float    scale;
    float    bias;
    uint32_t pad;
};

struct ka_quantize_q8_1 {
    uint64_t ptr_src;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint32_t n_blks;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t n_cols;
    uint32_t k_bytes;
    uint32_t pad;
};

struct ka_mul_mat_q8_1 {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t r2_shift;
    uint32_t m;
    uint32_t n;
};

struct ka_unary {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t pad;
};

struct ka_cpy {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t src_nb0;
    uint32_t dst_nb0;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad[5];
};

struct ka_rms_norm {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne00;
    float    eps;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    float    inv_ne00;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad;
};

struct ka_rms_norm_mul {
    uint64_t ptr_src;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t ne00;
    float    eps;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    float    inv_ne00;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad[3];
};

struct ka_add_rms_norm_mul {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_add_out;
    uint64_t ptr_w;
    uint64_t ptr_norm_out;
    uint32_t ne00;
    float    eps;
    float    inv_ne00;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t pad;
};

struct ka_soft_max {
    uint64_t ptr_src;
    uint64_t ptr_mask;
    uint64_t ptr_dst;
    uint64_t ptr_sink;
    uint32_t ne00;
    float    scale;
    float    slope;
    uint32_t flags;
    uint32_t src_nb1;
    uint32_t mask_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t mask_nb2;
    uint32_t dst_nb2;
    uint32_t sink_nb0;
    uint32_t pad;
};

struct ka_get_rows {
    uint64_t ptr_src;
    uint64_t ptr_idx;
    uint64_t ptr_dst;
    uint32_t ne00;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t idx_nb0;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t idx_nb1;
    uint32_t pad;
};

struct ka_add_n {
    uint64_t ptr_in[8];
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t count;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t pad[2];
};

struct ka_concat {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_d;
    uint32_t ne0;
    uint32_t split;
    uint32_t dim;
    uint32_t a_nb0;
    uint32_t a_nb1;
    uint32_t a_nb2;
    uint32_t b_nb0;
    uint32_t b_nb1;
    uint32_t b_nb2;
    uint32_t d_nb0;
    uint32_t d_nb1;
    uint32_t d_nb2;
    uint32_t pad[2];
};

struct ka_moe_group {
    uint64_t ptr_ids;
    uint64_t ptr_tiles;
    uint32_t ids_nb0;
    uint32_t ids_nb1;
    uint32_t n_used;
    uint32_t n_tok;
    uint32_t n_mats;
    uint32_t max_tiles;
    uint32_t n_used_mul;
    uint32_t total_pairs;
    uint32_t pad[4];
};

struct ka_mul_mat_id_grp8 {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint64_t ptr_tiles;
    uint32_t k;
    uint32_t m;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t b_ne1;
    uint32_t b_has_slot;
    uint32_t pad[2];
};

struct ka_set_rows {
    uint64_t ptr_src;
    uint64_t ptr_idx;
    uint64_t ptr_dst;
    uint32_t ne00;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t idx_nb0;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t idx_nb1;
    uint32_t pad[3];
};

struct ka_rope {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint64_t ptr_pos;
    uint64_t ptr_ff;
    uint32_t ne0;
    uint32_t n_dims;
    uint32_t n_offs;
    uint32_t flags;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    float    freq_scale;
    float    log2_th_scale;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pos_nb0;
    uint32_t pad;
    float    ext_factor;
    float    mscale_eff;
    float    corr_low;
    float    inv_corr_span;
};

struct ka_mrope {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint64_t ptr_pos;
    uint64_t ptr_ff;
    uint32_t ne0;
    uint32_t n_dims;
    uint32_t n_offs;
    uint32_t flags;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    float    freq_scale;
    float    log2_th_scale;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pos_nb0;
    uint32_t pos_plane_bytes;
    uint32_t sec0;
    uint32_t sec1;
    uint32_t sec2;
    uint32_t sect_dims;
};

struct ka_ssm_conv {
    uint64_t ptr_src;
    uint64_t ptr_w;
    uint64_t ptr_dst;
    uint32_t d_conv;
    uint32_t d_inner;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t w_nb1;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t n_t;
    uint32_t pad[2];
};

struct ka_transpose {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t src_nb0;
    uint32_t src_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pad[2];
};

struct ka_gdn {
    uint64_t ptr_q;
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_g;
    uint64_t ptr_beta;
    uint64_t ptr_state_in;
    uint64_t ptr_attn_out;
    uint64_t ptr_state_out;
    uint32_t n_tokens;
    uint32_t H;
    uint32_t H_q;
    uint32_t H_k;
    uint32_t nbq1;
    uint32_t nbq2;
    uint32_t nbk1;
    uint32_t nbk2;
    uint32_t nbv1;
    uint32_t nbv2;
    uint32_t nbg1;
    uint32_t nbg2;
    uint32_t nbb1;
    uint32_t nbb2;
    uint32_t flags_sv;
    float    scale;
};

struct ka_swiglu {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t n;
    uint32_t pad;
};

struct ka_glu {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t nc;
    uint32_t nb_a1;
    uint32_t nb_b1;
    uint32_t nb_c1;
    float    alpha;
    float    limit;
};

struct ka_pad {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t d_ne0;
    uint32_t s_ne0;
    uint32_t lp0;
    uint32_t s_ne1;
    uint32_t lp1;
    uint32_t s_ne2;
    uint32_t lp2;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t zero_plane;
};

struct ka_fill {
    uint64_t ptr_dst;
    uint32_t n;
    float    val;
    uint32_t pad[4];
};

struct ka_flash_attn {
    uint64_t ptr_q;
    uint64_t ptr_k;
    uint64_t ptr_v;
    uint64_t ptr_mask;
    uint64_t ptr_sinks;
    uint64_t ptr_dst;
    uint32_t dk;
    uint32_t dv;
    uint32_t nq;
    uint32_t nkv;
    uint32_t hq;
    uint32_t rk2;
    uint32_t rv2;
    uint32_t rk3;
    uint32_t rv3;
    uint32_t hm;
    uint32_t bm;
    uint32_t flags;
    float    scale;
    float    logit_softcap;
    float    alibi_k0;
    float    alibi_k1;
    uint32_t n_head_log2;
    uint32_t q_nb1;
    uint32_t q_nb2;
    uint32_t q_nb3;
    uint32_t k_nb1;
    uint32_t k_nb2;
    uint32_t k_nb3;
    uint32_t v_nb1;
    uint32_t v_nb2;
    uint32_t v_nb3;
    uint32_t m_nb1;
    uint32_t m_nb2;
    uint32_t m_nb3;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t dst_nb3;
    uint32_t n_splits;
    uint32_t split_kv;
    uint32_t partial_bytes;
    uint32_t pad;
    uint64_t ptr_bias_tbl;
    uint64_t ptr_bias_idx;
    uint32_t bt_nb1;
    uint32_t bt_nb2;
    uint32_t bi_nb1;
    uint32_t pad2;
};

struct ka_flash_attn_reduce {
    uint64_t ptr_partials;
    uint64_t ptr_sinks;
    uint64_t ptr_dst;
    uint32_t dv;
    uint32_t nq;
    uint32_t hq;
    uint32_t n_splits;
    uint32_t partial_bytes;
    uint32_t flags;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t dst_nb3;
    uint32_t pad;
};

struct ka_clamp {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t n;
    uint32_t src_nb0;
    uint32_t dst_nb0;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    float    min_val;
    float    max_val;
    uint32_t pad[3];
};

struct ka_repeat {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t dst_ne0;
    uint32_t s_ne0;
    uint32_t recip0;
    uint32_t s_ne1;
    uint32_t recip1;
    uint32_t s_ne2;
    uint32_t recip2;
    uint32_t src_nb0;
    uint32_t src_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb0;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
    uint32_t pad[3];
};

struct ka_sum_rows {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t src_nb0;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad[2];
};

struct ka_add_id {
    uint64_t ptr_src0;
    uint64_t ptr_src1;
    uint64_t ptr_ids;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t s0_nb1;
    uint32_t s0_nb2;
    uint32_t s1_nb1;
    uint32_t ids_nb0;
    uint32_t ids_nb1;
    uint32_t dst_nb1;
    uint32_t dst_nb2;
};

struct ka_argsort {
    uint64_t ptr_src;
    uint64_t ptr_dst;
    uint32_t ne0;
    uint32_t n_pad;
    uint32_t order_xor;
    uint32_t src_nb1;
    uint32_t dst_nb1;
    uint32_t src_nb2;
    uint32_t dst_nb2;
    uint32_t pad[5];
};

struct ka_mul_mat_id {
    uint64_t ptr_a;
    uint64_t ptr_b;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t ids_nb0;
    uint32_t m;
    uint32_t ids_nb1;
    uint64_t ptr_ids;
    uint32_t pad[2];
};

struct ka_mul_mat_id_q8_1 {
    uint64_t ptr_a;
    uint64_t ptr_qs;
    uint64_t ptr_ds;
    uint64_t ptr_c;
    uint32_t k;
    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb1;
    uint32_t nb2;
    uint32_t ids_nb0;
    uint32_t m;
    uint32_t b_ne1;
    uint64_t ptr_ids;
    uint32_t ids_nb1;
    uint32_t b_col_stride;
};

/* ========================================================================= */
/* Internal backend state                                                    */
/* ========================================================================= */

#define SPASM_DMA_STAGING_BYTES (4u * 1024u * 1024u)

struct spasm_ggml_device_ctx {
    spasm_ctx    * ctx;
    spasm_device * dev;
    spasm_queue  * dma_queue;
    spasm_buffer * dma_staging;
    spasm_kernel * k_dma_copy;
    uint32_t       spasm_dev_idx;
    uint32_t       cu_count;
    spasm_arch     arch;
    uint64_t       vram_total;
    char           name[32];
    char           description[128];
    char           pci_bus_id[32];
    struct ggml_backend_buffer_type buft;
};

struct spasm_ggml_buffer_ctx {
    struct spasm_ggml_device_ctx * dev_ctx;
    spasm_buffer * buf;
    uint64_t       gpu_va;
    size_t         size;
};

struct spasm_ref_slot {
    const struct ggml_tensor * ptr;
    uint32_t count;
    uint32_t epoch;
};

struct spasm_ggml_backend_ctx {
    struct spasm_ggml_device_ctx * dev_ctx;
    spasm_queue  * queue;
    uint32_t       pending_dispatches;
    uint32_t       concurrent_dispatches;
    bool           next_no_barrier;
    bool           batch_doorbell;

    spasm_buffer * q8_1_scratch;
    uint64_t       q8_1_scratch_va;
    size_t         q8_1_scratch_size;
    bool           q8_1_valid;
    uint64_t       q8_1_src_lo;
    uint64_t       q8_1_src_hi;
    uint32_t       q8_1_k;
    uint32_t       q8_1_n;
    uint32_t       q8_1_ne12;
    uint32_t       q8_1_nb11;
    uint32_t       q8_1_nb12;

    spasm_kernel * k_quantize_q8_1;
    spasm_kernel * k_mul_mat_f32;
    spasm_kernel * k_mul_mat_f32_vec4;
    spasm_kernel * k_mul_mat_f16;
    spasm_kernel * k_mul_mat_f16_vec;
    spasm_kernel * k_mul_mat_f16_wmma;
    spasm_kernel * k_mul_mat_q8_0;
    spasm_kernel * k_mul_mat_q8_0_vec;
    spasm_kernel * k_mul_mat_q8_0_vec4;
    spasm_kernel * k_mul_mat_q8_0_q8_1;
    spasm_kernel * k_mul_mat_q8_0_wmma;
    spasm_kernel * k_mul_mat_q8_0_wmma_lg;
    spasm_kernel * k_mul_mat_q4_0;
    spasm_kernel * k_mul_mat_q4_0_vec4;
    spasm_kernel * k_mul_mat_q4_0_vec8;
    spasm_kernel * k_mul_mat_q4_0_q8_1_v1;
    spasm_kernel * k_mul_mat_q4_0_q8_1;
    spasm_kernel * k_mul_mat_q4_0_wmma;
    spasm_kernel * k_mul_mat_q4_0_wmma_lg;
    spasm_kernel * k_mul_mat_q4_k_vec;
    spasm_kernel * k_mul_mat_q4_k_vec2;
    spasm_kernel * k_mul_mat_q4_k_q8_1_v1;
    spasm_kernel * k_mul_mat_q4_k_q8_1;
    spasm_kernel * k_mul_mat_q4_k_wmma;
    spasm_kernel * k_mul_mat_q4_k_wmma_lg;
    spasm_kernel * k_mul_mat_q6_k_vec;
    spasm_kernel * k_mul_mat_q6_k_vec2;
    spasm_kernel * k_mul_mat_q6_k_q8_1_v1;
    spasm_kernel * k_mul_mat_q6_k_q8_1;
    spasm_kernel * k_mul_mat_q6_k_wmma;
    spasm_kernel * k_mul_mat_q6_k_wmma_lg;
    spasm_kernel * k_add_f32;
    spasm_kernel * k_mul_f32;
    spasm_kernel * k_scale_f32;
    spasm_kernel * k_silu_f32;
    spasm_kernel * k_sigmoid_f32;
    spasm_kernel * k_softplus_f32;
    spasm_kernel * k_cpy_f32_f32;
    spasm_kernel * k_transpose_f32;
    spasm_kernel * k_cpy_f32_f16;
    spasm_kernel * k_cpy_f16_f32;
    spasm_kernel * k_cpy_f32_q8_0;
    spasm_kernel * k_cpy_q8_0_f32;
    spasm_kernel * k_cpy_q8_0_q8_0;
    spasm_kernel * k_rms_norm_f32;
    spasm_kernel * k_rms_norm_f32_w32;
    spasm_kernel * k_rms_norm_mul_f32;
    spasm_kernel * k_add_rms_norm_mul_f32;
    spasm_kernel * k_l2_norm_f32;
    spasm_kernel * k_soft_max_f32;
    spasm_kernel * k_get_rows_f32;
    spasm_kernel * k_get_rows_f16;
    spasm_kernel * k_get_rows_q8_0;
    spasm_kernel * k_get_rows_q4_0;
    spasm_kernel * k_get_rows_q4_k;
    spasm_kernel * k_get_rows_q6_k;
    spasm_kernel * k_set_rows_f32_f16;
    spasm_kernel * k_set_rows_f32_f32;
    spasm_kernel * k_set_rows_f32_q8_0;
    spasm_kernel * k_swiglu_f32;
    spasm_kernel * k_fill_f32;
    spasm_kernel * k_fill_f16;
    spasm_kernel * k_rope_f32;
    spasm_kernel * k_mrope_f32;
    spasm_kernel * k_ssm_conv_f32;
    spasm_kernel * k_ssm_conv_f32_tiled;
    spasm_kernel * k_gdn_128_f32;
    spasm_kernel * k_gdn_128_prefill_f32;
    spasm_kernel * k_gdn_gen_f32;
    spasm_kernel * k_flash_attn_f16_vec;
    spasm_kernel * k_flash_attn_f16_wmma_128;
    spasm_kernel * k_flash_attn_f16_wmma_256;
    spasm_kernel * k_flash_attn_f16_wmma_512;
    spasm_kernel * k_flash_attn_q8_0_vec;
    spasm_kernel * k_flash_attn_q8_0_wmma_128;
    spasm_kernel * k_flash_attn_q8_0_wmma_256;
    spasm_kernel * k_flash_attn_q8_0_wmma_512;
    spasm_kernel * k_flash_attn_split_reduce;
    spasm_kernel * k_sub_f32;
    spasm_kernel * k_div_f32;
    spasm_kernel * k_sqrt_f32;
    spasm_kernel * k_clamp_f32;
    spasm_kernel * k_repeat_f32;
    spasm_kernel * k_repeat_b16;
    spasm_kernel * k_sum_rows_f32;
    spasm_kernel * k_add_id_f32;
    spasm_kernel * k_argsort_f32;
    spasm_kernel * k_mul_mat_id_f32;
    spasm_kernel * k_mul_mat_id_f16;
    spasm_kernel * k_mul_mat_id_f16_vec;
    spasm_kernel * k_mul_mat_id_q8_0;
    spasm_kernel * k_mul_mat_id_q8_0_vec4;
    spasm_kernel * k_mul_mat_id_q4_0;
    spasm_kernel * k_mul_mat_id_q4_0_vec8;
    spasm_kernel * k_mul_mat_id_q4_0_q8_1;
    spasm_kernel * k_mul_mat_id_q4_k_vec;
    spasm_kernel * k_mul_mat_id_q4_k_q8_1;
    spasm_kernel * k_mul_mat_id_q6_k_vec;
    spasm_kernel * k_mul_mat_id_q6_k_q8_1;
    spasm_kernel * k_get_rows_bf16;
    spasm_kernel * k_get_rows_q5_k;
    spasm_kernel * k_get_rows_iq4_xs;
    spasm_kernel * k_get_rows_mxfp4;
    spasm_kernel * k_mul_mat_bf16;
    spasm_kernel * k_mul_mat_bf16_vec;
    spasm_kernel * k_mul_mat_q5_k_q8_1;
    spasm_kernel * k_mul_mat_iq4_xs_q8_1;
    spasm_kernel * k_mul_mat_mxfp4_q8_1;
    spasm_kernel * k_mul_mat_id_bf16;
    spasm_kernel * k_mul_mat_id_bf16_vec;
    spasm_kernel * k_mul_mat_id_q5_k_q8_1;
    spasm_kernel * k_mul_mat_id_iq4_xs_q8_1;
    spasm_kernel * k_mul_mat_id_mxfp4_q8_1;
    spasm_kernel * k_tanh_f32;
    spasm_kernel * k_gelu_f32;
    spasm_kernel * k_log_f32;
    spasm_kernel * k_cpy_i32_f32;
    spasm_kernel * k_geglu_f32;
    spasm_kernel * k_swiglu_oai_f32;
    spasm_kernel * k_pad_f32;
    spasm_kernel * k_flash_attn_q8_0_vec_512;
    spasm_kernel * k_get_rows_q5_0;
    spasm_kernel * k_get_rows_iq4_nl;
    spasm_kernel * k_get_rows_nvfp4;
    spasm_kernel * k_mul_mat_q5_0_q8_1;
    spasm_kernel * k_mul_mat_iq4_nl_q8_1;
    spasm_kernel * k_mul_mat_nvfp4_q8_1;
    spasm_kernel * k_mul_mat_id_q5_0_q8_1;
    spasm_kernel * k_mul_mat_id_iq4_nl_q8_1;
    spasm_kernel * k_mul_mat_id_nvfp4_q8_1;
    spasm_kernel * k_mul_mat_f16_vec4;
    spasm_kernel * k_mul_mat_bf16_vec4;
    spasm_kernel * k_add_n_f32;
    spasm_kernel * k_concat_f32;
    spasm_kernel * k_moe_group_ids;
    spasm_kernel * k_mul_mat_id_mxfp4_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_iq4_xs_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q4_k_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q6_k_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q5_k_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_nvfp4_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q8_0_q8_1_grp8;
    spasm_kernel * k_mul_mat_id_q5_0_q8_1_grp8;

    struct spasm_ref_slot * ref_table;
    uint32_t ref_cap;
    uint32_t ref_epoch;
};

struct spasm_ggml_reg_ctx {
    spasm_ctx * ctx;
    size_t      n_devices;
    struct spasm_ggml_device_ctx dev_ctxs[SPASM_MAX_DEVICES];
    struct ggml_backend_device   devices[SPASM_MAX_DEVICES];
};

static struct spasm_ggml_reg_ctx g_reg_ctx;
static bool g_reg_initialized = false;

static uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int spasm_profile_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char * e = getenv("SPASM_PROFILE");
        if (e && e[0] == '1') {
            mode = 1;
        } else if (e && e[0] == '2') {
            mode = 2;
        } else {
            mode = 0;
        }
    }
    return mode;
}

static uint64_t tensor_va(const struct ggml_tensor * t) {
    return (uint64_t)(uintptr_t)t->data;
}

static bool ensure_device_open(struct spasm_ggml_device_ctx * dctx) {
    if (dctx->dev != NULL) {
        return true;
    }
    if (spasm_device_open(dctx->ctx, dctx->spasm_dev_idx, &dctx->dev) != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: failed to open device %u: %s\n",
                dctx->spasm_dev_idx, spasm_last_error());
        dctx->dev = NULL;
        return false;
    }
    return true;
}

static spasm_kernel * load_embedded_kernel(
    spasm_ctx * ctx,
    spasm_device * dev,
    const char * src,
    size_t len,
    const char * label
) {
    spasm_bytecode * bc = NULL;
    spasm_status st = spasm_assemble(ctx, SPASM_ARCH_UNKNOWN, src, len, &bc);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: assemble %s failed (%d): %s\n",
                label, (int)st, spasm_last_error());
        return NULL;
    }

    spasm_kernel * kern = NULL;
    st = spasm_kernel_load(dev, spasm_bytecode_data(bc), spasm_bytecode_size(bc), &kern);
    spasm_bytecode_destroy(bc);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: load %s failed (%d): %s\n",
                label, (int)st, spasm_last_error());
        return NULL;
    }
    return kern;
}

static bool ensure_q8_1_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
    if (bctx->q8_1_scratch && bctx->q8_1_scratch_size >= need_bytes) {
        return true;
    }
    if (bctx->pending_dispatches > 0) {
        if (spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
            return false;
        }
        bctx->pending_dispatches = 0;
    }
    if (bctx->q8_1_scratch) {
        spasm_buffer_free(bctx->q8_1_scratch);
        bctx->q8_1_scratch = NULL;
        bctx->q8_1_scratch_va = 0;
        bctx->q8_1_scratch_size = 0;
        bctx->q8_1_valid = false;
    }
    size_t alloc_bytes = need_bytes < (4u << 20) ? (4u << 20) : ((need_bytes + 4095u) & ~(size_t)4095u);
    spasm_status st = spasm_buffer_alloc_ex(bctx->dev_ctx->dev, alloc_bytes, SPASM_MEM_VRAM_PUBLIC, &bctx->q8_1_scratch);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: q8_1 scratch alloc(%zu) failed (%d): %s\n",
                alloc_bytes, (int)st, spasm_last_error());
        return false;
    }
    bctx->q8_1_scratch_va   = spasm_buffer_gpu_va(bctx->q8_1_scratch);
    bctx->q8_1_scratch_size = alloc_bytes;
    return true;
}

static enum ggml_status dispatch_async(
    struct spasm_ggml_backend_ctx * bctx,
    spasm_kernel * kern,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
    uint32_t lds_bytes,
    const void * kernarg,
    size_t kernarg_size
) {
    uint32_t flags = bctx->next_no_barrier ? (uint32_t)SPASM_DISPATCH_NO_BARRIER : 0u;
    bctx->next_no_barrier = false;
    if (bctx->batch_doorbell) {
        flags |= (uint32_t)SPASM_DISPATCH_DEFER_DOORBELL;
    }

    if (bctx->pending_dispatches >= SPASM_RING_FLUSH_THRESHOLD) {
        spasm_status sync_st = spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
        if (sync_st != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: queue flush sync failed (%d): %s\n",
                    (int)sync_st, spasm_last_error());
            return GGML_STATUS_FAILED;
        }
        bctx->pending_dispatches = 0;
        flags &= ~(uint32_t)SPASM_DISPATCH_NO_BARRIER;
    }

    spasm_status st = spasm_queue_dispatch_ex(
        bctx->queue, kern,
        grid_x, grid_y, grid_z,
        wg_x, wg_y, wg_z,
        lds_bytes, kernarg, kernarg_size,
        flags
    );
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: dispatch failed (%d): %s\n",
                (int)st, spasm_last_error());
        return GGML_STATUS_FAILED;
    }
    bctx->pending_dispatches++;
    if (flags & (uint32_t)SPASM_DISPATCH_NO_BARRIER) {
        bctx->concurrent_dispatches++;
    }
    if (bctx->batch_doorbell && (bctx->pending_dispatches & 31u) == 0u) {
        spasm_queue_flush(bctx->queue);
    }
    return GGML_STATUS_SUCCESS;
}

/* ========================================================================= */
/* Buffer interface                                                          */
/* ========================================================================= */

static void spasm_buf_free(ggml_backend_buffer_t buffer) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    if (bctx) {
        spasm_buffer_free(bctx->buf);
        free(bctx);
    }
}

static void * spasm_buf_get_base(ggml_backend_buffer_t buffer) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    return (void *)(uintptr_t)bctx->gpu_va;
}

static void spasm_buf_memset_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor * tensor,
    uint8_t value,
    size_t offset,
    size_t size
) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    size_t buf_off = ((size_t)(uintptr_t)tensor->data - (size_t)bctx->gpu_va) + offset;
    spasm_status st = spasm_buffer_memset(bctx->buf, buf_off, value, size);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: memset_tensor failed (%d): %s\n",
                (int)st, spasm_last_error());
    }
}

static void spasm_buf_set_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor * tensor,
    const void * data,
    size_t offset,
    size_t size
) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    size_t buf_off = ((size_t)(uintptr_t)tensor->data - (size_t)bctx->gpu_va) + offset;
    const int pmode = spasm_profile_mode();
    double pt0 = (pmode == 1) ? now_us() : 0.0;
    spasm_status st = spasm_buffer_upload(bctx->buf, buf_off, data, size);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: set_tensor failed (%d): %s\n",
                (int)st, spasm_last_error());
    }
    if (pmode == 1 && (now_us() - pt0) > 100.0) {
        fprintf(stderr, "  set_tensor %s size=%zu time=%.1f us\n", tensor->name, size, now_us() - pt0);
    }
}

static bool ensure_dma_ready(struct spasm_ggml_device_ctx * dctx) {
    if (dctx->k_dma_copy != NULL) {
        return true;
    }
    if (!ensure_device_open(dctx)) {
        return false;
    }
    if (spasm_queue_create(dctx->dev, &dctx->dma_queue) != SPASM_OK) {
        return false;
    }
    if (spasm_buffer_alloc_ex(dctx->dev, SPASM_DMA_STAGING_BYTES, SPASM_MEM_HOST_COHERENT, &dctx->dma_staging) != SPASM_OK) {
        spasm_queue_destroy(dctx->dma_queue);
        dctx->dma_queue = NULL;
        return false;
    }
    dctx->k_dma_copy = load_embedded_kernel(
        dctx->ctx, dctx->dev,
        SPASM_KSRC_DMA_COPY_U32, SPASM_KLEN_DMA_COPY_U32, "dma_copy_u32"
    );
    if (!dctx->k_dma_copy) {
        spasm_buffer_free(dctx->dma_staging);
        spasm_queue_destroy(dctx->dma_queue);
        dctx->dma_staging = NULL;
        dctx->dma_queue = NULL;
        return false;
    }
    return true;
}

static void spasm_buf_get_tensor(
    ggml_backend_buffer_t buffer,
    const struct ggml_tensor * tensor,
    void * data,
    size_t offset,
    size_t size
) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    size_t buf_off = ((size_t)(uintptr_t)tensor->data - (size_t)bctx->gpu_va) + offset;
    const int pmode = spasm_profile_mode();
    double pt0 = (pmode == 1) ? now_us() : 0.0;

    /* Avoid slow x86 CPU reads from WC PCIe BAR VRAM by copying VRAM -> coherent GTT via GPU DMA. */
    if (size >= 256u && ((buf_off & 3u) == 0u) && ensure_dma_ready(bctx->dev_ctx)) {
        struct spasm_ggml_device_ctx * dctx = bctx->dev_ctx;
        const size_t aligned = size & ~(size_t)3u;
        const uint64_t staging_va = spasm_buffer_gpu_va(dctx->dma_staging);
        const void * staging_host = spasm_buffer_host_ptr(dctx->dma_staging);
        size_t done = 0;
        bool ok = true;
        while (done < aligned) {
            size_t chunk = aligned - done;
            if (chunk > SPASM_DMA_STAGING_BYTES) {
                chunk = SPASM_DMA_STAGING_BYTES;
            }
            uint32_t n_u32 = (uint32_t)(chunk >> 2);
            struct ka_dma_copy ka = {
                .ptr_src = bctx->gpu_va + (uint64_t)(buf_off + done),
                .ptr_dst = staging_va,
                .n_u32   = n_u32,
                .pad     = {0, 0, 0},
            };
            if (spasm_queue_dispatch_sync(
                    dctx->dma_queue, dctx->k_dma_copy,
                    align_up_u32(n_u32, 64u), 1u, 1u,
                    64u, 1u, 1u,
                    &ka, sizeof(ka), SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
                ok = false;
                break;
            }
            memcpy((char *)data + done, staging_host, chunk);
            done += chunk;
        }
        if (ok) {
            if (size > aligned) {
                spasm_buffer_download(bctx->buf, buf_off + aligned, (char *)data + aligned, size - aligned);
            }
            if (pmode == 1) {
                fprintf(stderr, "  DMA get_tensor %s size=%zu time=%.1f us\n", tensor->name, size, now_us() - pt0);
            }
            return;
        }
    }

    spasm_status st = spasm_buffer_download(bctx->buf, buf_off, data, size);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: get_tensor failed (%d): %s\n",
                (int)st, spasm_last_error());
    }
    if (pmode == 1) {
        fprintf(stderr, "  BAR get_tensor %s size=%zu time=%.1f us\n", tensor->name, size, now_us() - pt0);
    }
}

static void spasm_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    spasm_status st = spasm_buffer_memset(bctx->buf, 0, value, bctx->size);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: buffer clear failed (%d): %s\n",
                (int)st, spasm_last_error());
    }
}

static const struct ggml_backend_buffer_i spasm_buf_i = {
    /* .free_buffer   = */ spasm_buf_free,
    /* .get_base      = */ spasm_buf_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ spasm_buf_memset_tensor,
    /* .set_tensor    = */ spasm_buf_set_tensor,
    /* .get_tensor    = */ spasm_buf_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ NULL,
    /* .clear         = */ spasm_buf_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL,
};

/* ========================================================================= */
/* Buffer type interface                                                     */
/* ========================================================================= */

static const char * spasm_buft_get_name(ggml_backend_buffer_type_t buft) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)buft->context;
    return dctx->name;
}

static ggml_backend_buffer_t spasm_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)buft->context;
    if (!ensure_device_open(dctx)) {
        return NULL;
    }
    struct spasm_ggml_buffer_ctx * bctx =
        (struct spasm_ggml_buffer_ctx *)calloc(1, sizeof(*bctx));
    if (!bctx) {
        return NULL;
    }

    spasm_status st = spasm_buffer_alloc_ex(dctx->dev, size, SPASM_MEM_VRAM_PUBLIC, &bctx->buf);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: alloc_buffer(%zu) failed (%d): %s\n",
                size, (int)st, spasm_last_error());
        free(bctx);
        return NULL;
    }
    bctx->dev_ctx = dctx;
    bctx->gpu_va  = spasm_buffer_gpu_va(bctx->buf);
    bctx->size    = size;

    return ggml_backend_buffer_init(buft, spasm_buf_i, bctx, size);
}

static size_t spasm_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return SPASM_BUFFER_ALIGN;
}

static size_t spasm_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)buft->context;
    size_t half = (size_t)(dctx->vram_total / 2u);
    return half > 0 ? half : ((size_t)1u << 30);
}

static bool spasm_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static const struct ggml_backend_buffer_type_i spasm_buft_i = {
    /* .get_name         = */ spasm_buft_get_name,
    /* .alloc_buffer     = */ spasm_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ spasm_buft_get_alignment,
    /* .get_max_size     = */ spasm_buft_get_max_size,
    /* .get_alloc_size   = */ NULL,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ spasm_buft_is_host,
};

/* ========================================================================= */
/* Op dispatch helpers                                                       */
/* ========================================================================= */

static enum ggml_status op_mul_mat(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int64_t K  = src0->ne[0];
    const int64_t M  = src0->ne[1];
    const int64_t N  = src1->ne[1];
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];

    if (M == 0 || N == 0 || src1->ne[2] == 0 || src1->ne[3] == 0) {
        return GGML_STATUS_SUCCESS;
    }

    spasm_kernel * kern = NULL;
    uint32_t k_arg = (uint32_t)K;
    switch (src0->type) {
        case GGML_TYPE_F32:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_f32_vec4;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_f32;
            }
            break;
        case GGML_TYPE_F16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_f16_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_f16;
            }
            break;
        case GGML_TYPE_BF16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_bf16_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_bf16;
            }
            break;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            /* Handled via Q8_1 path below */
            break;
        case GGML_TYPE_Q8_0:
            if (K >= 512 && (K % 512) == 0) {
                kern  = bctx->k_mul_mat_q8_0_vec4;
                k_arg = (uint32_t)(K / 512);
            } else if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_q8_0_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_q8_0;
            }
            break;
        case GGML_TYPE_Q4_0:
            if (K >= 512 && (K % 512) == 0) {
                kern  = bctx->k_mul_mat_q4_0_vec8;
                k_arg = (uint32_t)K;
            } else if (K >= 256 && (K % 256) == 0) {
                kern  = bctx->k_mul_mat_q4_0_vec4;
                k_arg = (uint32_t)K;
            } else {
                kern = bctx->k_mul_mat_q4_0;
            }
            break;
        case GGML_TYPE_Q4_K:
            if (K >= 1024 && (K % 1024) == 0) {
                kern = bctx->k_mul_mat_q4_k_vec2;
            } else {
                kern = bctx->k_mul_mat_q4_k_vec;
            }
            k_arg = (uint32_t)K;
            break;
        case GGML_TYPE_Q6_K:
            if (K >= 1024 && (K % 1024) == 0) {
                kern = bctx->k_mul_mat_q6_k_vec2;
            } else {
                kern = bctx->k_mul_mat_q6_k_vec;
            }
            k_arg = (uint32_t)K;
            break;
        default:
            return GGML_STATUS_FAILED;
    }

    const uint64_t base_a = tensor_va(src0);
    const uint64_t base_b = tensor_va(src1);
    const uint64_t base_c = tensor_va(dst);

    const bool can_3d_base =
        r2 >= 1 && r2 <= 65535 &&
        src1->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX &&
        src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;
    const bool can_3d = can_3d_base && N <= 65535;

    const uint32_t r2_recip = (r2 <= 1) ? 0u : (uint32_t)((0x100000000ULL + (uint64_t)r2 - 1ULL) / (uint64_t)r2);

    const bool can_wmma_lg =
        (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) &&
        N >= 128 &&
        ((M + 127) / 128) * ((N + 127) / 128) * src1->ne[2] >= 32 &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 128u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 128u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 128u);
    const bool is_new_quant_wmma =
        (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) &&
        (can_wmma_lg || (
            ((uint64_t)M * src0->nb[1] <= (uint64_t)UINT32_MAX) &&
            ((uint64_t)N * src1->nb[1] <= (uint64_t)UINT32_MAX) &&
            ((uint64_t)N * dst->nb[1]  <= (uint64_t)UINT32_MAX)));
    if ((src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_F16 || is_new_quant_wmma) &&
        N >= 16 &&
        K >= 32 && (K % 32) == 0 &&
        can_3d &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 64u)) {
        spasm_kernel * wmma_kern = NULL;
        if (can_wmma_lg) {
            wmma_kern = (src0->type == GGML_TYPE_Q8_0) ? bctx->k_mul_mat_q8_0_wmma_lg
                      : (src0->type == GGML_TYPE_Q4_0) ? bctx->k_mul_mat_q4_0_wmma_lg
                      : (src0->type == GGML_TYPE_Q4_K) ? bctx->k_mul_mat_q4_k_wmma_lg
                                                       : bctx->k_mul_mat_q6_k_wmma_lg;
        } else if (src0->type == GGML_TYPE_Q8_0) {
            wmma_kern = bctx->k_mul_mat_q8_0_wmma;
        } else if (src0->type == GGML_TYPE_F16) {
            wmma_kern = bctx->k_mul_mat_f16_wmma;
        } else if (src0->type == GGML_TYPE_Q4_0) {
            wmma_kern = bctx->k_mul_mat_q4_0_wmma;
        } else if (src0->type == GGML_TYPE_Q4_K) {
            wmma_kern = bctx->k_mul_mat_q4_k_wmma;
        } else {
            wmma_kern = bctx->k_mul_mat_q6_k_wmma;
        }
        const uint32_t wmma_wg  = can_wmma_lg ? 256u : 128u;
        const uint32_t wmma_gx  = can_wmma_lg
            ? (((uint32_t)M + 127u) / 128u) * 256u
            : (((uint32_t)M + 63u) / 64u) * 128u;
        const uint32_t wmma_gy  = can_wmma_lg
            ? ((uint32_t)N + 127u) / 128u
            : ((uint32_t)N + 63u) / 64u;
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            struct ka_mul_mat ka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_b    = base_b + (uint64_t)i3  * src1->nb[3],
                .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                .k        = (uint32_t)(K / 32),
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb11     = (uint32_t)src1->nb[1],
                .nb12     = (uint32_t)src1->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)N,
            };
            enum ggml_status st = dispatch_async(
                bctx, wmma_kern,
                wmma_gx, wmma_gy, (uint32_t)src1->ne[2],
                (uint16_t)wmma_wg, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* Fast 4-row/wave F16/BF16 GEMV for ANY K % 8 == 0 (handles K=2880, 4096, 2816, 2304, ...) */
    if (can_3d && (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        K >= 8 && (K % 8) == 0) {
        spasm_kernel * b16_kern = (src0->type == GGML_TYPE_F16)
            ? bctx->k_mul_mat_f16_vec4
            : bctx->k_mul_mat_bf16_vec4;
        const uint32_t gx = (((uint32_t)M + 3u) / 4u) * 32u;
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            struct ka_mul_mat ka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_b    = base_b + (uint64_t)i3  * src1->nb[3],
                .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                .k        = (uint32_t)K,
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb11     = (uint32_t)src1->nb[1],
                .nb12     = (uint32_t)src1->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)N,
            };
            enum ggml_status st = dispatch_async(
                bctx, b16_kern,
                gx, (uint32_t)N, (uint32_t)src1->ne[2],
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* Pre-quantized Q8_1 multi-column GEMV/MMVQ path for small N (1..15) and general Q5_0/Q5_K/IQ4_NL/IQ4_XS/MXFP4/NVFP4 */
    spasm_kernel * q8_1_kern = NULL;
    const bool is_m3_q8_1 =
        (src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_Q5_K ||
         src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS ||
         src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4);
    if (can_3d && is_m3_q8_1) {
        if (src0->type == GGML_TYPE_Q5_0) {
            q8_1_kern = bctx->k_mul_mat_q5_0_q8_1;
        } else if (src0->type == GGML_TYPE_Q5_K) {
            q8_1_kern = bctx->k_mul_mat_q5_k_q8_1;
        } else if (src0->type == GGML_TYPE_IQ4_NL) {
            q8_1_kern = bctx->k_mul_mat_iq4_nl_q8_1;
        } else if (src0->type == GGML_TYPE_IQ4_XS) {
            q8_1_kern = bctx->k_mul_mat_iq4_xs_q8_1;
        } else if (src0->type == GGML_TYPE_NVFP4) {
            q8_1_kern = bctx->k_mul_mat_nvfp4_q8_1;
        } else {
            q8_1_kern = bctx->k_mul_mat_mxfp4_q8_1;
        }
    } else if (can_3d && N >= 1 && N <= 15) {
        if (src0->type == GGML_TYPE_Q4_K) {
            q8_1_kern = (N == 1 || (K % 1024) != 0) ? bctx->k_mul_mat_q4_k_q8_1_v1 : bctx->k_mul_mat_q4_k_q8_1;
        } else if (src0->type == GGML_TYPE_Q6_K) {
            q8_1_kern = (N == 1 || (K % 1024) != 0) ? bctx->k_mul_mat_q6_k_q8_1_v1 : bctx->k_mul_mat_q6_k_q8_1;
        } else if (src0->type == GGML_TYPE_Q4_0 && K >= 1024 && (K % 1024) == 0) {
            q8_1_kern = (N == 1) ? bctx->k_mul_mat_q4_0_q8_1_v1 : bctx->k_mul_mat_q4_0_q8_1;
        } else if (src0->type == GGML_TYPE_Q8_0 && N >= 2 && K >= 512 && (K % 512) == 0) {
            q8_1_kern = bctx->k_mul_mat_q8_0_q8_1;
        }
    }
    if (q8_1_kern != NULL) {
        const size_t total_cols = (size_t)src1->ne[2] * (size_t)N;
        const size_t qs_bytes   = total_cols * (size_t)K;
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = total_cols * (size_t)(K / 32) * 8u;
        const size_t need_bytes = ds_off + ds_bytes;
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
            const uint64_t ptr_qs = bctx->q8_1_scratch_va;
            const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
            const uint32_t n_blks = (uint32_t)(K / 32);
            const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
            const bool can_cache  = (src1->ne[3] == 1);
            const bool cache_hit  = can_cache && bctx->q8_1_valid &&
                bctx->q8_1_src_lo == base_b &&
                bctx->q8_1_k      == (uint32_t)K &&
                bctx->q8_1_n      == (uint32_t)N &&
                bctx->q8_1_ne12   == (uint32_t)src1->ne[2] &&
                bctx->q8_1_nb11   == (uint32_t)src1->nb[1] &&
                bctx->q8_1_nb12   == (uint32_t)src1->nb[2];
            for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                const int64_t i03 = i3 / r3;
                if (!cache_hit) {
                    struct ka_quantize_q8_1 qka = {
                        .ptr_src = base_b + (uint64_t)i3 * src1->nb[3],
                        .ptr_qs  = ptr_qs,
                        .ptr_ds  = ptr_ds,
                        .n_blks  = n_blks,
                        .nb11    = (uint32_t)src1->nb[1],
                        .nb12    = (uint32_t)src1->nb[2],
                        .n_cols  = (uint32_t)N,
                        .k_bytes = (uint32_t)K,
                        .pad     = 0u,
                    };
                    /* Ensure no prior concurrent matmul is still reading q8_1_scratch */
                    bctx->next_no_barrier = false;
                    enum ggml_status st = dispatch_async(
                        bctx, bctx->k_quantize_q8_1,
                        q_gx, (uint32_t)N, (uint32_t)src1->ne[2],
                        128u, 1u, 1u,
                        0u, &qka, sizeof(qka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        bctx->q8_1_valid = false;
                        return st;
                    }
                    if (can_cache) {
                        uint64_t span = (uint64_t)ggml_nbytes(src1);
                        if (src1->ne[1] > 1) {
                            uint64_t s1 = (uint64_t)(src1->ne[1] - 1) * (uint64_t)src1->nb[1] + (uint64_t)K * 4u;
                            if (s1 > span) span = s1;
                        }
                        if (src1->ne[2] > 1) {
                            uint64_t s2 = (uint64_t)(src1->ne[2] - 1) * (uint64_t)src1->nb[2] + (uint64_t)K * 4u;
                            if (s2 > span) span = s2;
                        }
                        bctx->q8_1_valid  = true;
                        bctx->q8_1_src_lo = base_b;
                        bctx->q8_1_src_hi = base_b + span;
                        bctx->q8_1_k      = (uint32_t)K;
                        bctx->q8_1_n      = (uint32_t)N;
                        bctx->q8_1_ne12   = (uint32_t)src1->ne[2];
                        bctx->q8_1_nb11   = (uint32_t)src1->nb[1];
                        bctx->q8_1_nb12   = (uint32_t)src1->nb[2];
                    } else {
                        bctx->q8_1_valid = false;
                    }
                }
                struct ka_mul_mat_q8_1 mka = {
                    .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                    .ptr_qs   = ptr_qs,
                    .ptr_ds   = ptr_ds,
                    .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                    .k        = (uint32_t)K,
                    .nb01     = (uint32_t)src0->nb[1],
                    .nb02     = (uint32_t)src0->nb[2],
                    .nb1      = (uint32_t)dst->nb[1],
                    .nb2      = (uint32_t)dst->nb[2],
                    .r2_shift = r2_recip,
                    .m        = (uint32_t)M,
                    .n        = (uint32_t)N,
                };
                const bool is_v1_layout = is_m3_q8_1 ||
                    q8_1_kern == bctx->k_mul_mat_q4_k_q8_1_v1 ||
                    q8_1_kern == bctx->k_mul_mat_q6_k_q8_1_v1 ||
                    q8_1_kern == bctx->k_mul_mat_q4_0_q8_1_v1;
                const uint32_t mm_gx_k = is_v1_layout ? ((((uint32_t)M + 3u) / 4u) * 32u) : ((((uint32_t)M + 15u) / 16u) * 256u);
                const uint32_t mm_wg_k = is_v1_layout ? 32u : 256u;
                const uint32_t mm_gy   = is_v1_layout ? (uint32_t)N : (((uint32_t)N + 7u) / 8u);
                enum ggml_status st = dispatch_async(
                    bctx, q8_1_kern,
                    mm_gx_k, mm_gy, (uint32_t)src1->ne[2],
                    mm_wg_k, 1u, 1u,
                    0u, &mka, sizeof(mka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    const bool is_q8_vec  = (kern == bctx->k_mul_mat_q8_0_vec);
    const bool is_vec8    = (kern == bctx->k_mul_mat_q8_0_vec4 || kern == bctx->k_mul_mat_q4_0_vec4 || kern == bctx->k_mul_mat_q4_0_vec8 || kern == bctx->k_mul_mat_q4_k_vec);
    const bool is_vec4    = (kern == bctx->k_mul_mat_q6_k_vec || kern == bctx->k_mul_mat_q4_k_vec2 || kern == bctx->k_mul_mat_q6_k_vec2);
    const bool is_f32_v4  = (kern == bctx->k_mul_mat_f32_vec4);
    const uint32_t wg_x   = is_q8_vec ? 128u : (is_f32_v4 ? 64u : 32u);
    const uint32_t grid_x = is_q8_vec  ? (((uint32_t)M + 7u) / 8u) * 128u
                          : is_vec8    ? (((uint32_t)M + 7u) / 8u) * 32u
                          : is_vec4    ? (((uint32_t)M + 3u) / 4u) * 32u
                          : is_f32_v4  ? (((uint32_t)M + 7u) / 8u) * 64u
                                       : (uint32_t)M * 32u;

    if (can_3d_base) {
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                const int64_t chunk_n = (N - n0 > 65535) ? 65535 : (N - n0);
                struct ka_mul_mat ka = {
                    .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                    .ptr_b    = base_b + (uint64_t)n0  * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                    .ptr_c    = base_c + (uint64_t)n0  * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                    .k        = k_arg,
                    .nb01     = (uint32_t)src0->nb[1],
                    .nb02     = (uint32_t)src0->nb[2],
                    .nb11     = (uint32_t)src1->nb[1],
                    .nb12     = (uint32_t)src1->nb[2],
                    .nb1      = (uint32_t)dst->nb[1],
                    .nb2      = (uint32_t)dst->nb[2],
                    .r2_shift = r2_recip,
                    .m        = (uint32_t)M,
                    .n        = (uint32_t)chunk_n,
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
                    wg_x, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
        const int64_t i03 = i3 / r3;
        for (int64_t i2 = 0; i2 < src1->ne[2]; i2++) {
            const int64_t i02 = i2 / r2;
            const uint64_t slice_a = base_a + (uint64_t)i02 * src0->nb[2] + (uint64_t)i03 * src0->nb[3];
            for (int64_t i1 = 0; i1 < N; i1++) {
                struct ka_mul_mat ka = {
                    .ptr_a    = slice_a,
                    .ptr_b    = base_b + (uint64_t)i1 * src1->nb[1] + (uint64_t)i2 * src1->nb[2] + (uint64_t)i3 * src1->nb[3],
                    .ptr_c    = base_c + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .k        = k_arg,
                    .nb01     = (uint32_t)src0->nb[1],
                    .nb02     = 0u,
                    .nb11     = 0u,
                    .nb12     = 0u,
                    .nb1      = 0u,
                    .nb2      = 0u,
                    .r2_shift = 0u,
                    .m        = (uint32_t)M,
                    .n        = 1u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, 1u, 1u,
                    wg_x, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_binary_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    /* Fast path: identical shape and all contiguous */
    if (ggml_are_same_shape(src0, src1) &&
        ggml_is_contiguous(src0) &&
        ggml_is_contiguous(src1) &&
        ggml_is_contiguous(dst) &&
        n_elem <= (int64_t)UINT32_MAX) {
        struct ka_binary ka = {
            .ptr_a = tensor_va(src0),
            .ptr_b = tensor_va(src1),
            .ptr_c = tensor_va(dst),
            .n     = (uint32_t)n_elem,
            .nb_a  = (uint32_t)sizeof(float),
            .nb_b  = (uint32_t)sizeof(float),
            .nb_c  = (uint32_t)sizeof(float),
            .nb_a1 = 0u,
            .nb_b1 = 0u,
            .nb_c1 = 0u,
            .nb_a2 = 0u,
            .nb_b2 = 0u,
            .nb_c2 = 0u,
        };
        return dispatch_async(
            bctx, kern,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    /* General row-wise path with 3D grid batching across ne[1] and ne[2] */
    const uint64_t base_a = tensor_va(src0);
    const uint64_t base_b = tensor_va(src1);
    const uint64_t base_c = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const uint32_t nb_b0  = (src1->ne[0] == 1) ? 0u : (uint32_t)src1->nb[0];
    const uint32_t grid_x = align_up_u32(ne0, 64u);
    const bool can_2d_y =
        dst->ne[1] <= 65535 &&
        (src1->ne[1] == 1 || src1->ne[1] == dst->ne[1]) &&
        src0->nb[1] <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX;
    const bool can_3d_yz =
        can_2d_y &&
        dst->ne[2] <= 65535 &&
        (src1->ne[2] == 1 || src1->ne[2] == dst->ne[2]) &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t i13 = i3 % src1->ne[3];
        if (can_3d_yz) {
            struct ka_binary ka = {
                .ptr_a = base_a + (uint64_t)i3  * src0->nb[3],
                .ptr_b = base_b + (uint64_t)i13 * src1->nb[3],
                .ptr_c = base_c + (uint64_t)i3  * dst->nb[3],
                .n     = ne0,
                .nb_a  = (uint32_t)src0->nb[0],
                .nb_b  = nb_b0,
                .nb_c  = (uint32_t)dst->nb[0],
                .nb_a1 = (uint32_t)src0->nb[1],
                .nb_b1 = (src1->ne[1] == 1) ? 0u : (uint32_t)src1->nb[1],
                .nb_c1 = (uint32_t)dst->nb[1],
                .nb_a2 = (uint32_t)src0->nb[2],
                .nb_b2 = (src1->ne[2] == 1) ? 0u : (uint32_t)src1->nb[2],
                .nb_c2 = (uint32_t)dst->nb[2],
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                grid_x, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            const int64_t i12 = i2 % src1->ne[2];
            if (can_2d_y) {
                struct ka_binary ka = {
                    .ptr_a = base_a + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                    .ptr_b = base_b + (uint64_t)i12 * src1->nb[2] + (uint64_t)i13 * src1->nb[3],
                    .ptr_c = base_c + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                    .n     = ne0,
                    .nb_a  = (uint32_t)src0->nb[0],
                    .nb_b  = nb_b0,
                    .nb_c  = (uint32_t)dst->nb[0],
                    .nb_a1 = (uint32_t)src0->nb[1],
                    .nb_b1 = (src1->ne[1] == 1) ? 0u : (uint32_t)src1->nb[1],
                    .nb_c1 = (uint32_t)dst->nb[1],
                    .nb_a2 = 0u,
                    .nb_b2 = 0u,
                    .nb_c2 = 0u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, (uint32_t)dst->ne[1], 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                continue;
            }
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                const int64_t i11 = i1 % src1->ne[1];
                struct ka_binary ka = {
                    .ptr_a = base_a + (uint64_t)i1  * src0->nb[1] + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                    .ptr_b = base_b + (uint64_t)i11 * src1->nb[1] + (uint64_t)i12 * src1->nb[2] + (uint64_t)i13 * src1->nb[3],
                    .ptr_c = base_c + (uint64_t)i1  * dst->nb[1]  + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                    .n     = ne0,
                    .nb_a  = (uint32_t)src0->nb[0],
                    .nb_b  = nb_b0,
                    .nb_c  = (uint32_t)dst->nb[0],
                    .nb_a1 = 0u,
                    .nb_b1 = 0u,
                    .nb_c1 = 0u,
                    .nb_a2 = 0u,
                    .nb_b2 = 0u,
                    .nb_c2 = 0u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_unary_2p_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float p0 = 0.0f;
    float p1 = 0.0f;
    memcpy(&p0, (const char *)dst->op_params + 0, sizeof(float));
    memcpy(&p1, (const char *)dst->op_params + 4, sizeof(float));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && n_elem <= (int64_t)UINT32_MAX) {
        struct ka_clamp ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .src_nb0 = (uint32_t)sizeof(float),
            .dst_nb0 = (uint32_t)sizeof(float),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .min_val = p0,
            .max_val = p1,
            .pad     = {0, 0, 0},
        };
        return dispatch_async(
            bctx, kern,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const uint32_t gx     = align_up_u32(ne0, 64u);
    const bool can_3d =
        dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_3d) {
            struct ka_clamp ka = {
                .ptr_src = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i3 * dst->nb[3],
                .n       = ne0,
                .src_nb0 = (uint32_t)src0->nb[0],
                .dst_nb0 = (uint32_t)dst->nb[0],
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .src_nb2 = (uint32_t)src0->nb[2],
                .dst_nb2 = (uint32_t)dst->nb[2],
                .min_val = p0,
                .max_val = p1,
                .pad     = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                gx, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                struct ka_clamp ka = {
                    .ptr_src = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .n       = ne0,
                    .src_nb0 = (uint32_t)src0->nb[0],
                    .dst_nb0 = (uint32_t)dst->nb[0],
                    .src_nb1 = 0u,
                    .dst_nb1 = 0u,
                    .src_nb2 = 0u,
                    .dst_nb2 = 0u,
                    .min_val = p0,
                    .max_val = p1,
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    gx, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_scale_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_unary_2p_f32(bctx, dst, bctx->k_scale_f32);
}

static enum ggml_status dispatch_cpy_like_3d(
    struct spasm_ggml_backend_ctx * bctx,
    spasm_kernel * kern,
    uint64_t base_s,
    uint64_t base_d,
    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
    uint64_t s_nb0, uint64_t s_nb1, uint64_t s_nb2, uint64_t s_nb3,
    uint64_t d_nb0, uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3
) {
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return GGML_STATUS_SUCCESS;
    }

    /* Coalesced 32x32 LDS-tiled transpose fast-path (e.g. CONCAT/CONT of transposed F32/I32 views) */
    if (kern == bctx->k_cpy_f32_f32 &&
        s_nb0 != 4u && s_nb1 == 4u && d_nb0 == 4u &&
        ne0 >= 8 && ne1 >= 8 &&
        ((ne1 + 31) / 32) <= 65535 &&
        s_nb0 <= (uint64_t)UINT32_MAX &&
        s_nb2 <= (uint64_t)UINT32_MAX &&
        d_nb1 <= (uint64_t)UINT32_MAX &&
        d_nb2 <= (uint64_t)UINT32_MAX) {
        const uint32_t gx = (((uint32_t)ne0 + 31u) / 32u) * 128u;
        const uint32_t gy = ((uint32_t)ne1 + 31u) / 32u;
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            for (int64_t i2 = 0; i2 < ne2; i2 += 65535) {
                const uint32_t chunk_z = (uint32_t)((ne2 - i2 > 65535) ? 65535 : (ne2 - i2));
                struct ka_transpose ka = {
                    .ptr_src = base_s + (uint64_t)i2 * s_nb2 + (uint64_t)i3 * s_nb3,
                    .ptr_dst = base_d + (uint64_t)i2 * d_nb2 + (uint64_t)i3 * d_nb3,
                    .ne0     = (uint32_t)ne0,
                    .ne1     = (uint32_t)ne1,
                    .src_nb0 = (uint32_t)s_nb0,
                    .src_nb2 = (uint32_t)s_nb2,
                    .dst_nb1 = (uint32_t)d_nb1,
                    .dst_nb2 = (uint32_t)d_nb2,
                    .pad     = {0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_transpose_f32,
                    gx, gy, chunk_z,
                    128u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    const bool is_q8_blk =
        (kern == bctx->k_cpy_f32_q8_0) ||
        (kern == bctx->k_cpy_q8_0_f32) ||
        (kern == bctx->k_cpy_q8_0_q8_0);
    const uint32_t grid_x = is_q8_blk
        ? ((((uint32_t)ne0 + 15u) / 16u) * 64u)
        : align_up_u32((uint32_t)ne0, 64u);
    const bool can_3d_chunk =
        ne1 <= 65535 &&
        s_nb1 <= (uint64_t)UINT32_MAX &&
        s_nb2 <= (uint64_t)UINT32_MAX &&
        d_nb1 <= (uint64_t)UINT32_MAX &&
        d_nb2 <= (uint64_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        if (can_3d_chunk) {
            for (int64_t i2 = 0; i2 < ne2; i2 += 65535) {
                const uint32_t chunk_z = (uint32_t)((ne2 - i2 > 65535) ? 65535 : (ne2 - i2));
                struct ka_cpy ka = {
                    .ptr_src = base_s + (uint64_t)i2 * s_nb2 + (uint64_t)i3 * s_nb3,
                    .ptr_dst = base_d + (uint64_t)i2 * d_nb2 + (uint64_t)i3 * d_nb3,
                    .n       = (uint32_t)ne0,
                    .src_nb0 = (uint32_t)s_nb0,
                    .dst_nb0 = (uint32_t)d_nb0,
                    .src_nb1 = (uint32_t)s_nb1,
                    .dst_nb1 = (uint32_t)d_nb1,
                    .src_nb2 = (uint32_t)s_nb2,
                    .dst_nb2 = (uint32_t)d_nb2,
                    .pad     = {0, 0, 0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, (uint32_t)ne1, chunk_z,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = 0; i1 < ne1; i1++) {
                struct ka_cpy ka = {
                    .ptr_src = base_s + (uint64_t)i1 * s_nb1 + (uint64_t)i2 * s_nb2 + (uint64_t)i3 * s_nb3,
                    .ptr_dst = base_d + (uint64_t)i1 * d_nb1 + (uint64_t)i2 * d_nb2 + (uint64_t)i3 * d_nb3,
                    .n       = (uint32_t)ne0,
                    .src_nb0 = (uint32_t)s_nb0,
                    .dst_nb0 = (uint32_t)d_nb0,
                    .src_nb1 = 0u,
                    .dst_nb1 = 0u,
                    .src_nb2 = 0u,
                    .dst_nb2 = 0u,
                    .pad     = {0, 0, 0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_unary_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && n_elem <= (int64_t)UINT32_MAX) {
        struct ka_cpy ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .src_nb0 = (uint32_t)sizeof(float),
            .dst_nb0 = (uint32_t)sizeof(float),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .pad     = {0, 0, 0, 0, 0},
        };
        return dispatch_async(
            bctx, kern,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    return dispatch_cpy_like_3d(
        bctx, kern,
        tensor_va(src0), tensor_va(dst),
        dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3]
    );
}

static enum ggml_status op_concat(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t dim = ((const int32_t *)dst->op_params)[0];
    if (dim < 0 || dim > 3) {
        return GGML_STATUS_FAILED;
    }

    const uint64_t base_d = tensor_va(dst);
    if (dim <= 2 &&
        dst->ne[3] == 1 &&
        dst->ne[0] > 0 && dst->ne[0] <= (int64_t)UINT32_MAX &&
        dst->ne[1] > 0 && dst->ne[1] <= 65535 &&
        dst->ne[2] > 0 && dst->ne[2] <= 65535 &&
        src0->nb[0] <= (size_t)UINT32_MAX && src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[0] <= (size_t)UINT32_MAX && src1->nb[1] <= (size_t)UINT32_MAX && src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[0]  <= (size_t)UINT32_MAX && dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX) {
        struct ka_concat ka = {
            .ptr_a = tensor_va(src0),
            .ptr_b = tensor_va(src1),
            .ptr_d = base_d,
            .ne0   = (uint32_t)dst->ne[0],
            .split = (uint32_t)src0->ne[dim],
            .dim   = (uint32_t)dim,
            .a_nb0 = (uint32_t)src0->nb[0],
            .a_nb1 = (uint32_t)src0->nb[1],
            .a_nb2 = (uint32_t)src0->nb[2],
            .b_nb0 = (uint32_t)src1->nb[0],
            .b_nb1 = (uint32_t)src1->nb[1],
            .b_nb2 = (uint32_t)src1->nb[2],
            .d_nb0 = (uint32_t)dst->nb[0],
            .d_nb1 = (uint32_t)dst->nb[1],
            .d_nb2 = (uint32_t)dst->nb[2],
            .pad   = {0u, 0u},
        };
        return dispatch_async(
            bctx, bctx->k_concat_f32,
            align_up_u32((uint32_t)dst->ne[0], 64u), (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    enum ggml_status st = dispatch_cpy_like_3d(
        bctx, bctx->k_cpy_f32_f32,
        tensor_va(src0), base_d,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3]
    );
    if (st != GGML_STATUS_SUCCESS) {
        return st;
    }

    const uint64_t base_d1 = base_d + (uint64_t)src0->ne[dim] * dst->nb[dim];
    return dispatch_cpy_like_3d(
        bctx, bctx->k_cpy_f32_f32,
        tensor_va(src1), base_d1,
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
        dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3]
    );
}

static enum ggml_status op_cpy(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    spasm_kernel * kern = NULL;
    bool is_q8 = false;
    if ((src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) ||
        (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_I32)) {
        kern = bctx->k_cpy_f32_f32;
    } else if (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32) {
        kern = bctx->k_cpy_i32_f32;
    } else if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) {
        kern = bctx->k_cpy_f32_f16;
    } else if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        kern = bctx->k_cpy_f16_f32;
    } else if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_Q8_0) {
        kern = bctx->k_cpy_f32_q8_0;
        is_q8 = true;
    } else if (src0->type == GGML_TYPE_Q8_0 && dst->type == GGML_TYPE_F32) {
        kern = bctx->k_cpy_q8_0_f32;
        is_q8 = true;
    } else if (src0->type == GGML_TYPE_Q8_0 && dst->type == GGML_TYPE_Q8_0) {
        kern = bctx->k_cpy_q8_0_q8_0;
        is_q8 = true;
    } else {
        return GGML_STATUS_FAILED;
    }

    /* Fast path: both contiguous (also handles reshaped CPY; note nb[0] may exceed type_size when ne[0]==1) */
    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        const uint32_t n_units = is_q8 ? (uint32_t)(n_elem / 32) : (uint32_t)n_elem;
        const uint32_t gx = is_q8 ? (((n_units + 15u) / 16u) * 64u) : align_up_u32(n_units, 64u);
        struct ka_cpy ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = n_units,
            .src_nb0 = (uint32_t)ggml_type_size(src0->type),
            .dst_nb0 = (uint32_t)ggml_type_size(dst->type),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .pad     = {0, 0, 0, 0, 0},
        };
        return dispatch_async(
            bctx, kern,
            gx, 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    /* 3D-batched strided copy: handles same-shape non-contiguous AND reshaped CONT/CPY into contiguous dst */
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const int64_t  ne0    = src0->ne[0];
    const int64_t  ne1    = src0->ne[1];
    const int64_t  ne2    = src0->ne[2];
    const int64_t  ne3    = src0->ne[3];

    uint64_t d_nb0, d_nb1, d_nb2, d_nb3;
    if (ggml_is_contiguous(dst)) {
        d_nb0 = (uint64_t)ggml_type_size(dst->type);
        d_nb1 = (uint64_t)ggml_row_size(dst->type, ne0);
        d_nb2 = d_nb1 * (uint64_t)ne1;
        d_nb3 = d_nb2 * (uint64_t)ne2;
    } else {
        d_nb0 = (uint64_t)dst->nb[0];
        d_nb1 = (uint64_t)dst->nb[1];
        d_nb2 = (uint64_t)dst->nb[2];
        d_nb3 = (uint64_t)dst->nb[3];
    }

    return dispatch_cpy_like_3d(
        bctx, kern,
        base_s, base_d,
        is_q8 ? (ne0 / 32) : ne0, ne1, ne2, ne3,
        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        d_nb0, d_nb1, d_nb2, d_nb3
    );
}

static enum ggml_status op_norm_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const uint32_t ne00     = (uint32_t)src0->ne[0];
    const uint32_t nrows    = (uint32_t)src0->ne[1];
    const float    inv_ne00 = 1.0f / (float)ne00;
    const uint64_t base_s   = tensor_va(src0);
    const uint64_t base_d   = tensor_va(dst);

    const bool can_2d =
        src0->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    const bool use_rms_w32 = (kern == bctx->k_rms_norm_f32 && ne00 <= 4096u);
    spasm_kernel * dispatch_kern = use_rms_w32 ? bctx->k_rms_norm_f32_w32 : kern;
    const uint32_t wg_x = use_rms_w32 ? 128u : ((kern == bctx->k_rms_norm_f32) ? 256u : 32u);
    const uint32_t gx   = use_rms_w32 ? (((nrows + 3u) / 4u) * 128u) : (nrows * wg_x);

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d) {
            struct ka_rms_norm ka = {
                .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                .ne00     = ne00,
                .eps      = eps,
                .src_nb1  = (uint32_t)src0->nb[1],
                .dst_nb1  = (uint32_t)dst->nb[1],
                .inv_ne00 = inv_ne00,
                .src_nb2  = (uint32_t)src0->nb[2],
                .dst_nb2  = (uint32_t)dst->nb[2],
                .pad      = nrows,
            };
            enum ggml_status st = dispatch_async(
                bctx, dispatch_kern,
                gx, (uint32_t)src0->ne[2], 1u,
                (uint16_t)wg_x, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            struct ka_rms_norm ka = {
                .ptr_src  = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst  = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne00     = ne00,
                .eps      = eps,
                .src_nb1  = (uint32_t)src0->nb[1],
                .dst_nb1  = (uint32_t)dst->nb[1],
                .inv_ne00 = inv_ne00,
                .src_nb2  = 0u,
                .dst_nb2  = 0u,
                .pad      = nrows,
            };
            enum ggml_status st = dispatch_async(
                bctx, dispatch_kern,
                gx, 1u, 1u,
                (uint16_t)wg_x, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_rms_norm_mul(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * norm_node,
    const struct ggml_tensor * w,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = norm_node->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const uint32_t ne00     = (uint32_t)src0->ne[0];
    const uint32_t nrows    = (uint32_t)src0->ne[1];
    const float    inv_ne00 = 1.0f / (float)ne00;
    const uint64_t base_s   = tensor_va(src0);
    const uint64_t base_w   = tensor_va(w);
    const uint64_t base_d   = tensor_va(dst);

    const bool can_2d =
        src0->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d) {
            struct ka_rms_norm_mul ka = {
                .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_w    = base_w,
                .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                .ne00     = ne00,
                .eps      = eps,
                .src_nb1  = (uint32_t)src0->nb[1],
                .dst_nb1  = (uint32_t)dst->nb[1],
                .inv_ne00 = inv_ne00,
                .src_nb2  = (uint32_t)src0->nb[2],
                .dst_nb2  = (uint32_t)dst->nb[2],
                .pad      = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_rms_norm_mul_f32,
                nrows * 256u, (uint32_t)src0->ne[2], 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            struct ka_rms_norm_mul ka = {
                .ptr_src  = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_w    = base_w,
                .ptr_dst  = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne00     = ne00,
                .eps      = eps,
                .src_nb1  = (uint32_t)src0->nb[1],
                .dst_nb1  = (uint32_t)dst->nb[1],
                .inv_ne00 = inv_ne00,
                .src_nb2  = 0u,
                .dst_nb2  = 0u,
                .pad      = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_rms_norm_mul_f32,
                nrows * 256u, 1u, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_add_rms_norm_mul(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * add_node,
    const struct ggml_tensor * norm_node,
    const struct ggml_tensor * w,
    struct ggml_tensor * norm_dst
) {
    const struct ggml_tensor * src_a = add_node->src[0];
    const struct ggml_tensor * src_b = add_node->src[1];
    if (ggml_nelements(norm_dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const uint32_t ne00     = (uint32_t)add_node->ne[0];
    const uint32_t nrows    = (uint32_t)add_node->ne[1];
    const float    inv_ne00 = 1.0f / (float)ne00;
    const uint64_t base_a   = tensor_va(src_a);
    const uint64_t base_b   = tensor_va(src_b);
    const uint64_t base_ao  = tensor_va(add_node);
    const uint64_t base_w   = tensor_va(w);
    const uint64_t base_no  = tensor_va(norm_dst);

    const bool can_2d =
        add_node->ne[2] <= 65535 &&
        add_node->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < add_node->ne[3]; i3++) {
        const uint64_t off3 = (uint64_t)i3 * add_node->nb[3];
        if (can_2d) {
            struct ka_add_rms_norm_mul ka = {
                .ptr_a        = base_a  + off3,
                .ptr_b        = base_b  + off3,
                .ptr_add_out  = base_ao + off3,
                .ptr_w        = base_w,
                .ptr_norm_out = base_no + off3,
                .ne00         = ne00,
                .eps          = eps,
                .inv_ne00     = inv_ne00,
                .nb1          = (uint32_t)add_node->nb[1],
                .nb2          = (uint32_t)add_node->nb[2],
                .pad          = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_add_rms_norm_mul_f32,
                nrows * 256u, (uint32_t)add_node->ne[2], 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < add_node->ne[2]; i2++) {
            const uint64_t off23 = off3 + (uint64_t)i2 * add_node->nb[2];
            struct ka_add_rms_norm_mul ka = {
                .ptr_a        = base_a  + off23,
                .ptr_b        = base_b  + off23,
                .ptr_add_out  = base_ao + off23,
                .ptr_w        = base_w,
                .ptr_norm_out = base_no + off23,
                .ne00         = ne00,
                .eps          = eps,
                .inv_ne00     = inv_ne00,
                .nb1          = (uint32_t)add_node->nb[1],
                .nb2          = 0u,
                .pad          = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_add_rms_norm_mul_f32,
                nrows * 256u, 1u, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_soft_max(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * src2 = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    (const char *)dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const char *)dst->op_params + 4, sizeof(float));

    const uint32_t n_head      = (uint32_t)src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t)floor(log2((double)n_head));
    const float m0 = powf(2.0f, -(max_bias)        / (float)n_head_log2);
    const float m1 = powf(2.0f, -(max_bias * 0.5f) / (float)n_head_log2);

    uint32_t flags = 0u;
    if (src1 != NULL) {
        flags |= 1u;
        if (src1->type == GGML_TYPE_F16) {
            flags |= 2u;
        }
    }
    if (src2 != NULL) {
        flags |= 4u;
    }

    const uint32_t ne00   = (uint32_t)src0->ne[0];
    const uint32_t nrows  = (uint32_t)src0->ne[1];
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_m = src1 ? tensor_va(src1) : 0u;
    const uint64_t base_d = tensor_va(dst);
    const uint64_t base_k = src2 ? tensor_va(src2) : 0u;
    const int64_t  ne12   = src1 ? src1->ne[2] : 1;
    const int64_t  ne13   = src1 ? src1->ne[3] : 1;

    const bool can_2d =
        max_bias == 0.0f &&
        src0->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        (!src1 || ((src1->ne[2] == 1 || src1->ne[2] == src0->ne[2]) && src1->nb[2] <= (size_t)UINT32_MAX));

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d) {
            uint64_t ptr_mask = src1 ? (base_m + (uint64_t)(i3 % ne13) * src1->nb[3]) : 0u;
            struct ka_soft_max ka = {
                .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_mask = ptr_mask,
                .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                .ptr_sink = base_k,
                .ne00     = ne00,
                .scale    = scale,
                .slope    = 1.0f,
                .flags    = flags,
                .src_nb1  = (uint32_t)src0->nb[1],
                .mask_nb1 = src1 ? (uint32_t)src1->nb[1] : 0u,
                .dst_nb1  = (uint32_t)dst->nb[1],
                .src_nb2  = (uint32_t)src0->nb[2],
                .mask_nb2 = (src1 && src1->ne[2] > 1) ? (uint32_t)src1->nb[2] : 0u,
                .dst_nb2  = (uint32_t)dst->nb[2],
                .sink_nb0 = src2 ? (uint32_t)sizeof(float) : 0u,
                .pad      = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_soft_max_f32,
                nrows * 32u, (uint32_t)src0->ne[2], 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            float slope = 1.0f;
            if (max_bias > 0.0f) {
                uint32_t h = (uint32_t)i2;
                slope = (h < n_head_log2)
                    ? powf(m0, (float)(h + 1u))
                    : powf(m1, (float)(2u * (h - n_head_log2) + 1u));
            }

            uint64_t ptr_mask = 0u;
            if (src1 != NULL) {
                ptr_mask = base_m
                    + (uint64_t)(i2 % ne12) * src1->nb[2]
                    + (uint64_t)(i3 % ne13) * src1->nb[3];
            }

            struct ka_soft_max ka = {
                .ptr_src  = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_mask = ptr_mask,
                .ptr_dst  = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ptr_sink = src2 ? (base_k + (uint64_t)i2 * sizeof(float)) : 0u,
                .ne00     = ne00,
                .scale    = scale,
                .slope    = slope,
                .flags    = flags,
                .src_nb1  = (uint32_t)src0->nb[1],
                .mask_nb1 = src1 ? (uint32_t)src1->nb[1] : 0u,
                .dst_nb1  = (uint32_t)dst->nb[1],
                .src_nb2  = 0u,
                .mask_nb2 = 0u,
                .dst_nb2  = 0u,
                .sink_nb0 = 0u,
                .pad      = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_soft_max_f32,
                nrows * 32u, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_get_rows(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    spasm_kernel * kern = NULL;
    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:    kern = bctx->k_get_rows_f32;    break;
        case GGML_TYPE_F16:    kern = bctx->k_get_rows_f16;    break;
        case GGML_TYPE_BF16:   kern = bctx->k_get_rows_bf16;   break;
        case GGML_TYPE_Q8_0:   kern = bctx->k_get_rows_q8_0;   break;
        case GGML_TYPE_Q4_0:   kern = bctx->k_get_rows_q4_0;   break;
        case GGML_TYPE_Q5_0:   kern = bctx->k_get_rows_q5_0;   break;
        case GGML_TYPE_Q4_K:   kern = bctx->k_get_rows_q4_k;   break;
        case GGML_TYPE_Q5_K:   kern = bctx->k_get_rows_q5_k;   break;
        case GGML_TYPE_Q6_K:   kern = bctx->k_get_rows_q6_k;   break;
        case GGML_TYPE_IQ4_NL: kern = bctx->k_get_rows_iq4_nl; break;
        case GGML_TYPE_IQ4_XS: kern = bctx->k_get_rows_iq4_xs; break;
        case GGML_TYPE_MXFP4:  kern = bctx->k_get_rows_mxfp4;  break;
        case GGML_TYPE_NVFP4:  kern = bctx->k_get_rows_nvfp4;  break;
        default: return GGML_STATUS_FAILED;
    }

    const uint32_t ne00       = (uint32_t)src0->ne[0];
    const uint32_t n_rows_out = (uint32_t)src1->ne[0];
    const uint64_t base_s     = tensor_va(src0);
    const uint64_t base_i     = tensor_va(src1);
    const uint64_t base_d     = tensor_va(dst);

    const bool is_f32_i32 = (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_I32);
    const bool is_2d_col = (is_f32_i32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    const uint32_t col_gx = align_up_u32(ne00, 64u);
    const bool can_3d_i2 = is_f32_i32 &&
        src1->ne[1] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < src1->ne[2]; i3++) {
        if (can_3d_i2) {
            for (int64_t r0 = 0; r0 < (int64_t)n_rows_out; r0 += 65535) {
                const uint32_t chunk_r = (uint32_t)(((int64_t)n_rows_out - r0 > 65535) ? 65535 : ((int64_t)n_rows_out - r0));
                struct ka_get_rows ka = {
                    .ptr_src = base_s + (uint64_t)i3 * src0->nb[3],
                    .ptr_idx = base_i + (uint64_t)r0 * src1->nb[0] + (uint64_t)i3 * src1->nb[2],
                    .ptr_dst = base_d + (uint64_t)r0 * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                    .ne00    = ne00,
                    .src_nb1 = (uint32_t)src0->nb[1],
                    .dst_nb1 = (uint32_t)dst->nb[1],
                    .idx_nb0 = (uint32_t)src1->nb[0],
                    .src_nb2 = (uint32_t)src0->nb[2],
                    .dst_nb2 = (uint32_t)dst->nb[2],
                    .idx_nb1 = (uint32_t)src1->nb[1],
                    .pad     = 0u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    col_gx, chunk_r, (uint32_t)src1->ne[1],
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src1->ne[1]; i2++) {
            if (is_2d_col) {
                for (int64_t r0 = 0; r0 < (int64_t)n_rows_out; r0 += 65535) {
                    const uint32_t chunk_r = (uint32_t)(((int64_t)n_rows_out - r0 > 65535) ? 65535 : ((int64_t)n_rows_out - r0));
                    struct ka_get_rows ka = {
                        .ptr_src = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                        .ptr_idx = base_i + (uint64_t)r0 * src1->nb[0] + (uint64_t)i2 * src1->nb[1] + (uint64_t)i3 * src1->nb[2],
                        .ptr_dst = base_d + (uint64_t)r0 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                        .ne00    = ne00,
                        .src_nb1 = (uint32_t)src0->nb[1],
                        .dst_nb1 = (uint32_t)dst->nb[1],
                        .idx_nb0 = (uint32_t)src1->nb[0],
                        .src_nb2 = 0u,
                        .dst_nb2 = 0u,
                        .idx_nb1 = 0u,
                        .pad     = 0u,
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, kern,
                        col_gx, chunk_r, 1u,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
                continue;
            }
            struct ka_get_rows ka = {
                .ptr_src = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_idx = base_i + (uint64_t)i2 * src1->nb[1] + (uint64_t)i3 * src1->nb[2],
                .ptr_dst = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne00    = ne00,
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .idx_nb0 = (uint32_t)src1->nb[0],
                .pad     = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                n_rows_out * 32u, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_set_rows(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(src0) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    spasm_kernel * kern = (dst->type == GGML_TYPE_F16)  ? bctx->k_set_rows_f32_f16
                        : (dst->type == GGML_TYPE_Q8_0) ? bctx->k_set_rows_f32_q8_0
                                                        : bctx->k_set_rows_f32_f32;

    const uint32_t ne00   = (uint32_t)src0->ne[0];
    const uint32_t nrows  = (uint32_t)src0->ne[1];
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_i = tensor_va(src1);
    const uint64_t base_d = tensor_va(dst);

    const bool can_2d =
        src0->ne[2] <= 65535 &&
        (src1->ne[1] == 1 || src1->ne[1] == src0->ne[2]) &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        const int64_t i12 = i3 % src1->ne[2];
        if (can_2d) {
            struct ka_set_rows ka = {
                .ptr_src = base_s + (uint64_t)i3  * src0->nb[3],
                .ptr_idx = base_i + (uint64_t)i12 * src1->nb[2],
                .ptr_dst = base_d + (uint64_t)i3  * dst->nb[3],
                .ne00    = ne00,
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .idx_nb0 = (uint32_t)src1->nb[0],
                .src_nb2 = (uint32_t)src0->nb[2],
                .dst_nb2 = (uint32_t)dst->nb[2],
                .idx_nb1 = (src1->ne[1] > 1) ? (uint32_t)src1->nb[1] : 0u,
                .pad     = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                nrows * 32u, (uint32_t)src0->ne[2], 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            const int64_t i11 = i2 % src1->ne[1];
            struct ka_set_rows ka = {
                .ptr_src = base_s + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                .ptr_idx = base_i + (uint64_t)i11 * src1->nb[1] + (uint64_t)i12 * src1->nb[2],
                .ptr_dst = base_d + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                .ne00    = ne00,
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .idx_nb0 = (uint32_t)src1->nb[0],
                .src_nb2 = 0u,
                .dst_nb2 = 0u,
                .idx_nb1 = 0u,
                .pad     = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                nrows * 32u, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_swiglu(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    if (src1 != NULL && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        struct ka_swiglu ka = {
            .ptr_a = tensor_va(src0),
            .ptr_b = tensor_va(src1),
            .ptr_c = tensor_va(dst),
            .n     = (uint32_t)n_elem,
            .pad   = 0u,
        };
        return dispatch_async(
            bctx, bctx->k_swiglu_f32,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const int64_t nc      = dst->ne[0];
    const int64_t nr      = ggml_nrows(dst);
    const int32_t swapped = ((const int32_t *)dst->op_params)[1];
    const uint64_t base_a = tensor_va(src0);
    const uint64_t base_b = src1 ? tensor_va(src1) : base_a;
    const uint64_t base_c = tensor_va(dst);
    const size_t   nb_a1  = src0->nb[1];
    const size_t   nb_b1  = src1 ? src1->nb[1] : src0->nb[1];
    const size_t   nb_c1  = dst->nb[1];
    const uint64_t off_a  = (!src1 && swapped)  ? (uint64_t)nc * sizeof(float) : 0u;
    const uint64_t off_b  = (!src1 && !swapped) ? (uint64_t)nc * sizeof(float) : 0u;
    const uint32_t grid_x = align_up_u32((uint32_t)nc, 64u);

    for (int64_t r = 0; r < nr; r++) {
        struct ka_swiglu ka = {
            .ptr_a = base_a + (uint64_t)r * nb_a1 + off_a,
            .ptr_b = base_b + (uint64_t)r * nb_b1 + off_b,
            .ptr_c = base_c + (uint64_t)r * nb_c1,
            .n     = (uint32_t)nc,
            .pad   = 0u,
        };
        enum ggml_status st = dispatch_async(
            bctx, bctx->k_swiglu_f32,
            grid_x, 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_glu_2d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    spasm_kernel * kern,
    float alpha_arg,
    float limit_arg
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int64_t  nc      = dst->ne[0];
    const int64_t  nr      = ggml_nrows(dst);
    const int32_t  swapped = ((const int32_t *)dst->op_params)[1];
    const uint64_t base_a  = tensor_va(src0);
    const uint64_t base_b  = src1 ? tensor_va(src1) : base_a;
    const uint64_t base_c  = tensor_va(dst);
    const size_t   nb_a1   = src0->nb[1];
    const size_t   nb_b1   = src1 ? src1->nb[1] : src0->nb[1];
    const size_t   nb_c1   = dst->nb[1];
    const uint64_t off_a   = (!src1 && swapped)  ? (uint64_t)nc * sizeof(float) : 0u;
    const uint64_t off_b   = (!src1 && !swapped) ? (uint64_t)nc * sizeof(float) : 0u;
    const uint32_t grid_x  = align_up_u32((uint32_t)nc, 64u);

    for (int64_t r0 = 0; r0 < nr; r0 += 65535) {
        const uint32_t chunk_r = (uint32_t)((nr - r0 > 65535) ? 65535 : (nr - r0));
        struct ka_glu ka = {
            .ptr_a = base_a + (uint64_t)r0 * nb_a1 + off_a,
            .ptr_b = base_b + (uint64_t)r0 * nb_b1 + off_b,
            .ptr_c = base_c + (uint64_t)r0 * nb_c1,
            .nc    = (uint32_t)nc,
            .nb_a1 = (uint32_t)nb_a1,
            .nb_b1 = (uint32_t)nb_b1,
            .nb_c1 = (uint32_t)nb_c1,
            .alpha = alpha_arg,
            .limit = limit_arg,
        };
        enum ggml_status st = dispatch_async(
            bctx, kern,
            grid_x, chunk_r, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_pad_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int32_t * ip = (const int32_t *)dst->op_params;
    const int32_t lp0 = ip[0];
    const int32_t lp1 = ip[2];
    const int32_t lp2 = ip[4];
    const int32_t lp3 = ip[6];

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t grid_x = align_up_u32((uint32_t)dst->ne[0], 64u);

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const bool zero_plane = (i3 < (int64_t)lp3) || (i3 >= (int64_t)lp3 + src0->ne[3]);
        struct ka_pad ka = {
            .ptr_src    = zero_plane ? base_s : (base_s + (uint64_t)(i3 - (int64_t)lp3) * src0->nb[3]),
            .ptr_dst    = base_d + (uint64_t)i3 * dst->nb[3],
            .d_ne0      = (uint32_t)dst->ne[0],
            .s_ne0      = (uint32_t)src0->ne[0],
            .lp0        = (uint32_t)lp0,
            .s_ne1      = (uint32_t)src0->ne[1],
            .lp1        = (uint32_t)lp1,
            .s_ne2      = (uint32_t)src0->ne[2],
            .lp2        = (uint32_t)lp2,
            .src_nb1    = (uint32_t)src0->nb[1],
            .src_nb2    = (uint32_t)src0->nb[2],
            .dst_nb1    = (uint32_t)dst->nb[1],
            .dst_nb2    = (uint32_t)dst->nb[2],
            .zero_plane = zero_plane ? 1u : 0u,
        };
        enum ggml_status st = dispatch_async(
            bctx, bctx->k_pad_f32,
            grid_x, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_fill(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float val = 0.0f;
    memcpy(&val, dst->op_params, sizeof(float));

    spasm_kernel * kern = (dst->type == GGML_TYPE_F16) ? bctx->k_fill_f16 : bctx->k_fill_f32;

    if (ggml_is_contiguous(dst)) {
        struct ka_fill ka = {
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .val     = val,
            .pad     = {0, 0, 0, 0},
        };
        return dispatch_async(
            bctx, kern,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const uint32_t grid_x = align_up_u32(ne0, 64u);
    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                struct ka_fill ka = {
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1] + (uint64_t)i2 * dst->nb[2] + (uint64_t)i3 * dst->nb[3],
                    .n       = ne0,
                    .val     = val,
                    .pad     = {0, 0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_gated_delta_net(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src_q     = dst->src[0];
    const struct ggml_tensor * src_k     = dst->src[1];
    const struct ggml_tensor * src_v     = dst->src[2];
    const struct ggml_tensor * src_g     = dst->src[3];
    const struct ggml_tensor * src_beta  = dst->src[4];
    const struct ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    if (S_v == 0 || H == 0 || n_tokens == 0 || n_seqs == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int64_t rq3 = n_seqs / src_q->ne[3];
    const int64_t rk3 = n_seqs / src_k->ne[3];
    const bool    kda = (src_g->ne[0] == S_v);
    const float   scale = 1.0f / sqrtf((float)S_v);

    const uint64_t base_q = tensor_va(src_q);
    const uint64_t base_k = tensor_va(src_k);
    const uint64_t base_v = tensor_va(src_v);
    const uint64_t base_g = tensor_va(src_g);
    const uint64_t base_b = tensor_va(src_beta);
    const uint64_t base_s = tensor_va(src_state);
    const uint64_t base_d = tensor_va(dst);
    const uint64_t state_out_base = base_d + (uint64_t)(S_v * H * n_tokens * n_seqs) * sizeof(float);

    const bool use_prefill = (S_v == 128 && !kda && n_tokens >= 16);
    spasm_kernel * kern = use_prefill ? bctx->k_gdn_128_prefill_f32
                        : (S_v == 128) ? bctx->k_gdn_128_f32 : bctx->k_gdn_gen_f32;
    const uint32_t grid_x = use_prefill ? 512u : ((S_v == 128) ? 1024u : ((uint32_t)S_v * 32u));
    const uint16_t wg_x   = (S_v == 128) ? 128u : 32u;

    for (int64_t seq = 0; seq < n_seqs; seq++) {
        const int64_t iq3 = seq / rq3;
        const int64_t ik3 = seq / rk3;
        struct ka_gdn ka = {
            .ptr_q         = base_q + (uint64_t)iq3 * src_q->nb[3],
            .ptr_k         = base_k + (uint64_t)ik3 * src_k->nb[3],
            .ptr_v         = base_v + (uint64_t)seq * src_v->nb[3],
            .ptr_g         = base_g + (uint64_t)seq * src_g->nb[3],
            .ptr_beta      = base_b + (uint64_t)seq * src_beta->nb[3],
            .ptr_state_in  = base_s + (uint64_t)seq * src_state->nb[3],
            .ptr_attn_out  = base_d + (uint64_t)(seq * n_tokens * H * S_v) * sizeof(float),
            .ptr_state_out = state_out_base + (uint64_t)(seq * H * S_v * S_v) * sizeof(float),
            .n_tokens      = (uint32_t)n_tokens,
            .H             = (uint32_t)H,
            .H_q           = (uint32_t)src_q->ne[1],
            .H_k           = (uint32_t)src_k->ne[1],
            .nbq1          = (uint32_t)src_q->nb[1],
            .nbq2          = (uint32_t)src_q->nb[2],
            .nbk1          = (uint32_t)src_k->nb[1],
            .nbk2          = (uint32_t)src_k->nb[2],
            .nbv1          = (uint32_t)src_v->nb[1],
            .nbv2          = (uint32_t)src_v->nb[2],
            .nbg1          = (uint32_t)src_g->nb[1],
            .nbg2          = (uint32_t)src_g->nb[2],
            .nbb1          = (uint32_t)src_beta->nb[1],
            .nbb2          = (uint32_t)src_beta->nb[2],
            .flags_sv      = ((uint32_t)S_v << 16) | (kda ? 1u : 0u),
            .scale         = scale,
        };
        enum ggml_status st = dispatch_async(
            bctx, kern,
            grid_x, (uint32_t)H, 1u,
            wg_x, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_flash_attn_ext(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * q            = dst->src[0];
    const struct ggml_tensor * k            = dst->src[1];
    const struct ggml_tensor * v            = dst->src[2];
    const struct ggml_tensor * mask         = dst->src[3];
    const struct ggml_tensor * sinks        = dst->src[4];
    const struct ggml_tensor * bias_table   = dst->src[6];
    const struct ggml_tensor * bias_indices = dst->src[7];

    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t dk  = (uint32_t)k->ne[0];
    const uint32_t dv  = (uint32_t)v->ne[0];
    const uint32_t nq  = (uint32_t)q->ne[1];
    const uint32_t nkv = (uint32_t)k->ne[1];
    const uint32_t hq  = (uint32_t)q->ne[2];
    const uint32_t b   = (uint32_t)q->ne[3];

    float scale = 1.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *)dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *)dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *)dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head_log2 = 1u << (uint32_t)floor(log2((double)hq));
    const float alibi_k0 = (max_bias > 0.0f) ? (-max_bias / (float)n_head_log2) : 0.0f;
    const float alibi_k1 = (max_bias > 0.0f) ? (-(max_bias * 0.5f) / (float)n_head_log2) : 0.0f;

    const bool k_q8     = (k->type == GGML_TYPE_Q8_0);
    const bool v_q8     = (v->type == GGML_TYPE_Q8_0);
    const bool any_q8   = k_q8 || v_q8;
    const bool has_bias = (bias_table != NULL && bias_indices != NULL);
    const bool need_512 = (dk > 256u || dv > 256u);

    uint32_t flags = 0u;
    if (mask)                  flags |= 1u;
    if (logit_softcap != 0.0f) flags |= 2u;
    if (sinks)                 flags |= 4u;
    if (max_bias > 0.0f)       flags |= 8u;
    if (k_q8)                  flags |= 16u;
    if (v_q8)                  flags |= 32u;
    if (has_bias)              flags |= 128u;

    struct ka_flash_attn ka = {
        .ptr_q         = tensor_va(q),
        .ptr_k         = tensor_va(k),
        .ptr_v         = tensor_va(v),
        .ptr_mask      = mask ? tensor_va(mask) : 0u,
        .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
        .ptr_dst       = tensor_va(dst),
        .dk            = dk,
        .dv            = dv,
        .nq            = nq,
        .nkv           = nkv,
        .hq            = hq,
        .rk2           = (uint32_t)(q->ne[2] / k->ne[2]),
        .rv2           = (uint32_t)(q->ne[2] / v->ne[2]),
        .rk3           = (uint32_t)(q->ne[3] / k->ne[3]),
        .rv3           = (uint32_t)(q->ne[3] / v->ne[3]),
        .hm            = mask ? (uint32_t)mask->ne[2] : 1u,
        .bm            = mask ? (uint32_t)mask->ne[3] : 1u,
        .flags         = flags,
        .scale         = scale,
        .logit_softcap = logit_softcap,
        .alibi_k0      = alibi_k0,
        .alibi_k1      = alibi_k1,
        .n_head_log2   = n_head_log2,
        .q_nb1         = (uint32_t)q->nb[1],
        .q_nb2         = (uint32_t)q->nb[2],
        .q_nb3         = (uint32_t)q->nb[3],
        .k_nb1         = (uint32_t)k->nb[1],
        .k_nb2         = (uint32_t)k->nb[2],
        .k_nb3         = (uint32_t)k->nb[3],
        .v_nb1         = (uint32_t)v->nb[1],
        .v_nb2         = (uint32_t)v->nb[2],
        .v_nb3         = (uint32_t)v->nb[3],
        .m_nb1         = mask ? (uint32_t)mask->nb[1] : 0u,
        .m_nb2         = mask ? (uint32_t)mask->nb[2] : 0u,
        .m_nb3         = mask ? (uint32_t)mask->nb[3] : 0u,
        .dst_nb1       = (uint32_t)dst->nb[1],
        .dst_nb2       = (uint32_t)dst->nb[2],
        .dst_nb3       = (uint32_t)dst->nb[3],
        .n_splits      = 1u,
        .split_kv      = nkv,
        .partial_bytes = need_512 ? 2064u : 1040u,
        .pad           = 0u,
        .ptr_bias_tbl  = has_bias ? tensor_va(bias_table) : 0u,
        .ptr_bias_idx  = has_bias ? tensor_va(bias_indices) : 0u,
        .bt_nb1        = has_bias ? (uint32_t)bias_table->nb[1] : 0u,
        .bt_nb2        = has_bias ? (uint32_t)bias_table->nb[2] : 0u,
        .bi_nb1        = has_bias ? (uint32_t)bias_indices->nb[1] : 0u,
        .pad2          = 0u,
    };

    const bool can_wmma =
        !has_bias &&
        (dk <= 512u && dv <= 512u) &&
        nq >= 16u &&
        (dk % 16u == 0u) && (dv % 16u == 0u) &&
        (!k_q8 || (dk % 32u == 0u)) &&
        (!v_q8 || (dv % 32u == 0u)) &&
        (k->nb[1] <= (size_t)(UINT32_MAX / 32u)) &&
        (v->nb[1] <= (size_t)(UINT32_MAX / 32u)) &&
        ((uint64_t)nq * q->nb[1] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nq * dst->nb[2] <= (uint64_t)UINT32_MAX) &&
        (!mask || ((uint64_t)nq * mask->nb[1] <= (uint64_t)UINT32_MAX));

    if (can_wmma) {
        spasm_kernel * kern;
        if (any_q8) {
            if (need_512) {
                kern = bctx->k_flash_attn_q8_0_wmma_512;
            } else if (dk <= 128u && dv <= 128u) {
                kern = bctx->k_flash_attn_q8_0_wmma_128;
            } else {
                kern = bctx->k_flash_attn_q8_0_wmma_256;
            }
        } else {
            if (need_512) {
                kern = bctx->k_flash_attn_f16_wmma_512;
            } else if (dk <= 128u && dv <= 128u) {
                kern = bctx->k_flash_attn_f16_wmma_128;
            } else {
                kern = bctx->k_flash_attn_f16_wmma_256;
            }
        }
        const uint32_t q_tiles = need_512 ? ((nq + 31u) / 32u) : ((nq + 63u) / 64u);
        return dispatch_async(
            bctx, kern,
            q_tiles * 128u, hq, b,
            128u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    /* Split-KV decode path for Q8_0 and F16 KV when WGs < 256 and nkv >= 256 */
    const uint64_t base_wgs = (uint64_t)nq * (uint64_t)hq * (uint64_t)b;
    uint32_t n_splits = 1u;
    if (nkv >= 256u && base_wgs < 256u) {
        const uint32_t target_wgs = (nkv >= 4096u) ? 512u : 256u;
        uint32_t max_by_kv = nkv / 64u;
        if (max_by_kv > 64u) max_by_kv = 64u;
        n_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
        if (n_splits > max_by_kv) n_splits = max_by_kv;
        if (n_splits < 2u) n_splits = 1u;
    }

    if (n_splits > 1u &&
        (uint64_t)nq * (uint64_t)n_splits * 128u <= (uint64_t)UINT32_MAX) {
        const uint32_t partial_bytes = need_512 ? 2064u : 1040u;
        const size_t need_bytes = (size_t)base_wgs * (size_t)n_splits * (size_t)partial_bytes;
        if (need_bytes <= (64u << 20) && ensure_q8_1_scratch(bctx, need_bytes)) {
            bctx->q8_1_valid = false;
            const uint32_t split_kv = (nkv + n_splits - 1u) / n_splits;
            struct ka_flash_attn ka_sp = ka;
            ka_sp.ptr_dst       = bctx->q8_1_scratch_va;
            ka_sp.flags        |= 64u;
            ka_sp.n_splits      = n_splits;
            ka_sp.split_kv      = split_kv;
            ka_sp.partial_bytes = partial_bytes;

            spasm_kernel * sp_kern = need_512
                ? bctx->k_flash_attn_q8_0_vec_512
                : bctx->k_flash_attn_q8_0_vec;
            enum ggml_status st = dispatch_async(
                bctx, sp_kern,
                nq * n_splits * 128u, hq, b,
                128u, 1u, 1u,
                0u, &ka_sp, sizeof(ka_sp)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }

            struct ka_flash_attn_reduce ka_red = {
                .ptr_partials  = bctx->q8_1_scratch_va,
                .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
                .ptr_dst       = tensor_va(dst),
                .dv            = dv,
                .nq            = nq,
                .hq            = hq,
                .n_splits      = n_splits,
                .partial_bytes = partial_bytes,
                .flags         = flags,
                .dst_nb1       = (uint32_t)dst->nb[1],
                .dst_nb2       = (uint32_t)dst->nb[2],
                .dst_nb3       = (uint32_t)dst->nb[3],
                .pad           = 0u,
            };
            return dispatch_async(
                bctx, bctx->k_flash_attn_split_reduce,
                nq * 32u, hq, b,
                32u, 1u, 1u,
                0u, &ka_red, sizeof(ka_red)
            );
        }
    }

    spasm_kernel * vec_kern = need_512
        ? bctx->k_flash_attn_q8_0_vec_512
        : ((any_q8 || has_bias) ? bctx->k_flash_attn_q8_0_vec : bctx->k_flash_attn_f16_vec);
    return dispatch_async(
        bctx, vec_kern,
        nq * 128u, hq, b,
        128u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_ssm_conv(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t d_conv  = (uint32_t)src1->ne[0];
    const uint32_t d_inner = (uint32_t)src0->ne[1];
    const int64_t  n_t     = dst->ne[1];
    const int64_t  n_s     = dst->ne[2];
    const uint64_t base_s  = tensor_va(src0);
    const uint64_t base_w  = tensor_va(src1);
    const uint64_t base_d  = tensor_va(dst);
    const uint32_t grid_x  = align_up_u32(d_inner, 64u);

    const bool can_tiled =
        n_t >= 8 &&
        ((n_t + 31) / 32) <= 65535 &&
        n_s <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    if (can_tiled) {
        struct ka_ssm_conv ka = {
            .ptr_src = base_s,
            .ptr_w   = base_w,
            .ptr_dst = base_d,
            .d_conv  = d_conv,
            .d_inner = d_inner,
            .src_nb1 = (uint32_t)src0->nb[1],
            .src_nb2 = (uint32_t)src0->nb[2],
            .w_nb1   = (uint32_t)src1->nb[1],
            .dst_nb1 = (uint32_t)dst->nb[1],
            .dst_nb2 = (uint32_t)dst->nb[2],
            .n_t     = (uint32_t)n_t,
            .pad     = {0, 0},
        };
        return dispatch_async(
            bctx, bctx->k_ssm_conv_f32_tiled,
            (((uint32_t)d_inner + 31u) / 32u) * 128u, ((uint32_t)n_t + 31u) / 32u, (uint32_t)n_s,
            128u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const bool can_3d =
        n_t <= 65535 &&
        n_s <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    if (can_3d) {
        struct ka_ssm_conv ka = {
            .ptr_src = base_s,
            .ptr_w   = base_w,
            .ptr_dst = base_d,
            .d_conv  = d_conv,
            .d_inner = d_inner,
            .src_nb1 = (uint32_t)src0->nb[1],
            .src_nb2 = (uint32_t)src0->nb[2],
            .w_nb1   = (uint32_t)src1->nb[1],
            .dst_nb1 = (uint32_t)dst->nb[1],
            .dst_nb2 = (uint32_t)dst->nb[2],
            .n_t     = (uint32_t)n_t,
            .pad     = {0, 0},
        };
        return dispatch_async(
            bctx, bctx->k_ssm_conv_f32,
            grid_x, (uint32_t)n_t, (uint32_t)n_s,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    for (int64_t s = 0; s < n_s; s++) {
        for (int64_t t = 0; t < n_t; t++) {
            struct ka_ssm_conv ka = {
                .ptr_src = base_s + (uint64_t)t * sizeof(float) + (uint64_t)s * src0->nb[2],
                .ptr_w   = base_w,
                .ptr_dst = base_d + (uint64_t)t * dst->nb[1]    + (uint64_t)s * dst->nb[2],
                .d_conv  = d_conv,
                .d_inner = d_inner,
                .src_nb1 = (uint32_t)src0->nb[1],
                .src_nb2 = 0u,
                .w_nb1   = (uint32_t)src1->nb[1],
                .dst_nb1 = 0u,
                .dst_nb2 = 0u,
                .n_t     = 1u,
                .pad     = {0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_ssm_conv_f32,
                grid_x, 1u, 1u,
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_rope(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * src2 = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int32_t * ip = (const int32_t *)dst->op_params;
    const int32_t n_dims = ip[1];
    const int32_t mode   = ip[2];
    const int32_t n_offs = ip[15];

    float freq_base  = 10000.0f;
    float freq_scale = 1.0f;
    memcpy(&freq_base,  ip + 5, sizeof(float));
    memcpy(&freq_scale, ip + 6, sizeof(float));

    const float log2_th_scale = (-2.0f / (float)n_dims) * log2f(freq_base);
    const bool is_mrope = (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);

    const uint32_t ne0    = (uint32_t)src0->ne[0];
    const uint32_t n_head = (uint32_t)src0->ne[1];
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint64_t base_p = tensor_va(src1);
    const uint64_t base_f = src2 ? tensor_va(src2) : 0u;

    const bool can_2d =
        src0->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        src1->nb[0] <= (size_t)UINT32_MAX;

    if (is_mrope) {
        const uint32_t sec0 = (uint32_t)ip[11];
        const uint32_t sec1 = (uint32_t)ip[12];
        const uint32_t sec2 = (uint32_t)ip[13];
        const uint32_t sec3 = (uint32_t)ip[14];
        const uint32_t sect_dims = sec0 + sec1 + sec2 + sec3;
        const uint32_t pos_plane_bytes = (uint32_t)((uint64_t)src0->ne[2] * src1->nb[0]);
        uint32_t mflags = 0u;
        if (mode == GGML_ROPE_TYPE_IMROPE) {
            mflags |= 1u;
        }
        if (src2 != NULL) {
            mflags |= 2u;
        }
        for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
            if (can_2d) {
                struct ka_mrope ka = {
                    .ptr_src         = base_s + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst         = base_d + (uint64_t)i3 * dst->nb[3],
                    .ptr_pos         = base_p,
                    .ptr_ff          = base_f,
                    .ne0             = ne0,
                    .n_dims          = (uint32_t)n_dims,
                    .n_offs          = (uint32_t)n_offs,
                    .flags           = mflags,
                    .src_nb1         = (uint32_t)src0->nb[1],
                    .dst_nb1         = (uint32_t)dst->nb[1],
                    .freq_scale      = freq_scale,
                    .log2_th_scale   = log2_th_scale,
                    .src_nb2         = (uint32_t)src0->nb[2],
                    .dst_nb2         = (uint32_t)dst->nb[2],
                    .pos_nb0         = (uint32_t)src1->nb[0],
                    .pos_plane_bytes = pos_plane_bytes,
                    .sec0            = sec0,
                    .sec1            = sec1,
                    .sec2            = sec2,
                    .sect_dims       = sect_dims,
                };
                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_mrope_f32,
                    n_head * 32u, (uint32_t)src0->ne[2], 1u,
                    32u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                continue;
            }
            for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
                struct ka_mrope ka = {
                    .ptr_src         = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst         = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .ptr_pos         = base_p + (uint64_t)i2 * src1->nb[0],
                    .ptr_ff          = base_f,
                    .ne0             = ne0,
                    .n_dims          = (uint32_t)n_dims,
                    .n_offs          = (uint32_t)n_offs,
                    .flags           = mflags,
                    .src_nb1         = (uint32_t)src0->nb[1],
                    .dst_nb1         = (uint32_t)dst->nb[1],
                    .freq_scale      = freq_scale,
                    .log2_th_scale   = log2_th_scale,
                    .src_nb2         = 0u,
                    .dst_nb2         = 0u,
                    .pos_nb0         = 0u,
                    .pos_plane_bytes = pos_plane_bytes,
                    .sec0            = sec0,
                    .sec1            = sec1,
                    .sec2            = sec2,
                    .sect_dims       = sect_dims,
                };
                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_mrope_f32,
                    n_head * 32u, 1u, 1u,
                    32u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    uint32_t flags = 0u;
    if (mode == GGML_ROPE_TYPE_NEOX) {
        flags |= 1u;
    }
    if (src2 != NULL) {
        flags |= 2u;
    }

    const int32_t n_ctx_orig = ip[4];
    const bool    truncate   = (ip[3] == 0);
    float ext_factor  = 0.0f;
    float attn_factor = 1.0f;
    float beta_fast   = 32.0f;
    float beta_slow   = 1.0f;
    memcpy(&ext_factor,  ip + 7,  sizeof(float));
    memcpy(&attn_factor, ip + 8,  sizeof(float));
    memcpy(&beta_fast,   ip + 9,  sizeof(float));
    memcpy(&beta_slow,   ip + 10, sizeof(float));

    float corr_low      = 0.0f;
    float inv_corr_span = 1.0f;
    float mscale_eff    = attn_factor;
    if (ext_factor != 0.0f) {
        flags |= 4u;
        const float inv_denom = 1.0f / (2.0f * logf(freq_base));
        const float two_pi    = 6.28318530717958647692f;
        float c_start = (float)n_dims * logf((float)n_ctx_orig / (beta_fast * two_pi)) * inv_denom;
        float c_end   = (float)n_dims * logf((float)n_ctx_orig / (beta_slow * two_pi)) * inv_denom;
        if (truncate) {
            c_start = floorf(c_start);
            c_end   = ceilf(c_end);
        }
        corr_low = fmaxf(0.0f, c_start);
        const float corr_high = fminf((float)(n_dims - 1), c_end);
        inv_corr_span = 1.0f / fmaxf(0.001f, corr_high - corr_low);
        mscale_eff *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d) {
            struct ka_rope ka = {
                .ptr_src       = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst       = base_d + (uint64_t)i3 * dst->nb[3],
                .ptr_pos       = base_p,
                .ptr_ff        = base_f,
                .ne0           = ne0,
                .n_dims        = (uint32_t)n_dims,
                .n_offs        = (uint32_t)n_offs,
                .flags         = flags,
                .src_nb1       = (uint32_t)src0->nb[1],
                .dst_nb1       = (uint32_t)dst->nb[1],
                .freq_scale    = freq_scale,
                .log2_th_scale = log2_th_scale,
                .src_nb2       = (uint32_t)src0->nb[2],
                .dst_nb2       = (uint32_t)dst->nb[2],
                .pos_nb0       = (uint32_t)src1->nb[0],
                .pad           = 0u,
                .ext_factor    = ext_factor,
                .mscale_eff    = mscale_eff,
                .corr_low      = corr_low,
                .inv_corr_span = inv_corr_span,
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_rope_f32,
                n_head * 32u, (uint32_t)src0->ne[2], 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            struct ka_rope ka = {
                .ptr_src       = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst       = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ptr_pos       = base_p + (uint64_t)i2 * src1->nb[0],
                .ptr_ff        = base_f,
                .ne0           = ne0,
                .n_dims        = (uint32_t)n_dims,
                .n_offs        = (uint32_t)n_offs,
                .flags         = flags,
                .src_nb1       = (uint32_t)src0->nb[1],
                .dst_nb1       = (uint32_t)dst->nb[1],
                .freq_scale    = freq_scale,
                .log2_th_scale = log2_th_scale,
                .src_nb2       = 0u,
                .dst_nb2       = 0u,
                .pos_nb0       = 0u,
                .pad           = 0u,
                .ext_factor    = ext_factor,
                .mscale_eff    = mscale_eff,
                .corr_low      = corr_low,
                .inv_corr_span = inv_corr_span,
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_rope_f32,
                n_head * 32u, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_clamp_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float min_val = 0.0f;
    float max_val = 0.0f;
    memcpy(&min_val, (const char *)dst->op_params + 0, sizeof(float));
    memcpy(&max_val, (const char *)dst->op_params + 4, sizeof(float));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && n_elem <= (int64_t)UINT32_MAX) {
        struct ka_clamp ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .src_nb0 = (uint32_t)sizeof(float),
            .dst_nb0 = (uint32_t)sizeof(float),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .min_val = min_val,
            .max_val = max_val,
            .pad     = {0, 0, 0},
        };
        return dispatch_async(
            bctx, bctx->k_clamp_f32,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const uint32_t gx     = align_up_u32(ne0, 64u);
    const bool can_3d =
        dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_3d) {
            struct ka_clamp ka = {
                .ptr_src = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i3 * dst->nb[3],
                .n       = ne0,
                .src_nb0 = (uint32_t)src0->nb[0],
                .dst_nb0 = (uint32_t)dst->nb[0],
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .src_nb2 = (uint32_t)src0->nb[2],
                .dst_nb2 = (uint32_t)dst->nb[2],
                .min_val = min_val,
                .max_val = max_val,
                .pad     = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_clamp_f32,
                gx, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                struct ka_clamp ka = {
                    .ptr_src = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .n       = ne0,
                    .src_nb0 = (uint32_t)src0->nb[0],
                    .dst_nb0 = (uint32_t)dst->nb[0],
                    .src_nb1 = 0u,
                    .dst_nb1 = 0u,
                    .src_nb2 = 0u,
                    .dst_nb2 = 0u,
                    .min_val = min_val,
                    .max_val = max_val,
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_clamp_f32,
                    gx, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_repeat(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    spasm_kernel * kern = NULL;
    if (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_I32) {
        kern = bctx->k_repeat_f32;
    } else if (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_I16) {
        kern = bctx->k_repeat_b16;
    } else {
        return GGML_STATUS_FAILED;
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t dst_ne0 = (uint32_t)dst->ne[0];
    const uint32_t gx      = align_up_u32(dst_ne0, 64u);

    const uint32_t s_ne0   = (src0->ne[0] <= 1) ? 2u : (uint32_t)src0->ne[0];
    const uint32_t recip0  = (src0->ne[0] <= 1) ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)src0->ne[0]);
    const uint32_t src_nb0 = (src0->ne[0] <= 1) ? 0u : (uint32_t)src0->nb[0];

    const uint32_t s_ne1   = (src0->ne[1] <= 1) ? 2u : (uint32_t)src0->ne[1];
    const uint32_t recip1  = (src0->ne[1] <= 1) ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)src0->ne[1]);
    const uint32_t src_nb1 = (src0->ne[1] <= 1) ? 0u : (uint32_t)src0->nb[1];

    const uint32_t s_ne2   = (src0->ne[2] <= 1) ? 2u : (uint32_t)src0->ne[2];
    const uint32_t recip2  = (src0->ne[2] <= 1) ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)src0->ne[2]);
    const uint32_t src_nb2 = (src0->ne[2] <= 1) ? 0u : (uint32_t)src0->nb[2];

    const bool can_3d =
        dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t i03 = i3 % src0->ne[3];
        if (can_3d) {
            struct ka_repeat ka = {
                .ptr_src = base_s + (uint64_t)i03 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i3  * dst->nb[3],
                .dst_ne0 = dst_ne0,
                .s_ne0   = s_ne0,
                .recip0  = recip0,
                .s_ne1   = s_ne1,
                .recip1  = recip1,
                .s_ne2   = s_ne2,
                .recip2  = recip2,
                .src_nb0 = src_nb0,
                .src_nb1 = src_nb1,
                .src_nb2 = src_nb2,
                .dst_nb0 = (uint32_t)dst->nb[0],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .dst_nb2 = (uint32_t)dst->nb[2],
                .pad     = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                gx, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            const int64_t i02 = i2 % src0->ne[2];
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                const int64_t i01 = i1 % src0->ne[1];
                struct ka_repeat ka = {
                    .ptr_src = base_s + (uint64_t)i01 * src0->nb[1] + (uint64_t)i02 * src0->nb[2] + (uint64_t)i03 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i1  * dst->nb[1]  + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                    .dst_ne0 = dst_ne0,
                    .s_ne0   = s_ne0,
                    .recip0  = recip0,
                    .s_ne1   = 2u,
                    .recip1  = 0u,
                    .s_ne2   = 2u,
                    .recip2  = 0u,
                    .src_nb0 = src_nb0,
                    .src_nb1 = 0u,
                    .src_nb2 = 0u,
                    .dst_nb0 = (uint32_t)dst->nb[0],
                    .dst_nb1 = 0u,
                    .dst_nb2 = 0u,
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    gx, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_sum_rows_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)src0->ne[0];
    const uint32_t gx     = (uint32_t)dst->ne[1] * 32u;
    const bool can_2d =
        dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_2d) {
            struct ka_sum_rows ka = {
                .ptr_src = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i3 * dst->nb[3],
                .ne0     = ne0,
                .src_nb0 = (uint32_t)src0->nb[0],
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .src_nb2 = (uint32_t)src0->nb[2],
                .dst_nb2 = (uint32_t)dst->nb[2],
                .pad     = {0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_sum_rows_f32,
                gx, (uint32_t)dst->ne[2], 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            struct ka_sum_rows ka = {
                .ptr_src = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne0     = ne0,
                .src_nb0 = (uint32_t)src0->nb[0],
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .src_nb2 = 0u,
                .dst_nb2 = 0u,
                .pad     = {0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_sum_rows_f32,
                gx, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_add_id_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint64_t base_s0  = tensor_va(src0);
    const uint64_t base_s1  = tensor_va(src1);
    const uint64_t base_ids = tensor_va(ids);
    const uint64_t base_d   = tensor_va(dst);
    const uint32_t ne0      = (uint32_t)dst->ne[0];
    const uint32_t n_used   = (uint32_t)dst->ne[1];
    const int64_t  n_tok    = dst->ne[2];
    const uint32_t gx       = align_up_u32(ne0, 64u);

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
            const uint32_t t_chunk = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
            struct ka_add_id ka = {
                .ptr_src0 = base_s0  + (uint64_t)t0 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_src1 = base_s1,
                .ptr_ids  = base_ids + (uint64_t)t0 * ids->nb[1],
                .ptr_dst  = base_d   + (uint64_t)t0 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne0      = ne0,
                .s0_nb1   = (uint32_t)src0->nb[1],
                .s0_nb2   = (uint32_t)src0->nb[2],
                .s1_nb1   = (uint32_t)src1->nb[1],
                .ids_nb0  = (uint32_t)ids->nb[0],
                .ids_nb1  = (uint32_t)ids->nb[1],
                .dst_nb1  = (uint32_t)dst->nb[1],
                .dst_nb2  = (uint32_t)dst->nb[2],
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_add_id_f32,
                gx, n_used, t_chunk,
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_argsort_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t ne0 = (uint32_t)src0->ne[0];
    uint32_t n_pad = 2u;
    while (n_pad < ne0) {
        n_pad <<= 1;
    }
    const enum ggml_sort_order order = (enum ggml_sort_order)((const int32_t *)dst->op_params)[0];
    const uint32_t order_xor = (order == GGML_SORT_ORDER_DESC) ? 0xffffffffu : 0u;
    const uint32_t lds_bytes = n_pad * 8u;

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx     = (uint32_t)dst->ne[1] * 256u;
    const bool can_2d =
        dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_2d) {
            struct ka_argsort ka = {
                .ptr_src   = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst   = base_d + (uint64_t)i3 * dst->nb[3],
                .ne0       = ne0,
                .n_pad     = n_pad,
                .order_xor = order_xor,
                .src_nb1   = (uint32_t)src0->nb[1],
                .dst_nb1   = (uint32_t)dst->nb[1],
                .src_nb2   = (uint32_t)src0->nb[2],
                .dst_nb2   = (uint32_t)dst->nb[2],
                .pad       = {0, 0, 0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_argsort_f32,
                gx, (uint32_t)dst->ne[2], 1u,
                256u, 1u, 1u,
                lds_bytes, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            struct ka_argsort ka = {
                .ptr_src   = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst   = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne0       = ne0,
                .n_pad     = n_pad,
                .order_xor = order_xor,
                .src_nb1   = (uint32_t)src0->nb[1],
                .dst_nb1   = (uint32_t)dst->nb[1],
                .src_nb2   = 0u,
                .dst_nb2   = 0u,
                .pad       = {0, 0, 0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, bctx->k_argsort_f32,
                gx, 1u, 1u,
                256u, 1u, 1u,
                lds_bytes, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_mul_mat_id(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * as  = dst->src[0];
    const struct ggml_tensor * b   = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    const int64_t K      = as->ne[0];
    const int64_t M      = as->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];

    if (M == 0 || n_used == 0 || n_tok == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint64_t base_a   = tensor_va(as);
    const uint64_t base_b   = tensor_va(b);
    const uint64_t base_ids = tensor_va(ids);
    const uint64_t base_c   = tensor_va(dst);

    /* Fast pre-quantized Q8_1 path for Q4_K / Q6_K (K % 256 == 0), Q4_0 (K % 1024 == 0), and general Q5_0/Q5_K/IQ4_NL/IQ4_XS/MXFP4/NVFP4 */
    spasm_kernel * q8_1_kern = NULL;
    if (n_tok <= 65535) {
        if (as->type == GGML_TYPE_Q5_0) {
            q8_1_kern = bctx->k_mul_mat_id_q5_0_q8_1;
        } else if (as->type == GGML_TYPE_Q5_K) {
            q8_1_kern = bctx->k_mul_mat_id_q5_k_q8_1;
        } else if (as->type == GGML_TYPE_IQ4_NL) {
            q8_1_kern = bctx->k_mul_mat_id_iq4_nl_q8_1;
        } else if (as->type == GGML_TYPE_IQ4_XS) {
            q8_1_kern = bctx->k_mul_mat_id_iq4_xs_q8_1;
        } else if (as->type == GGML_TYPE_MXFP4) {
            q8_1_kern = bctx->k_mul_mat_id_mxfp4_q8_1;
        } else if (as->type == GGML_TYPE_NVFP4) {
            q8_1_kern = bctx->k_mul_mat_id_nvfp4_q8_1;
        } else if (as->type == GGML_TYPE_Q4_K && K >= 256 && (K % 256) == 0) {
            q8_1_kern = bctx->k_mul_mat_id_q4_k_q8_1;
        } else if (as->type == GGML_TYPE_Q6_K && K >= 256 && (K % 256) == 0) {
            q8_1_kern = bctx->k_mul_mat_id_q6_k_q8_1;
        } else if (as->type == GGML_TYPE_Q4_0 && K >= 1024 && (K % 1024) == 0) {
            q8_1_kern = bctx->k_mul_mat_id_q4_0_q8_1;
        }
    }
    spasm_kernel * grp8_kern = NULL;
    const int64_t n_mats = as->ne[2];
    const int64_t total_pairs = n_tok * n_used;
    int64_t max_tiles = (n_mats + 1) + (total_pairs / 8);
    if (max_tiles > total_pairs) {
        max_tiles = total_pairs;
    }
    if (n_tok <= 65535 && max_tiles <= 65535) {
        const uint64_t ids_span = (uint64_t)(n_tok - 1) * (uint64_t)ids->nb[1] +
                                  (uint64_t)(n_used - 1) * (uint64_t)ids->nb[0] + 4u;
        if ((n_tok >= 8 || (n_tok >= 4 && total_pairs * 2 >= n_mats)) &&
            n_mats >= 1 && n_mats <= 512 &&
            n_used >= 1 && n_used <= 64 &&
            total_pairs <= 524288 &&
            ids_span <= (uint64_t)UINT32_MAX) {
            if (as->type == GGML_TYPE_MXFP4) {
                grp8_kern = bctx->k_mul_mat_id_mxfp4_q8_1_grp8;
            } else if (as->type == GGML_TYPE_IQ4_XS) {
                grp8_kern = bctx->k_mul_mat_id_iq4_xs_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q4_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q4_k_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q6_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q6_k_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q5_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q5_k_q8_1_grp8;
            } else if (as->type == GGML_TYPE_NVFP4 && K >= 64 && (K % 64) == 0) {
                grp8_kern = bctx->k_mul_mat_id_nvfp4_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q8_0 && K >= 32 && (K % 32) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q8_0_q8_1_grp8;
            } else if (as->type == GGML_TYPE_Q5_0 && K >= 32 && (K % 32) == 0) {
                grp8_kern = bctx->k_mul_mat_id_q5_0_q8_1_grp8;
            }
        }
    }
    if (q8_1_kern != NULL || grp8_kern != NULL) {

        const size_t total_cols  = (size_t)n_tok * (size_t)b->ne[1];
        const size_t qs_bytes    = total_cols * (size_t)K;
        const size_t ds_off      = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes    = total_cols * (size_t)(K / 32) * 8u;
        const size_t tiles_off   = ((ds_off + ds_bytes) + 255u) & ~(size_t)255u;
        const size_t tiles_bytes = grp8_kern ? ((size_t)max_tiles * 64u) : 0u;
        const size_t need_bytes  = grp8_kern ? (tiles_off + tiles_bytes) : (ds_off + ds_bytes);
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
            const uint64_t ptr_qs = bctx->q8_1_scratch_va;
            const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
            const uint32_t n_blks = (uint32_t)(K / 32);
            const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
            const bool cache_hit  = bctx->q8_1_valid &&
                bctx->q8_1_src_lo == base_b &&
                bctx->q8_1_k      == (uint32_t)K &&
                bctx->q8_1_n      == (uint32_t)b->ne[1] &&
                bctx->q8_1_ne12   == (uint32_t)n_tok &&
                bctx->q8_1_nb11   == (uint32_t)b->nb[1] &&
                bctx->q8_1_nb12   == (uint32_t)b->nb[2];
            if (!cache_hit) {
                struct ka_quantize_q8_1 qka = {
                    .ptr_src = base_b,
                    .ptr_qs  = ptr_qs,
                    .ptr_ds  = ptr_ds,
                    .n_blks  = n_blks,
                    .nb11    = (uint32_t)b->nb[1],
                    .nb12    = (uint32_t)b->nb[2],
                    .n_cols  = (uint32_t)b->ne[1],
                    .k_bytes = (uint32_t)K,
                    .pad     = 0u,
                };
                bctx->next_no_barrier = false;
                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_quantize_q8_1,
                    q_gx, (uint32_t)b->ne[1], (uint32_t)n_tok,
                    128u, 1u, 1u,
                    0u, &qka, sizeof(qka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    bctx->q8_1_valid = false;
                    return st;
                }
                uint64_t span = (uint64_t)ggml_nbytes(b);
                if (b->ne[1] > 1) {
                    uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
                    if (s1 > span) span = s1;
                }
                if (b->ne[2] > 1) {
                    uint64_t s2 = (uint64_t)(b->ne[2] - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
                    if (s2 > span) span = s2;
                }
                bctx->q8_1_valid  = true;
                bctx->q8_1_src_lo = base_b;
                bctx->q8_1_src_hi = base_b + span;
                bctx->q8_1_k      = (uint32_t)K;
                bctx->q8_1_n      = (uint32_t)b->ne[1];
                bctx->q8_1_ne12   = (uint32_t)n_tok;
                bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                bctx->q8_1_nb12   = (uint32_t)b->nb[2];
            }
            if (grp8_kern != NULL) {
                const uint64_t ptr_tiles = bctx->q8_1_scratch_va + (uint64_t)tiles_off;
                const uint32_t n_used_mul = (n_used >= 2)
                    ? (uint32_t)((((uint64_t)1u << 32) + (uint64_t)n_used - 1u) / (uint64_t)n_used)
                    : 0u;
                struct ka_moe_group gka = {
                    .ptr_ids     = base_ids,
                    .ptr_tiles   = ptr_tiles,
                    .ids_nb0     = (uint32_t)ids->nb[0],
                    .ids_nb1     = (uint32_t)ids->nb[1],
                    .n_used      = (uint32_t)n_used,
                    .n_tok       = (uint32_t)n_tok,
                    .n_mats      = (uint32_t)n_mats,
                    .max_tiles   = (uint32_t)max_tiles,
                    .n_used_mul  = n_used_mul,
                    .total_pairs = (uint32_t)total_pairs,
                    .pad         = {0u, 0u, 0u, 0u},
                };
                /* Run moe_group_ids concurrently with quantize_q8_1 when !cache_hit */
                bctx->next_no_barrier = !cache_hit;
                enum ggml_status st = dispatch_async(
                    bctx, bctx->k_moe_group_ids,
                    256u, 1u, 1u,
                    256u, 1u, 1u,
                    0u, &gka, sizeof(gka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                struct ka_mul_mat_id_grp8 mka8 = {
                    .ptr_a      = base_a,
                    .ptr_qs     = ptr_qs,
                    .ptr_ds     = ptr_ds,
                    .ptr_c      = base_c,
                    .ptr_tiles  = ptr_tiles,
                    .k          = (uint32_t)K,
                    .m          = (uint32_t)M,
                    .nb01       = (uint32_t)as->nb[1],
                    .nb02       = (uint32_t)as->nb[2],
                    .nb1        = (uint32_t)dst->nb[1],
                    .nb2        = (uint32_t)dst->nb[2],
                    .b_ne1      = (uint32_t)b->ne[1],
                    .b_has_slot = (b->ne[1] > 1) ? 1u : 0u,
                    .pad        = {0u, 0u},
                };
                bctx->next_no_barrier = false;
                return dispatch_async(
                    bctx, grp8_kern,
                    (uint32_t)(((M + 1) / 2) * 32), (uint32_t)max_tiles, 1u,
                    32u, 1u, 1u,
                    0u, &mka8, sizeof(mka8)
                );
            }
            struct ka_mul_mat_id_q8_1 mka = {
                .ptr_a        = base_a,
                .ptr_qs       = ptr_qs,
                .ptr_ds       = ptr_ds,
                .ptr_c        = base_c,
                .k            = (uint32_t)K,
                .nb01         = (uint32_t)as->nb[1],
                .nb02         = (uint32_t)as->nb[2],
                .nb1          = (uint32_t)dst->nb[1],
                .nb2          = (uint32_t)dst->nb[2],
                .ids_nb0      = (uint32_t)ids->nb[0],
                .m            = (uint32_t)M,
                .b_ne1        = (uint32_t)b->ne[1],
                .ptr_ids      = base_ids,
                .ids_nb1      = (uint32_t)ids->nb[1],
                .b_col_stride = (b->ne[1] == 1) ? 0u : 1u,
            };
            const uint32_t gx = (((uint32_t)M + 3u) / 4u) * 32u;
            return dispatch_async(
                bctx, q8_1_kern,
                gx, (uint32_t)n_used, (uint32_t)n_tok,
                32u, 1u, 1u,
                0u, &mka, sizeof(mka)
            );
        }
    }

    spasm_kernel * kern = NULL;
    uint32_t k_arg = (uint32_t)K;
    uint32_t rows_per_wave = 1u;
    switch (as->type) {
        case GGML_TYPE_F32:
            kern = bctx->k_mul_mat_id_f32;
            break;
        case GGML_TYPE_F16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_id_f16_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_id_f16;
            }
            break;
        case GGML_TYPE_BF16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = bctx->k_mul_mat_id_bf16_vec;
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = bctx->k_mul_mat_id_bf16;
            }
            break;
        case GGML_TYPE_Q8_0:
            if (K >= 512 && (K % 512) == 0) {
                kern          = bctx->k_mul_mat_id_q8_0_vec4;
                k_arg         = (uint32_t)(K / 512);
                rows_per_wave = 8u;
            } else {
                kern = bctx->k_mul_mat_id_q8_0;
            }
            break;
        case GGML_TYPE_Q4_0:
            if (K >= 512 && (K % 512) == 0) {
                kern          = bctx->k_mul_mat_id_q4_0_vec8;
                rows_per_wave = 8u;
            } else {
                kern = bctx->k_mul_mat_id_q4_0;
            }
            break;
        case GGML_TYPE_Q4_K:
            kern          = bctx->k_mul_mat_id_q4_k_vec;
            rows_per_wave = 8u;
            break;
        case GGML_TYPE_Q6_K:
            kern          = bctx->k_mul_mat_id_q6_k_vec;
            rows_per_wave = 4u;
            break;
        default:
            return GGML_STATUS_FAILED;
    }

    const uint32_t gx = (((uint32_t)M + rows_per_wave - 1u) / rows_per_wave) * 32u;
    const uint32_t nb11_eff = (b->ne[1] == 1) ? 0u : (uint32_t)b->nb[1];

    for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
        const uint32_t t_chunk = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
        struct ka_mul_mat_id ka = {
            .ptr_a   = base_a,
            .ptr_b   = base_b   + (uint64_t)t0 * b->nb[2],
            .ptr_c   = base_c   + (uint64_t)t0 * dst->nb[2],
            .k       = k_arg,
            .nb01    = (uint32_t)as->nb[1],
            .nb02    = (uint32_t)as->nb[2],
            .nb11    = nb11_eff,
            .nb12    = (uint32_t)b->nb[2],
            .nb1     = (uint32_t)dst->nb[1],
            .nb2     = (uint32_t)dst->nb[2],
            .ids_nb0 = (uint32_t)ids->nb[0],
            .m       = (uint32_t)M,
            .ids_nb1 = (uint32_t)ids->nb[1],
            .ptr_ids = base_ids + (uint64_t)t0 * ids->nb[1],
            .pad     = {0, 0},
        };
        enum ggml_status st = dispatch_async(
            bctx, kern,
            gx, (uint32_t)n_used, t_chunk,
            32u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

/* ========================================================================= */
/* Backend (stream) interface                                                */
/* ========================================================================= */

static const char * spasm_backend_get_name(ggml_backend_t backend) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    return bctx->dev_ctx->name;
}

static void spasm_backend_free(ggml_backend_t backend) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    if (bctx) {
        if (bctx->queue) {
            spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
        }
        spasm_kernel_unload(bctx->k_quantize_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_f32);
        spasm_kernel_unload(bctx->k_mul_mat_f32_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_f16);
        spasm_kernel_unload(bctx->k_mul_mat_f16_vec);
        spasm_kernel_unload(bctx->k_mul_mat_f16_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_f16_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_vec);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q8_0_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_vec8);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_q8_1_v1);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q4_0_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_vec);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_vec2);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_q8_1_v1);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q4_k_wmma_lg);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_vec);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_vec2);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_q8_1_v1);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_wmma);
        spasm_kernel_unload(bctx->k_mul_mat_q6_k_wmma_lg);
        spasm_kernel_unload(bctx->k_add_f32);
        spasm_kernel_unload(bctx->k_add_n_f32);
        spasm_kernel_unload(bctx->k_concat_f32);
        spasm_kernel_unload(bctx->k_mul_f32);
        spasm_kernel_unload(bctx->k_scale_f32);
        spasm_kernel_unload(bctx->k_silu_f32);
        spasm_kernel_unload(bctx->k_sigmoid_f32);
        spasm_kernel_unload(bctx->k_softplus_f32);
        spasm_kernel_unload(bctx->k_cpy_f32_f32);
        spasm_kernel_unload(bctx->k_transpose_f32);
        spasm_kernel_unload(bctx->k_cpy_f32_f16);
        spasm_kernel_unload(bctx->k_cpy_f16_f32);
        spasm_kernel_unload(bctx->k_cpy_f32_q8_0);
        spasm_kernel_unload(bctx->k_cpy_q8_0_f32);
        spasm_kernel_unload(bctx->k_cpy_q8_0_q8_0);
        spasm_kernel_unload(bctx->k_rms_norm_f32);
        spasm_kernel_unload(bctx->k_rms_norm_f32_w32);
        spasm_kernel_unload(bctx->k_rms_norm_mul_f32);
        spasm_kernel_unload(bctx->k_add_rms_norm_mul_f32);
        spasm_kernel_unload(bctx->k_l2_norm_f32);
        spasm_kernel_unload(bctx->k_soft_max_f32);
        spasm_kernel_unload(bctx->k_get_rows_f32);
        spasm_kernel_unload(bctx->k_get_rows_f16);
        spasm_kernel_unload(bctx->k_get_rows_q8_0);
        spasm_kernel_unload(bctx->k_get_rows_q4_0);
        spasm_kernel_unload(bctx->k_get_rows_q4_k);
        spasm_kernel_unload(bctx->k_get_rows_q6_k);
        spasm_kernel_unload(bctx->k_set_rows_f32_f16);
        spasm_kernel_unload(bctx->k_set_rows_f32_f32);
        spasm_kernel_unload(bctx->k_set_rows_f32_q8_0);
        spasm_kernel_unload(bctx->k_swiglu_f32);
        spasm_kernel_unload(bctx->k_fill_f32);
        spasm_kernel_unload(bctx->k_fill_f16);
        spasm_kernel_unload(bctx->k_rope_f32);
        spasm_kernel_unload(bctx->k_mrope_f32);
        spasm_kernel_unload(bctx->k_ssm_conv_f32);
        spasm_kernel_unload(bctx->k_ssm_conv_f32_tiled);
        spasm_kernel_unload(bctx->k_gdn_128_f32);
        spasm_kernel_unload(bctx->k_gdn_128_prefill_f32);
        spasm_kernel_unload(bctx->k_gdn_gen_f32);
        spasm_kernel_unload(bctx->k_flash_attn_f16_vec);
        spasm_kernel_unload(bctx->k_flash_attn_f16_wmma_128);
        spasm_kernel_unload(bctx->k_flash_attn_f16_wmma_256);
        spasm_kernel_unload(bctx->k_flash_attn_f16_wmma_512);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_vec);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_wmma_128);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_wmma_256);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_wmma_512);
        spasm_kernel_unload(bctx->k_flash_attn_split_reduce);
        spasm_kernel_unload(bctx->k_sub_f32);
        spasm_kernel_unload(bctx->k_div_f32);
        spasm_kernel_unload(bctx->k_sqrt_f32);
        spasm_kernel_unload(bctx->k_clamp_f32);
        spasm_kernel_unload(bctx->k_repeat_f32);
        spasm_kernel_unload(bctx->k_repeat_b16);
        spasm_kernel_unload(bctx->k_sum_rows_f32);
        spasm_kernel_unload(bctx->k_add_id_f32);
        spasm_kernel_unload(bctx->k_argsort_f32);
        spasm_kernel_unload(bctx->k_mul_mat_id_f32);
        spasm_kernel_unload(bctx->k_mul_mat_id_f16);
        spasm_kernel_unload(bctx->k_mul_mat_id_f16_vec);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_0);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_0_vec8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_vec);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_vec);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_q8_1);
        spasm_kernel_unload(bctx->k_get_rows_bf16);
        spasm_kernel_unload(bctx->k_get_rows_q5_k);
        spasm_kernel_unload(bctx->k_get_rows_iq4_xs);
        spasm_kernel_unload(bctx->k_get_rows_mxfp4);
        spasm_kernel_unload(bctx->k_mul_mat_bf16);
        spasm_kernel_unload(bctx->k_mul_mat_bf16_vec);
        spasm_kernel_unload(bctx->k_mul_mat_bf16_vec4);
        spasm_kernel_unload(bctx->k_mul_mat_q5_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_xs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_mxfp4_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_bf16);
        spasm_kernel_unload(bctx->k_mul_mat_id_bf16_vec);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_xs_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_mxfp4_q8_1);
        spasm_kernel_unload(bctx->k_tanh_f32);
        spasm_kernel_unload(bctx->k_gelu_f32);
        spasm_kernel_unload(bctx->k_log_f32);
        spasm_kernel_unload(bctx->k_cpy_i32_f32);
        spasm_kernel_unload(bctx->k_geglu_f32);
        spasm_kernel_unload(bctx->k_swiglu_oai_f32);
        spasm_kernel_unload(bctx->k_pad_f32);
        spasm_kernel_unload(bctx->k_flash_attn_q8_0_vec_512);
        spasm_kernel_unload(bctx->k_get_rows_q5_0);
        spasm_kernel_unload(bctx->k_get_rows_iq4_nl);
        spasm_kernel_unload(bctx->k_get_rows_nvfp4);
        spasm_kernel_unload(bctx->k_mul_mat_q5_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_iq4_nl_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_nvfp4_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_0_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_nl_q8_1);
        spasm_kernel_unload(bctx->k_mul_mat_id_nvfp4_q8_1);
        spasm_kernel_unload(bctx->k_moe_group_ids);
        spasm_kernel_unload(bctx->k_mul_mat_id_mxfp4_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_iq4_xs_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q4_k_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q6_k_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_k_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_nvfp4_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q8_0_q8_1_grp8);
        spasm_kernel_unload(bctx->k_mul_mat_id_q5_0_q8_1_grp8);
        if (bctx->q8_1_scratch) {
            spasm_buffer_free(bctx->q8_1_scratch);
        }
        free(bctx->ref_table);
        spasm_queue_destroy(bctx->queue);
        free(bctx);
    }
    free(backend);
}

static void spasm_backend_synchronize(ggml_backend_t backend) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    if (bctx->pending_dispatches > 0) {
        spasm_status st = spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
        if (st != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: synchronize failed (%d): %s\n",
                    (int)st, spasm_last_error());
        }
        bctx->pending_dispatches = 0;
    }
}

#define SPASM_HAZARD_MAX 64

struct spasm_va_range {
    uint64_t lo;
    uint64_t hi;
};

struct spasm_hazard_state {
    struct spasm_va_range writes[SPASM_HAZARD_MAX];
    struct spasm_va_range reads[SPASM_HAZARD_MAX];
    uint32_t n_writes;
    uint32_t n_reads;
};

static bool tensor_va_range(const struct ggml_tensor * t, struct spasm_va_range * out) {
    if (!t || !t->data) {
        return false;
    }
    uint64_t base = (uint64_t)(uintptr_t)t->data;
    size_t blck  = (size_t)ggml_blck_size(t->type);
    size_t tsize = ggml_type_size(t->type);
    uint64_t max_off = (uint64_t)tsize;
    if (t->ne[0] > 0 && blck > 0) {
        uint64_t nb0_cnt = ((uint64_t)t->ne[0] + blck - 1u) / blck;
        if (nb0_cnt > 1u) {
            max_off += (nb0_cnt - 1u) * (uint64_t)t->nb[0];
        }
    }
    for (int d = 1; d < GGML_MAX_DIMS; d++) {
        if (t->ne[d] > 1) {
            max_off += (uint64_t)(t->ne[d] - 1) * (uint64_t)t->nb[d];
        }
    }
    uint64_t nb = (uint64_t)ggml_nbytes(t);
    if (nb > max_off) {
        max_off = nb;
    }
    out->lo = base;
    out->hi = base + max_off;
    return true;
}

static bool va_overlaps(const struct spasm_va_range * a, const struct spasm_va_range * b) {
    return a->lo < b->hi && b->lo < a->hi;
}

static bool hazard_prepare_multi(
    struct spasm_hazard_state * haz,
    const struct ggml_tensor * const * dsts,
    int n_dsts,
    const struct ggml_tensor * const * srcs,
    int n_srcs
) {
    struct spasm_va_range w_rngs[2];
    struct spasm_va_range r_rngs[GGML_MAX_SRC];
    int n_w = 0;
    int n_r = 0;
    for (int d = 0; d < n_dsts && d < 2; d++) {
        if (dsts[d] && tensor_va_range(dsts[d], &w_rngs[n_w])) {
            n_w++;
        }
    }
    for (int s = 0; s < n_srcs && s < GGML_MAX_SRC; s++) {
        if (srcs[s] && tensor_va_range(srcs[s], &r_rngs[n_r])) {
            n_r++;
        }
    }

    bool need_barrier = (haz->n_writes == 0 && haz->n_reads == 0) ||
                        (haz->n_writes + (uint32_t)n_w > SPASM_HAZARD_MAX) ||
                        (haz->n_reads + (uint32_t)n_r > SPASM_HAZARD_MAX);

    if (!need_barrier) {
        for (int r = 0; r < n_r && !need_barrier; r++) {
            for (uint32_t w = 0; w < haz->n_writes; w++) {
                if (va_overlaps(&r_rngs[r], &haz->writes[w])) {
                    need_barrier = true;
                    break;
                }
            }
        }
    }
    if (!need_barrier) {
        for (int d = 0; d < n_w && !need_barrier; d++) {
            for (uint32_t w = 0; w < haz->n_writes && !need_barrier; w++) {
                if (va_overlaps(&w_rngs[d], &haz->writes[w])) {
                    need_barrier = true;
                }
            }
            for (uint32_t r = 0; r < haz->n_reads && !need_barrier; r++) {
                if (va_overlaps(&w_rngs[d], &haz->reads[r])) {
                    need_barrier = true;
                }
            }
        }
    }

    if (need_barrier) {
        haz->n_writes = 0;
        haz->n_reads  = 0;
    }
    for (int d = 0; d < n_w && haz->n_writes < SPASM_HAZARD_MAX; d++) {
        haz->writes[haz->n_writes++] = w_rngs[d];
    }
    for (int r = 0; r < n_r && haz->n_reads < SPASM_HAZARD_MAX; r++) {
        haz->reads[haz->n_reads++] = r_rngs[r];
    }
    return !need_barrier;
}

static bool hazard_prepare(
    struct spasm_hazard_state * haz,
    const struct ggml_tensor * dst,
    const struct ggml_tensor * const * srcs,
    int n_srcs
) {
    return hazard_prepare_multi(haz, &dst, 1, srcs, n_srcs);
}

static void ref_table_reset(struct spasm_ggml_backend_ctx * bctx, int n_nodes) {
    uint32_t need = (uint32_t)(n_nodes > 0 ? n_nodes : 1) * 4u;
    if (need < 1024u) {
        need = 1024u;
    }
    uint32_t cap = 1024u;
    while (cap < need && cap < (1u << 24)) {
        cap <<= 1;
    }
    if (cap > bctx->ref_cap) {
        struct spasm_ref_slot * nt = (struct spasm_ref_slot *)calloc(cap, sizeof(*nt));
        if (!nt) {
            return;
        }
        free(bctx->ref_table);
        bctx->ref_table = nt;
        bctx->ref_cap   = cap;
        bctx->ref_epoch = 0u;
    }
    bctx->ref_epoch++;
    if (bctx->ref_epoch == 0u) {
        memset(bctx->ref_table, 0, (size_t)bctx->ref_cap * sizeof(*bctx->ref_table));
        bctx->ref_epoch = 1u;
    }
}

static inline uint32_t ref_hash_ptr(const struct ggml_tensor * p, uint32_t mask) {
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x & mask;
}

static void ref_table_inc(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * p) {
    if (!p || !bctx->ref_table) {
        return;
    }
    const uint32_t mask  = bctx->ref_cap - 1u;
    const uint32_t epoch = bctx->ref_epoch;
    uint32_t idx = ref_hash_ptr(p, mask);
    for (uint32_t step = 0; step < bctx->ref_cap; step++) {
        struct spasm_ref_slot * s = &bctx->ref_table[idx];
        if (s->epoch != epoch) {
            s->ptr   = p;
            s->count = 1u;
            s->epoch = epoch;
            return;
        }
        if (s->ptr == p) {
            s->count++;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static uint32_t ref_table_get(const struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * p) {
    if (!p || !bctx->ref_table) {
        return UINT32_MAX;
    }
    const uint32_t mask  = bctx->ref_cap - 1u;
    const uint32_t epoch = bctx->ref_epoch;
    uint32_t idx = ref_hash_ptr(p, mask);
    for (uint32_t step = 0; step < bctx->ref_cap; step++) {
        const struct spasm_ref_slot * s = &bctx->ref_table[idx];
        if (s->epoch != epoch) {
            return 0u;
        }
        if (s->ptr == p) {
            return s->count;
        }
        idx = (idx + 1u) & mask;
    }
    return UINT32_MAX;
}

static int next_compute_node_idx(const struct ggml_cgraph * cgraph, int after_idx, int n_nodes) {
    for (int k = after_idx + 1; k < n_nodes; k++) {
        struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, k);
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
            t->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        return k;
    }
    return -1;
}

static bool can_fuse_rms_norm_mul(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * node,
    struct ggml_tensor ** out_next,
    const struct ggml_tensor ** out_w,
    int * out_last_idx
) {
    if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    struct ggml_tensor * next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    if (next->op != GGML_OP_MUL ||
        (next->src[0] != node && next->src[1] != node)) {
        return false;
    }
    const struct ggml_tensor * w = (next->src[0] == node) ? next->src[1] : next->src[0];
    if (w == NULL ||
        w->type != GGML_TYPE_F32 ||
        w->ne[0] != node->ne[0] ||
        w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->nb[0] != sizeof(float) ||
        w->data == next->data ||
        !ggml_are_same_shape(node->src[0], next) ||
        next->nb[0] != sizeof(float) ||
        next->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    if (ref_table_get(bctx, node) != 1u) {
        return false;
    }
    *out_next     = next;
    *out_w        = w;
    *out_last_idx = next_idx;
    return true;
}

static bool can_fuse_add_rms_norm_mul(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * add_node,
    struct ggml_tensor ** out_norm,
    struct ggml_tensor ** out_mul,
    const struct ggml_tensor ** out_w,
    int * out_last_idx
) {
    const struct ggml_tensor * a = add_node->src[0];
    const struct ggml_tensor * b = add_node->src[1];
    if (!a || !b ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(add_node) ||
        !ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, add_node) ||
        add_node->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    int norm_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (norm_idx < 0) {
        return false;
    }
    struct ggml_tensor * norm_node = ggml_graph_node((struct ggml_cgraph *)cgraph, norm_idx);
    if (norm_node->op != GGML_OP_RMS_NORM ||
        norm_node->src[0] != add_node) {
        return false;
    }
    struct ggml_tensor * mul_node = NULL;
    const struct ggml_tensor * w = NULL;
    int mul_idx = norm_idx;
    if (!can_fuse_rms_norm_mul(bctx, cgraph, norm_idx, n_nodes, norm_node, &mul_node, &w, &mul_idx)) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) ||
        add_node->data == w->data ||
        mul_node->data == add_node->data) {
        return false;
    }
    *out_norm     = norm_node;
    *out_mul      = mul_node;
    *out_w        = w;
    *out_last_idx = mul_idx;
    return true;
}

static bool can_fuse_add_chain(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * first_add,
    const struct ggml_tensor * out_srcs[8],
    int * out_count,
    struct ggml_tensor ** out_last_add,
    int * out_last_idx
) {
    if (i + 1 >= n_nodes || (first_add->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    if (first_add->type != GGML_TYPE_F32 ||
        first_add->ne[2] != 1 || first_add->ne[3] != 1 ||
        first_add->ne[0] <= 0 || first_add->ne[0] > (int64_t)UINT32_MAX ||
        first_add->ne[1] <= 0 || first_add->ne[1] > 65535 ||
        first_add->nb[0] != sizeof(float) ||
        first_add->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * s0 = first_add->src[0];
    const struct ggml_tensor * s1 = first_add->src[1];
    if (!s0 || !s1 ||
        s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(s0, first_add) || !ggml_are_same_shape(s1, first_add) ||
        s0->nb[0] != sizeof(float) || s1->nb[0] != sizeof(float) ||
        s0->nb[1] > (size_t)UINT32_MAX ||
        (first_add->ne[1] > 1 && s1->nb[1] != s0->nb[1])) {
        return false;
    }

    const struct ggml_tensor * srcs[8];
    srcs[0] = s0;
    srcs[1] = s1;
    int count = 2;

    struct ggml_tensor * prev = (struct ggml_tensor *)first_add;
    int prev_idx = i;

    while (count < 8) {
        if ((prev->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, prev) != 1u) {
            break;
        }
        int next_idx = -1;
        for (int k = prev_idx + 1; k < n_nodes; k++) {
            struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, k);
            if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
                t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
                t->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            next_idx = k;
            break;
        }
        if (next_idx < 0) {
            break;
        }
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
        if (cand->op != GGML_OP_ADD) {
            break;
        }
        /* Leave residual ADD + RMS_NORM + MUL intact for fuse_add_rms */
        struct ggml_tensor * dn = NULL;
        struct ggml_tensor * dm = NULL;
        const struct ggml_tensor * dw = NULL;
        int dlast = next_idx;
        if (can_fuse_add_rms_norm_mul(bctx, cgraph, next_idx, n_nodes, cand, &dn, &dm, &dw, &dlast)) {
            break;
        }
        const struct ggml_tensor * other = NULL;
        if (cand->src[0] == prev && cand->src[1] != prev) {
            other = cand->src[1];
        } else if (cand->src[1] == prev && cand->src[0] != prev) {
            other = cand->src[0];
        } else {
            break;
        }
        if (!other ||
            other->type != GGML_TYPE_F32 || cand->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(other, first_add) || !ggml_are_same_shape(cand, first_add) ||
            other->nb[0] != sizeof(float) || cand->nb[0] != sizeof(float) ||
            cand->nb[1] > (size_t)UINT32_MAX ||
            (first_add->ne[1] > 1 && other->nb[1] != srcs[0]->nb[1])) {
            break;
        }

        srcs[count++] = other;
        prev = cand;
        prev_idx = next_idx;
    }

    if (count < 3) {
        return false;
    }

    /* Ensure final dst does not partially overlap any input unless exact same address & row stride */
    struct spasm_va_range d_rng;
    if (tensor_va_range(prev, &d_rng)) {
        for (int p = 0; p < count; p++) {
            struct spasm_va_range s_rng;
            if (tensor_va_range(srcs[p], &s_rng) && va_overlaps(&d_rng, &s_rng)) {
                if (prev->data != srcs[p]->data ||
                    (prev->ne[1] > 1 && prev->nb[1] != srcs[p]->nb[1])) {
                    return false;
                }
            }
        }
    }

    for (int p = 0; p < count; p++) {
        out_srcs[p] = srcs[p];
    }
    *out_count    = count;
    *out_last_add = prev;
    *out_last_idx = prev_idx;
    return true;
}

static enum ggml_status op_add_n_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * const srcs[8],
    int count,
    struct ggml_tensor * dst
) {
    struct ka_add_n ka;
    memset(&ka, 0, sizeof(ka));
    for (int p = 0; p < count; p++) {
        ka.ptr_in[p] = tensor_va(srcs[p]);
    }
    ka.ptr_dst = tensor_va(dst);
    ka.ne0     = (uint32_t)dst->ne[0];
    ka.count   = (uint32_t)count;
    ka.src_nb1 = (uint32_t)srcs[0]->nb[1];
    ka.dst_nb1 = (uint32_t)dst->nb[1];
    return dispatch_async(
        bctx, bctx->k_add_n_f32,
        align_up_u32(ka.ne0, 64u), (uint32_t)dst->ne[1], 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status spasm_backend_graph_compute(
    ggml_backend_t backend,
    struct ggml_cgraph * cgraph
) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    const int pmode = spasm_profile_mode();
    const bool prof = (pmode == 1);
    const bool prof_fast = (pmode == 2);
    double t_graph_start = prof_fast ? now_us() : 0.0;
    uint32_t d_graph_start = bctx->pending_dispatches;
    uint32_t c_graph_start = bctx->concurrent_dispatches;
    double op_us[GGML_OP_COUNT];
    uint32_t op_cnt[GGML_OP_COUNT];
    uint32_t op_disp[GGML_OP_COUNT];
    if (prof) {
        memset(op_us, 0, sizeof(op_us));
        memset(op_cnt, 0, sizeof(op_cnt));
        memset(op_disp, 0, sizeof(op_disp));
    }

    struct spasm_hazard_state haz;
    haz.n_writes = 0;
    haz.n_reads  = 0;
    bctx->next_no_barrier = false;
    bctx->q8_1_valid      = false;
    bctx->batch_doorbell  = !prof;

    ref_table_reset(bctx, n_nodes);
    for (int i = 0; i < n_nodes; i++) {
        struct ggml_tensor * t = ggml_graph_node(cgraph, i);
        if (t->view_src) {
            ref_table_inc(bctx, t->view_src);
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (t->src[s]) {
                ref_table_inc(bctx, t->src[s]);
            }
        }
    }

    for (int i = 0; i < n_nodes; i++) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        if (node->op == GGML_OP_NONE ||
            node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE) {
            continue;
        }

        double t0 = 0.0;
        uint32_t d0 = bctx->pending_dispatches;
        if (prof) {
            spasm_backend_synchronize(backend);
            d0 = bctx->pending_dispatches;
            t0 = now_us();
        }

        struct ggml_tensor * fused_norm = NULL;
        struct ggml_tensor * fused_next = NULL;
        const struct ggml_tensor * fused_w = NULL;
        int fused_last_idx = i;
        const struct ggml_tensor * add_chain_srcs[8];
        int add_chain_count = 0;
        struct ggml_tensor * add_chain_dst = NULL;
        int add_chain_last_idx = i;
        const bool fuse_add_rms = (node->op == GGML_OP_ADD) &&
            can_fuse_add_rms_norm_mul(bctx, cgraph, i, n_nodes, node, &fused_norm, &fused_next, &fused_w, &fused_last_idx);
        const bool fuse_add_n = (!fuse_add_rms) && (node->op == GGML_OP_ADD) &&
            can_fuse_add_chain(bctx, cgraph, i, n_nodes, node, add_chain_srcs, &add_chain_count, &add_chain_dst, &add_chain_last_idx);
        const bool fuse_rms = (!fuse_add_rms) && (node->op == GGML_OP_RMS_NORM) &&
            can_fuse_rms_norm_mul(bctx, cgraph, i, n_nodes, node, &fused_next, &fused_w, &fused_last_idx);

        if (!prof) {
            if (fuse_add_rms) {
                const struct ggml_tensor * fdsts[2] = { node, fused_next };
                const struct ggml_tensor * fsrcs[3] = { node->src[0], node->src[1], fused_w };
                bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, 3);
            } else if (fuse_add_n) {
                bctx->next_no_barrier = hazard_prepare(&haz, add_chain_dst, add_chain_srcs, add_chain_count);
            } else if (fuse_rms) {
                const struct ggml_tensor * fsrcs[2] = { node->src[0], fused_w };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 2);
            } else {
                const struct ggml_tensor * srcs[GGML_MAX_SRC];
                int n_srcs = 0;
                const int src_limit = (node->op == GGML_OP_CPY) ? 1 : GGML_MAX_SRC;
                for (int s = 0; s < src_limit; s++) {
                    if (node->src[s]) {
                        srcs[n_srcs++] = node->src[s];
                    }
                }
                bctx->next_no_barrier = hazard_prepare(&haz, node, srcs, n_srcs);
            }
        } else {
            bctx->next_no_barrier = false;
        }

        if (bctx->q8_1_valid) {
            struct spasm_va_range q_rng = { bctx->q8_1_src_lo, bctx->q8_1_src_hi };
            struct spasm_va_range d_rng;
            const struct ggml_tensor * primary_dst = fuse_add_n ? add_chain_dst : node;
            if (tensor_va_range(primary_dst, &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                bctx->q8_1_valid = false;
            }
            if (fuse_add_rms && tensor_va_range(fused_next, &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                bctx->q8_1_valid = false;
            } else if (fuse_rms && tensor_va_range(fused_next, &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                bctx->q8_1_valid = false;
            }
        }

        enum ggml_status st = GGML_STATUS_SUCCESS;
        switch (node->op) {
            case GGML_OP_MUL_MAT:
                st = op_mul_mat(bctx, node);
                break;

            case GGML_OP_MUL_MAT_ID:
                st = op_mul_mat_id(bctx, node);
                break;

            case GGML_OP_ADD:
                if (fuse_add_rms) {
                    st = op_add_rms_norm_mul(bctx, node, fused_norm, fused_w, fused_next);
                    i = fused_last_idx;
                } else if (fuse_add_n) {
                    st = op_add_n_f32(bctx, add_chain_srcs, add_chain_count, add_chain_dst);
                    i = add_chain_last_idx;
                } else {
                    st = op_binary_f32(bctx, node, bctx->k_add_f32);
                }
                break;

            case GGML_OP_ADD_ID:
                st = op_add_id_f32(bctx, node);
                break;

            case GGML_OP_SUB:
                st = op_binary_f32(bctx, node, bctx->k_sub_f32);
                break;

            case GGML_OP_MUL:
                st = op_binary_f32(bctx, node, bctx->k_mul_f32);
                break;

            case GGML_OP_DIV:
                st = op_binary_f32(bctx, node, bctx->k_div_f32);
                break;

            case GGML_OP_SQRT:
                st = op_unary_f32(bctx, node, bctx->k_sqrt_f32);
                break;

            case GGML_OP_LOG:
                st = op_unary_f32(bctx, node, bctx->k_log_f32);
                break;

            case GGML_OP_PAD:
                st = op_pad_f32(bctx, node);
                break;

            case GGML_OP_CLAMP:
                st = op_clamp_f32(bctx, node);
                break;

            case GGML_OP_REPEAT:
                st = op_repeat(bctx, node);
                break;

            case GGML_OP_SUM_ROWS:
                st = op_sum_rows_f32(bctx, node);
                break;

            case GGML_OP_ARGSORT:
                st = op_argsort_f32(bctx, node);
                break;

            case GGML_OP_SCALE:
                st = op_scale_f32(bctx, node);
                break;

            case GGML_OP_UNARY: {
                enum ggml_unary_op uop = ggml_get_unary_op(node);
                if (uop == GGML_UNARY_OP_SILU) {
                    st = op_unary_f32(bctx, node, bctx->k_silu_f32);
                } else if (uop == GGML_UNARY_OP_SIGMOID) {
                    st = op_unary_f32(bctx, node, bctx->k_sigmoid_f32);
                } else if (uop == GGML_UNARY_OP_SOFTPLUS) {
                    st = op_unary_f32(bctx, node, bctx->k_softplus_f32);
                } else if (uop == GGML_UNARY_OP_TANH) {
                    st = op_unary_f32(bctx, node, bctx->k_tanh_f32);
                } else if (uop == GGML_UNARY_OP_GELU) {
                    st = op_unary_f32(bctx, node, bctx->k_gelu_f32);
                } else {
                    fprintf(stderr, "ggml-spasm: unsupported unary op %s\n", ggml_op_desc(node));
                    return GGML_STATUS_FAILED;
                }
                break;
            }

            case GGML_OP_CONCAT:
                st = op_concat(bctx, node);
                break;

            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_DUP:
                st = op_cpy(bctx, node);
                break;

            case GGML_OP_RMS_NORM:
                if (fuse_rms) {
                    st = op_rms_norm_mul(bctx, node, fused_w, fused_next);
                    i = fused_last_idx;
                } else {
                    st = op_norm_f32(bctx, node, bctx->k_rms_norm_f32);
                }
                break;

            case GGML_OP_L2_NORM:
                st = op_norm_f32(bctx, node, bctx->k_l2_norm_f32);
                break;

            case GGML_OP_SOFT_MAX:
                st = op_soft_max(bctx, node);
                break;

            case GGML_OP_GET_ROWS:
                st = op_get_rows(bctx, node);
                break;

            case GGML_OP_SET_ROWS:
                st = op_set_rows(bctx, node);
                break;

            case GGML_OP_GLU: {
                enum ggml_glu_op gop = ggml_get_glu_op(node);
                if (gop == GGML_GLU_OP_SWIGLU) {
                    st = op_swiglu(bctx, node);
                } else if (gop == GGML_GLU_OP_GEGLU) {
                    st = op_glu_2d(bctx, node, bctx->k_geglu_f32, 0.0f, 0.0f);
                } else if (gop == GGML_GLU_OP_SWIGLU_OAI) {
                    float alpha = 1.702f;
                    float limit = 7.0f;
                    memcpy(&alpha, (const float *)node->op_params + 2, sizeof(float));
                    memcpy(&limit, (const float *)node->op_params + 3, sizeof(float));
                    st = op_glu_2d(bctx, node, bctx->k_swiglu_oai_f32, -alpha * 1.44269504088896340736f, limit);
                } else {
                    fprintf(stderr, "ggml-spasm: unsupported glu op %s\n", ggml_op_desc(node));
                    return GGML_STATUS_FAILED;
                }
                break;
            }

            case GGML_OP_FILL:
                st = op_fill(bctx, node);
                break;

            case GGML_OP_ROPE:
                st = op_rope(bctx, node);
                break;

            case GGML_OP_SSM_CONV:
                st = op_ssm_conv(bctx, node);
                break;

            case GGML_OP_GATED_DELTA_NET:
                st = op_gated_delta_net(bctx, node);
                break;

            case GGML_OP_FLASH_ATTN_EXT:
                st = op_flash_attn_ext(bctx, node);
                break;

            default:
                fprintf(stderr, "ggml-spasm: unsupported op %s\n", ggml_op_desc(node));
                return GGML_STATUS_FAILED;
        }

        bctx->next_no_barrier = false;

        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        if (prof && node->op < GGML_OP_COUNT) {
            uint32_t dd = bctx->pending_dispatches - d0;
            spasm_backend_synchronize(backend);
            double dt = now_us() - t0;
            op_us[node->op] += dt;
            op_cnt[node->op] += 1;
            op_disp[node->op] += dd;
            if (dt > 5000.0) {
                fprintf(stderr, "  SLOW op=%s name=%s type0=%s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] src0=[%" PRId64 ",%" PRId64 "] dispatches=%u time=%.1f us\n",
                        ggml_op_name(node->op), node->name,
                        node->src[0] ? ggml_type_name(node->src[0]->type) : "-",
                        node->ne[0], node->ne[1], node->ne[2], node->ne[3],
                        node->src[0] ? node->src[0]->ne[0] : 0,
                        node->src[0] ? node->src[0]->ne[1] : 0,
                        dd, dt);
            }
        }
    }

    bctx->batch_doorbell = false;
    spasm_queue_flush(bctx->queue);

    if (prof_fast) {
        static double prev_end = 0.0;
        double t_submit = now_us() - t_graph_start;
        uint32_t n_disp = bctx->pending_dispatches - d_graph_start;
        uint32_t n_conc = bctx->concurrent_dispatches - c_graph_start;
        spasm_backend_synchronize(backend);
        double now = now_us();
        double t_total = now - t_graph_start;
        double gap = prev_end > 0.0 ? (t_graph_start - prev_end) : 0.0;
        prev_end = now;
        fprintf(stderr, "SPASM_FAST graph nodes=%d dispatches=%u concurrent=%u submit=%.1f us gpu_total=%.1f us gap=%.1f us\n",
                n_nodes, n_disp, n_conc, t_submit, t_total, gap);
    }

    if (prof) {
        static double prev_end = 0.0;
        double now = now_us();
        double gap = prev_end > 0.0 ? (now - prev_end) : 0.0;
        double tot = 0.0;
        for (int o = 0; o < GGML_OP_COUNT; o++) tot += op_us[o];
        fprintf(stderr, "=== SPASM_PROFILE graph (%d nodes, gpu=%.1f us, wall_since_prev=%.1f us) ===\n",
                n_nodes, tot, gap);
        prev_end = now;
        for (int o = 0; o < GGML_OP_COUNT; o++) {
            if (op_cnt[o] > 0 && op_us[o] > 50.0) {
                fprintf(stderr, "  %-12s calls=%4u dispatches=%5u total=%9.1f us (%5.1f%%)\n",
                        ggml_op_name((enum ggml_op)o), op_cnt[o], op_disp[o],
                        op_us[o], tot > 0 ? (op_us[o] * 100.0 / tot) : 0.0);
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i spasm_backend_i = {
    /* .get_name            = */ spasm_backend_get_name,
    /* .free                = */ spasm_backend_free,
    /* .set_tensor_async    = */ NULL,
    /* .get_tensor_async    = */ NULL,
    /* .set_tensor_2d_async = */ NULL,
    /* .get_tensor_2d_async = */ NULL,
    /* .cpy_tensor_async    = */ NULL,
    /* .synchronize         = */ spasm_backend_synchronize,
    /* .graph_plan_create   = */ NULL,
    /* .graph_plan_free     = */ NULL,
    /* .graph_plan_update   = */ NULL,
    /* .graph_plan_compute  = */ NULL,
    /* .graph_compute       = */ spasm_backend_graph_compute,
    /* .event_record        = */ NULL,
    /* .event_wait          = */ NULL,
    /* .graph_optimize      = */ NULL,
};

static ggml_guid_t spasm_backend_guid(void) {
    static ggml_guid guid = {
        0x53, 0x50, 0x41, 0x53, 0x4d, 0x2d, 0x52, 0x44,
        0x4e, 0x41, 0x34, 0x2d, 0x47, 0x47, 0x4d, 0x4c,
    };
    return &guid;
}

/* ========================================================================= */
/* Device interface                                                          */
/* ========================================================================= */

static const char * spasm_dev_get_name(ggml_backend_dev_t dev) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return dctx->name;
}

static const char * spasm_dev_get_description(ggml_backend_dev_t dev) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return dctx->description;
}

static void spasm_dev_get_memory(ggml_backend_dev_t dev, size_t * free_mem, size_t * total_mem) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    uint64_t avail = 0;
    if (spasm_ctx_device_available_vram_bytes(dctx->ctx, dctx->spasm_dev_idx, &avail) != SPASM_OK) {
        avail = dctx->vram_total;
    }
    *free_mem  = (size_t)avail;
    *total_mem = (size_t)dctx->vram_total;
}

static enum ggml_backend_dev_type spasm_dev_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void spasm_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    props->name        = dctx->name;
    props->description = dctx->description;
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id   = dctx->pci_bus_id[0] ? dctx->pci_bus_id : NULL;
    spasm_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async                 = true;
    props->caps.host_buffer           = false;
    props->caps.buffer_from_host_ptr  = false;
    props->caps.events                = false;
    props->caps.mmap_support          = false;
    props->caps.fast_async_host_input = false;
}

static ggml_backend_t spasm_dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    if (!ensure_device_open(dctx)) {
        return NULL;
    }

    struct spasm_ggml_backend_ctx * bctx =
        (struct spasm_ggml_backend_ctx *)calloc(1, sizeof(*bctx));
    if (!bctx) {
        return NULL;
    }
    bctx->dev_ctx = dctx;

    spasm_status st = spasm_queue_create(dctx->dev, &bctx->queue);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: queue_create failed (%d): %s\n",
                (int)st, spasm_last_error());
        free(bctx);
        return NULL;
    }

    bctx->k_quantize_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_QUANTIZE_Q8_1,    SPASM_KLEN_QUANTIZE_Q8_1,    "quantize_q8_1");
    bctx->k_mul_mat_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F32,      SPASM_KLEN_MUL_MAT_F32,      "mul_mat_f32");
    bctx->k_mul_mat_f32_vec4 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F32_VEC4, SPASM_KLEN_MUL_MAT_F32_VEC4, "mul_mat_f32_vec4");
    bctx->k_mul_mat_f16      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16,      SPASM_KLEN_MUL_MAT_F16,      "mul_mat_f16");
    bctx->k_mul_mat_f16_vec  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_VEC,  SPASM_KLEN_MUL_MAT_F16_VEC,  "mul_mat_f16_vec");
    bctx->k_mul_mat_f16_vec4 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_VEC4, SPASM_KLEN_MUL_MAT_F16_VEC4, "mul_mat_f16_vec4");
    bctx->k_mul_mat_f16_wmma = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_F16_WMMA, SPASM_KLEN_MUL_MAT_F16_WMMA, "mul_mat_f16_wmma");
    bctx->k_mul_mat_q8_0      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0,      SPASM_KLEN_MUL_MAT_Q8_0,      "mul_mat_q8_0");
    bctx->k_mul_mat_q8_0_vec  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_VEC,  SPASM_KLEN_MUL_MAT_Q8_0_VEC,  "mul_mat_q8_0_vec");
    bctx->k_mul_mat_q8_0_vec4    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_VEC4,    SPASM_KLEN_MUL_MAT_Q8_0_VEC4,    "mul_mat_q8_0_vec4");
    bctx->k_mul_mat_q8_0_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_Q8_1,    SPASM_KLEN_MUL_MAT_Q8_0_Q8_1,    "mul_mat_q8_0_q8_1");
    bctx->k_mul_mat_q8_0_wmma    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_WMMA,    SPASM_KLEN_MUL_MAT_Q8_0_WMMA,    "mul_mat_q8_0_wmma");
    bctx->k_mul_mat_q8_0_wmma_lg = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q8_0_WMMA_LG, SPASM_KLEN_MUL_MAT_Q8_0_WMMA_LG, "mul_mat_q8_0_wmma_lg");
    bctx->k_mul_mat_q4_0         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0,         SPASM_KLEN_MUL_MAT_Q4_0,         "mul_mat_q4_0");
    bctx->k_mul_mat_q4_0_vec4    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_VEC4,    SPASM_KLEN_MUL_MAT_Q4_0_VEC4,    "mul_mat_q4_0_vec4");
    bctx->k_mul_mat_q4_0_vec8    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_VEC8,    SPASM_KLEN_MUL_MAT_Q4_0_VEC8,    "mul_mat_q4_0_vec8");
    bctx->k_mul_mat_q4_0_q8_1_v1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_Q8_1_V1, SPASM_KLEN_MUL_MAT_Q4_0_Q8_1_V1, "mul_mat_q4_0_q8_1_v1");
    bctx->k_mul_mat_q4_0_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_Q8_1,    SPASM_KLEN_MUL_MAT_Q4_0_Q8_1,    "mul_mat_q4_0_q8_1");
    bctx->k_mul_mat_q4_0_wmma    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_WMMA,    SPASM_KLEN_MUL_MAT_Q4_0_WMMA,    "mul_mat_q4_0_wmma");
    bctx->k_mul_mat_q4_0_wmma_lg = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_0_WMMA_LG, SPASM_KLEN_MUL_MAT_Q4_0_WMMA_LG, "mul_mat_q4_0_wmma_lg");
    bctx->k_mul_mat_q4_k_vec     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_VEC,     SPASM_KLEN_MUL_MAT_Q4_K_VEC,     "mul_mat_q4_k_vec");
    bctx->k_mul_mat_q4_k_vec2    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_VEC2,    SPASM_KLEN_MUL_MAT_Q4_K_VEC2,    "mul_mat_q4_k_vec2");
    bctx->k_mul_mat_q4_k_q8_1_v1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_Q8_1_V1, SPASM_KLEN_MUL_MAT_Q4_K_Q8_1_V1, "mul_mat_q4_k_q8_1_v1");
    bctx->k_mul_mat_q4_k_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_Q8_1,    SPASM_KLEN_MUL_MAT_Q4_K_Q8_1,    "mul_mat_q4_k_q8_1");
    bctx->k_mul_mat_q4_k_wmma    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_WMMA,    SPASM_KLEN_MUL_MAT_Q4_K_WMMA,    "mul_mat_q4_k_wmma");
    bctx->k_mul_mat_q4_k_wmma_lg = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q4_K_WMMA_LG, SPASM_KLEN_MUL_MAT_Q4_K_WMMA_LG, "mul_mat_q4_k_wmma_lg");
    bctx->k_mul_mat_q6_k_vec     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_VEC,     SPASM_KLEN_MUL_MAT_Q6_K_VEC,     "mul_mat_q6_k_vec");
    bctx->k_mul_mat_q6_k_vec2    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_VEC2,    SPASM_KLEN_MUL_MAT_Q6_K_VEC2,    "mul_mat_q6_k_vec2");
    bctx->k_mul_mat_q6_k_q8_1_v1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_Q8_1_V1, SPASM_KLEN_MUL_MAT_Q6_K_Q8_1_V1, "mul_mat_q6_k_q8_1_v1");
    bctx->k_mul_mat_q6_k_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_Q8_1,    SPASM_KLEN_MUL_MAT_Q6_K_Q8_1,    "mul_mat_q6_k_q8_1");
    bctx->k_mul_mat_q6_k_wmma    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_WMMA,    SPASM_KLEN_MUL_MAT_Q6_K_WMMA,    "mul_mat_q6_k_wmma");
    bctx->k_mul_mat_q6_k_wmma_lg = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q6_K_WMMA_LG, SPASM_KLEN_MUL_MAT_Q6_K_WMMA_LG, "mul_mat_q6_k_wmma_lg");
    bctx->k_add_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_F32,      SPASM_KLEN_ADD_F32,      "add_f32");
    bctx->k_add_n_f32    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_N_F32,    SPASM_KLEN_ADD_N_F32,    "add_n_f32");
    bctx->k_concat_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CONCAT_F32,   SPASM_KLEN_CONCAT_F32,   "concat_f32");
    bctx->k_mul_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_F32,      SPASM_KLEN_MUL_F32,      "mul_f32");
    bctx->k_scale_f32    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SCALE_F32,    SPASM_KLEN_SCALE_F32,    "scale_f32");
    bctx->k_silu_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SILU_F32,     SPASM_KLEN_SILU_F32,     "silu_f32");
    bctx->k_sigmoid_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SIGMOID_F32,  SPASM_KLEN_SIGMOID_F32,  "sigmoid_f32");
    bctx->k_softplus_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SOFTPLUS_F32, SPASM_KLEN_SOFTPLUS_F32, "softplus_f32");
    bctx->k_cpy_f32_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_F32,   SPASM_KLEN_CPY_F32_F32,   "cpy_f32_f32");
    bctx->k_transpose_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TRANSPOSE_F32, SPASM_KLEN_TRANSPOSE_F32, "transpose_f32");
    bctx->k_cpy_f32_f16   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_F16,   SPASM_KLEN_CPY_F32_F16,   "cpy_f32_f16");
    bctx->k_cpy_f16_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F16_F32,   SPASM_KLEN_CPY_F16_F32,   "cpy_f16_f32");
    bctx->k_cpy_f32_q8_0  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_F32_Q8_0,  SPASM_KLEN_CPY_F32_Q8_0,  "cpy_f32_q8_0");
    bctx->k_cpy_q8_0_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q8_0_F32,  SPASM_KLEN_CPY_Q8_0_F32,  "cpy_q8_0_f32");
    bctx->k_cpy_q8_0_q8_0 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_Q8_0_Q8_0, SPASM_KLEN_CPY_Q8_0_Q8_0, "cpy_q8_0_q8_0");
    bctx->k_rms_norm_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_F32,         SPASM_KLEN_RMS_NORM_F32,         "rms_norm_f32");
    bctx->k_rms_norm_f32_w32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_F32_W32,     SPASM_KLEN_RMS_NORM_F32_W32,     "rms_norm_f32_w32");
    bctx->k_rms_norm_mul_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_RMS_NORM_MUL_F32,     SPASM_KLEN_RMS_NORM_MUL_F32,     "rms_norm_mul_f32");
    bctx->k_add_rms_norm_mul_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_RMS_NORM_MUL_F32, SPASM_KLEN_ADD_RMS_NORM_MUL_F32, "add_rms_norm_mul_f32");
    bctx->k_l2_norm_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_L2_NORM_F32,      SPASM_KLEN_L2_NORM_F32,      "l2_norm_f32");
    bctx->k_soft_max_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SOFT_MAX_F32,     SPASM_KLEN_SOFT_MAX_F32,     "soft_max_f32");
    bctx->k_get_rows_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_F32,     SPASM_KLEN_GET_ROWS_F32,     "get_rows_f32");
    bctx->k_get_rows_f16     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_F16,     SPASM_KLEN_GET_ROWS_F16,     "get_rows_f16");
    bctx->k_get_rows_q8_0    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q8_0,    SPASM_KLEN_GET_ROWS_Q8_0,    "get_rows_q8_0");
    bctx->k_get_rows_q4_0    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q4_0,    SPASM_KLEN_GET_ROWS_Q4_0,    "get_rows_q4_0");
    bctx->k_get_rows_q4_k    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q4_K,    SPASM_KLEN_GET_ROWS_Q4_K,    "get_rows_q4_k");
    bctx->k_get_rows_q6_k    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q6_K,    SPASM_KLEN_GET_ROWS_Q6_K,    "get_rows_q6_k");
    bctx->k_set_rows_f32_f16  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_F16,  SPASM_KLEN_SET_ROWS_F32_F16,  "set_rows_f32_f16");
    bctx->k_set_rows_f32_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_F32,  SPASM_KLEN_SET_ROWS_F32_F32,  "set_rows_f32_f32");
    bctx->k_set_rows_f32_q8_0 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SET_ROWS_F32_Q8_0, SPASM_KLEN_SET_ROWS_F32_Q8_0, "set_rows_f32_q8_0");
    bctx->k_swiglu_f32       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SWIGLU_F32,       SPASM_KLEN_SWIGLU_F32,       "swiglu_f32");
    bctx->k_fill_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FILL_F32,         SPASM_KLEN_FILL_F32,         "fill_f32");
    bctx->k_fill_f16         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FILL_F16,         SPASM_KLEN_FILL_F16,         "fill_f16");
    bctx->k_rope_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ROPE_F32,         SPASM_KLEN_ROPE_F32,         "rope_f32");
    bctx->k_mrope_f32        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MROPE_F32,        SPASM_KLEN_MROPE_F32,        "mrope_f32");
    bctx->k_ssm_conv_f32       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SSM_CONV_F32,       SPASM_KLEN_SSM_CONV_F32,       "ssm_conv_f32");
    bctx->k_ssm_conv_f32_tiled = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SSM_CONV_F32_TILED, SPASM_KLEN_SSM_CONV_F32_TILED, "ssm_conv_f32_tiled");
    bctx->k_gdn_128_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GATED_DELTA_NET_128_F32,         SPASM_KLEN_GATED_DELTA_NET_128_F32,         "gated_delta_net_128_f32");
    bctx->k_gdn_128_prefill_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GATED_DELTA_NET_128_PREFILL_F32, SPASM_KLEN_GATED_DELTA_NET_128_PREFILL_F32, "gated_delta_net_128_prefill_f32");
    bctx->k_gdn_gen_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GATED_DELTA_NET_GEN_F32,         SPASM_KLEN_GATED_DELTA_NET_GEN_F32,         "gated_delta_net_gen_f32");
    bctx->k_flash_attn_f16_vec       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_VEC,       SPASM_KLEN_FLASH_ATTN_F16_VEC,       "flash_attn_f16_vec");
    bctx->k_flash_attn_f16_wmma_128  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_WMMA_128,  SPASM_KLEN_FLASH_ATTN_F16_WMMA_128,  "flash_attn_f16_wmma_128");
    bctx->k_flash_attn_f16_wmma_256  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_WMMA_256,  SPASM_KLEN_FLASH_ATTN_F16_WMMA_256,  "flash_attn_f16_wmma_256");
    bctx->k_flash_attn_f16_wmma_512  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_F16_WMMA_512,  SPASM_KLEN_FLASH_ATTN_F16_WMMA_512,  "flash_attn_f16_wmma_512");
    bctx->k_flash_attn_q8_0_vec      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_VEC,      SPASM_KLEN_FLASH_ATTN_Q8_0_VEC,      "flash_attn_q8_0_vec");
    bctx->k_flash_attn_q8_0_wmma_128 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_WMMA_128, SPASM_KLEN_FLASH_ATTN_Q8_0_WMMA_128, "flash_attn_q8_0_wmma_128");
    bctx->k_flash_attn_q8_0_wmma_256 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_WMMA_256, SPASM_KLEN_FLASH_ATTN_Q8_0_WMMA_256, "flash_attn_q8_0_wmma_256");
    bctx->k_flash_attn_q8_0_wmma_512 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_WMMA_512, SPASM_KLEN_FLASH_ATTN_Q8_0_WMMA_512, "flash_attn_q8_0_wmma_512");
    bctx->k_flash_attn_split_reduce  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_SPLIT_REDUCE,  SPASM_KLEN_FLASH_ATTN_SPLIT_REDUCE,  "flash_attn_split_reduce");
    bctx->k_sub_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SUB_F32,      SPASM_KLEN_SUB_F32,      "sub_f32");
    bctx->k_div_f32      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_DIV_F32,      SPASM_KLEN_DIV_F32,      "div_f32");
    bctx->k_sqrt_f32     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SQRT_F32,     SPASM_KLEN_SQRT_F32,     "sqrt_f32");
    bctx->k_clamp_f32    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CLAMP_F32,    SPASM_KLEN_CLAMP_F32,    "clamp_f32");
    bctx->k_repeat_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_REPEAT_F32,   SPASM_KLEN_REPEAT_F32,   "repeat_f32");
    bctx->k_repeat_b16   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_REPEAT_B16,   SPASM_KLEN_REPEAT_B16,   "repeat_b16");
    bctx->k_sum_rows_f32 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SUM_ROWS_F32, SPASM_KLEN_SUM_ROWS_F32, "sum_rows_f32");
    bctx->k_add_id_f32   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ADD_ID_F32,   SPASM_KLEN_ADD_ID_F32,   "add_id_f32");
    bctx->k_argsort_f32  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_ARGSORT_F32,  SPASM_KLEN_ARGSORT_F32,  "argsort_f32");
    bctx->k_mul_mat_id_f32       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_F32,       SPASM_KLEN_MUL_MAT_ID_F32,       "mul_mat_id_f32");
    bctx->k_mul_mat_id_f16       = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_F16,       SPASM_KLEN_MUL_MAT_ID_F16,       "mul_mat_id_f16");
    bctx->k_mul_mat_id_f16_vec   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_F16_VEC,   SPASM_KLEN_MUL_MAT_ID_F16_VEC,   "mul_mat_id_f16_vec");
    bctx->k_mul_mat_id_q8_0      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0,      SPASM_KLEN_MUL_MAT_ID_Q8_0,      "mul_mat_id_q8_0");
    bctx->k_mul_mat_id_q8_0_vec4 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0_VEC4, SPASM_KLEN_MUL_MAT_ID_Q8_0_VEC4, "mul_mat_id_q8_0_vec4");
    bctx->k_mul_mat_id_q4_0      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_0,      SPASM_KLEN_MUL_MAT_ID_Q4_0,      "mul_mat_id_q4_0");
    bctx->k_mul_mat_id_q4_0_vec8 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_0_VEC8, SPASM_KLEN_MUL_MAT_ID_Q4_0_VEC8, "mul_mat_id_q4_0_vec8");
    bctx->k_mul_mat_id_q4_0_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_0_Q8_1, SPASM_KLEN_MUL_MAT_ID_Q4_0_Q8_1, "mul_mat_id_q4_0_q8_1");
    bctx->k_mul_mat_id_q4_k_vec  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_VEC,  SPASM_KLEN_MUL_MAT_ID_Q4_K_VEC,  "mul_mat_id_q4_k_vec");
    bctx->k_mul_mat_id_q4_k_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_Q8_1, SPASM_KLEN_MUL_MAT_ID_Q4_K_Q8_1, "mul_mat_id_q4_k_q8_1");
    bctx->k_mul_mat_id_q6_k_vec  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_VEC,  SPASM_KLEN_MUL_MAT_ID_Q6_K_VEC,  "mul_mat_id_q6_k_vec");
    bctx->k_mul_mat_id_q6_k_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_Q8_1, SPASM_KLEN_MUL_MAT_ID_Q6_K_Q8_1, "mul_mat_id_q6_k_q8_1");
    bctx->k_get_rows_bf16   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_BF16,   SPASM_KLEN_GET_ROWS_BF16,   "get_rows_bf16");
    bctx->k_get_rows_q5_k   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q5_K,   SPASM_KLEN_GET_ROWS_Q5_K,   "get_rows_q5_k");
    bctx->k_get_rows_iq4_xs = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ4_XS, SPASM_KLEN_GET_ROWS_IQ4_XS, "get_rows_iq4_xs");
    bctx->k_get_rows_mxfp4  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_MXFP4,  SPASM_KLEN_GET_ROWS_MXFP4,  "get_rows_mxfp4");
    bctx->k_mul_mat_bf16        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16,        SPASM_KLEN_MUL_MAT_BF16,        "mul_mat_bf16");
    bctx->k_mul_mat_bf16_vec    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16_VEC,    SPASM_KLEN_MUL_MAT_BF16_VEC,    "mul_mat_bf16_vec");
    bctx->k_mul_mat_bf16_vec4   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_BF16_VEC4,   SPASM_KLEN_MUL_MAT_BF16_VEC4,   "mul_mat_bf16_vec4");
    bctx->k_mul_mat_q5_k_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_K_Q8_1,   SPASM_KLEN_MUL_MAT_Q5_K_Q8_1,   "mul_mat_q5_k_q8_1");
    bctx->k_mul_mat_iq4_xs_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_XS_Q8_1, SPASM_KLEN_MUL_MAT_IQ4_XS_Q8_1, "mul_mat_iq4_xs_q8_1");
    bctx->k_mul_mat_mxfp4_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_MXFP4_Q8_1,  SPASM_KLEN_MUL_MAT_MXFP4_Q8_1,  "mul_mat_mxfp4_q8_1");
    bctx->k_mul_mat_id_bf16        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_BF16,        SPASM_KLEN_MUL_MAT_ID_BF16,        "mul_mat_id_bf16");
    bctx->k_mul_mat_id_bf16_vec    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_BF16_VEC,    SPASM_KLEN_MUL_MAT_ID_BF16_VEC,    "mul_mat_id_bf16_vec");
    bctx->k_mul_mat_id_q5_k_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_Q8_1,   SPASM_KLEN_MUL_MAT_ID_Q5_K_Q8_1,   "mul_mat_id_q5_k_q8_1");
    bctx->k_mul_mat_id_iq4_xs_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_XS_Q8_1, SPASM_KLEN_MUL_MAT_ID_IQ4_XS_Q8_1, "mul_mat_id_iq4_xs_q8_1");
    bctx->k_mul_mat_id_mxfp4_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_MXFP4_Q8_1,  SPASM_KLEN_MUL_MAT_ID_MXFP4_Q8_1,  "mul_mat_id_mxfp4_q8_1");
    bctx->k_tanh_f32               = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_TANH_F32,               SPASM_KLEN_TANH_F32,               "tanh_f32");
    bctx->k_gelu_f32               = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GELU_F32,               SPASM_KLEN_GELU_F32,               "gelu_f32");
    bctx->k_log_f32                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_LOG_F32,                SPASM_KLEN_LOG_F32,                "log_f32");
    bctx->k_cpy_i32_f32            = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_CPY_I32_F32,            SPASM_KLEN_CPY_I32_F32,            "cpy_i32_f32");
    bctx->k_geglu_f32              = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GEGLU_F32,              SPASM_KLEN_GEGLU_F32,              "geglu_f32");
    bctx->k_swiglu_oai_f32         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_SWIGLU_OAI_F32,         SPASM_KLEN_SWIGLU_OAI_F32,         "swiglu_oai_f32");
    bctx->k_pad_f32                = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_PAD_F32,                SPASM_KLEN_PAD_F32,                "pad_f32");
    bctx->k_flash_attn_q8_0_vec_512 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_FLASH_ATTN_Q8_0_VEC_512, SPASM_KLEN_FLASH_ATTN_Q8_0_VEC_512, "flash_attn_q8_0_vec_512");
    bctx->k_get_rows_q5_0          = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_Q5_0,          SPASM_KLEN_GET_ROWS_Q5_0,          "get_rows_q5_0");
    bctx->k_get_rows_iq4_nl        = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_IQ4_NL,        SPASM_KLEN_GET_ROWS_IQ4_NL,        "get_rows_iq4_nl");
    bctx->k_get_rows_nvfp4         = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_GET_ROWS_NVFP4,         SPASM_KLEN_GET_ROWS_NVFP4,         "get_rows_nvfp4");
    bctx->k_mul_mat_q5_0_q8_1      = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_Q5_0_Q8_1,      SPASM_KLEN_MUL_MAT_Q5_0_Q8_1,      "mul_mat_q5_0_q8_1");
    bctx->k_mul_mat_iq4_nl_q8_1    = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_IQ4_NL_Q8_1,    SPASM_KLEN_MUL_MAT_IQ4_NL_Q8_1,    "mul_mat_iq4_nl_q8_1");
    bctx->k_mul_mat_nvfp4_q8_1     = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_NVFP4_Q8_1,     SPASM_KLEN_MUL_MAT_NVFP4_Q8_1,     "mul_mat_nvfp4_q8_1");
    bctx->k_mul_mat_id_q5_0_q8_1   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_0_Q8_1,   SPASM_KLEN_MUL_MAT_ID_Q5_0_Q8_1,   "mul_mat_id_q5_0_q8_1");
    bctx->k_mul_mat_id_iq4_nl_q8_1 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_NL_Q8_1, SPASM_KLEN_MUL_MAT_ID_IQ4_NL_Q8_1, "mul_mat_id_iq4_nl_q8_1");
    bctx->k_mul_mat_id_nvfp4_q8_1  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_NVFP4_Q8_1,  SPASM_KLEN_MUL_MAT_ID_NVFP4_Q8_1,  "mul_mat_id_nvfp4_q8_1");
    bctx->k_moe_group_ids               = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MOE_GROUP_IDS,               SPASM_KLEN_MOE_GROUP_IDS,               "moe_group_ids");
    bctx->k_mul_mat_id_mxfp4_q8_1_grp8  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_MXFP4_Q8_1_GRP8,  SPASM_KLEN_MUL_MAT_ID_MXFP4_Q8_1_GRP8,  "mul_mat_id_mxfp4_q8_1_grp8");
    bctx->k_mul_mat_id_iq4_xs_q8_1_grp8 = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_IQ4_XS_Q8_1_GRP8, SPASM_KLEN_MUL_MAT_ID_IQ4_XS_Q8_1_GRP8, "mul_mat_id_iq4_xs_q8_1_grp8");
    bctx->k_mul_mat_id_q4_k_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q4_K_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q4_K_Q8_1_GRP8,   "mul_mat_id_q4_k_q8_1_grp8");
    bctx->k_mul_mat_id_q6_k_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q6_K_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q6_K_Q8_1_GRP8,   "mul_mat_id_q6_k_q8_1_grp8");
    bctx->k_mul_mat_id_q5_k_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_K_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q5_K_Q8_1_GRP8,   "mul_mat_id_q5_k_q8_1_grp8");
    bctx->k_mul_mat_id_nvfp4_q8_1_grp8  = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_NVFP4_Q8_1_GRP8,  SPASM_KLEN_MUL_MAT_ID_NVFP4_Q8_1_GRP8,  "mul_mat_id_nvfp4_q8_1_grp8");
    bctx->k_mul_mat_id_q8_0_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q8_0_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q8_0_Q8_1_GRP8,   "mul_mat_id_q8_0_q8_1_grp8");
    bctx->k_mul_mat_id_q5_0_q8_1_grp8   = load_embedded_kernel(dctx->ctx, dctx->dev, SPASM_KSRC_MUL_MAT_ID_Q5_0_Q8_1_GRP8,   SPASM_KLEN_MUL_MAT_ID_Q5_0_Q8_1_GRP8,   "mul_mat_id_q5_0_q8_1_grp8");

    if (!bctx->k_quantize_q8_1 || !bctx->k_mul_mat_f32 || !bctx->k_mul_mat_f32_vec4 || !bctx->k_mul_mat_f16 || !bctx->k_mul_mat_f16_vec || !bctx->k_mul_mat_f16_vec4 || !bctx->k_mul_mat_f16_wmma ||
        !bctx->k_mul_mat_q8_0 || !bctx->k_mul_mat_q8_0_vec || !bctx->k_mul_mat_q8_0_vec4 || !bctx->k_mul_mat_q8_0_q8_1 || !bctx->k_mul_mat_q8_0_wmma || !bctx->k_mul_mat_q8_0_wmma_lg ||
        !bctx->k_mul_mat_q4_0 || !bctx->k_mul_mat_q4_0_vec4 || !bctx->k_mul_mat_q4_0_vec8 || !bctx->k_mul_mat_q4_0_q8_1_v1 || !bctx->k_mul_mat_q4_0_q8_1 || !bctx->k_mul_mat_q4_0_wmma || !bctx->k_mul_mat_q4_0_wmma_lg ||
        !bctx->k_mul_mat_q4_k_vec || !bctx->k_mul_mat_q4_k_vec2 || !bctx->k_mul_mat_q4_k_q8_1_v1 || !bctx->k_mul_mat_q4_k_q8_1 || !bctx->k_mul_mat_q4_k_wmma || !bctx->k_mul_mat_q4_k_wmma_lg ||
        !bctx->k_mul_mat_q6_k_vec || !bctx->k_mul_mat_q6_k_vec2 || !bctx->k_mul_mat_q6_k_q8_1_v1 || !bctx->k_mul_mat_q6_k_q8_1 || !bctx->k_mul_mat_q6_k_wmma || !bctx->k_mul_mat_q6_k_wmma_lg ||
        !bctx->k_add_f32 || !bctx->k_add_n_f32 || !bctx->k_concat_f32 || !bctx->k_mul_f32 ||
        !bctx->k_scale_f32 || !bctx->k_silu_f32 || !bctx->k_sigmoid_f32 || !bctx->k_softplus_f32 ||
        !bctx->k_cpy_f32_f32 || !bctx->k_transpose_f32 || !bctx->k_cpy_f32_f16 || !bctx->k_cpy_f16_f32 ||
        !bctx->k_cpy_f32_q8_0 || !bctx->k_cpy_q8_0_f32 || !bctx->k_cpy_q8_0_q8_0 ||
        !bctx->k_rms_norm_f32 || !bctx->k_rms_norm_f32_w32 || !bctx->k_rms_norm_mul_f32 || !bctx->k_add_rms_norm_mul_f32 || !bctx->k_l2_norm_f32 || !bctx->k_soft_max_f32 ||
        !bctx->k_get_rows_f32 || !bctx->k_get_rows_f16 || !bctx->k_get_rows_q8_0 ||
        !bctx->k_get_rows_q4_0 || !bctx->k_get_rows_q4_k || !bctx->k_get_rows_q6_k ||
        !bctx->k_set_rows_f32_f16 || !bctx->k_set_rows_f32_f32 || !bctx->k_set_rows_f32_q8_0 ||
        !bctx->k_swiglu_f32 || !bctx->k_fill_f32 || !bctx->k_fill_f16 || !bctx->k_rope_f32 ||
        !bctx->k_mrope_f32 || !bctx->k_ssm_conv_f32 || !bctx->k_ssm_conv_f32_tiled || !bctx->k_gdn_128_f32 || !bctx->k_gdn_128_prefill_f32 || !bctx->k_gdn_gen_f32 ||
        !bctx->k_flash_attn_f16_vec || !bctx->k_flash_attn_f16_wmma_128 || !bctx->k_flash_attn_f16_wmma_256 || !bctx->k_flash_attn_f16_wmma_512 ||
        !bctx->k_flash_attn_q8_0_vec || !bctx->k_flash_attn_q8_0_wmma_128 || !bctx->k_flash_attn_q8_0_wmma_256 || !bctx->k_flash_attn_q8_0_wmma_512 ||
        !bctx->k_flash_attn_split_reduce ||
        !bctx->k_sub_f32 || !bctx->k_div_f32 || !bctx->k_sqrt_f32 || !bctx->k_clamp_f32 ||
        !bctx->k_repeat_f32 || !bctx->k_repeat_b16 || !bctx->k_sum_rows_f32 || !bctx->k_add_id_f32 || !bctx->k_argsort_f32 ||
        !bctx->k_mul_mat_id_f32 || !bctx->k_mul_mat_id_f16 || !bctx->k_mul_mat_id_f16_vec ||
        !bctx->k_mul_mat_id_q8_0 || !bctx->k_mul_mat_id_q8_0_vec4 ||
        !bctx->k_mul_mat_id_q4_0 || !bctx->k_mul_mat_id_q4_0_vec8 || !bctx->k_mul_mat_id_q4_0_q8_1 ||
        !bctx->k_mul_mat_id_q4_k_vec || !bctx->k_mul_mat_id_q4_k_q8_1 ||
        !bctx->k_mul_mat_id_q6_k_vec || !bctx->k_mul_mat_id_q6_k_q8_1 ||
        !bctx->k_get_rows_bf16 || !bctx->k_get_rows_q5_k || !bctx->k_get_rows_iq4_xs || !bctx->k_get_rows_mxfp4 ||
        !bctx->k_mul_mat_bf16 || !bctx->k_mul_mat_bf16_vec || !bctx->k_mul_mat_bf16_vec4 ||
        !bctx->k_mul_mat_q5_k_q8_1 || !bctx->k_mul_mat_iq4_xs_q8_1 || !bctx->k_mul_mat_mxfp4_q8_1 ||
        !bctx->k_mul_mat_id_bf16 || !bctx->k_mul_mat_id_bf16_vec ||
        !bctx->k_mul_mat_id_q5_k_q8_1 || !bctx->k_mul_mat_id_iq4_xs_q8_1 || !bctx->k_mul_mat_id_mxfp4_q8_1 ||
        !bctx->k_tanh_f32 || !bctx->k_gelu_f32 || !bctx->k_log_f32 || !bctx->k_cpy_i32_f32 ||
        !bctx->k_geglu_f32 || !bctx->k_swiglu_oai_f32 || !bctx->k_pad_f32 || !bctx->k_flash_attn_q8_0_vec_512 ||
        !bctx->k_get_rows_q5_0 || !bctx->k_get_rows_iq4_nl || !bctx->k_get_rows_nvfp4 ||
        !bctx->k_mul_mat_q5_0_q8_1 || !bctx->k_mul_mat_iq4_nl_q8_1 || !bctx->k_mul_mat_nvfp4_q8_1 ||
        !bctx->k_mul_mat_id_q5_0_q8_1 || !bctx->k_mul_mat_id_iq4_nl_q8_1 || !bctx->k_mul_mat_id_nvfp4_q8_1 ||
        !bctx->k_moe_group_ids || !bctx->k_mul_mat_id_mxfp4_q8_1_grp8 || !bctx->k_mul_mat_id_iq4_xs_q8_1_grp8 ||
        !bctx->k_mul_mat_id_q4_k_q8_1_grp8 || !bctx->k_mul_mat_id_q6_k_q8_1_grp8 || !bctx->k_mul_mat_id_q5_k_q8_1_grp8 ||
        !bctx->k_mul_mat_id_nvfp4_q8_1_grp8 || !bctx->k_mul_mat_id_q8_0_q8_1_grp8 || !bctx->k_mul_mat_id_q5_0_q8_1_grp8) {
        ggml_backend_t tmp = (ggml_backend_t)calloc(1, sizeof(*tmp));
        if (tmp) {
            tmp->context = bctx;
            spasm_backend_free(tmp);
        }
        return NULL;
    }

    ggml_backend_t backend = (ggml_backend_t)calloc(1, sizeof(*backend));
    if (!backend) {
        ggml_backend_t tmp = (ggml_backend_t)calloc(1, sizeof(*tmp));
        if (tmp) {
            tmp->context = bctx;
            spasm_backend_free(tmp);
        }
        return NULL;
    }

    backend->guid    = spasm_backend_guid();
    backend->iface   = spasm_backend_i;
    backend->device  = dev;
    backend->context = bctx;
    return backend;
}

static ggml_backend_buffer_type_t spasm_dev_get_buffer_type(ggml_backend_dev_t dev) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return &dctx->buft;
}

static bool spasm_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32 &&
                src0->type != GGML_TYPE_F16 &&
                src0->type != GGML_TYPE_BF16 &&
                src0->type != GGML_TYPE_Q8_0 &&
                src0->type != GGML_TYPE_Q4_0 &&
                src0->type != GGML_TYPE_Q5_0 &&
                src0->type != GGML_TYPE_Q4_K &&
                src0->type != GGML_TYPE_Q5_K &&
                src0->type != GGML_TYPE_Q6_K &&
                src0->type != GGML_TYPE_IQ4_NL &&
                src0->type != GGML_TYPE_IQ4_XS &&
                src0->type != GGML_TYPE_MXFP4 &&
                src0->type != GGML_TYPE_NVFP4) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 ||
                 src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_IQ4_NL ||
                 src0->type == GGML_TYPE_MXFP4) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 32) != 0)) {
                return false;
            }
            if (src0->type == GGML_TYPE_NVFP4 && (src0->ne[0] == 0 || (src0->ne[0] % 64) != 0)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                 src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_IQ4_XS) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 256) != 0)) {
                return false;
            }
            if (src0->nb[0] != ggml_type_size(src0->type) ||
                src1->nb[0] != sizeof(float) ||
                !ggml_is_contiguous(op)) {
                return false;
            }
            if (src0->ne[0] > (int64_t)UINT32_MAX || src0->nb[1] > (size_t)UINT32_MAX) {
                return false;
            }
            if (src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_Q5_K ||
                src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS ||
                src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4) {
                const int64_t r2 = src1->ne[2] / src0->ne[2];
                if (r2 < 1 || r2 > 65535 ||
                    src1->ne[1] > 65535 || src1->ne[2] > 65535 ||
                    src0->nb[2] > (size_t)UINT32_MAX ||
                    src1->nb[1] > (size_t)UINT32_MAX || src1->nb[2] > (size_t)UINT32_MAX ||
                    op->nb[1]   > (size_t)UINT32_MAX || op->nb[2]   > (size_t)UINT32_MAX) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_MUL_MAT_ID: {
            const struct ggml_tensor * as  = op->src[0];
            const struct ggml_tensor * b   = op->src[1];
            const struct ggml_tensor * ids = op->src[2];
            if (b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
                return false;
            }
            if (as->type != GGML_TYPE_F32 &&
                as->type != GGML_TYPE_F16 &&
                as->type != GGML_TYPE_BF16 &&
                as->type != GGML_TYPE_Q8_0 &&
                as->type != GGML_TYPE_Q4_0 &&
                as->type != GGML_TYPE_Q5_0 &&
                as->type != GGML_TYPE_Q4_K &&
                as->type != GGML_TYPE_Q5_K &&
                as->type != GGML_TYPE_Q6_K &&
                as->type != GGML_TYPE_IQ4_NL &&
                as->type != GGML_TYPE_IQ4_XS &&
                as->type != GGML_TYPE_MXFP4 &&
                as->type != GGML_TYPE_NVFP4) {
                return false;
            }
            if ((as->type == GGML_TYPE_Q8_0 || as->type == GGML_TYPE_Q4_0 ||
                 as->type == GGML_TYPE_Q5_0 || as->type == GGML_TYPE_IQ4_NL ||
                 as->type == GGML_TYPE_MXFP4) &&
                (as->ne[0] == 0 || (as->ne[0] % 32) != 0)) {
                return false;
            }
            if (as->type == GGML_TYPE_NVFP4 && (as->ne[0] == 0 || (as->ne[0] % 64) != 0)) {
                return false;
            }
            if ((as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q5_K ||
                 as->type == GGML_TYPE_Q6_K || as->type == GGML_TYPE_IQ4_XS) &&
                (as->ne[0] == 0 || (as->ne[0] % 256) != 0)) {
                return false;
            }
            if ((as->type == GGML_TYPE_Q5_0 || as->type == GGML_TYPE_Q5_K ||
                 as->type == GGML_TYPE_IQ4_NL || as->type == GGML_TYPE_IQ4_XS ||
                 as->type == GGML_TYPE_MXFP4 || as->type == GGML_TYPE_NVFP4) &&
                ids->ne[1] > 65535) {
                return false;
            }
            if (as->nb[0] != ggml_type_size(as->type) ||
                b->nb[0] != sizeof(float) ||
                ids->nb[0] != sizeof(int32_t) ||
                !ggml_is_contiguous(op)) {
                return false;
            }
            if (as->ne[3] != 1 || b->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
                return false;
            }
            if (b->ne[1] != 1 && b->ne[1] != ids->ne[0]) {
                return false;
            }
            if (ids->ne[0] > 65535 ||
                as->ne[0] > (int64_t)UINT32_MAX ||
                as->ne[1] > (int64_t)(UINT32_MAX / 32u) ||
                as->nb[1] > (size_t)UINT32_MAX ||
                as->nb[2] > (size_t)UINT32_MAX ||
                b->nb[1]  > (size_t)UINT32_MAX ||
                b->nb[2]  > (size_t)UINT32_MAX ||
                ids->nb[1] > (size_t)UINT32_MAX ||
                op->nb[1] > (size_t)UINT32_MAX ||
                op->nb[2] > (size_t)UINT32_MAX) {
                return false;
            }
            return true;
        }

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op)) {
                return false;
            }
            if (src1->ne[0] != op->ne[0] && src1->ne[0] != 1) {
                return false;
            }
            if (src1->ne[1] <= 0 || src1->ne[2] <= 0 || src1->ne[3] <= 0 ||
                (op->ne[1] % src1->ne[1]) != 0 ||
                (op->ne[2] % src1->ne[2]) != 0 ||
                (op->ne[3] % src1->ne[3]) != 0) {
                return false;
            }
            if (op->ne[0] > (int64_t)UINT32_MAX ||
                src0->nb[0] > (size_t)UINT32_MAX ||
                src1->nb[0] > (size_t)UINT32_MAX ||
                op->nb[0]   > (size_t)UINT32_MAX) {
                return false;
            }
            return true;
        }

        case GGML_OP_ADD_ID: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * ids  = op->src[2];
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
                ids->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) ||
                ids->nb[0] != sizeof(int32_t) || op->nb[0] != sizeof(float)) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op) ||
                src1->ne[0] != op->ne[0] ||
                ids->ne[0] != op->ne[1] ||
                ids->ne[1] != op->ne[2] ||
                op->ne[1] > 65535) {
                return false;
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
                   src1->nb[1] <= (size_t)UINT32_MAX &&
                   ids->nb[1]  <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX && op->nb[2] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_CLAMP: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_PAD: {
            const struct ggml_tensor * src0 = op->src[0];
            const int32_t * ip = (const int32_t *)op->op_params;
            if (ip[8] != 0) {
                return false; /* circular pad not supported */
            }
            if (ip[0] < 0 || ip[1] < 0 || ip[2] < 0 || ip[3] < 0 ||
                ip[4] < 0 || ip[5] < 0 || ip[6] < 0 || ip[7] < 0) {
                return false;
            }
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   op->ne[1] <= 65535 &&
                   op->ne[2] <= 65535 &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   src0->nb[2] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX &&
                   op->nb[2]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_REPEAT: {
            const struct ggml_tensor * src0 = op->src[0];
            if (src0->type != op->type) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_I32 &&
                op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_BF16 &&
                op->type != GGML_TYPE_I16) {
                return false;
            }
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                if (src0->ne[d] <= 0 || (op->ne[d] % src0->ne[d]) != 0) {
                    return false;
                }
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)UINT32_MAX &&
                   src0->ne[2] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SUM_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->ne[0] == 1 &&
                   op->ne[1] == src0->ne[1] &&
                   op->ne[2] == src0->ne[2] &&
                   op->ne[3] == src0->ne[3] &&
                   op->nb[0] == sizeof(float) &&
                   src0->ne[0] > 0 &&
                   src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)(UINT32_MAX / 32u) &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_ARGSORT: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_I32 &&
                   ggml_are_same_shape(src0, op) &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(int32_t) &&
                   src0->ne[0] >= 1 &&
                   src0->ne[0] <= 4096 &&
                   src0->ne[1] <= (int64_t)(UINT32_MAX / 256u) &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SCALE: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_UNARY: {
            const struct ggml_tensor * src0 = op->src[0];
            enum ggml_unary_op uop = ggml_get_unary_op(op);
            if (uop != GGML_UNARY_OP_SILU &&
                uop != GGML_UNARY_OP_SIGMOID &&
                uop != GGML_UNARY_OP_SOFTPLUS &&
                uop != GGML_UNARY_OP_TANH &&
                uop != GGML_UNARY_OP_GELU) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op)) {
                return false;
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_CONCAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const int32_t dim = ((const int32_t *)op->op_params)[0];
            if (dim < 0 || dim > 3) {
                return false;
            }
            if ((op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_I32) ||
                src0->type != op->type || src1->type != op->type) {
                return false;
            }
            return src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src1->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   src1->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0]   <= (size_t)UINT32_MAX;
        }

        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP: {
            const struct ggml_tensor * src0 = op->src[0];
            const bool is_q8 =
                (src0->type == GGML_TYPE_F32  && op->type == GGML_TYPE_Q8_0) ||
                (src0->type == GGML_TYPE_Q8_0 && op->type == GGML_TYPE_F32)  ||
                (src0->type == GGML_TYPE_Q8_0 && op->type == GGML_TYPE_Q8_0);
            bool types_ok =
                is_q8 ||
                (src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) ||
                (src0->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32) ||
                (src0->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32) ||
                (src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16) ||
                (src0->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32);
            if (!types_ok) {
                return false;
            }
            if (is_q8) {
                if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                    const int64_t ne = ggml_nelements(op);
                    return (ne % 32) == 0 && (ne / 32) <= (int64_t)UINT32_MAX;
                }
                if (src0->nb[0] != ggml_type_size(src0->type) ||
                    op->nb[0]   != ggml_type_size(op->type) ||
                    src0->ne[0] <= 0 || (src0->ne[0] % 32) != 0) {
                    return false;
                }
                if (!ggml_is_contiguous(op) && !ggml_are_same_shape(src0, op)) {
                    return false;
                }
                return (src0->ne[0] / 32) <= (int64_t)UINT32_MAX;
            }
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                return ggml_nelements(op) <= (int64_t)UINT32_MAX;
            }
            if (ggml_is_contiguous(op)) {
                return src0->ne[0] <= (int64_t)UINT32_MAX &&
                       src0->nb[0] <= (size_t)UINT32_MAX;
            }
            if (!ggml_are_same_shape(src0, op)) {
                return false;
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[0] <= (size_t)UINT32_MAX &&
                   op->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM: {
            const struct ggml_tensor * src0 = op->src[0];
            return src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_are_same_shape(src0, op) &&
                   src0->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) &&
                   src0->ne[0] > 0 &&
                   src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SOFT_MAX: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * src2 = op->src[2];
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op) ||
                src0->nb[0] != sizeof(float) ||
                op->nb[0] != sizeof(float)) {
                return false;
            }
            if (src0->ne[0] <= 0 || src0->ne[0] > (int64_t)UINT32_MAX ||
                src0->nb[1] > (size_t)UINT32_MAX || op->nb[1] > (size_t)UINT32_MAX) {
                return false;
            }
            if (src1 != NULL) {
                if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
                    return false;
                }
                if (src1->nb[0] != ggml_type_size(src1->type) ||
                    src1->ne[0] != src0->ne[0] ||
                    src1->ne[1] < src0->ne[1] ||
                    src1->ne[2] <= 0 || src1->ne[3] <= 0 ||
                    (src0->ne[2] % src1->ne[2]) != 0 ||
                    (src0->ne[3] % src1->ne[3]) != 0 ||
                    src1->nb[1] > (size_t)UINT32_MAX) {
                    return false;
                }
            }
            if (src2 != NULL) {
                if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2)) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_GET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const bool is_i32_rows = (src0->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32);
            const bool is_f32_rows =
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
                 src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q5_0 ||
                 src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
                 src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS ||
                 src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4) &&
                op->type == GGML_TYPE_F32;
            if ((!is_i32_rows && !is_f32_rows) || src1->type != GGML_TYPE_I32) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 ||
                 src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_IQ4_NL ||
                 src0->type == GGML_TYPE_MXFP4) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 32) != 0)) {
                return false;
            }
            if (src0->type == GGML_TYPE_NVFP4 && (src0->ne[0] == 0 || (src0->ne[0] % 64) != 0)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                 src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_IQ4_XS) &&
                (src0->ne[0] == 0 || (src0->ne[0] % 256) != 0)) {
                return false;
            }
            if (src0->nb[0] != ggml_type_size(src0->type) ||
                op->nb[0] != ggml_type_size(op->type) ||
                src0->ne[0] != op->ne[0] ||
                src0->ne[2] != src1->ne[1] ||
                src0->ne[3] != src1->ne[2]) {
                return false;
            }
            return src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1] <= (size_t)UINT32_MAX &&
                   src1->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src0->type != GGML_TYPE_F32 ||
                (src1->type != GGML_TYPE_I64 && src1->type != GGML_TYPE_I32) ||
                (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_Q8_0)) {
                return false;
            }
            if (op->type == GGML_TYPE_Q8_0 && (src0->ne[0] <= 0 || (src0->ne[0] % 32) != 0)) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) ||
                op->nb[0] != ggml_type_size(op->type) ||
                src0->ne[0] != op->ne[0] ||
                src0->ne[2] != op->ne[2] ||
                src0->ne[3] != op->ne[3] ||
                src1->ne[1] <= 0 || src1->ne[2] <= 0 ||
                (src0->ne[2] % src1->ne[1]) != 0 ||
                (src0->ne[3] % src1->ne[2]) != 0) {
                return false;
            }
            return src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1] <= (size_t)UINT32_MAX &&
                   src1->nb[0] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_GLU: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            enum ggml_glu_op gop = ggml_get_glu_op(op);
            if (gop != GGML_GLU_OP_SWIGLU &&
                gop != GGML_GLU_OP_GEGLU &&
                gop != GGML_GLU_OP_SWIGLU_OAI) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous_1(src0) || !ggml_is_contiguous_1(op)) {
                return false;
            }
            if (src1 != NULL) {
                if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous_1(src1)) {
                    return false;
                }
            }
            if (gop == GGML_GLU_OP_SWIGLU) {
                return ggml_nelements(op) <= (int64_t)UINT32_MAX;
            }
            return op->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1]   <= (size_t)UINT32_MAX &&
                   (!src1 || src1->nb[1] <= (size_t)UINT32_MAX);
        }

        case GGML_OP_FILL: {
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   op->nb[0] == ggml_type_size(op->type) &&
                   ggml_nelements(op) <= (int64_t)UINT32_MAX;
        }

        case GGML_OP_ROPE: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * src2 = op->src[2];
            if (src0->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32 ||
                src1->type != GGML_TYPE_I32) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op) ||
                src0->nb[0] != sizeof(float) ||
                op->nb[0] != sizeof(float)) {
                return false;
            }
            const int32_t * ip = (const int32_t *)op->op_params;
            const int32_t n_dims = ip[1];
            const int32_t mode   = ip[2];
            const int32_t n_offs = ip[15];
            float ext_factor = 0.0f;
            float attn_factor = 1.0f;
            memcpy(&ext_factor,  ip + 7, sizeof(float));
            memcpy(&attn_factor, ip + 8, sizeof(float));
            if (mode != GGML_ROPE_TYPE_NORMAL &&
                mode != GGML_ROPE_TYPE_NEOX &&
                mode != GGML_ROPE_TYPE_MROPE &&
                mode != GGML_ROPE_TYPE_IMROPE) {
                return false;
            }
            if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
                const int64_t sect_dims = (int64_t)ip[11] + ip[12] + ip[13] + ip[14];
                if (ext_factor != 0.0f || attn_factor != 1.0f ||
                    ip[11] < 0 || ip[12] < 0 || ip[13] < 0 || ip[14] < 0 ||
                    sect_dims <= 0 || sect_dims > src0->ne[0] ||
                    (uint64_t)src0->ne[2] * src1->nb[0] > (uint64_t)UINT32_MAX) {
                    return false;
                }
            } else if (ext_factor != 0.0f) {
                float freq_scale = 1.0f;
                memcpy(&freq_scale, ip + 6, sizeof(float));
                if (ip[4] <= 0 || freq_scale <= 0.0f) {
                    return false;
                }
            }
            if (n_dims <= 0 || (n_dims % 2) != 0 || n_offs < 0 || (n_offs % 2) != 0 ||
                n_offs + n_dims > src0->ne[0]) {
                return false;
            }
            if (src2 != NULL) {
                if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2)) {
                    return false;
                }
            }
            return src0->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   op->nb[1] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_SSM_CONV: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
                return false;
            }
            if (src1->ne[0] <= 0 || src0->ne[1] != op->ne[0]) {
                return false;
            }
            return src1->ne[0] <= (int64_t)UINT32_MAX &&
                   src0->ne[1] <= (int64_t)UINT32_MAX &&
                   src0->nb[1] <= (size_t)UINT32_MAX &&
                   src1->nb[1] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_GATED_DELTA_NET: {
            const struct ggml_tensor * src_q     = op->src[0];
            const struct ggml_tensor * src_k     = op->src[1];
            const struct ggml_tensor * src_v     = op->src[2];
            const struct ggml_tensor * src_g     = op->src[3];
            const struct ggml_tensor * src_beta  = op->src[4];
            const struct ggml_tensor * src_state = op->src[5];
            const int32_t K = ((const int32_t *)op->op_params)[0];
            if (K != 1 || op->src[6] != NULL) {
                return false;
            }
            if (!src_q || !src_k || !src_v || !src_g || !src_beta || !src_state) {
                return false;
            }
            if (src_q->type != GGML_TYPE_F32 || src_k->type != GGML_TYPE_F32 ||
                src_v->type != GGML_TYPE_F32 || src_g->type != GGML_TYPE_F32 ||
                src_beta->type != GGML_TYPE_F32 || src_state->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32) {
                return false;
            }
            const int64_t S_v = src_v->ne[0];
            if (S_v <= 0 || S_v > 128 || src_q->ne[0] != S_v || src_k->ne[0] != S_v) {
                return false;
            }
            if ((src_g->ne[0] != 1 && src_g->ne[0] != S_v) || src_beta->ne[0] != 1) {
                return false;
            }
            if (!ggml_is_contiguous_rows(src_q) || !ggml_is_contiguous_rows(src_k) ||
                !ggml_is_contiguous_rows(src_v) || !ggml_is_contiguous(src_g) ||
                !ggml_is_contiguous(src_beta) || !ggml_is_contiguous(src_state)) {
                return false;
            }
            if (src_v->ne[1] <= 0 || src_v->ne[1] > 65535 ||
                src_q->ne[1] <= 0 || src_k->ne[1] <= 0 ||
                src_v->ne[2] > (int64_t)UINT32_MAX) {
                return false;
            }
            return src_q->nb[1] <= (size_t)UINT32_MAX && src_q->nb[2] <= (size_t)UINT32_MAX &&
                   src_k->nb[1] <= (size_t)UINT32_MAX && src_k->nb[2] <= (size_t)UINT32_MAX &&
                   src_v->nb[1] <= (size_t)UINT32_MAX && src_v->nb[2] <= (size_t)UINT32_MAX &&
                   src_g->nb[1] <= (size_t)UINT32_MAX && src_g->nb[2] <= (size_t)UINT32_MAX &&
                   src_beta->nb[1] <= (size_t)UINT32_MAX && src_beta->nb[2] <= (size_t)UINT32_MAX;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            const struct ggml_tensor * q            = op->src[0];
            const struct ggml_tensor * k            = op->src[1];
            const struct ggml_tensor * v            = op->src[2];
            const struct ggml_tensor * mask         = op->src[3];
            const struct ggml_tensor * sinks        = op->src[4];
            const struct ggml_tensor * bias_table   = op->src[6];
            const struct ggml_tensor * bias_indices = op->src[7];
            const bool has_bias = (((const int32_t *)op->op_params)[5] != 0);
            if (!q || !k || !v || op->src[5] != NULL) {
                return false;
            }
            if (has_bias) {
                if (!mask || !bias_table || !bias_indices) {
                    return false;
                }
                if (bias_table->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias_table) ||
                    bias_table->ne[0] <= 0 || bias_table->ne[1] != q->ne[2] ||
                    bias_table->ne[2] != q->ne[1] * q->ne[3] || bias_table->ne[3] != 1) {
                    return false;
                }
                if (bias_indices->type != GGML_TYPE_I32 || !ggml_is_contiguous(bias_indices) ||
                    bias_indices->ne[0] != k->ne[1] || bias_indices->ne[1] != bias_table->ne[2]) {
                    return false;
                }
                if (bias_table->nb[1] > UINT32_MAX || bias_table->nb[2] > UINT32_MAX ||
                    bias_indices->nb[1] > UINT32_MAX) {
                    return false;
                }
            } else if (bias_table != NULL || bias_indices != NULL) {
                return false;
            }
            if (q->type != GGML_TYPE_F32 ||
                (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0) ||
                (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0) ||
                op->type != GGML_TYPE_F32) {
                return false;
            }
            if (k->type == GGML_TYPE_Q8_0 && (k->ne[0] % 32) != 0) {
                return false;
            }
            if (v->type == GGML_TYPE_Q8_0 && (v->ne[0] % 32) != 0) {
                return false;
            }
            if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) ||
                v->nb[0] != ggml_type_size(v->type) || !ggml_is_contiguous(op)) {
                return false;
            }
            if (k->ne[0] <= 0 || k->ne[0] > 512 || v->ne[0] <= 0 || v->ne[0] > 512 ||
                q->ne[0] != k->ne[0] || k->ne[1] <= 0 || q->ne[1] <= 0 ||
                q->ne[2] <= 0 || q->ne[2] > 65535 || q->ne[3] <= 0 || q->ne[3] > 65535) {
                return false;
            }
            if (mask && (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask))) {
                return false;
            }
            if (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks))) {
                return false;
            }
            if (q->nb[1] > UINT32_MAX || q->nb[2] > UINT32_MAX || q->nb[3] > UINT32_MAX ||
                k->nb[1] > (UINT32_MAX / 4u) || k->nb[2] > UINT32_MAX || k->nb[3] > UINT32_MAX ||
                v->nb[1] > (UINT32_MAX / 4u) || v->nb[2] > UINT32_MAX || v->nb[3] > UINT32_MAX ||
                op->nb[1] > UINT32_MAX || op->nb[2] > UINT32_MAX || op->nb[3] > UINT32_MAX) {
                return false;
            }
            if (mask && (mask->nb[1] > UINT32_MAX || mask->nb[2] > UINT32_MAX || mask->nb[3] > UINT32_MAX)) {
                return false;
            }
            return true;
        }

        default:
            return false;
    }
}

static bool spasm_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return buft == &dctx->buft;
}

static bool spasm_dev_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    /* Only offload host-resident weight ops when batch compute outweighs PCIe copy. */
    return false;
}

static const struct ggml_backend_device_i spasm_dev_i = {
    /* .get_name             = */ spasm_dev_get_name,
    /* .get_description      = */ spasm_dev_get_description,
    /* .get_memory           = */ spasm_dev_get_memory,
    /* .get_type             = */ spasm_dev_get_type,
    /* .get_props            = */ spasm_dev_get_props,
    /* .init_backend         = */ spasm_dev_init_backend,
    /* .get_buffer_type      = */ spasm_dev_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ spasm_dev_supports_op,
    /* .supports_buft        = */ spasm_dev_supports_buft,
    /* .offload_op           = */ spasm_dev_offload_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

/* ========================================================================= */
/* Registry interface                                                        */
/* ========================================================================= */

static const char * spasm_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "SPASM";
}

static size_t spasm_reg_get_device_count(ggml_backend_reg_t reg) {
    struct spasm_ggml_reg_ctx * rctx = (struct spasm_ggml_reg_ctx *)reg->context;
    return rctx->n_devices;
}

static ggml_backend_dev_t spasm_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    struct spasm_ggml_reg_ctx * rctx = (struct spasm_ggml_reg_ctx *)reg->context;
    if (index >= rctx->n_devices) {
        return NULL;
    }
    return &rctx->devices[index];
}

static const struct ggml_backend_reg_i spasm_reg_i = {
    /* .get_name         = */ spasm_reg_get_name,
    /* .get_device_count = */ spasm_reg_get_device_count,
    /* .get_device       = */ spasm_reg_get_device,
    /* .get_proc_address = */ NULL,
};

static struct ggml_backend_reg g_spasm_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ {0},
    /* .context     = */ &g_reg_ctx,
};

static const char * arch_label(spasm_arch arch) {
    switch (arch) {
        case SPASM_ARCH_RDNA4_GFX1200: return "gfx1200";
        case SPASM_ARCH_RDNA4_GFX1201: return "gfx1201";
        default:                       return "unknown";
    }
}

ggml_backend_reg_t ggml_backend_spasm_reg(void) {
    if (!g_reg_initialized) {
        g_reg_initialized = true;
        g_spasm_reg.iface = spasm_reg_i;

        if (spasm_ctx_create(&g_reg_ctx.ctx) != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: spasm_ctx_create failed: %s\n", spasm_last_error());
            return &g_spasm_reg;
        }

        const uint32_t total = spasm_ctx_device_count(g_reg_ctx.ctx);
        for (uint32_t i = 0; i < total && g_reg_ctx.n_devices < SPASM_MAX_DEVICES; i++) {
            spasm_arch arch = SPASM_ARCH_UNKNOWN;
            if (spasm_ctx_device_arch(g_reg_ctx.ctx, i, &arch) != SPASM_OK) {
                continue;
            }
            if (arch != SPASM_ARCH_RDNA4_GFX1200 && arch != SPASM_ARCH_RDNA4_GFX1201) {
                continue;
            }

            size_t slot = g_reg_ctx.n_devices++;
            struct spasm_ggml_device_ctx * dctx = &g_reg_ctx.dev_ctxs[slot];
            dctx->ctx           = g_reg_ctx.ctx;
            dctx->dev           = NULL;
            dctx->spasm_dev_idx = i;
            dctx->arch          = arch;
            spasm_ctx_device_cu_count(g_reg_ctx.ctx, i, &dctx->cu_count);
            spasm_ctx_device_vram_bytes(g_reg_ctx.ctx, i, &dctx->vram_total);
            spasm_ctx_device_pci_bus_id(g_reg_ctx.ctx, i, dctx->pci_bus_id, sizeof(dctx->pci_bus_id));

            snprintf(dctx->name, sizeof(dctx->name), "SPASM%zu", slot);
            snprintf(dctx->description, sizeof(dctx->description),
                     "SPASM RDNA4 (%s, %u CUs, %s)",
                     arch_label(dctx->arch), dctx->cu_count,
                     dctx->pci_bus_id[0] ? dctx->pci_bus_id : "kfd");

            struct ggml_backend_device * gdev = &g_reg_ctx.devices[slot];
            gdev->iface   = spasm_dev_i;
            gdev->reg     = &g_spasm_reg;
            gdev->context = dctx;

            dctx->buft.iface   = spasm_buft_i;
            dctx->buft.device  = gdev;
            dctx->buft.context = dctx;
        }
    }

    return &g_spasm_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_spasm_reg)
