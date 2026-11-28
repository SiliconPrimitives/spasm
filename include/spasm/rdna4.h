#ifndef SPASM_RDNA4_H
#define SPASM_RDNA4_H

#include "spasm/spasm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* RDNA4 (GFX12) memory synchronization scope. */
typedef enum spasm_rdna4_scope {
    SPASM_RDNA4_SCOPE_CU = 0,
    SPASM_RDNA4_SCOPE_SE = 1,
    SPASM_RDNA4_SCOPE_DEV = 2,
    SPASM_RDNA4_SCOPE_SYS = 3,
    SPASM_RDNA4_SCOPE_FORCE_U32 = 0x7FFFFFFF
} spasm_rdna4_scope;

/* Special RDNA4 SGPR indices. */
#define SPASM_RDNA4_SGPR_VCC_LO  0x6Au
#define SPASM_RDNA4_SGPR_VCC_HI  0x6Bu
#define SPASM_RDNA4_SGPR_TTMP7   0x73u
#define SPASM_RDNA4_SGPR_TTMP9   0x75u
#define SPASM_RDNA4_SGPR_NULL    0x7Cu
#define SPASM_RDNA4_SGPR_M0      0x7Du
#define SPASM_RDNA4_SGPR_EXEC_LO 0x7Eu
#define SPASM_RDNA4_SGPR_EXEC_HI 0x7Fu

/* Tagged 64-bit RDNA4 source operand (zero allocation, ABI-stable scalar):
 *   upper 32 bits = kind (0=scalar, 1=vgpr, 2=inline_int, 3=literal)
 *   lower 32 bits = value
 */
typedef uint64_t spasm_rdna4_src;

static inline spasm_rdna4_src spasm_rdna4_s(uint8_t sgpr) {
    return (uint64_t)sgpr;
}
static inline spasm_rdna4_src spasm_rdna4_v(uint8_t vgpr) {
    return (1ULL << 32) | (uint64_t)vgpr;
}
static inline spasm_rdna4_src spasm_rdna4_i(int8_t imm) {
    return (2ULL << 32) | (uint64_t)(uint8_t)imm;
}
static inline spasm_rdna4_src spasm_rdna4_lit(uint32_t imm32) {
    return (3ULL << 32) | (uint64_t)imm32;
}

#define SPASM_RDNA4_SRC_VCC_LO  ((spasm_rdna4_src)SPASM_RDNA4_SGPR_VCC_LO)
#define SPASM_RDNA4_SRC_VCC_HI  ((spasm_rdna4_src)SPASM_RDNA4_SGPR_VCC_HI)
#define SPASM_RDNA4_SRC_TTMP7   ((spasm_rdna4_src)SPASM_RDNA4_SGPR_TTMP7)
#define SPASM_RDNA4_SRC_TTMP9   ((spasm_rdna4_src)SPASM_RDNA4_SGPR_TTMP9)
#define SPASM_RDNA4_SRC_NULL    ((spasm_rdna4_src)SPASM_RDNA4_SGPR_NULL)
#define SPASM_RDNA4_SRC_M0      ((spasm_rdna4_src)SPASM_RDNA4_SGPR_M0)
#define SPASM_RDNA4_SRC_EXEC_LO ((spasm_rdna4_src)SPASM_RDNA4_SGPR_EXEC_LO)
#define SPASM_RDNA4_SRC_EXEC_HI ((spasm_rdna4_src)SPASM_RDNA4_SGPR_EXEC_HI)

/* SOPP: program control, waits, barriers, and symbolic branches. */
spasm_status spasm_rdna4_s_nop(spasm_builder *builder, uint16_t simm16);
spasm_status spasm_rdna4_s_endpgm(spasm_builder *builder);
spasm_status spasm_rdna4_s_wait_loadcnt(spasm_builder *builder, uint16_t cnt);
spasm_status spasm_rdna4_s_wait_storecnt(spasm_builder *builder, uint16_t cnt);
spasm_status spasm_rdna4_s_wait_dscnt(spasm_builder *builder, uint16_t cnt);
spasm_status spasm_rdna4_s_wait_kmcnt(spasm_builder *builder, uint16_t cnt);
spasm_status spasm_rdna4_s_barrier_wait(spasm_builder *builder, uint16_t id);
spasm_status spasm_rdna4_s_branch(spasm_builder *builder, uint32_t label);
spasm_status spasm_rdna4_s_cbranch_scc0(spasm_builder *builder, uint32_t label);
spasm_status spasm_rdna4_s_cbranch_scc1(spasm_builder *builder, uint32_t label);
spasm_status spasm_rdna4_s_cbranch_vccz(spasm_builder *builder, uint32_t label);
spasm_status spasm_rdna4_s_cbranch_vccnz(spasm_builder *builder, uint32_t label);
spasm_status spasm_rdna4_s_cbranch_execz(spasm_builder *builder, uint32_t label);
spasm_status spasm_rdna4_s_cbranch_execnz(spasm_builder *builder, uint32_t label);

/* SOP1 / SOP2 / SOPC: scalar ALU & comparisons. */
spasm_status spasm_rdna4_s_mov_b32(spasm_builder *builder, uint8_t sdst,
                                   spasm_rdna4_src ssrc0);
spasm_status spasm_rdna4_s_and_saveexec_b32(spasm_builder *builder, uint8_t sdst,
                                            spasm_rdna4_src ssrc0);
spasm_status spasm_rdna4_s_barrier_signal(spasm_builder *builder, int8_t id);
spasm_status spasm_rdna4_s_add_co_u32(spasm_builder *builder, uint8_t sdst,
                                      spasm_rdna4_src ssrc0,
                                      spasm_rdna4_src ssrc1);
spasm_status spasm_rdna4_s_mul_i32(spasm_builder *builder, uint8_t sdst,
                                   spasm_rdna4_src ssrc0,
                                   spasm_rdna4_src ssrc1);
spasm_status spasm_rdna4_s_cmp_lt_u32(spasm_builder *builder,
                                      spasm_rdna4_src ssrc0,
                                      spasm_rdna4_src ssrc1);

/* SMEM: scalar loads. */
spasm_status spasm_rdna4_s_load_b32(spasm_builder *builder, uint8_t sdst,
                                    uint8_t sbase, int32_t offset,
                                    spasm_rdna4_scope scope);
spasm_status spasm_rdna4_s_load_b64(spasm_builder *builder, uint8_t sdst,
                                    uint8_t sbase, int32_t offset,
                                    spasm_rdna4_scope scope);
spasm_status spasm_rdna4_s_load_b128(spasm_builder *builder, uint8_t sdst,
                                     uint8_t sbase, int32_t offset,
                                     spasm_rdna4_scope scope);

/* VOP1 / VOP2 / VOPC / VOP3 / WMMA: vector & matrix ALU. */
spasm_status spasm_rdna4_v_mov_b32(spasm_builder *builder, uint8_t vdst,
                                   spasm_rdna4_src src0);
spasm_status spasm_rdna4_v_mov_b32_imm(spasm_builder *builder, uint8_t vdst,
                                       uint32_t imm);
spasm_status spasm_rdna4_v_add_f32(spasm_builder *builder, uint8_t vdst,
                                   spasm_rdna4_src src0, uint8_t vsrc1);
spasm_status spasm_rdna4_v_mul_f32(spasm_builder *builder, uint8_t vdst,
                                   spasm_rdna4_src src0, uint8_t vsrc1);
spasm_status spasm_rdna4_v_fmac_f32(spasm_builder *builder, uint8_t vdst,
                                    spasm_rdna4_src src0, uint8_t vsrc1);
spasm_status spasm_rdna4_v_lshlrev_b32(spasm_builder *builder, uint8_t vdst,
                                       spasm_rdna4_src src0, uint8_t vsrc1);
spasm_status spasm_rdna4_v_add_nc_u32(spasm_builder *builder, uint8_t vdst,
                                      spasm_rdna4_src src0, uint8_t vsrc1);
spasm_status spasm_rdna4_v_cmp_lt_u32(spasm_builder *builder,
                                      spasm_rdna4_src src0, uint8_t vsrc1);
spasm_status spasm_rdna4_v_fma_f32(spasm_builder *builder, uint8_t vdst,
                                   spasm_rdna4_src src0, spasm_rdna4_src src1,
                                   spasm_rdna4_src src2);
spasm_status spasm_rdna4_v_mad_u32_u24(spasm_builder *builder, uint8_t vdst,
                                       spasm_rdna4_src src0,
                                       spasm_rdna4_src src1,
                                       spasm_rdna4_src src2);
spasm_status spasm_rdna4_v_wmma_f32_16x16x16_f16(spasm_builder *builder,
                                                 uint8_t vdst, uint8_t vsrc0,
                                                 uint8_t vsrc1, uint8_t vsrc2);
spasm_status spasm_rdna4_v_wmma_f32_16x16x16_bf16(spasm_builder *builder,
                                                  uint8_t vdst, uint8_t vsrc0,
                                                  uint8_t vsrc1, uint8_t vsrc2);

/* VDS (LDS) & VGLOBAL memory operations. */
spasm_status spasm_rdna4_ds_load_b32(spasm_builder *builder, uint8_t vdst,
                                     uint8_t vaddr, uint16_t offset);
spasm_status spasm_rdna4_ds_store_b32(spasm_builder *builder, uint8_t vaddr,
                                      uint8_t vdata, uint16_t offset);
spasm_status spasm_rdna4_global_load_b32(spasm_builder *builder, uint8_t vdst,
                                         uint8_t vaddr, uint8_t saddr,
                                         int32_t offset,
                                         spasm_rdna4_scope scope);
spasm_status spasm_rdna4_global_store_b32(spasm_builder *builder, uint8_t vaddr,
                                          uint8_t vsrc, uint8_t saddr,
                                          int32_t offset,
                                          spasm_rdna4_scope scope);

#ifdef __cplusplus
}
#endif

#endif /* SPASM_RDNA4_H */
