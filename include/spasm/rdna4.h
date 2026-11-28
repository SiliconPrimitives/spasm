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

/* Special RDNA4 SGPR encoding for `null` / `off`. */
#define SPASM_RDNA4_SGPR_NULL 0x7Cu

/* RDNA4 (GFX12) SOPP instructions. */
spasm_status spasm_rdna4_s_nop(spasm_builder *builder, uint16_t simm16);
spasm_status spasm_rdna4_s_endpgm(spasm_builder *builder);
spasm_status spasm_rdna4_s_wait_kmcnt(spasm_builder *builder, uint16_t cnt);
spasm_status spasm_rdna4_s_wait_storecnt(spasm_builder *builder, uint16_t cnt);

/* RDNA4 (GFX12) SMEM instructions. */
spasm_status spasm_rdna4_s_load_b64(spasm_builder *builder, uint8_t sdst,
                                    uint8_t sbase, int32_t offset,
                                    spasm_rdna4_scope scope);

/* RDNA4 (GFX12) VOP1 instructions. */
spasm_status spasm_rdna4_v_mov_b32_imm(spasm_builder *builder, uint8_t vdst,
                                       uint32_t imm);

/* RDNA4 (GFX12) VGLOBAL instructions. */
spasm_status spasm_rdna4_global_store_b32(spasm_builder *builder, uint8_t vaddr,
                                          uint8_t vsrc, uint8_t saddr,
                                          int32_t offset,
                                          spasm_rdna4_scope scope);

#ifdef __cplusplus
}
#endif

#endif /* SPASM_RDNA4_H */
