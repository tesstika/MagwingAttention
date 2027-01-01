// SPDX-License-Identifier: Apache-2.0
#ifndef MAGWING_OPS_H
#define MAGWING_OPS_H
#include "magwing_e4m3.h"
#define MW_STATUS_UNSUPPORTED MW_UNSUPPORTED
/* Ordinary attention only. These algorithms require plan-sized scratch. */
#define MW_INT8 INT32_C(3)
#define MW_INT8_FP8 INT32_C(4)
/* Experimental. Center K before matched Q/K packing. Keep V in input precision. */
#define MW_INT8_RHT INT32_C(5)
#define MW_INT8_FIT INT32_C(6)
#define MW_INT8_RHT_FIT INT32_C(7)
/* Ordinary forward only. Dense v2 needs no scratch. Fused RHT uses
   16 common key samples for centering and keeps V in input precision. */
#define MW_DENSE_V2 INT32_C(8)
#define MW_FUSED_RHT INT32_C(9)
#define MW_FP32 INT32_C(3)
#define MW_INTERLEAVED INT32_C(0)
#define MW_SPLIT_HALF INT32_C(1)
#ifdef __cplusplus
extern "C" {
#define MW_CHECK static_assert
#define MW_ALIGNMENT alignof
#else
#define MW_CHECK _Static_assert
#define MW_ALIGNMENT _Alignof
#endif

typedef struct mw_kv_layout_v1 {
    uint64_t storage_bytes, run_workspace_bytes;
} mw_kv_layout_v1;
typedef struct mw_rotary_v1 {
    const float *cos_q, *sin_q, *cos_k, *sin_k; /* contiguous [length, rotary_dim/2] */
    const void *gamma_q, *gamma_k; /* optional [D], shared over heads */
    int32_t gamma_dtype, pairing, rotary_dim;
    float eps;
} mw_rotary_v1;

MW_CHECK(sizeof(mw_kv_layout_v1)==16 && MW_ALIGNMENT(mw_kv_layout_v1)==8, "kv layout");
MW_CHECK(offsetof(mw_kv_layout_v1,storage_bytes)==0 &&
         offsetof(mw_kv_layout_v1,run_workspace_bytes)==8, "kv offsets");
MW_CHECK(sizeof(mw_rotary_v1)==64 && MW_ALIGNMENT(mw_rotary_v1)==8, "rotary layout");
#define MW_OFF(f,n) MW_CHECK(offsetof(mw_rotary_v1,f)==n,#f)
MW_OFF(cos_q,0); MW_OFF(sin_q,8); MW_OFF(cos_k,16); MW_OFF(sin_k,24);
MW_OFF(gamma_q,32); MW_OFF(gamma_k,40); MW_OFF(gamma_dtype,48);
MW_OFF(pairing,52); MW_OFF(rotary_dim,56); MW_OFF(eps,60);
#undef MW_OFF
#undef MW_CHECK
#undef MW_ALIGNMENT

/* Storage is opaque, 256-byte aligned and immutable after prepare.
   Use the same device, algorithm, dtype and B,H,Lkv,D. Order readers
   after the prepare stream and retain the bytes through last replay. */
mw_status __cdecl mw_kv_sizes_v1(const mw_plan *, mw_kv_layout_v1 *);
mw_status __cdecl mw_prepare_kv_v1(const mw_plan *, const void *k, const void *v,
                                    void *storage, uint64_t storage_bytes, mw_stream_t);
mw_status __cdecl mw_run_prepacked_v1(const mw_plan *, const void *q, const void *storage,
                                      uint64_t storage_bytes, void *out, void *workspace,
                                      uint64_t workspace_bytes, mw_stream_t);
/* Same workspace as mw_run_v1. The host rotary descriptor is copied at enqueue. */
mw_status __cdecl mw_run_rotary_v1(const mw_plan *, const void *q, const void *k, const void *v,
                                   void *out, void *workspace, uint64_t workspace_bytes,
                                   const mw_rotary_v1 *, mw_stream_t);
#ifdef __cplusplus
}
#endif
#endif
