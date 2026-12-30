#ifndef MAGWING_ATTN_H
#define MAGWING_ATTN_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#define MW_ASSERT static_assert
#define MW_ALIGNOF alignof
#else
#define MW_ASSERT _Static_assert
#define MW_ALIGNOF _Alignof
#endif

typedef struct CUstream_st *mw_stream_t;
typedef struct mw_plan mw_plan;
typedef int32_t mw_status;
#define MW_OK INT32_C(0)
#define MW_BAD_ABI INT32_C(1)
#define MW_INVALID INT32_C(2)
#define MW_UNSUPPORTED INT32_C(3)
#define MW_WORKSPACE INT32_C(4)
#define MW_INIT INT32_C(5)
#define MW_LAUNCH INT32_C(6)
#define MW_FP16 INT32_C(1)
#define MW_BF16 INT32_C(2)
#define MW_DENSE INT32_C(1)

typedef struct mw_desc_v1 {
    uint32_t size_bytes, abi_major, abi_minor, flags;
    int32_t device, dtype, algorithm, reserved0;
    int64_t b, h, lq, lkv, d;
    int64_t stride[4][4]; /* elements in logical B,H,L,D order for Q,K,V,O */
    float scale;
    uint32_t reserved1;
    uint64_t reserved[4];
} mw_desc_v1;

MW_ASSERT(sizeof(mw_desc_v1) == 240 && MW_ALIGNOF(mw_desc_v1) == 8, "ABI layout");
#define MW_FIELD(field, off) MW_ASSERT(offsetof(mw_desc_v1, field) == off, #field)
MW_FIELD(size_bytes,0); MW_FIELD(abi_major,4); MW_FIELD(abi_minor,8); MW_FIELD(flags,12);
MW_FIELD(device,16); MW_FIELD(dtype,20); MW_FIELD(algorithm,24); MW_FIELD(reserved0,28);
MW_FIELD(b,32); MW_FIELD(h,40); MW_FIELD(lq,48); MW_FIELD(lkv,56); MW_FIELD(d,64);
MW_FIELD(stride,72); MW_FIELD(scale,200); MW_FIELD(reserved1,204); MW_FIELD(reserved,208);
#undef MW_FIELD
#undef MW_ASSERT
#undef MW_ALIGNOF

uint32_t __cdecl mw_abi_version(void);
mw_status __cdecl mw_create_plan_v1(const mw_desc_v1 *, mw_plan **, uint64_t *workspace_bytes);
/* Inputs may alias each other. Output must be disjoint. Scratch is null/0 in v1.
   Keep the same device/context current. Borrow all spans until stream completion. */
mw_status __cdecl mw_run_v1(const mw_plan *, const void *q, const void *k, const void *v,
                            void *out, void *workspace, uint64_t bytes, mw_stream_t stream);
mw_status __cdecl mw_destroy_plan_v1(mw_plan *);
#ifdef __cplusplus
}
#endif
#endif
