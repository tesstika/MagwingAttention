#ifndef MAGWING_SPARSE_H
#define MAGWING_SPARSE_H
#include "magwing_attn.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct mw_sparse_plan mw_sparse_plan;
/* Separate additive ABI. CSR is HOST memory, copied and validated at create.
   Logical blocks are 64 query x 64 key rows, two physical 64x32 tiles.
   Rows are flattened [B,H,ceil(Lq/64)]; broadcast=1 shares a single head CSR.
   row_ptr starts at 0, ends at nnz; columns must be strictly monotone in
   either direction within each row. No duplicates or out-of-range columns.
   schedule: 0=static flattened grid, 1=stable descending active-block count.
   Create/destroy outside capture, on descriptor.device, after joining users.
   Forward is allocation-free and graph replay safe. LSE is contiguous FP32
   [B,H,Lq]; empty rows write exact zero output and negative infinity LSE.
   Callers retain input/output storage through stream completion and retain
   the plan until all graphs using it are destroyed. */
typedef struct mw_sparse_desc_v1 {
    uint32_t size_bytes, version, broadcast, schedule;
    mw_desc_v1 dense;
    const int32_t *row_ptr, *col_idx;
    int64_t row_count, nnz;
    uint64_t reserved[4];
} mw_sparse_desc_v1;
mw_status __cdecl magwing_attn_block_sparse_create(const mw_sparse_desc_v1 *, mw_sparse_plan **);
mw_status __cdecl magwing_attn_block_sparse_forward(const mw_sparse_plan *, const void *q,
    const void *k, const void *v, void *out, float *lse, mw_stream_t stream);
mw_status __cdecl magwing_attn_block_sparse_destroy(mw_sparse_plan *);
#ifdef __cplusplus
}
static_assert(sizeof(mw_sparse_desc_v1)==320,"sparse ABI layout");
#endif
#endif
