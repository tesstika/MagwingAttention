// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "magwing_ops.h"
#include <cuda_runtime.h>

struct Geometry {
    int64_t step[4][3];
    int64_t nq, nk;
    float scale;
    const int32_t *row_ptr = nullptr, *col_idx = nullptr, *schedule = nullptr;
    float *lse = nullptr;
    int qblocks = 0, heads = 0;
    bool broadcast = false;
};
const void *select_kernel(int width, int dtype);
const void *select_v2(int width,int dtype,bool cross=false);
const void *select_sparse(int width, int dtype);

struct PackSet { const void *mean, *query, *key; };
PackSet select_pack(int width, int dtype);
const void *select_fp8(int width, int dtype);

const void *select_copy();
const void *select_rotary(int width,int dtype);
PackSet select_rotary_pack(int width,int dtype);


struct ValuePack { const void *stats,*encode; };
ValuePack select_value(int type);
PackSet select_signed(int width,int type,int algorithm);
const void *select_fast(int d,int type,bool full);
const void *select_fused_key(int d,int type);
const void *select_int8(int width,int type,bool fp8_value,bool full);


struct ParallelPack { const void *reduce,*finish,*values; };
ParallelPack select_parallel(int width,int type,bool mixed);
