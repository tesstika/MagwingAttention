#pragma once
#include "magwing_attn.h"
#include <cuda_runtime.h>

struct Geometry {
    int64_t step[4][3];
    int64_t nq, nk;
    float scale;
};
const void *select_kernel(int width, int dtype);


struct PackSet { const void *mean, *query, *key; };
PackSet select_pack(int width, int dtype);
const void *select_fp8(int width, int dtype);
