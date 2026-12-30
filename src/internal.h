#pragma once
#include "magwing_attn.h"
#include <cuda_runtime.h>

struct Geometry {
    int64_t step[4][3];
    int64_t nq, nk;
    float scale;
};
const void *select_kernel(int width, int dtype);
