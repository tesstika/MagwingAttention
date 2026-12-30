#pragma once
#include "magwing_ops.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {
__device__ __forceinline__ float weight(const void *p, int type, int c) {
    if (!p) return 1.f;
    if (type==MW_FP32) return static_cast<const float *>(p)[c];
    if (type==MW_FP16) return float(static_cast<const __half *>(p)[c]);
    return float(static_cast<const __nv_bfloat16 *>(p)[c]);
}

// One warp owns the row. Every lane reads its pairs before the shuffle,
// so the caller may replace a shared row in place.
template<int D, bool Key, class Read, class Write>
__device__ __forceinline__ void transform(const mw_rotary_v1 &r, int64_t row,
                                         Read read, Write write) {
    constexpr int P=D/64;
    const int lane=threadIdx.x%32, half_width=r.rotary_dim/2;
    float a[P],b[P],sum=0;
    int x[P],y[P];
    #pragma unroll
    for(int j=0;j<P;++j) {
        int i=lane+j*32;
        bool split=r.pairing==MW_SPLIT_HALF && i<half_width;
        x[j]=split ? i : 2*i;
        y[j]=split ? i+half_width : 2*i+1;
        a[j]=read(x[j]);
        b[j]=read(y[j]);
        sum+=a[j]*a[j]+b[j]*b[j];
    }
    for(int i=16;i;i/=2) sum+=__shfl_xor_sync(0xffffffff,sum,i);
    float inv=rsqrtf(sum*(1.f/D)+r.eps);
    const void *gamma=Key ? r.gamma_k : r.gamma_q;
    #pragma unroll
    for(int j=0;j<P;++j) {
        int i=lane+j*32;
        float u=a[j]*inv*weight(gamma,r.gamma_dtype,x[j]);
        float v=b[j]*inv*weight(gamma,r.gamma_dtype,y[j]);
        if(i<half_width) {
            int64_t ix=row*half_width+i;
            float c=(Key ? r.cos_k : r.cos_q)[ix], s=(Key ? r.sin_k : r.sin_q)[ix];
            float tmp=u*c-v*s;
            v=v*c+u*s;
            u=tmp;
        }
        write(x[j],u);
        write(y[j],v);
    }
}
}
