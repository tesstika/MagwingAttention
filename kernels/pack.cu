#include "internal.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {
// Eight adjacent channels per block, 32 independent partial sums per channel.
template<int D, class T>
__global__ void center(Geometry g, const T *k, float *mean) {
    int c = blockIdx.x * 8 + threadIdx.x % 8;
    int lane = threadIdx.x / 8;
    k += blockIdx.z*g.step[1][0]+blockIdx.y*g.step[1][1]+c;
    float sum = 0;
    for (int64_t y=lane; y<g.nk; y+=32) sum += float(k[y*g.step[1][2]]);
    __shared__ float part[32][8];
    part[lane][c%8] = sum;
    __syncthreads();
    sum = part[threadIdx.x%32][threadIdx.x/32];
    for (int i=16; i; i/=2) sum += __shfl_down_sync(0xffffffff,sum,i);
    int64_t head = int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    if (threadIdx.x%32==0)
        mean[head*D+blockIdx.x*8+threadIdx.x/32] = sum/float(g.nk);
}

__device__ unsigned short encode(float lo, float hi) {
    unsigned short x;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(x) : "f"(hi), "f"(lo));
    return x;
}

__device__ float largest(float v) {
    for (int i=16; i; i/=2) v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,i));
    return v;
}

// One block owns one complete quantization tile. Keep centered data live
// through the reduction and write the packed tile once.
template<int D, class T, int N, int I>
__global__ void pack(Geometry g, const T *src, const float *mean, unsigned *out, float *scales) {
    constexpr int P=(D+31)/32*32, R=(N*P/8+255)/256;
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    int64_t rows=I ? g.nk : g.nq;
    src += blockIdx.z*g.step[I][0]+blockIdx.y*g.step[I][1];
    float val[R][8];
    float top=0;
    #pragma unroll
    for(int i=0;i<R;++i) {
        int seg=threadIdx.x+256*i, c=8*(seg%(P/8));
        int64_t y=int64_t(blockIdx.x)*N+seg/(P/8);
        bool valid=seg<N*P/8 && y<rows && c<D;
        uint4 raw{};
        if(valid) raw=*reinterpret_cast<const uint4 *>(src+y*g.step[I][2]+c);
        #pragma unroll
        for(int j=0;j<8;++j) {
            float x=float(reinterpret_cast<T *>(&raw)[j]);
            if constexpr (I) x-=valid ? mean[h*D+c+j] : 0.f;
            val[i][j]=x;
            top=fmaxf(top,fabsf(x));
        }
    }
    __shared__ float peaks[8];
    top=largest(top);
    if(threadIdx.x%32==0) peaks[threadIdx.x/32]=top;
    __syncthreads();
    top=largest(peaks[threadIdx.x%8]);
    float scale=top==0 ? 1.f : fmaxf(top/448.f,0x1p-149f);
    if(!threadIdx.x) scales[h*gridDim.x+blockIdx.x]=scale;
    #pragma unroll
    for(int i=0;i<R;++i) {
        int seg=threadIdx.x+256*i;
        int64_t y=int64_t(blockIdx.x)*N+seg/(P/8);
        if(seg<N*P/8 && y<rows) {
            uint2 words;
            #pragma unroll
            for(int j=0;j<4;++j)
                reinterpret_cast<unsigned short *>(&words)[j]=encode(val[i][2*j]/scale,val[i][2*j+1]/scale);
            *reinterpret_cast<uint2 *>(out+(h*rows+y)*(P/4)+2*(seg%(P/8)))=words;
        }
    }
}
}

template<int D,class T>
static PackSet kernels() {
    return {(const void*)center<D,T>,(const void*)pack<D,T,64,0>,(const void*)pack<D,T,D==80?64:32,1>};
}
PackSet select_pack(int d,int type) {
#define PICK(x) case x: return type==MW_FP16 ? kernels<x,__half>() : kernels<x,__nv_bfloat16>()
    switch(d) { PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); default: return {}; }
#undef PICK
}
