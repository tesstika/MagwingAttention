#include "internal.h"
#include "rotary.cuh"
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
    unsigned short x=0;
#if __CUDA_ARCH__ >= 890
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(x) : "f"(hi), "f"(lo));
#endif
    return x;
}

__device__ float largest(float v) {
    for (int i=16; i; i/=2) v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,i));
    return v;
}

// Rotate keys directly into channel sums. No materialized normalized K.
template<int D,class T>
__global__ void rotary_center(Geometry g,const T *k,float *mean,mw_rotary_v1 rot) {
    __shared__ float part[8][D];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    float *acc=part[warp];
    for(int c=lane;c<D;c+=32) acc[c]=0;
    __syncwarp();
    k+=blockIdx.z*g.step[1][0]+blockIdx.y*g.step[1][1];
    for(int64_t i=warp;i<g.nk;i+=8)
        transform<D,true>(rot,i,[&](int c){return float(k[i*g.step[1][2]+c]);},
            [&](int c,float x){acc[c]+=x;});
    __syncthreads();
    if(threadIdx.x<D) {
        float sum=0;
        for(int w=0;w<8;++w) sum+=part[w][threadIdx.x];
        mean[(int64_t(blockIdx.z)*gridDim.y+blockIdx.y)*D+threadIdx.x]=sum/float(g.nk);
    }
}

// One warp per row. Only K combines maxima across warps.
template<int D,class T,int I,bool Rotary=false>
__global__ void pack(Geometry g,const T *src,const float *mean,unsigned char *out,
                     float *scales,mw_rotary_v1 rot) {
    constexpr int P=(D+31)/32*32, C=P>128 ? 8 : 4;
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    int64_t rows=I ? g.nk : g.nq;
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int64_t y=int64_t(blockIdx.x)*(I ? 16 : 8)+warp;
    int c=lane*C;
    src+=blockIdx.z*g.step[I][0]+blockIdx.y*g.step[I][1];
    float val[C]={},top=0;
    if(y<rows) {
        const T *row=src+y*g.step[I][2];
        if constexpr(Rotary) {
            __shared__ float data[I ? 16 : 8][D];
            transform<D,I!=0>(rot,y,[&](int i){return float(row[i]);},
                [&](int i,float x){data[warp][i]=x;});
            __syncwarp();
            if(c<D) for(int j=0;j<C;++j) val[j]=data[warp][c+j];
        } else if(c<D) {
            using Vec=std::conditional_t<C==8,uint4,uint2>;
            Vec raw=*reinterpret_cast<const Vec *>(row+c);
            #pragma unroll
            for(int j=0;j<C;++j) val[j]=float(reinterpret_cast<T *>(&raw)[j]);
        }
        if(c<D) {
            #pragma unroll
            for(int j=0;j<C;++j) {
                if constexpr(I) val[j]-=mean[h*D+c+j];
                top=fmaxf(top,fabsf(val[j]));
            }
        }
    }
    top=largest(top);
    if constexpr(I) {
        __shared__ float peaks[16];
        if(!lane) peaks[warp]=top;
        __syncthreads();
        top=largest(peaks[lane%16]);
    }
    float scale=top==0 ? 1.f : fmaxf(top/448.f,0x1p-149f);
    if constexpr(I) {
        if(!threadIdx.x) scales[h*gridDim.x+blockIdx.x]=scale;
    } else if(!lane && y<rows) scales[h*rows+y]=scale;
    if(y<rows && c<P) {
        using Word=std::conditional_t<C==8,uint2,unsigned>;
        Word result;
        #pragma unroll
        for(int j=0;j<C/2;++j)
            reinterpret_cast<unsigned short *>(&result)[j]=encode(val[2*j]/scale,val[2*j+1]/scale);
        *reinterpret_cast<Word *>(out+(h*rows+y)*P+c)=result;
    }
}

// Canonical head-major rows of contiguous 16-byte segments for cp.async.
__global__ void canonical(Geometry g,const uint4 *k,const uint4 *v,uint4 *pk,uint4 *pv,int width) {
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    int64_t count=g.nk*width;
    for(int64_t i=int64_t(blockIdx.x)*256+threadIdx.x;i<count;i+=int64_t(gridDim.x)*256) {
        int64_t y=i/width,c=i%width;
        if(pk) pk[h*count+i]=k[(blockIdx.z*g.step[1][0]+blockIdx.y*g.step[1][1]+y*g.step[1][2])/8+c];
        pv[h*count+i]=v[(blockIdx.z*g.step[2][0]+blockIdx.y*g.step[2][1]+y*g.step[2][2])/8+c];
    }
}
}

const void *select_copy() { return (const void*)canonical; }
template<int D,class T,bool R=false>
static PackSet kernels() {
    const void *avg=(const void*)center<D,T>;
    if constexpr(R) avg=(const void*)rotary_center<D,T>;
    return {avg,(const void*)pack<D,T,0,R>,(const void*)pack<D,T,1,R>};
}
PackSet select_pack(int d,int type) {
#define PICK(x) case x: return type==MW_FP16 ? kernels<x,__half>() : kernels<x,__nv_bfloat16>()
    switch(d) { PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); default: return {}; }
#undef PICK
}
PackSet select_rotary_pack(int d,int type) {
#define PICK(x) case x: return type==MW_FP16 ? kernels<x,__half,true>() : kernels<x,__nv_bfloat16,true>()
    switch(d) { PICK(64); PICK(128); default: return {}; }
#undef PICK
}
