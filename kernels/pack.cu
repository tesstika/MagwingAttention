// SPDX-License-Identifier: Apache-2.0
#include "internal.h"
#include <type_traits>
#include "rotary.cuh"
#include "hadamard.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {
// G adjacent channels per block, 32 independent partial sums per channel.
template<int D, class T,int G=8>
__global__ void center(Geometry g, const T *k, float *mean) {
    int c = blockIdx.x * G + threadIdx.x % G;
    int lane = threadIdx.x / G;
    k += blockIdx.z*g.step[1][0]+blockIdx.y*g.step[1][1]+c;
    float sum = 0;
    #pragma unroll 8
    for (int64_t y=lane; y<g.nk; y+=32) sum += float(k[y*g.step[1][2]]);
    __shared__ float part[32][G+1];
    part[lane][c%G] = sum;
    __syncthreads();
    sum = part[threadIdx.x%32][threadIdx.x/32];
    for (int i=16; i; i/=2) sum += __shfl_down_sync(0xffffffff,sum,i);
    int64_t head = int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    if (threadIdx.x%32==0)
        mean[head*D+blockIdx.x*G+threadIdx.x/32] = sum/float(g.nk);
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

// One lane group per row. Only E4M3 keys combine maxima across warps.
template<int D,class T,int I,bool Rotary=false,bool Signed=false,int Mode=0>
__global__ void pack(Geometry g,const T *src,const float *mean,unsigned char *out,
                     float *scales,mw_rotary_v1 rot) {
    constexpr bool rotate=Mode==MW_INT8_RHT || Mode==MW_INT8_RHT_FIT;
    constexpr bool fit=Mode==MW_INT8_FIT || Mode==MW_INT8_RHT_FIT;
    static_assert(!Mode || (Signed && !Rotary));
    constexpr bool vectorized=Signed && (D==64 || D==128);
    constexpr int P=(D+31)/32*32, C=P>128 || vectorized ? 8 : 4;
    constexpr int group=vectorized ? D/C : 32;
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    int64_t rows=I ? g.nk : g.nq;
    int warp=threadIdx.x/group,lane=threadIdx.x%group;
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
                if constexpr(!rotate) top=fmaxf(top,fabsf(val[j]));
            }
        }
    }
    if constexpr(rotate) {
        mw_rht::transform<D,group>(val,lane);
        #pragma unroll
        for(int j=0;j<C;++j) top=fmaxf(top,fabsf(val[j]));
    }
    #pragma unroll
    for(int i=group/2;i;i/=2) top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,i,group));
    if constexpr(I && !Signed) {
        __shared__ float peaks[16];
        if(!lane) peaks[warp]=top;
        __syncthreads();
        top=largest(peaks[lane%16]);
    }
    float scale=top==0 ? 1.f : fmaxf(top/(Signed ? 127.f : 448.f),0x1p-149f);
    // Scale invariance allows the normalization to be folded into
    // dequantization. Keep the integer codes unchanged when fitting.
    [[maybe_unused]] int code[C]={};
    if constexpr(fit) {
        float dot=0.f,norm=0.f;
        #pragma unroll
        for(int j=0;j<C;++j) {
            float x=val[j]/scale;
            code[j]=max(-127,min(127,__float2int_rn(x)));
            float q=float(code[j]);
            dot=fmaf(x,q,dot);
            norm=fmaf(q,q,norm);
        }
        #pragma unroll
        for(int i=group/2;i;i/=2) {
            dot+=__shfl_xor_sync(0xffffffff,dot,i,group);
            norm+=__shfl_xor_sync(0xffffffff,norm,i,group);
        }
        if(norm>0.f) scale*=dot/norm;
    }
    float output_scale=scale;
    if constexpr(rotate) {
        if(top!=0.f) output_scale=fmaxf(scale*mw_rht::normalization<D>(),0x1p-149f);
    }
    if constexpr(I && !Signed) {
        if(!threadIdx.x) scales[h*gridDim.x+blockIdx.x]=scale;
    } else if(!lane && y<rows) scales[h*rows+y]=output_scale;
    [[maybe_unused]] unsigned active=__ballot_sync(0xffffffff,y<rows && c<P);
    if(y<rows && c<P) {
        using Word=std::conditional_t<C==8,uint2,unsigned>;
        Word result;
        if constexpr(Signed) {
            #pragma unroll
            for(int j=0;j<C;++j)
                reinterpret_cast<signed char *>(&result)[j]=
                    static_cast<signed char>(fit ? code[j] : max(-127,min(127,__float2int_rn(val[j]/scale))));
        } else
        for(int j=0;j<C/2;++j)
            reinterpret_cast<unsigned short *>(&result)[j]=encode(val[2*j]/scale,val[2*j+1]/scale);
        if constexpr(vectorized) {
            uint2 next=make_uint2(__shfl_xor_sync(active,result.x,1),__shfl_xor_sync(active,result.y,1));
            if(!(lane&1)) *reinterpret_cast<uint4 *>(out+(h*rows+y)*P+c)=
                make_uint4(result.x,result.y,next.x,next.y);
        } else *reinterpret_cast<Word *>(out+(h*rows+y)*P+c)=result;
    }
}

// Each warp follows several residue classes modulo 32. Adjacent lanes
// read complete 16-byte segments. Keep the sum order of the single CTA
// reduction, including its final butterfly.
template<int D,class T,bool Mixed>
__global__ void stripes(Geometry g,const T *k,const T *v,float *scratch) {
    constexpr int G=D/8, Rows=32/G, Blocks=32/Rows;
    const int c=threadIdx.x%G*8, lane=threadIdx.x/G;
    const int tile=blockIdx.x%Blocks;
    const int which=1+int(Mixed && blockIdx.x>=Blocks);
    const T *src=(which==2 ? v+blockIdx.z*g.step[2][0]+blockIdx.y*g.step[2][1]
                           : k+blockIdx.z*g.step[1][0]+blockIdx.y*g.step[1][1])+c;
    int64_t stride=which==2 ? g.step[2][2] : g.step[1][2];
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    float sum[8]={},lo[8],hi[8];
    #pragma unroll
    for(int j=0;j<8;++j) { lo[j]=INFINITY; hi[j]=-INFINITY; }
    #pragma unroll 8
    for(int64_t y=tile*Rows+lane;y<g.nk;y+=32) {
        uint4 row=*reinterpret_cast<const uint4 *>(src+y*stride);
        #pragma unroll
        for(int j=0;j<8;++j) {
            float x=float(reinterpret_cast<T *>(&row)[j]);
            sum[j]+=x;
            if constexpr(Mixed) {lo[j]=fminf(lo[j],x); hi[j]=fmaxf(hi[j],x);}
        }
    }
    int64_t index=h*(Mixed ? 4 : 1)*32*D+(tile*Rows+lane)*D+c;
    if(which==2) index+=32*D;
    #pragma unroll
    for(int i=0;i<8;i+=4) {
        *reinterpret_cast<float4 *>(scratch+index+i)=make_float4(sum[i],sum[i+1],sum[i+2],sum[i+3]);
        if(which==2) {
            *reinterpret_cast<float4 *>(scratch+index+32*D+i)=make_float4(lo[i],lo[i+1],lo[i+2],lo[i+3]);
            *reinterpret_cast<float4 *>(scratch+index+64*D+i)=make_float4(hi[i],hi[i+1],hi[i+2],hi[i+3]);
        }
    }
}

template<int D,bool Mixed>
__global__ void finish_stats(Geometry g,const float *scratch,float *mean,float2 *stats) {
    int c=blockIdx.x*8+threadIdx.x/32, i=threadIdx.x%32;
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    const float *p=scratch+h*(Mixed ? 4 : 1)*32*D+i*D+c;
    float k=p[0];
    [[maybe_unused]] float v=0,lo=0,hi=0;
    if constexpr(Mixed) { v=p[32*D];lo=p[64*D];hi=p[96*D]; }
    #pragma unroll
    for(int step=16;step;step/=2) {
        k+=__shfl_down_sync(0xffffffff,k,step);
        if constexpr(Mixed) {
            v+=__shfl_down_sync(0xffffffff,v,step);
            lo=fminf(lo,__shfl_down_sync(0xffffffff,lo,step));
            hi=fmaxf(hi,__shfl_down_sync(0xffffffff,hi,step));
        }
    }
    if(!i) {
        mean[h*D+c]=k/float(g.nk);
        if constexpr(Mixed) {
            float m=v/float(g.nk),top=fmaxf(fabsf(lo-m),fabsf(hi-m));
            stats[h*D+c]=make_float2(m,top==0 ? 1.f : fmaxf(top/448.f,0x1p-149f));
        }
    }
}

// One 32-row stripe per block. Convert contiguous 128-bit vectors, then
// gather bytes in the same permutation as the packed probability operand.
template<int D,class T>
__global__ void transpose_values(Geometry g,const T *v,const float2 *stats,uint4 *dst) {
    constexpr int G=D/8;
    int c=(threadIdx.x%G)*8;
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    int row=threadIdx.x/G;
    int64_t y=32LL*blockIdx.x+row;
    v+=blockIdx.z*g.step[2][0]+blockIdx.y*g.step[2][1];
    uint4 data{};
    if(D!=256 || y<g.nk) data=*reinterpret_cast<const uint4 *>(v+y*g.step[2][2]+c);
    __shared__ unsigned words[32][D/4+1];
    #pragma unroll
    for(int j=0;j<8;j+=4) {
        float a[4];
        #pragma unroll
        for(int i=0;i<4;++i) {
            float2 s=stats[h*D+c+j+i];
            a[i]=(D!=256 || y<g.nk) ? (float(reinterpret_cast<T *>(&data)[j+i])-s.x)/s.y : 0.f;
        }
        words[row][(c+j)/4]=unsigned(encode(a[0],a[1]))|(unsigned(encode(a[2],a[3]))<<16);
    }
    __syncthreads();
    if(threadIdx.x<2*D) {
        int col=threadIdx.x/2, z=16*(threadIdx.x%2);
        unsigned packed[4]={};
        #pragma unroll
        for(int i=0;i<4;++i) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                unsigned x=words[z+2*i+8*(j/2)+j%2][col/4];
                packed[i]|=((x>>(8*(col%4)))&255u)<<(8*j);
            }
        }
        dst[(h*gridDim.x+blockIdx.x)*2*D+threadIdx.x]=make_uint4(packed[0],packed[1],packed[2],packed[3]);
    }
}

// Sixteen channel columns per CTA. Extrema and the sum need just one
// traversal since translation preserves the ordering of the samples.
template<class T>
__global__ void joint_stats(Geometry g,const T *k,const T *v,float *means,float2 *stats) {
    // Split the grid between K and V. Blocks share no intermediate state.
    int channels=gridDim.x*8;
    int tile=blockIdx.x%(gridDim.x/2);
    int c=tile*16+threadIdx.x%16;
    int lane=threadIdx.x/16;
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    if(blockIdx.x<gridDim.x/2) {
        k+=blockIdx.z*g.step[1][0]+blockIdx.y*g.step[1][1]+c;
        float sum=0;
        #pragma unroll 8
        for(int64_t y=lane;y<g.nk;y+=32) sum+=float(k[y*g.step[1][2]]);
        __shared__ float sums[32][17];
        sums[lane][c%16]=sum;
        __syncthreads();
        sum=sums[threadIdx.x%32][threadIdx.x/32];
        for(int i=16;i;i/=2) sum+=__shfl_down_sync(0xffffffff,sum,i);
        if(threadIdx.x%32==0)
            means[h*channels+tile*16+threadIdx.x/32]=sum/float(g.nk);
        return;
    }
    v+=blockIdx.z*g.step[2][0]+blockIdx.y*g.step[2][1]+c;
    float sum=0,lo=INFINITY,hi=-INFINITY;
    #pragma unroll 8
    for(int64_t y=lane;y<g.nk;y+=32) {
        float a=float(v[y*g.step[2][2]]);
        sum+=a;
        lo=fminf(lo,a);
        hi=fmaxf(hi,a);
    }
    __shared__ float3 part[32][17];
    part[lane][c%16]=make_float3(sum,lo,hi);
    __syncthreads();
    float3 z=part[threadIdx.x%32][threadIdx.x/32];
    for(int i=16;i;i/=2) {
        z.x+=__shfl_down_sync(0xffffffff,z.x,i);
        z.y=fminf(z.y,__shfl_down_sync(0xffffffff,z.y,i));
        z.z=fmaxf(z.z,__shfl_down_sync(0xffffffff,z.z,i));
    }
    if(threadIdx.x%32==0) {
        float mean=z.x/float(g.nk);
        float peak=fmaxf(fabsf(z.y-mean),fabsf(z.z-mean));
        stats[h*channels+tile*16+threadIdx.x/32]=
            make_float2(mean,peak==0 ? 1.f : fmaxf(peak/448.f,0x1p-149f));
    }
}

// Store V as [head, key tile, channel, 32 keys] for column operands.
template<class T>
__global__ void value_bytes(Geometry g,const T *v,const float2 *stats,unsigned short *dst,int d) {
    int64_t h=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    v+=blockIdx.z*g.step[2][0]+blockIdx.y*g.step[2][1];
    // Each lane reads four key rows for one channel. The packed word
    // order matches a score lane, removing all PV shuffles.
    __shared__ unsigned words[8][260];
    for(int i=threadIdx.x;i<8*d;i+=256) {
        int c=i%d, slot=i/d;
        int64_t y=32LL*blockIdx.x+(slot/4)*16+2*(slot%4);
        float2 s=stats[h*d+c];
        float a[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            int64_t row=y+(j/2)*8+j%2;
            a[j]=row<g.nk ? (float(v[row*g.step[2][2]+c])-s.x)/s.y : 0;
        }
        words[slot][c]=unsigned(encode(a[0],a[1]))|(unsigned(encode(a[2],a[3]))<<16);
    }
    __syncthreads();
    for(int i=threadIdx.x;i<2*d;i+=256) {
        int c=i/2, z=4*(i%2);
        reinterpret_cast<uint4 *>(dst)[(h*gridDim.x+blockIdx.x)*2*d+i]=
            make_uint4(words[z][c],words[z+1][c],words[z+2][c],words[z+3][c]);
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

// Every CTA uses the same evenly spaced landmarks. A common translation
// cancels in row softmax before rounding. Never center each tile differently.
template<int D,class T>
__global__ void fused_key(Geometry g,const T *k,const float *,uint2 *dst,float *scales,mw_rotary_v1) {
    constexpr int lanes=D/8;
    int lane=threadIdx.x%lanes, row=threadIdx.x/lanes;
    int64_t head=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    k+=blockIdx.z*g.step[1][0]+blockIdx.y*g.step[1][1]+lane*8;
    int64_t y=16LL*blockIdx.x+row;
    uint4 sample=*reinterpret_cast<const uint4*>(k+((2*row+1)*g.nk/32)*g.step[1][2]);
    __shared__ float mean[16][D];
    #pragma unroll
    for(int j=0;j<8;++j) mean[row][lane*8+j]=float(reinterpret_cast<T*>(&sample)[j]);
    __syncthreads();
    uint4 data{};
    if(y<g.nk) data=*reinterpret_cast<const uint4*>(k+y*g.step[1][2]);
    float v[8];
    #pragma unroll
    for(int j=0;j<8;++j) {
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<16;++i) sum+=mean[i][lane*8+j];
        v[j]=float(reinterpret_cast<T*>(&data)[j])-sum*.0625f;
    }
    float scale;
    uint2 packed=mw_rht::quantize<D>(v,lane,scale);
    if(y<g.nk) {
        dst[(head*g.nk+y)*lanes+lane]=packed;
        if(!lane) scales[head*g.nk+y]=scale;
    }
}

const void *select_fused_key(int d,int type) {
#define PICK(x) case x: return type==MW_FP16 ? (const void*)fused_key<x,__half> : (const void*)fused_key<x,__nv_bfloat16>
    switch(d) { PICK(64); PICK(128); PICK(256); default: return nullptr; }
#undef PICK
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
    switch(d) { PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); PICK(256); default: return {}; }
#undef PICK
}
PackSet select_rotary_pack(int d,int type) {
#define PICK(x) case x: return type==MW_FP16 ? kernels<x,__half,true>() : kernels<x,__nv_bfloat16,true>()
    switch(d) { PICK(64); PICK(128); default: return {}; }
#undef PICK
}


ValuePack select_value(int type) {
    if(type==MW_FP16) return {(const void*)joint_stats<__half>,(const void*)value_bytes<__half>};
    return {(const void*)joint_stats<__nv_bfloat16>,(const void*)value_bytes<__nv_bfloat16>};
}

template<int D,class T,int Mode=0>
static PackSet signed_set() {
    return {(const void*)center<D,T,16>,(const void*)pack<D,T,0,false,true,Mode>,
            (const void*)pack<D,T,1,false,true,Mode>};
}
template<int D,class T>
static PackSet signed_variant(int algorithm) {
    switch(algorithm) {
        case MW_INT8_RHT: return signed_set<D,T,MW_INT8_RHT>();
        case MW_INT8_FIT: return signed_set<D,T,MW_INT8_FIT>();
        case MW_INT8_RHT_FIT: return signed_set<D,T,MW_INT8_RHT_FIT>();
        default: return signed_set<D,T>();
    }
}
PackSet select_signed(int d,int type,int algorithm) {
#define PICK(x) case x: return type==MW_FP16 ? signed_variant<x,__half>(algorithm) : signed_variant<x,__nv_bfloat16>(algorithm)
    switch(d) { PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); PICK(256); default: return {}; }
#undef PICK
}

template<int D,class T>
static ParallelPack parallel_set(bool mixed) {
    if(mixed) return {(const void*)stripes<D,T,true>,(const void*)finish_stats<D,true>,
                      (const void*)transpose_values<D,T>};
    return {(const void*)stripes<D,T,false>,(const void*)finish_stats<D,false>,nullptr};
}
ParallelPack select_parallel(int d,int type,bool mixed) {
#define PICK(x) case x: return type==MW_FP16 ? parallel_set<x,__half>(mixed) : parallel_set<x,__nv_bfloat16>(mixed)
    switch(d) { PICK(64); PICK(128); PICK(256); default: return {}; }
#undef PICK
}
