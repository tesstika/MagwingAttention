#include "internal.h"
#include "rotary.cuh"
#include <cuda_fp16.h>
#include <type_traits>
#include <math_constants.h>
#include <cuda_bf16.h>

namespace {
using U = unsigned;
struct E4 {};
struct Quad { float x[4]; };
struct Left { U x[4]; };
struct IntegerQuad { int x[4]; };

__device__ __forceinline__ void dot8(IntegerQuad &c,const Left &a,U b0,U b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x[0]), "+r"(c.x[1]), "+r"(c.x[2]), "+r"(c.x[3])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b0), "r"(b1));
#endif
}

// Each score register pair covers two keys. Gather four consecutive
// probabilities into a lane word for the k32 left operand.
__device__ __forceinline__ U probability(const Quad &a,const Quad &b,int row) {
    unsigned short x=0,y=0;
#if __CUDA_ARCH__ >= 890
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(x)
        : "f"(448.f*a.x[2*row+1]), "f"(448.f*a.x[2*row]));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(y)
        : "f"(448.f*b.x[2*row+1]), "f"(448.f*b.x[2*row]));
#endif
    U both=U(x)|(U(y)<<16);
    int src=2*(threadIdx.x%2);
    U lo=__shfl_sync(0xffffffff,both,src,4),hi=__shfl_sync(0xffffffff,both,src+1,4);
    return threadIdx.x&2 ? (lo>>16)|(hi&0xffff0000u) : (lo&65535u)|(hi<<16);
}

template<class T>
__device__ __forceinline__ U pair(T a, T b) {
    if constexpr (std::is_same_v<T,__half>)
        return U(__half_as_ushort(a)) | (U(__half_as_ushort(b)) << 16);
    else
        return U(__bfloat16_as_ushort(a)) | (U(__bfloat16_as_ushort(b)) << 16);
}

template<class T>
__device__ __forceinline__ void product(Quad &c, const Left &a, U b0, U b1) {
#define MM(TYPE) asm("mma.sync.aligned.m16n8k16.row.col.f32." TYPE "." TYPE ".f32 " \
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
    : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3]) \
    : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b0), "r"(b1))
    if constexpr (std::is_same_v<T,E4>) {
#if __CUDA_ARCH__ >= 890
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
            : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b0), "r"(b1));
#endif
    } else if constexpr (sizeof(T) == 2 && std::is_same_v<T, __half>) { MM("f16"); }
    else { MM("bf16"); }
#undef MM
}

__device__ __forceinline__ float reduce4(float a, bool maximum) {
    #pragma unroll
    for (int i = 1; i <= 2; i *= 2) {
        float b = __shfl_xor_sync(0xffffffff, a, i);
        a = maximum ? fmaxf(a,b) : a+b;
    }
    return a;
}

// Eight 16-byte segments span the 32 shared banks. For any fixed logical
// segment, the low three address bits (in segments) permute the eight rows.
template<int D>
__device__ __forceinline__ int place(int row, int col) {
    constexpr int width = D/8;
    constexpr int period = width & -width;
    constexpr int lanes = period < 8 ? period : 8;
    return row*width + (col ^ ((row/(8/lanes)) & (lanes-1)));
}

template<int D, int N>
__device__ __forceinline__ void stage(uint4 *dst, const U *k, const U *v,
                                     int ks, int vs, int64_t remaining) {
    constexpr int count = N*(D/8);
#ifdef MW_SMALL_D128
    constexpr int copies = D == 128 ? 1 : (count+127)/128;
    #pragma unroll copies
#else
    #pragma unroll
#endif
    for (int i = threadIdx.x; i < count; i += 128) {
        int y = i/(D/8), col = i%(D/8);
        U ptr = U(__cvta_generic_to_shared(dst+place<D>(y,col)));
        int bytes = y < remaining ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(ptr), "l"(k+y*ks+4*col), "r"(bytes) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(ptr+count*16), "l"(v+y*vs+4*col), "r"(bytes) : "memory");
    }
}

template<int W, int N>
__device__ __forceinline__ void copy_tile(uint4 *dst, const U *src, int stride, int64_t left) {
    #pragma unroll
    for(int i=threadIdx.x; i<N*(W/8); i+=128) {
        int y=i/(W/8), col=i%(W/8);
        U ptr=U(__cvta_generic_to_shared(dst+place<W>(y,col)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(ptr), "l"(src+y*stride+4*col), "r"(y<left ? 16 : 0) : "memory");
    }
}

template<int D, int N, int W>
__device__ __forceinline__ void fetch(uint4 *dst, const U *k, const U *v, int ks, int vs, int64_t left) {
    if constexpr (D==W) stage<D,N>(dst,k,v,ks,vs,left);
    else {
        copy_tile<W,N>(dst,k,ks,left);
        copy_tile<D,N>(dst+N*(W/8),v,vs,left);
    }
}

template<bool PackedV,int D,int N,int W>
__device__ __forceinline__ void load_stage(uint4 *dst,const U *k,const U *v,int ks,int vs,int64_t left) {
    if constexpr(PackedV) {
        static_assert(N==32);
        copy_tile<W,N>(dst,k,ks,left);
    } else fetch<D,N,W>(dst,k,v,ks,vs,left);
}

template<int D, bool transpose>
__device__ __forceinline__ Left matrix(uint4 *tile, int row, int col) {
    int lane = threadIdx.x % 32;
    U addr = U(__cvta_generic_to_shared(tile+place<D>(lane%16,lane/16)));
    if constexpr (D % 64 == 0)
        addr = (addr + row*(D*2) + (col/8)*128) ^ ((col%8)*16);
    else
        addr = U(__cvta_generic_to_shared(tile+place<D>(row+lane%16,col+lane/16)));
    Left b;
#define LOAD4(mod) asm volatile("ldmatrix.sync.aligned.m8n8.x4" mod ".shared.b16 {%0,%1,%2,%3}, [%4];" \
        : "=r"(b.x[0]),"=r"(b.x[1]),"=r"(b.x[2]),"=r"(b.x[3]) : "r"(addr) : "memory")
    if constexpr (transpose) { LOAD4(".trans"); } else { LOAD4(""); }
#undef LOAD4
    return b;
}

__device__ __forceinline__ float power2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// SM120 needs a larger register budget for D128 dense.
#if __CUDA_ARCH__ >= 1200
constexpr bool wide_budget=true;
#else
constexpr bool wide_budget=false;
#endif
// One warp updates 16 rows. Four adjacent lanes share two softmax states.
#ifdef MW_SMALL_D128
template<int D, class T, bool FP8=false, bool Rotary=false, bool Signed=false, bool PackedV=false, int N = Signed ? 32 : D == 128 && !FP8 ? 16 : (D == 80 ? 64 : 32)>
__global__ void __launch_bounds__(128, (Signed || Rotary || (wide_budget && D==128)) ? 2 : (D == 160 || D == 80) ? 2 : (D == 64 || (D == 128 && !FP8) ? 4 : 3))
#else
template<int D, class T, bool FP8=false, bool Rotary=false, bool Signed=false, bool PackedV=false, int N = Signed ? 32 : D == 80 ? 64 : 32>
__global__ void __launch_bounds__(128, (Signed || Rotary || (wide_budget && D==128)) ? 2 : (D == 160 || D == 80) ? 2 : (D == 64 ? 4 : 3))
#endif
dense(Geometry g, const U *q, const U *k, const U *v, U *o, const float *qs, const float *ks, mw_rotary_v1 rot,const float2 *vs) {
    constexpr int W=FP8 ? ((D+31)/32)*16 : D;
    constexpr int count=N*(W/8);
    __shared__ __align__(128) uint4 stages[2][count+(PackedV ? 0 : N*(D/8))];
    const int lane = threadIdx.x % 32, r = lane/4, t = lane%4;
    const int64_t row = 64LL*blockIdx.x + 16*(threadIdx.x/32) + r;
    int64_t origin[4];
    int step[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        origin[i] = (blockIdx.z*g.step[i][0]+blockIdx.y*g.step[i][1])/2;
        step[i] = g.step[i][2]/2;
    }
    [[maybe_unused]] int64_t head=int64_t(blockIdx.z)*gridDim.y+blockIdx.y;
    if constexpr (FP8) {
        origin[0]=head*g.nq*(W/2);
        origin[1]=head*g.nk*(W/2);
        step[0]=step[1]=W/2;
    }
    if constexpr (Rotary) {
        T *buffer=reinterpret_cast<T *>(stages);
        for(int i=threadIdx.x/32;i<64;i+=4) {
            int64_t y=64LL*blockIdx.x+i;
            if(y<g.nq) {
                const T *src=reinterpret_cast<const T *>(q+origin[0]+y*step[0]);
                transform<D,false>(rot,y,[&](int c){return float(src[c]);},
                    [&](int c,float x){buffer[8*place<D>(i,c/8)+c%8]=T(x);});
            }
        }
        __syncthreads();
    }
    Left query[W/16];
    #pragma unroll
    for (int i = 0; i < W/16; ++i) {
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            int64_t y = row + 8*(a%2);
            if constexpr (Rotary) {
                U *buffer=reinterpret_cast<U *>(stages);
                int ix=place<D>(int(y%64),2*i+a/2);
                query[i].x[a]=y<g.nq ? buffer[4*ix+t] : 0;
            } else query[i].x[a] = y < g.nq ? q[origin[0]+y*step[0]+8*i+4*(a/2)+t] : 0;
        }
    }
    if constexpr (Rotary) __syncthreads();
    Quad numerator[D/8] = {};
    float peak[2] = {-CUDART_INF_F,-CUDART_INF_F}, mass[2] = {};
    k += origin[1];
    if constexpr(PackedV) {
        v+=head*((g.nk+31)/32)*D*8;
        vs+=head*D;
    } else v+=origin[2];
    float scale2 = g.scale * 1.4426950408889634f;
    float row_scale[2]={scale2,scale2};
    if constexpr (FP8) {
        #pragma unroll
        for(int a=0;a<2;++a)
            if(row+8*a<g.nq) row_scale[a]*=qs[head*g.nq+row+8*a];
        ks += head*(Signed ? g.nk : (g.nk+15)/16);
    }
    load_stage<PackedV,D,N,W>(stages[0], k, v, step[1], step[2], g.nk);
    asm volatile("cp.async.commit_group;" ::: "memory");
    int current = 0;
    for (int64_t start = 0; start < g.nk; start += N, current ^= 1) {
        if (start+N < g.nk) {
            k += N*step[1];
            if constexpr(!PackedV) v+=N*step[2];
            load_stage<PackedV,D,N,W>(stages[current^1], k, v, step[1], step[2], g.nk-start-N);
        }
        // An empty final group lets the last iteration use the same wait.
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        int valid = int(min(g.nk-start,int64_t(N)));
        if constexpr (Rotary) {
            T *buffer=reinterpret_cast<T *>(stages[current]);
            for(int i=threadIdx.x/32;i<valid;i+=4) {
                transform<D,true>(rot,start+i,
                    [&](int c){return float(buffer[8*place<D>(i,c/8)+c%8]);},
                    [&](int c,float x){buffer[8*place<D>(i,c/8)+c%8]=T(x);});
            }
            __syncthreads();
        }
        [[maybe_unused]] float key_scale[N/16];
        if constexpr(FP8 && !Signed) {
            #pragma unroll
            for(int j=0;j<N/16;++j) key_scale[j]=j*16<valid ? ks[start/16+j] : 0;
        }
        Quad scores[N/8] = {};
        [[maybe_unused]] IntegerQuad integers[N/8] = {};
        #pragma unroll
        for (int i = 0; i < W/16; ++i) {
            #pragma unroll
            for (int j = 0; j < N/16; ++j) {
                Left b = matrix<W,false>(stages[current],16*j,2*i);
                if constexpr(Signed) {
                    dot8(integers[2*j],query[i],b.x[0],b.x[2]);
                    dot8(integers[2*j+1],query[i],b.x[1],b.x[3]);
                } else {
                    product<std::conditional_t<FP8,E4,T>>(scores[2*j],query[i],b.x[0],b.x[2]);
                    product<std::conditional_t<FP8,E4,T>>(scores[2*j+1],query[i],b.x[1],b.x[3]);
                }
            }
        }
        #pragma unroll
        for (int a = 0; a < 2; ++a) {
            float top = peak[a];
            #pragma unroll
            for (int j = 0; j < N/8; ++j) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float &x = scores[j].x[2*a+b];
                    float factor=row_scale[a];
                    if constexpr(Signed) {
                        int column=8*j+2*t+b;
                        x=float(integers[j].x[2*a+b]);
                        factor*=column<valid ? ks[start+column] : 0.f;
                    } else if constexpr(FP8) factor*=key_scale[j/2];
                    x = 8*j+2*t+b < valid ? x*factor : -CUDART_INF_F;
#ifdef MW_DIAGNOSTICS
                    if (8*j+2*t+b < valid && !isfinite(x)) asm volatile("trap;");
#endif
                    top = fmaxf(top,x);
                }
            }
            top = reduce4(top,true);
            float gain = power2(peak[a]-top);
            peak[a] = top;
            float total = 0;
            #pragma unroll
            for (int j = 0; j < N/8; ++j) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float &x = scores[j].x[2*a+b];
                    x = power2(x-top);
                    total += x;
                }
            }
            mass[a] = fmaf(mass[a],gain,reduce4(total,false));
#ifdef MW_DIAGNOSTICS
            if (!isfinite(top) || !isfinite(mass[a]) || mass[a] < 1.f) asm volatile("trap;");
#endif
            #pragma unroll
            for (int j = 0; j < D/8; ++j) {
                numerator[j].x[2*a] *= gain;
                numerator[j].x[2*a+1] *= gain;
            }
        }
        if constexpr(PackedV) {
            Left weights;
            #pragma unroll
            for(int a=0;a<4;++a)
                weights.x[a]=probability(scores[2*(a/2)],scores[2*(a/2)+1],a%2);
            #pragma unroll
            for(int i=0;i<D/8;++i) {
                // V already has column-major k32 fragments. Each four-lane
                // group reads two contiguous 16-byte halves directly.
                const U *col=v+(8*i+r)*8+t;
                product<E4>(numerator[i],weights,col[0],col[4]);
            }
            v+=D*8;
        } else
        for (int j = 0; j < N/16; ++j) {
            Left weights;
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const float *p = &scores[2*j+a/2].x[2*(a%2)];
                weights.x[a] = pair(T(p[0]),T(p[1]));
            }
            #pragma unroll
            for (int i = 0; i < D/16; ++i) {
                Left b = matrix<D,true>(stages[current]+count,16*j,2*i);
                product<T>(numerator[2*i],weights,b.x[0],b.x[1]);
                product<T>(numerator[2*i+1],weights,b.x[2],b.x[3]);
            }
        }
#ifdef MW_DIAGNOSTICS
        for (auto &piece : numerator)
            for (float x : piece.x)
                if (!isfinite(x)) asm volatile("trap;");
#endif
        __syncthreads();
    }
    #pragma unroll
    for (int a = 0; a < 2; ++a) {
        int64_t y = row+8*a;
        if (y < g.nq) {
            float inv = 1.f/mass[a];
            #pragma unroll
            for (int i = 0; i < D/8; ++i) {
                float *u = &numerator[i].x[2*a];
                float x=u[0]*inv,z=u[1]*inv;
                if constexpr(PackedV) {
                    float2 l=vs[8*i+2*t],h=vs[8*i+2*t+1];
                    x=fmaf(x,l.y/448.f,l.x);
                    z=fmaf(z,h.y/448.f,h.x);
                }
                o[origin[3]+y*step[3]+4*i+t]=pair(T(x),T(z));
            }
        }
    }
}
} // namespace

const void *select_kernel(int width, int dtype) {
#define WIDTH(d) case d: return dtype == MW_FP16 ? reinterpret_cast<const void *>(dense<d,__half>) \
                                                : reinterpret_cast<const void *>(dense<d,__nv_bfloat16>)
    switch (width) {
        WIDTH(64); WIDTH(80); WIDTH(96); WIDTH(128); WIDTH(160);
        default: return nullptr;
    }
#undef WIDTH
}


const void *select_fp8(int width,int dtype) {
#define PICK(d) case d: return dtype==MW_FP16 ? (const void*)dense<d,__half,true> : (const void*)dense<d,__nv_bfloat16,true>
    switch(width) { PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); default: return nullptr; }
#undef PICK
}


const void *select_rotary(int d,int type) {
    if(d==64) return type==MW_FP16 ? (const void*)dense<64,__half,false,true>
                                    : (const void*)dense<64,__nv_bfloat16,false,true>;
    if(d==128) return type==MW_FP16 ? (const void*)dense<128,__half,false,true>
                                     : (const void*)dense<128,__nv_bfloat16,false,true>;
    return nullptr;
}


template<int D,class T>
static const void *integer_kernel(bool packed) {
    return packed ? (const void*)dense<D,T,true,false,true,true>
                  : (const void*)dense<D,T,true,false,true,false>;
}
const void *select_int8(int d,int type,bool packed) {
#define PICK(x) case x: return type==MW_FP16 ? integer_kernel<x,__half>(packed) : integer_kernel<x,__nv_bfloat16>(packed)
    switch(d) { PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); default: return nullptr; }
#undef PICK
}
