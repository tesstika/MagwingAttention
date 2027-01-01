// SPDX-License-Identifier: Apache-2.0
#include "internal.h"
#include "rotary.cuh"
#include "hadamard.cuh"
#include <cuda_fp16.h>
#include <type_traits>
#include <math_constants.h>
#include <cuda_bf16.h>
#ifndef MW_LAZY_TAU
#define MW_LAZY_TAU -1
#endif
#ifndef MW_LAZY_WARP
#define MW_LAZY_WARP 1
#endif
// Bound packed-P and its FP16 partial sums at the original 3.5 maximum.
#if MW_LAZY_TAU > 0
constexpr float probability_scale = 3.5f / float(1 << MW_LAZY_TAU);
#else
constexpr float probability_scale = 3.5f;
#endif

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

// Each score register pair covers two keys. Combine two pairs eight keys
// apart into a lane word for the k32 left operand.
__device__ __forceinline__ U probability(const Quad &a,const Quad &b,int row) {
    unsigned short x=0,y=0;
#if __CUDA_ARCH__ >= 890
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(x)
        : "f"(probability_scale*a.x[2*row+1]), "f"(probability_scale*a.x[2*row]));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(y)
        : "f"(probability_scale*b.x[2*row+1]), "f"(probability_scale*b.x[2*row]));
#endif
    return U(x)|(U(y)<<16);
}

// Reset the inner accumulator after exactly 32 products. The largest
// possible absolute sum is 32 * 448 * 3.5 = 50176.
__device__ __forceinline__ void add_partial(Quad &u,const Left &a,U b0,U b1) {
#if __CUDA_ARCH__ >= 890
    U x=0,y=0;
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(x),"+r"(y)
        : "r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b0),"r"(b1));
    float2 l=__half22float2(*reinterpret_cast<__half2 *>(&x));
    float2 h=__half22float2(*reinterpret_cast<__half2 *>(&y));
    u.x[0]+=l.x; u.x[1]+=l.y; u.x[2]+=h.x; u.x[3]+=h.y;
#endif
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
        // Pad the final eight channels of D40 in shared memory only.
        int bytes = y < remaining && (D!=48 || col<5) ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(ptr), "l"(k+y*ks+4*col), "r"(bytes) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(ptr+count*16), "l"(v+y*vs+4*col), "r"(bytes) : "memory");
    }
}

template<int W, int N>
__device__ __forceinline__ void copy_tile(uint4 *dst, const U *src, int stride, int64_t left) {
    #pragma unroll
    for(int off=0;off<N*(W/8);off+=128) {
        int i=off+threadIdx.x;
        if(i>=N*(W/8)) break;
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
        copy_tile<W,N>(dst,k,ks,left);
        #pragma unroll
        for(int i=0;i<N/32;++i) {
            // V is padded on the final 32-key stripe, but a whole
            // stripe beyond that allocation must use zero-byte copies.
            copy_tile<16,D>(dst+N*(W/8)+i*D*2,v+i*D*8,8,left>32*i ? D : 0);
        }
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
template<int D, class T, bool FP8=false, bool Rotary=false, bool Signed=false, bool PackedV=false, bool Full=false, int N = D==256 && !FP8 ? 16 : Signed ? 32 : D == 128 && !FP8 ? 16 : (D == 80 ? 64 : 32), bool Sparse=false, bool Exact=false,bool Fused=false,bool Correct=false>
__global__ void __launch_bounds__(128, Correct || D==256 || (Exact && D==64) ? 2 : Signed && (!Full || !PackedV || D==64) && D<=128 && !wide_budget ? 3 : (Signed || Rotary || (wide_budget && D==128)) ? 2 : (D == 160 || D == 80) ? 2 : (D == 64 || (D == 128 && !FP8) ? 4 : 3))
#else
template<int D, class T, bool FP8=false, bool Rotary=false, bool Signed=false, bool PackedV=false, bool Full=false, int N = D==256 && !FP8 ? 16 : Signed ? 32 : D == 80 ? 64 : 32, bool Sparse=false, bool Exact=false,bool Fused=false,bool Correct=false>
__global__ void __launch_bounds__(128, Correct || D==256 || (Exact && D==64) ? 2 : Signed && (!Full || !PackedV || D==64) && D<=128 && !wide_budget ? 3 : (Signed || Rotary || (wide_budget && D==128)) ? 2 : (D == 160 || D == 80) ? 2 : (D == 64 ? 4 : 3))
#endif
dense(Geometry g, const U *q, const U *k, const U *v, U *o, const float *qs, const float *ks, mw_rotary_v1 rot,const float2 *vs) {
    constexpr int W=FP8 ? ((D+31)/32)*16 : D;
    constexpr int count=N*(W/8);
    // With two stages, waiting for the current stage before issuing the
    // next also joins readers of the previous stage before it is refilled.
    constexpr bool single_barrier=((Fused || Exact) && (D==256 || D==48)) || (PackedV && (Full || D==256));
    constexpr bool Inline=Fused || (Full && (D==64 || PackedV));
    __shared__ __align__(128) uint4 stages[2][count+(PackedV ? N*(D/16) : N*(D/8))];
    const int lane = threadIdx.x % 32, r = lane/4, t = lane%4;
    int qb=blockIdx.x, hi=blockIdx.y, bi=blockIdx.z;
    if constexpr(Sparse) {
        int work=g.schedule ? g.schedule[blockIdx.x] : int(blockIdx.x);
        qb=work%g.qblocks;
        hi=(work/g.qblocks)%g.heads;
        bi=work/g.qblocks/g.heads;
    }
    const int64_t row = 64LL*qb + 16*(threadIdx.x/32) + r;
    int64_t origin[4];
    int step[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        origin[i] = (bi*g.step[i][0]+hi*g.step[i][1])/2;
        step[i] = g.step[i][2]/2;
    }
    [[maybe_unused]] int64_t head=int64_t(bi)*(Sparse ? g.heads : gridDim.y)+hi;
    if constexpr (FP8) {
        if constexpr(!Inline) {
            origin[0]=head*g.nq*(W/2);
            step[0]=W/2;
        }
        origin[1]=head*g.nk*(W/2);
        step[1]=W/2;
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
    [[maybe_unused]] float qscale[2];
    if constexpr(Fused) {
        // Reuse the two idle K/V stages for Q before the first async copy.
        static_assert(sizeof(stages)>=64*D+64*sizeof(float));
        constexpr int lanes=D/8;
        auto packed=reinterpret_cast<uint2*>(stages);
        auto local_scale=reinterpret_cast<float*>(packed+64*lanes);
        int lane8=threadIdx.x%lanes;
        #pragma unroll 1
        for(int i=threadIdx.x/lanes;i<64;i+=128/lanes) {
            int64_t y=64LL*qb+i;
            uint4 data{};
            if(y<g.nq) data=*reinterpret_cast<const uint4*>(q+origin[0]+y*step[0]+4*lane8);
            float a[8],scale;
            #pragma unroll
            for(int j=0;j<8;++j) a[j]=float(reinterpret_cast<T*>(&data)[j]);
            packed[i*lanes+lane8]=mw_rht::quantize<D>(a,lane8,scale);
            if(!lane8) local_scale[i]=scale;
        }
        __syncthreads();
        #pragma unroll
        for(int a=0;a<2;++a) {
            int y=row%64+8*a;
            qscale[a]=local_scale[y];
            #pragma unroll
            for(int j=0;j<D/16;++j)
                query[j/2].x[a+2*(j%2)]=reinterpret_cast<U*>(packed)[y*(D/4)+4*j+t];
        }
        __syncthreads();
    } else if constexpr(Inline) {
        #pragma unroll
        for(int a=0;a<2;++a) {
            int64_t y=row+8*a;
            float vals[D/16][4],top=0;
            #pragma unroll
            for(int j=0;j<D/16;++j) {
                uint2 raw={};
                if(y<g.nq) raw=*reinterpret_cast<const uint2 *>(q+origin[0]+y*step[0]+8*j+2*t);
                #pragma unroll
                for(int l=0;l<4;++l) {
                    vals[j][l]=float(reinterpret_cast<T *>(&raw)[l]);
                    top=fmaxf(top,fabsf(vals[j][l]));
                }
            }
            top=reduce4(top,true);
            float scale=top==0 ? 1.f : fmaxf(top/127.f,0x1p-149f);
            qscale[a]=scale;
            #pragma unroll
            for(int j=0;j<D/16;++j) {
                U word;
                #pragma unroll
                for(int l=0;l<4;++l)
                    reinterpret_cast<signed char *>(&word)[l]=
                        static_cast<signed char>(max(-127,min(127,__float2int_rn(vals[j][l]/scale))));
                query[j/2].x[a+2*(j%2)]=word;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < W/16; ++i) {
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                int64_t y = row + 8*(a%2);
                if constexpr (Rotary) {
                    U *buffer=reinterpret_cast<U *>(stages);
                    int ix=place<D>(int(y%64),2*i+a/2);
                    query[i].x[a]=y<g.nq ? buffer[4*ix+t] : 0;
                } else query[i].x[a] = y < g.nq && (D!=48 || 2*i+a/2<5) ? q[origin[0]+y*step[0]+8*i+4*(a/2)+t] : 0;
            }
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
            if constexpr(Inline) row_scale[a]*=qscale[a];
            else if(row+8*a<g.nq) row_scale[a]*=qs[head*g.nq+row+8*a];
        ks += head*(Signed ? g.nk : (g.nk+15)/16);
    }
    [[maybe_unused]] int first=0;
    int64_t tiles=(g.nk+N-1)/N;
    if constexpr(Sparse) {
        int id=(g.broadcast ? 0 : int(head))*g.qblocks+qb;
        first=g.row_ptr[id];
        tiles=(g.row_ptr[id+1]-first)*(64/N);
    }
    auto key_start=[&](int64_t i)->int64_t {
        if constexpr(Sparse) return int64_t(g.col_idx[first+i/(64/N)])*64+(i%(64/N))*N;
        else return int64_t(i)*N;
    };
    if(tiles) {
        int64_t begin=key_start(0);
        load_stage<PackedV,D,N,W>(stages[0], k+begin*step[1], v+begin*step[2], step[1], step[2], Full ? N : g.nk-begin);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    int current = 0;
    // Defer the four-lane sum until the final normalization. All lanes
    // in the group apply the same gain at each step.
    [[maybe_unused]] float partial_mass[2]={};
    for (int64_t tile=0; tile<tiles; ++tile, current ^= 1) {
        int64_t start=key_start(tile);
        [[maybe_unused]] float2 scales[N/8];
        if constexpr(Full) {
            #pragma unroll
            for(int j=0;j<N/8;++j)
                scales[j]=*reinterpret_cast<const float2 *>(ks+start+8*j+2*t);
        }
        // All reads of the previous stage precede this rendezvous. No warp
        // can start refilling it until the current stage has also arrived.
        if constexpr(single_barrier) {
            asm volatile("cp.async.wait_group 0; bar.sync 1, 128;" ::: "memory");
        }
        if (tile+1 < tiles) {
            if constexpr(Sparse) {
                int64_t next=key_start(tile+1);
                load_stage<PackedV,D,N,W>(stages[current^1], k+next*step[1], v+next*step[2], step[1], step[2], g.nk-next);
            } else {
                k += N*step[1];
                if constexpr(PackedV) v+=N*(D/4);
                else v+=N*step[2];
                load_stage<PackedV,D,N,W>(stages[current^1], k, v, step[1], step[2], Full ? N : g.nk-start-N);
            }
        }
        if constexpr(single_barrier) asm volatile("cp.async.commit_group;" ::: "memory");
        else {
            asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
        }
        int valid = Full ? N : int(min(g.nk-start,int64_t(N)));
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
            float top = peak[a], other = -CUDART_INF_F;
            #pragma unroll
            for (int j = 0; j < N/8; ++j) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float &x = scores[j].x[2*a+b];
                    float factor=row_scale[a];
                    if constexpr(Signed) {
                        [[maybe_unused]] int column=8*j+2*t+b;
                        x=float(integers[j].x[2*a+b]);
                        if constexpr(Full) factor*=b ? scales[j].y : scales[j].x;
                        else if constexpr(D==256) {
                            // Invalid lanes are masked below. Clamp their scale
                            // reads to a valid element of the last tile.
                            factor*=ks[start+min(column,valid-1)];
                        } else factor*=column<valid ? ks[start+column] : 0.f;
                    } else if constexpr(FP8) factor*=key_scale[j/2];
                    x = 8*j+2*t+b < valid ? x*factor : -CUDART_INF_F;
#ifdef MW_DIAGNOSTICS
                    if (8*j+2*t+b < valid && !isfinite(x)) asm volatile("trap;");
#endif
                    if ((Signed || (Exact && D!=128)) && b) other=fmaxf(other,x);
                    else top=fmaxf(top,x);
                }
            }
            if constexpr(Signed || Exact) top=fmaxf(top,other);
            top = reduce4(top,true);
            bool commit=true;
#if MW_LAZY_TAU >= 0
            // First finite tile must establish a reference. Row groups share
            // four lanes; every lane reaches this vote, including tail rows.
            bool defer=isfinite(peak[a]) && top-peak[a]<=float(MW_LAZY_TAU);
#if MW_LAZY_WARP
            commit=!__all_sync(0xffffffff,defer);
#else
            commit=!defer;
#endif
            if(!commit) top=peak[a];
#endif
            float gain = commit ? power2(peak[a]-top) : 1.f;
            peak[a] = top;
            float total = 0, second = 0;
            #pragma unroll
            for (int j = 0; j < N/8; ++j) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float &x = scores[j].x[2*a+b];
                    x = power2(x-top);
                    if((Signed || Exact) && b) second+=x;
                    else total+=x;
                }
            }
            if constexpr(Signed || Exact) partial_mass[a]=fmaf(partial_mass[a],gain,total+second);
            else mass[a] = fmaf(mass[a],gain,reduce4(total,false));
#ifdef MW_DIAGNOSTICS
            if constexpr(Signed || Exact) mass[a]=reduce4(partial_mass[a],false);
            if (!isfinite(top) || !isfinite(mass[a]) || mass[a] < 1.f) asm volatile("trap;");
#endif
            bool rescale=commit;
            if constexpr(D==256 && (Exact || Fused)) rescale=__any_sync(0xffffffff,gain!=1.f);
            if(rescale) {
                #pragma unroll
                for (int j = 0; j < D/8; ++j) {
                    numerator[j].x[2*a] *= gain;
                    numerator[j].x[2*a+1] *= gain;
                }
            }
        }
        if constexpr(PackedV) {
            #pragma unroll
            for(int j=0;j<N/32;++j) {
                Left weights;
                #pragma unroll
                for(int a=0;a<4;++a)
                    weights.x[a]=probability(scores[4*j+2*(a/2)],scores[4*j+2*(a/2)+1],a%2);
                #pragma unroll
                for(int i=0;i<D/16;++i) {
                    Left b=matrix<16,false>(stages[current]+count+2*j*D,16*i,0);
                    if constexpr(D==256) {
                        // Keep the running sum out of the tensor-core accumulator.
                        // A single 32-key FP32 partial avoids FP16 conversion while
                        // preserving cancellation across equal opposite tiles.
                        Quad lo={},hi={};
                        product<E4>(lo,weights,b.x[0],b.x[2]);
                        product<E4>(hi,weights,b.x[1],b.x[3]);
                        #pragma unroll
                        for(int z=0;z<4;++z) {
                            numerator[2*i].x[z]+=lo.x[z];
                            numerator[2*i+1].x[z]+=hi.x[z];
                        }
                    } else {
                        add_partial(numerator[2*i],weights,b.x[0],b.x[2]);
                        add_partial(numerator[2*i+1],weights,b.x[1],b.x[3]);
                    }
                }
            }
            // Tail variants issue next-stage copies before their wait.
            if constexpr(!single_barrier) asm volatile("bar.sync 1, 128;" ::: "memory");
        } else {
            for (int j = 0; j < N/16; ++j) {
                Left weights;
                [[maybe_unused]] Left residual;
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const float *p = &scores[2*j+a/2].x[2*(a%2)];
                    weights.x[a] = pair(T(p[0]),T(p[1]));
                    // Preserve small probabilities in high-contrast FP16 cross attention.
                    if constexpr(Correct)
                        residual.x[a]=pair(T(p[0]-float(T(p[0]))),T(p[1]-float(T(p[1]))));
                }
                #pragma unroll
                for (int i = 0; i < D/16; ++i) {
                    Left b = matrix<D,true>(stages[current]+count,16*j,2*i);
                    product<T>(numerator[2*i],weights,b.x[0],b.x[1]);
                    product<T>(numerator[2*i+1],weights,b.x[2],b.x[3]);
                    if constexpr(Correct) {
                        product<T>(numerator[2*i],residual,b.x[0],b.x[1]);
                        product<T>(numerator[2*i+1],residual,b.x[2],b.x[3]);
                    }
                }
            }
            if constexpr(!single_barrier) __syncthreads();
        }
#ifdef MW_DIAGNOSTICS
        for (auto &piece : numerator)
            for (float x : piece.x)
                if (!isfinite(x)) asm volatile("trap;");
#endif
    }
    #pragma unroll
    for (int a = 0; a < 2; ++a) {
        if constexpr(Signed || Exact) mass[a]=reduce4(partial_mass[a],false);
        int64_t y = row+8*a;
        if (y < g.nq) {
            float inv = mass[a]>0 ? 1.f/mass[a] : 0.f;
            if constexpr(Sparse) {
                if(t==0 && g.lse) g.lse[head*g.nq+y]=mass[a]>0 ? peak[a]*0.6931471805599453f+logf(mass[a]) : -CUDART_INF_F;
            }
            #pragma unroll
            for (int i = 0; i < D/8; ++i) {
                float *u = &numerator[i].x[2*a];
                float x=u[0]*inv,z=u[1]*inv;
                if constexpr(PackedV) {
                    float2 l=vs[8*i+2*t],h=vs[8*i+2*t+1];
                    x=fmaf(x,l.y/probability_scale,l.x);
                    z=fmaf(z,h.y/probability_scale,h.x);
                }
                if(D!=48 || i<5) o[origin[3]+y*step[3]+4*i+t]=pair(T(x),T(z));
            }
        }
    }
}
} // namespace

const void *select_sparse(int width,int dtype) {
#define PICK(d) case d: return dtype==MW_FP16 ? (const void*)dense<d,__half,false,false,false,false,false,32,true> : (const void*)dense<d,__nv_bfloat16,false,false,false,false,false,32,true>
    switch(width) { PICK(64); PICK(80); PICK(128); PICK(160); default: return nullptr; }
#undef PICK
}

const void *select_kernel(int width, int dtype) {
#define WIDTH(d) case d: return dtype == MW_FP16 ? reinterpret_cast<const void *>(dense<d,__half>) \
                                                : reinterpret_cast<const void *>(dense<d,__nv_bfloat16>)
    switch (width) {
        case 40: return select_v2(40,dtype);
        WIDTH(64); WIDTH(80); WIDTH(96); WIDTH(128); WIDTH(160); WIDTH(256);
        default: return nullptr;
    }
#undef WIDTH
}


template<int D,class T>
static const void *exact_kernel() {
    constexpr int n=D<=80 ? 64 : D==256 ? 16 : 32;
    return (const void*)dense<D,T,false,false,false,false,false,n,false,true>;
}

const void *select_v2(int width,int dtype,bool cross) {
    if(cross && width==128 && dtype==MW_FP16)
        return (const void*)dense<128,__half,false,false,false,false,false,32,false,true,false,true>;
#define PICK(d) case d: return dtype==MW_FP16 ? exact_kernel<d,__half>() : exact_kernel<d,__nv_bfloat16>()
    switch(width) {
        case 40: return dtype==MW_FP16 ? exact_kernel<48,__half>() : exact_kernel<48,__nv_bfloat16>();
        PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); PICK(256);
        default: return nullptr;
    }
#undef PICK
}

const void *select_fp8(int width,int dtype) {
#define PICK(d) case d: return dtype==MW_FP16 ? (const void*)dense<d,__half,true> : (const void*)dense<d,__nv_bfloat16,true>
    switch(width) { PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); PICK(256); default: return nullptr; }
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
static const void *integer_kernel(bool packed,bool full) {
    if constexpr(D==256) {
        // Two buffers of 32 K/V rows take 32 KiB packed or 48 KiB with 16-bit V.
        if(full) return packed ? (const void*)dense<D,T,true,false,true,true,true,32>
                               : (const void*)dense<D,T,true,false,true,false,true,32>;
    }
    if constexpr(D==64 || D==128) {
        if(full) return packed ? (const void*)dense<D,T,true,false,true,true,true,64>
                               : (const void*)dense<D,T,true,false,true,false,true,(D==128 ? 32 : 64)>;
    }
    return packed ? (const void*)dense<D,T,true,false,true,true>
                  : (const void*)dense<D,T,true,false,true,false>;
}
template<int D,class T>
static const void *fast_kernel(bool full) {
    constexpr int n=32;
    if(full) return (const void*)dense<D,T,true,false,true,false,true,n,false,false,true>;
    return (const void*)dense<D,T,true,false,true,false,false,n,false,false,true>;
}

const void *select_fast(int d,int type,bool full) {
#define PICK(x) case x: return type==MW_FP16 ? fast_kernel<x,__half>(full) : fast_kernel<x,__nv_bfloat16>(full)
    switch(d) { PICK(64); PICK(128); PICK(256); default: return nullptr; }
#undef PICK
}

const void *select_int8(int d,int type,bool packed,bool full) {
#define PICK(x) case x: return type==MW_FP16 ? integer_kernel<x,__half>(packed,full) : integer_kernel<x,__nv_bfloat16>(packed,full)
    switch(d) { PICK(64); PICK(80); PICK(96); PICK(128); PICK(160); PICK(256); default: return nullptr; }
#undef PICK
}
