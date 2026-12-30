#include "internal.h"
#include <cuda_fp16.h>
#include <type_traits>
#include <math_constants.h>
#include <cuda_bf16.h>

namespace {
using U = unsigned;
struct Quad { float x[4]; };
struct Left { U x[4]; };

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
    if constexpr (sizeof(T) == 2 && std::is_same_v<T, __half>) { MM("f16"); }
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

// One warp updates 16 rows. Four adjacent lanes share two softmax states.
template<int D, class T>
__global__ void dense(Geometry g, const U *q, const U *k, const U *v, U *o) {
    constexpr int N = 32, words = D/2, pitch = words+4;
    __shared__ __align__(16) U keys[N][pitch], values[N][pitch];
    const int lane = threadIdx.x % 32, r = lane/4, t = lane%4;
    const int64_t row = 64LL*blockIdx.x + 16*(threadIdx.x/32) + r;
    int64_t origin[4], step[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        origin[i] = (blockIdx.z*g.step[i][0]+blockIdx.y*g.step[i][1])/2;
        step[i] = g.step[i][2]/2;
    }
    Left query[D/16];
    #pragma unroll
    for (int i = 0; i < D/16; ++i) {
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            int64_t y = row + 8*(a%2);
            query[i].x[a] = y < g.nq ? q[origin[0]+y*step[0]+8*i+4*(a/2)+t] : 0;
        }
    }
    Quad numerator[D/8] = {};
    float peak[2] = {-CUDART_INF_F,-CUDART_INF_F}, mass[2] = {};
    for (int64_t start = 0; start < g.nk; start += N) {
        // Every transfer covers eight features. Padding shifts shared banks per row.
        #pragma unroll
        for (int x = threadIdx.x; x < N*(D/8); x += 128) {
            int y = x/(D/8), col = (x%(D/8))*4;
            int64_t j = start+y;
            uint4 a{}, b{};
            if (j < g.nk) {
                a = *reinterpret_cast<const uint4 *>(k+origin[1]+j*step[1]+col);
                b = *reinterpret_cast<const uint4 *>(v+origin[2]+j*step[2]+col);
            }
            *reinterpret_cast<uint4 *>(&keys[y][col]) = a;
            *reinterpret_cast<uint4 *>(&values[y][col]) = b;
        }
        __syncthreads();
        Quad scores[N/8] = {};
        #pragma unroll
        for (int i = 0; i < D/16; ++i) {
            #pragma unroll
            for (int j = 0; j < N/8; ++j) {
                const U *p = &keys[8*j+r][8*i+t];
                product<T>(scores[j],query[i],p[0],p[4]);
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
                    x = start+8*j+2*t+b < g.nk ? x*g.scale : -CUDART_INF_F;
#ifdef MW_DIAGNOSTICS
                    if (start+8*j+2*t+b < g.nk && !isfinite(x)) asm volatile("trap;");
#endif
                    top = fmaxf(top,x);
                }
            }
            top = reduce4(top,true);
            float gain = expf(peak[a]-top);
            peak[a] = top;
            float total = 0;
            #pragma unroll
            for (int j = 0; j < N/8; ++j) {
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float &x = scores[j].x[2*a+b];
                    x = expf(x-top);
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
        #pragma unroll
        for (int j = 0; j < N/16; ++j) {
            Left high, low;
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                const float *p = &scores[2*j+a/2].x[2*(a%2)];
                T x(p[0]), y(p[1]);
                high.x[a] = pair(x,y);
                low.x[a] = pair(T(p[0]-float(x)),T(p[1]-float(y)));
            }
            #pragma unroll
            for (int i = 0; i < D/8; ++i) {
                U b0,b1;
                U address = U(__cvta_generic_to_shared(&values[16*j+lane%16][4*i]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1) : "r"(address) : "memory");
                product<T>(numerator[i],high,b0,b1);
                product<T>(numerator[i],low,b0,b1);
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
                o[origin[3]+y*step[3]+4*i+t] = pair(T(u[0]*inv),T(u[1]*inv));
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
