// SPDX-License-Identifier: Apache-2.0
#pragma once

// One lane owns C contiguous channels. A complete row uses Group lanes.
// Each independent signed Sylvester block spans the largest power of two
// dividing D. Extra lanes required by the score packing stay zero.
namespace mw_rht {
template<int D>
constexpr int block = D & -D;

#ifdef __CUDACC__
#define MW_LOCAL __device__ __forceinline__
static __device__ __constant__
#else
#define MW_LOCAL inline
static constexpr
#endif
// Bit i is one for sign -1. Seed 704, identical prefix at every width.
unsigned masks[8] = {0x197463d2u,0xcbe95ecdu,0xacc1f7e8u,0x6e62cd77u,
                     0xd3b01e9cu,0x33444046u,0x1c787aabu,0xf3a75258u};

template<int D>
MW_LOCAL constexpr float normalization() {
    static_assert(D==64 || D==80 || D==96 || D==128 || D==160 || D==256);
    if constexpr(block<D> == 16) return .25f;
    if constexpr(block<D> == 32) return .17677669529663688f;
    if constexpr(block<D> == 64) return .125f;
    if constexpr(block<D> == 128) return .08838834764831844f;
    return .0625f;
}

template<int Step=1,int C>
MW_LOCAL void local(float (&v)[C]) {
    if constexpr(Step<C) {
#ifdef __CUDACC__
        #pragma unroll
#endif
        for(int j=0;j<C;++j) {
            if(!(j&Step)) {
                float a=v[j], b=v[j+Step];
                v[j]=a+b;
                v[j+Step]=a-b;
            }
        }
        local<Step*2>(v);
    }
}

template<int D,int C>
MW_LOCAL void start(float (&v)[C],int c) {
    static_assert(C==4 || C==8);
    static_assert(block<D> % C==0);
    const unsigned signs=masks[c/32]>>(c%32);
#ifdef __CUDACC__
    #pragma unroll
#endif
    for(int j=0;j<C;++j)
        if((signs>>j)&1u) v[j]=-v[j];
    local(v);
}

#ifdef __CUDACC__
template<int D,int Group,int C>
MW_LOCAL void transform(float (&v)[C],int lane) {
    constexpr int width=block<D>/C;
    static_assert(Group%width==0 && Group<=32 && Group*C<=256);
    start<D>(v,lane*C);
    // All lanes participate, including padded lanes and incomplete rows.
    #pragma unroll
    for(int step=1;step<width;step*=2) {
        #pragma unroll
        for(int j=0;j<C;++j) {
            float other=__shfl_xor_sync(0xffffffff,v[j],step,width);
            v[j]=(lane&step) ? other-v[j] : v[j]+other;
        }
    }
}
#endif
#ifdef __CUDACC__
template<int D>
MW_LOCAL uint2 quantize(float (&v)[8],int lane,float &scale) {
    constexpr int width=D/8;
    transform<D,D/8>(v,lane);
    float peak=0.f;
    #pragma unroll
    for(float x:v) peak=fmaxf(peak,fabsf(x));
    #pragma unroll
    for(int s=width/2;s;s/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s,width));
    float unit=peak==0 ? 1.f : fmaxf(peak/127.f,0x1p-149f);
    scale=fmaxf(unit*normalization<D>(),0x1p-149f);
    uint2 packed;
    #pragma unroll
    for(int j=0;j<8;++j)
        reinterpret_cast<signed char*>(&packed)[j]=static_cast<signed char>(max(-127,min(127,__float2int_rn(v[j]/unit))));
    return packed;
}
#endif
#undef MW_LOCAL
}
