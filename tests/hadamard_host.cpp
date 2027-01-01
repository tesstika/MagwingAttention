// Compile as a small standalone C++17 program. No CUDA runtime needed.
#include "../kernels/hadamard.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>

template<int D>
void check() {
    constexpr int C=(D==64 || D>=128) ? 8 : 4;
    constexpr int group=(D==64 || D==128) ? D/C : 32;
    constexpr int block=mw_rht::block<D>;
    constexpr int span=group*C;
    constexpr float scale=mw_rht::normalization<D>();
    assert(std::fabs(double(scale)*scale*block-1.)<1e-7);
    for(int row=0;row<D;++row) {
        float v[group][C]{};
        v[row/C][row%C]=1;
        for(int i=0;i<group;++i) mw_rht::start<D>(v[i],i*C);
        // Model simultaneous XOR shuffles by updating pairs once.
        for(int step=1;step<block/C;step*=2) {
            for(int i=0;i<group;++i) if(!(i&step)) {
                for(int j=0;j<C;++j) {
                    const float a=v[i][j],b=v[i+step][j];
                    v[i][j]=a+b;
                    v[i+step][j]=a-b;
                }
            }
        }
        // Independent formula for a Sylvester entry and padding.
        for(int j=0;j<span;++j) {
            int parity=(mw_rht::masks[row/32]>>(row%32))&1;
            for(int bits=(row&j)&(block-1);bits;bits&=bits-1) parity^=1;
            const float ref=row/block==j/block ? (parity ? -1.f : 1.f) : 0.f;
            assert(v[j/C][j%C]==ref);
        }
    }
    std::printf("D=%d block=%d group=%d channels=%d all basis rows passed\n",D,block,group,C);
}

int main() {
    check<64>(); check<80>(); check<96>(); check<128>(); check<160>(); check<256>();
}
