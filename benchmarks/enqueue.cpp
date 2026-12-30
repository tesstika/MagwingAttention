// Isolate host dispatch cost. Time a short burst after a fence to avoid queue saturation.
#include "magwing_attn.h"
#include <cuda_runtime_api.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#define CHECK(x) do { if ((x) != 0) return 1; } while (0)
using Clock = std::chrono::steady_clock;

int main() {
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for (int d : {64,80,96,128,160}) for (int n : {1024,4096}) for (int m : {77,n}) {
        if (d != 64 && m == 77) continue;
        mw_desc_v1 x{};
        x.size_bytes = sizeof x;
        x.abi_major = x.dtype = x.algorithm = 1;
        x.scale = 1.f/sqrtf(float(d));
        x.b = 2;
        x.h = n == 1024 ? 20 : 10;
        x.lq = n;
        x.lkv = m;
        x.d = d;
        void *buffers[4];
        for (int i=0; i<4; ++i) {
            auto s = x.stride[i];
            s[0] = x.h*d*(i==0 || i==3 ? n : m);
            s[1] = i==3 ? n*d : d;
            s[2] = i==3 ? d : x.h*d;
            s[3] = 1;
            CHECK(cudaMalloc(&buffers[i],4*s[0]));
            CHECK(cudaMemsetAsync(buffers[i],0,4*s[0],stream));
        }
        mw_plan *p;
        uint64_t workspace;
        CHECK(mw_create_plan_v1(&x,&p,&workspace));
        auto enqueue = [&] {
            return mw_run_v1(p,buffers[0],buffers[1],buffers[2],buffers[3],nullptr,0,stream);
        };
        for (int i=0; i<300; ++i) CHECK(enqueue());
        for (int i=0; i<16; ++i) {
            CHECK(cudaStreamSynchronize(stream));
            auto start = Clock::now();
            for (int j=0; j<8; ++j) CHECK(enqueue());
            double us = std::chrono::duration<double,std::micro>(Clock::now()-start).count()/8;
            printf("%d,%d,%d,%.4f\n",n,m,d,us);
        }
        CHECK(cudaStreamSynchronize(stream));
        CHECK(mw_destroy_plan_v1(p));
        for (auto buf : buffers) CHECK(cudaFree(buf));
    }
    CHECK(cudaStreamDestroy(stream));
}
