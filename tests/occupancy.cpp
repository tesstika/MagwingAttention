#include "internal.h"
#include <cstdio>
#include <initializer_list>
int main() {
    int max_threads;
    if (cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, 0)) return 1;
    for (int alg : {1,2,3,4}) for (int d : {64,80,96,128,160,256}) for (int t : {1,2}) {
        auto f = alg==1 ? select_kernel(d,t) : alg==2 ? select_fp8(d,t) : select_int8(d,t,alg==4,true);
        int blocks;
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a,f) ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,128,0)) return 1;
        printf("alg=%d D=%d type=%d regs=%d shared=%zu local=%zu blocks=%d occupancy=%.2f%%\n",
               alg,d,t,a.numRegs,a.sharedSizeBytes,a.localSizeBytes,blocks,12800.*blocks/max_threads);
    }
}
