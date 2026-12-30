// No import library for the core. Exercise explicit loader ownership in a live context.
#include "magwing_ops.h"
#include <windows.h>
#include <cuda_runtime_api.h>
#include <cstdio>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr,"failed at line %d\n",__LINE__); return 1; } } while (0)
#define SYMBOL(name) auto name = reinterpret_cast<decltype(&::name)>(GetProcAddress(module,#name)); REQUIRE(name)

int wmain(int argc, wchar_t **argv) {
    REQUIRE(argc == 2);
    cudaStream_t stream;
    REQUIRE(!cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    void *x, *y;
    REQUIRE(!cudaMalloc(&x,128) && !cudaMalloc(&y,128));
    REQUIRE(!cudaMemsetAsync(x,0,128,stream));
    for (int i=0; i<10; ++i) {
        HMODULE module = LoadLibraryExW(argv[1],nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        REQUIRE(module);
        SYMBOL(mw_abi_version);
        SYMBOL(mw_create_plan_v1);
        SYMBOL(mw_run_v1);
        SYMBOL(mw_destroy_plan_v1);
        SYMBOL(mw_kv_sizes_v1);
        SYMBOL(mw_prepare_kv_v1);
        SYMBOL(mw_run_prepacked_v1);
        SYMBOL(mw_run_rotary_v1);
        REQUIRE(mw_abi_version() == 65536);
        mw_desc_v1 a{};
        a.size_bytes = sizeof a;
        a.abi_major = a.dtype = a.algorithm = 1;
        a.scale = .125f;
        a.b = a.h = a.lq = a.lkv = 1;
        a.d = 64;
        for (auto &s : a.stride) {
            s[0] = s[1] = s[2] = 64;
            s[3] = 1;
        }
        mw_plan *p;
        uint64_t bytes;
        REQUIRE(!mw_create_plan_v1(&a,&p,&bytes));
        REQUIRE(!mw_run_v1(p,x,x,x,y,nullptr,0,stream));
        REQUIRE(!cudaStreamSynchronize(stream));
        REQUIRE(!mw_destroy_plan_v1(p));
        REQUIRE(FreeLibrary(module));
        REQUIRE(!GetModuleHandleW(L"magwing_attn.dll"));
    }
    REQUIRE(!cudaFree(x) && !cudaFree(y));
    REQUIRE(!cudaStreamDestroy(stream));
    puts("10 load, enqueue, fence, unload cycles passed");
}
