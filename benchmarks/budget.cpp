// WDDM process-local resident usage and budget, in bytes.
#include <dxgi1_4.h>
#include <stdint.h>

extern "C" __declspec(dllexport) int __cdecl query_budget(uint64_t *result) {
    IDXGIFactory1 *factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 1;
    IDXGIAdapter1 *a = nullptr;
    int status = 2;
    for (UINT n=0; factory->EnumAdapters1(n,&a) == S_OK; ++n) {
        DXGI_ADAPTER_DESC1 desc{};
        a->GetDesc1(&desc);
        IDXGIAdapter3 *gpu = nullptr;
        if (desc.VendorId == 0x10de && SUCCEEDED(a->QueryInterface(IID_PPV_ARGS(&gpu)))) {
            DXGI_QUERY_VIDEO_MEMORY_INFO local{}, shared{};
            if (SUCCEEDED(gpu->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&local)) &&
                SUCCEEDED(gpu->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,&shared))) {
                result[0] = local.CurrentUsage;
                result[1] = local.Budget;
                result[2] = shared.CurrentUsage;
                result[3] = shared.Budget;
                status = 0;
            }
            gpu->Release();
        }
        a->Release();
        if (!status) break;
    }
    factory->Release();
    return status;
}
