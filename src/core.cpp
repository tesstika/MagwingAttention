#include "internal.h"
#include <cmath>
#include <cstdlib>

struct mw_plan {
    Geometry geometry;
    uint64_t span[4];
    const void *function;
    dim3 grid;
    int device;
};

uint32_t __cdecl mw_abi_version() { return 1u << 16; }

mw_status __cdecl mw_create_plan_v1(const mw_desc_v1 *x, mw_plan **out, uint64_t *bytes) {
    if (!out || !bytes) return MW_INVALID;
    *out = nullptr;
    *bytes = 0;
    if (!x || (uintptr_t(x) & 7)) return MW_INVALID;
    if (x->size_bytes < sizeof(*x) || x->abi_major != 1 || x->abi_minor) return MW_BAD_ABI;
    if (x->flags || x->reserved0 || x->reserved1) return MW_INVALID;
    for (auto v : x->reserved) if (v) return MW_INVALID;
    if (x->device < 0 || !std::isfinite(x->scale) || x->b <= 0 || x->h <= 0 ||
        x->lq <= 0 || x->lkv <= 0 || x->d <= 0) return MW_INVALID;
    if (x->algorithm != MW_DENSE || (x->dtype != MW_FP16 && x->dtype != MW_BF16))
        return MW_UNSUPPORTED;
    if (x->d > 160) return MW_UNSUPPORTED;
    mw_plan p{};
    p.function = select_kernel(int(x->d), x->dtype);
    if (!p.function) return MW_UNSUPPORTED;
    if (x->h > 65535 || x->b > 65535 || x->lq > 64LL * INT32_MAX) return MW_INVALID;
    for (int i = 0; i < 4; ++i) {
        const auto n = i == 0 || i == 3 ? x->lq : x->lkv;
        const auto s = x->stride[i];
        if (n > INT64_MAX / 2 / x->b / x->h / x->d) return MW_INVALID;
        if (s[3] != 1 || s[0] != n*x->h*x->d ||
            !((s[1] == n*x->d && s[2] == x->d) ||
              (s[1] == x->d && s[2] == x->h*x->d))) return MW_INVALID;
        for (int j = 0; j < 3; ++j) p.geometry.step[i][j] = s[j];
        p.span[i] = 2*x->b*s[0];
    }
    p.geometry.nq = x->lq;
    p.geometry.nk = x->lkv;
    p.geometry.scale = x->scale;
    p.grid = dim3(unsigned((x->lq + 63)/64), unsigned(x->h), unsigned(x->b));
    int major, minor;
    if (cudaGetDevice(&p.device) != cudaSuccess) return MW_INIT;
    if (p.device != x->device) return MW_INVALID;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, p.device) ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, p.device)) return MW_INIT;
    if (major != 8 || minor != 9) return MW_UNSUPPORTED;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, p.function) || attr.binaryVersion != 89) return MW_INIT;
    *out = static_cast<mw_plan *>(std::malloc(sizeof(p)));
    if (!*out) return MW_INIT;
    **out = p;
    return MW_OK;
}

mw_status __cdecl mw_run_v1(const mw_plan *p, const void *q, const void *k, const void *v,
                            void *o, void *work, uint64_t bytes, mw_stream_t stream) {
    if (!p) return MW_INVALID;
    if (bytes || work) return MW_WORKSPACE;
    const uintptr_t a[] = {uintptr_t(q),uintptr_t(k),uintptr_t(v),uintptr_t(o)};
    for (int i = 0; i < 4; ++i)
        if (!a[i] || (a[i]&15) || a[i] > UINTPTR_MAX-p->span[i]) return MW_INVALID;
    for (int i = 0; i < 3; ++i)
        if (a[3] < a[i]+p->span[i] && a[i] < a[3]+p->span[3]) return MW_INVALID;
    void *args[] = {const_cast<Geometry *>(&p->geometry), &q, &k, &v, &o};
    return cudaLaunchKernel(p->function, p->grid, dim3(128), args, 0, stream)
        == cudaSuccess ? MW_OK : MW_LAUNCH;
}

mw_status __cdecl mw_destroy_plan_v1(mw_plan *p) {
    if (!p) return MW_INVALID;
    std::free(p);
    return MW_OK;
}
