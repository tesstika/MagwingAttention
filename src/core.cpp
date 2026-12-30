#include "internal.h"
#include "magwing_e4m3.h"
#include <cmath>
#include <cstdlib>

struct mw_plan {
    Geometry geometry;
    uint64_t span[4];
    const void *function;
    dim3 grid;
    int device;
    PackSet pack;
    dim3 mean_grid, key_grid;
    uint64_t q, k, qs, ks, scratch;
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
    if ((x->algorithm != MW_DENSE && x->algorithm != MW_E4M3) || (x->dtype != MW_FP16 && x->dtype != MW_BF16))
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
    if (x->algorithm == MW_E4M3) {
        const int n=x->d==80 ? 64 : 32;
        if (x->lkv > int64_t(INT32_MAX)*n) return MW_INVALID;
        p.function=select_fp8(int(x->d),x->dtype);
        p.pack=select_pack(int(x->d),x->dtype);
        p.mean_grid=p.key_grid=p.grid;
        p.mean_grid.x=unsigned(x->d/8);
        p.key_grid.x=unsigned((x->lkv+n-1)/n);
        uint64_t heads=x->b*x->h, width=(x->d+31)/32*32;
        auto align=[](uint64_t size) {return (size+255)&~uint64_t(255);};
        // Each dense input span is <= INT64_MAX and packing uses <= 60% of it.
        p.q=align(heads*x->d*4);
        p.k=p.q+align(heads*x->lq*width);
        p.qs=p.k+align(heads*x->lkv*width);
        p.ks=p.qs+align(heads*p.grid.x*4);
        p.scratch=p.ks+align(heads*p.key_grid.x*4);
        if (p.scratch>INT64_MAX) return MW_INVALID;
    }
    int major, minor;
    if (cudaGetDevice(&p.device) != cudaSuccess) return MW_INIT;
    if (p.device != x->device) return MW_INVALID;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, p.device) ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, p.device)) return MW_INIT;
    if (major != 8 || minor != 9) return MW_UNSUPPORTED;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, p.function) || attr.binaryVersion != 89) return MW_INIT;
    if (p.scratch) {
        const void *prep[]={p.pack.mean,p.pack.query,p.pack.key};
        for(auto f : prep)
            if(cudaFuncGetAttributes(&attr,f) || attr.binaryVersion!=89) return MW_INIT;
    }
    *out = static_cast<mw_plan *>(std::malloc(sizeof(p)));
    if (!*out) return MW_INIT;
    **out = p;
    *bytes = p.scratch;
    return MW_OK;
}

mw_status __cdecl mw_run_v1(const mw_plan *p, const void *q, const void *k, const void *v,
                            void *o, void *work, uint64_t bytes, mw_stream_t stream) {
    if (!p) return MW_INVALID;
    if (!p->scratch && (bytes || work)) return MW_WORKSPACE;
    const uintptr_t a[] = {uintptr_t(q),uintptr_t(k),uintptr_t(v),uintptr_t(o)};
    for (int i = 0; i < 4; ++i)
        if (!a[i] || (a[i]&15) || a[i] > UINTPTR_MAX-p->span[i]) return MW_INVALID;
    for (int i = 0; i < 3; ++i)
        if (a[3] < a[i]+p->span[i] && a[i] < a[3]+p->span[3]) return MW_INVALID;
    auto g=const_cast<Geometry *>(&p->geometry);
    void *qs=nullptr,*ks=nullptr;
    if (p->scratch) {
        uintptr_t w=uintptr_t(work);
        if (!w || (w&255) || bytes<p->scratch || w>UINTPTR_MAX-p->scratch) return MW_WORKSPACE;
        for(int i=0;i<4;++i)
            if(w<a[i]+p->span[i] && a[i]<w+p->scratch) return MW_WORKSPACE;
        auto base=static_cast<unsigned char *>(work);
        void *pq=base+p->q,*pk=base+p->k;
        qs=base+p->qs;
        ks=base+p->ks;
        void *mean[]={g,&k,&work};
        void *query[]={g,&q,&work,&pq,&qs};
        void *key[]={g,&k,&work,&pk,&ks};
        if(cudaLaunchKernel(p->pack.mean,p->mean_grid,dim3(256),mean,0,stream) ||
           cudaLaunchKernel(p->pack.query,p->grid,dim3(256),query,0,stream) ||
           cudaLaunchKernel(p->pack.key,p->key_grid,dim3(256),key,0,stream)) return MW_LAUNCH;
        q=pq;
        k=pk;
    }
    void *args[] = {g, &q, &k, &v, &o, &qs, &ks};
    return cudaLaunchKernel(p->function, p->grid, dim3(128), args, 0, stream)
        == cudaSuccess ? MW_OK : MW_LAUNCH;
}

mw_status __cdecl mw_destroy_plan_v1(mw_plan *p) {
    if (!p) return MW_INVALID;
    std::free(p);
    return MW_OK;
}
