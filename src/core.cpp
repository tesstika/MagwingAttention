// SPDX-License-Identifier: Apache-2.0
#include "internal.h"
#include "magwing_e4m3.h"
#include <cmath>
#include <cstdlib>
#include "magwing_sparse.h"
#include <algorithm>

struct mw_plan {
    Geometry geometry;
    uint64_t span[4];
    const void *function;
    dim3 grid;
    int device;
    PackSet pack, rotary_pack;
    ValuePack values;
    ParallelPack parallel;
    uint64_t stats, packed_v;
    dim3 value_grid;
    int algorithm;
    unsigned group;
    bool inline_q;
    const void *rotary, *copy;
    int d;
    dim3 query_grid, copy_grid;
    uint64_t pk, pv, pks, pqs;
    mw_kv_layout_v1 kv;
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
    if ((x->algorithm < MW_DENSE || x->algorithm > MW_FUSED_RHT) || (x->dtype != MW_FP16 && x->dtype != MW_BF16))
        return MW_UNSUPPORTED;
    if (x->d > 160 && x->d != 256) return MW_UNSUPPORTED;
    mw_plan p{};
    bool exact=x->algorithm==MW_DENSE_V2;
    if(x->d==40 && !exact && x->algorithm!=MW_DENSE) return MW_UNSUPPORTED;
    p.function = exact ? select_v2(int(x->d),x->dtype,x->lq!=x->lkv) : select_kernel(int(x->d), x->dtype);
    if (!p.function) return MW_UNSUPPORTED;
    if (x->h > 65535 || x->b > 65535 || x->lq > 64LL * INT32_MAX) return MW_INVALID;
    for (int i = 0; i < 4; ++i) {
        const auto n = i == 0 || i == 3 ? x->lq : x->lkv;
        const auto s = x->stride[i];
        if (n > INT64_MAX / 2 / x->b / x->h / x->d) return MW_INVALID;
        // Padded BLHD projections can be views into a fused projection.
        // Count only through the last logical element of the last batch.
        int64_t row=x->h*x->d;
        bool bhld=s[1]==n*x->d && s[2]==x->d && s[0]==n*row;
        bool blhd=s[1]==x->d && s[2]>=row && s[2]%8==0 &&
                  s[2]<=INT64_MAX/n && s[0]==n*s[2];
        if(s[3]!=1 || !(bhld || blhd) || s[2]>INT32_MAX/64 || s[0]>INT64_MAX/2/x->b) return MW_INVALID;
        for (int j = 0; j < 3; ++j) p.geometry.step[i][j] = s[j];
        p.span[i]=2*(x->b*s[0]-(blhd ? s[2]-row : 0));
    }
    p.geometry.nq = x->lq;
    p.geometry.nk = x->lkv;
    p.geometry.scale = x->scale;
    p.grid = dim3(unsigned((x->lq + 63)/64), unsigned(x->h), unsigned(x->b));
    auto align=[](uint64_t size) {return (size+255)&~uint64_t(255);};
    p.d=int(x->d);
    p.copy=select_copy();
    p.copy_grid=p.grid;
    uint64_t blocks=(x->lkv*(x->d/8)+255)/256;
    p.copy_grid.x=unsigned(blocks>65535 ? 65535 : blocks);
    // Static KV storage is always compact, including when inputs are views.
    const uint64_t compact_bytes=align(2*x->b*x->h*x->lkv*x->d);
    p.pv=compact_bytes;
    p.rotary=select_rotary(p.d,x->dtype);
    p.algorithm=x->algorithm;
    bool fused=p.algorithm==MW_FUSED_RHT;
    bool integer=x->algorithm>=MW_INT8 && !exact;
    if(fused && p.d!=64 && p.d!=128 && p.d!=256) return MW_UNSUPPORTED;
    p.group=integer && (p.d==64 || p.d==128) ? p.d/8 : 32;
    if(exact) p.rotary=nullptr;
    if (x->algorithm != MW_DENSE && !exact) {
        if (x->lkv > int64_t(INT32_MAX)*16 || x->lq > int64_t(INT32_MAX)*8) return MW_INVALID;
        p.rotary_pack=select_rotary_pack(p.d,x->dtype);
        p.query_grid=p.grid;
        p.query_grid.x=unsigned((x->lq+7)/8);
        p.function=select_fp8(int(x->d),x->dtype);
        p.pack=select_pack(int(x->d),x->dtype);
        if(fused) {
            p.inline_q=true;
            p.function=select_fast(p.d,x->dtype,x->lkv%32==0 && x->lkv<=INT32_MAX);
            p.pack={nullptr,nullptr,select_fused_key(p.d,x->dtype)};
            p.rotary=nullptr;
            p.rotary_pack={};
        } else if(integer) {
            bool full=x->lkv<=INT32_MAX && x->lkv%(p.d==256 ? 32 : 64)==0;
            // D64 full tiles quantize Q inside the score kernel. Use the
            // packed-query path whenever Q needs a transform or fitted scale.
            if(p.d==64 && x->algorithm>=MW_INT8_RHT) full=false;
            p.inline_q=(p.d==64 || ((p.d==128 || p.d==256) && x->algorithm==MW_INT8_FP8)) && full;
            p.function=select_int8(p.d,x->dtype,x->algorithm==MW_INT8_FP8,full);
            if(x->lkv>=1024 && (p.d==256 || x->lkv%32==0))
                p.parallel=select_parallel(p.d,x->dtype,x->algorithm==MW_INT8_FP8);
            p.pack=select_signed(p.d,x->dtype,x->algorithm);
            p.rotary=nullptr;
            p.rotary_pack={};
        }
        p.mean_grid=p.key_grid=p.grid;
        p.mean_grid.x=unsigned(x->d/(integer ? 16 : 8));
        p.key_grid.x=unsigned((x->lkv+15)/16);
        uint64_t heads=x->b*x->h, width=(x->d+31)/32*32;
        // Each dense input span is <= INT64_MAX and packing uses <= 60% of it.
        p.q=fused ? 0 : align(heads*x->d*4);
        p.k=p.q+(p.inline_q ? 0 : align(heads*x->lq*width));
        p.qs=p.k+align(heads*x->lkv*width);
        p.ks=p.qs+(p.inline_q ? 0 : align(heads*x->lq*4));
        p.scratch=p.ks+align(heads*(integer ? x->lkv : p.key_grid.x)*4);
        if(p.algorithm==MW_INT8_FP8) {
            p.values=select_value(x->dtype);
            p.value_grid=p.grid;
            p.value_grid.x=unsigned((x->lkv+31)/32);
            p.stats=p.scratch;
            p.packed_v=p.stats+align(heads*p.d*8);
            uint64_t length=align(heads*p.value_grid.x*32*p.d);
            if(length>INT64_MAX || p.packed_v>INT64_MAX-length) return MW_INVALID;
            p.scratch=p.packed_v+length;
        }
        if (p.scratch>INT64_MAX) return MW_INVALID;
        p.pk=p.q;
        p.pks=p.pk+align(heads*x->lkv*width);
        p.pv=p.pks+align(heads*p.key_grid.x*4);
        p.pqs=align(heads*x->lq*width);
        p.kv.run_workspace_bytes=p.pqs+align(heads*x->lq*4);
    }
    // Two separately aligned, valid signed spans can sum to exactly 2^64.
    // Preserve ordinary attention support even when packing is impossible.
    const uint64_t value_bytes=compact_bytes;
    p.kv.storage_bytes=p.pv>UINT64_MAX-value_bytes ? UINT64_MAX : p.pv+value_bytes;
    int major, minor;
    if (cudaGetDevice(&p.device) != cudaSuccess) return MW_INIT;
    if (p.device != x->device) return MW_INVALID;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, p.device) ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, p.device)) return MW_INIT;
    const int sm=major*10+minor, targets[]={MW_TARGETS};
    bool native=false;
    for(int arch:targets) native|=arch==sm;
    if(!native || ((p.algorithm==MW_E4M3 || p.algorithm==MW_INT8_FP8 || fused) && sm<89)) return MW_UNSUPPORTED;
    cudaFuncAttributes attr{};
    const void *functions[]={p.function,p.copy,p.pack.mean,p.pack.query,p.pack.key,
        p.parallel.reduce,p.parallel.finish,p.parallel.values,
        p.values.stats,p.values.encode,p.rotary,p.rotary_pack.mean,p.rotary_pack.query,p.rotary_pack.key};
    for(auto f:functions)
        if(f && (cudaFuncGetAttributes(&attr,f) || attr.binaryVersion!=sm)) return MW_INIT;
    *out = static_cast<mw_plan *>(std::malloc(sizeof(p)));
    if (!*out) return MW_INIT;
    **out = p;
    *bytes = p.scratch;
    return MW_OK;
}

namespace {
struct Span {
    const void *ptr;
    uint64_t size;
    bool valid(unsigned alignment) const {
        return ptr && !(uintptr_t(ptr)%alignment) && uintptr_t(ptr)<=UINTPTR_MAX-size;
    }
    bool overlaps(Span b) const {
        return uintptr_t(ptr)<uintptr_t(b.ptr)+b.size && uintptr_t(b.ptr)<uintptr_t(ptr)+size;
    }
};

mw_status run(const mw_plan *p,const void *q,const void *k,const void *v,void *o,
              void *work,uint64_t bytes,mw_stream_t stream,const void *storage,
              const mw_rotary_v1 *options) {
    if(!p) return MW_INVALID;
    Geometry g=p->geometry;
    Span output{o,p->span[3]};
    uint64_t required=storage ? p->kv.run_workspace_bytes : p->scratch;
    Span tmp{work,required};
    if(required ? (!tmp.valid(256) || bytes<required) : (bytes || work)) return MW_WORKSPACE;
    if(!output.valid(16)) return MW_INVALID;
    if(required && tmp.overlaps(output)) return MW_WORKSPACE;
    Span input[]={{q,p->span[0]},{k,p->span[1]},{v,p->span[2]}};
    if(storage) {
        input[1]={storage,p->kv.storage_bytes};
        if(!input[1].valid(256)) return MW_WORKSPACE;
    }
    for(int i=0;i<(storage?2:3);++i) {
        if(!input[i].valid(16) || output.overlaps(input[i])) return MW_INVALID;
        if(required && tmp.overlaps(input[i])) return MW_WORKSPACE;
    }
    mw_rotary_v1 rot{};
    if(options) {
        if(!p->rotary) return MW_UNSUPPORTED;
        if(uintptr_t(options)%8) return MW_INVALID;
        rot=*options;
        if(rot.pairing<0 || rot.pairing>1 || rot.rotary_dim<2 || rot.rotary_dim>p->d ||
           rot.rotary_dim%2 || !(rot.eps>0) || !std::isfinite(rot.eps) ||
           ((rot.gamma_q || rot.gamma_k) && (rot.gamma_dtype<1 || rot.gamma_dtype>3))) return MW_INVALID;
        uint64_t nq=g.nq*rot.rotary_dim*2,nk=g.nk*rot.rotary_dim*2;
        uint64_t item=rot.gamma_dtype==MW_FP32 ? 4 : 2;
        Span extra[]={{rot.cos_q,nq},{rot.sin_q,nq},{rot.cos_k,nk},{rot.sin_k,nk},
                      {rot.gamma_q,item*p->d},{rot.gamma_k,item*p->d}};
        for(int i=0;i<6;++i) {
            if(i>=4 && !extra[i].ptr) continue;
            if(!extra[i].valid(i>=4 ? unsigned(item) : 4) || output.overlaps(extra[i])) return MW_INVALID;
            if(required && tmp.overlaps(extra[i])) return MW_WORKSPACE;
        }
    }
    const void *qs=nullptr,*ks=nullptr,*vs=nullptr;
    if(storage) {
        auto base=static_cast<const unsigned char *>(storage);
        k=base+p->pk;
        v=base+p->pv;
        if(p->scratch) ks=base+p->pks;
        for(int i=1;i<=2;++i) {
            g.step[i][0]=g.nk*p->d*p->grid.y;
            g.step[i][1]=g.nk*p->d;
            g.step[i][2]=p->d;
        }
    }
    if(p->scratch) {
        auto pack=options ? p->rotary_pack : p->pack;
        auto base=static_cast<unsigned char *>(work);
        void *pq=storage ? base : base+p->q;
        qs=base+(storage ? p->pqs : p->qs);
        void *query[]={&g,&q,&work,&pq,&qs,&rot};
        if(!p->inline_q) {
            if(cudaLaunchKernel(pack.query,p->query_grid,dim3(8*p->group),query,0,stream)) return MW_LAUNCH;
            q=pq;
        }
        if(!storage) {
            void *pk=base+p->k;
            ks=base+p->ks;
            void *mean[]={&g,&k,&work,&rot};
            void *key[]={&g,&k,&work,&pk,&ks,&rot};
            auto grid=p->mean_grid;
            if(options) grid.x=1;
            if(p->parallel.reduce) {
                // Reuse the not-yet-written packed K span. At most 4 × 32 ×
                // D floats per head fit in the minimum 1024 × D bytes.
                bool mixed=p->algorithm==MW_INT8_FP8;
                if(mixed) vs=base+p->stats;
                void *first[]={&g,&k,&v,&pk};
                void *last[]={&g,&pk,&work,&vs};
                grid.x=p->d/8*(mixed ? 2 : 1);
                if(cudaLaunchKernel(p->parallel.reduce,grid,dim3(32),first,0,stream)) return MW_LAUNCH;
                grid.x=p->d/8;
                if(cudaLaunchKernel(p->parallel.finish,grid,dim3(256),last,0,stream)) return MW_LAUNCH;
            } else if(p->algorithm==MW_INT8_FP8) {
                vs=base+p->stats;
                void *stats[]={&g,&k,&v,&work,&vs};
                grid.x*=2;
                if(cudaLaunchKernel(p->values.stats,grid,dim3(512),stats,0,stream)) return MW_LAUNCH;
            } else if(pack.mean && cudaLaunchKernel(pack.mean,grid,dim3(p->algorithm>=MW_INT8 ? 512 : 256),mean,0,stream)) return MW_LAUNCH;
            if(cudaLaunchKernel(pack.key,p->key_grid,dim3(16*p->group),key,0,stream)) return MW_LAUNCH;
            k=pk;
            if(p->algorithm==MW_INT8_FP8) {
                void *pv=base+p->packed_v;
                int d=p->d;
                void *values[]={&g,&v,&vs,&pv,&d};
                auto fn=p->parallel.values;
                if(cudaLaunchKernel(fn ? fn : p->values.encode,p->value_grid,
                                    dim3(fn ? 4*d : 256),values,0,stream)) return MW_LAUNCH;
                v=pv;
            }
        }
    }
    void *args[]={&g,&q,&k,&v,&o,&qs,&ks,&rot,&vs};
    auto kernel=options && !p->scratch ? p->rotary : p->function;
    return cudaLaunchKernel(kernel,p->grid,dim3(128),args,0,stream)==cudaSuccess ? MW_OK : MW_LAUNCH;
}
}

mw_status __cdecl mw_kv_sizes_v1(const mw_plan *p,mw_kv_layout_v1 *out) {
    if(!p || !out || uintptr_t(out)%8 || p->kv.storage_bytes>INT64_MAX) return MW_INVALID;
    if(p->algorithm>=MW_INT8) return MW_UNSUPPORTED;
    *out=p->kv;
    return MW_OK;
}

mw_status __cdecl mw_prepare_kv_v1(const mw_plan *p,const void *k,const void *v,
                                    void *storage,uint64_t bytes,mw_stream_t stream) {
    if(!p) return MW_INVALID;
    if(p->algorithm>=MW_INT8) return MW_UNSUPPORTED;
    Span dst{storage,p->kv.storage_bytes}, key{k,p->span[1]}, value{v,p->span[2]};
    if(!dst.valid(256) || bytes<dst.size || dst.size>INT64_MAX) return MW_WORKSPACE;
    if(!key.valid(16) || !value.valid(16) || dst.overlaps(key) || dst.overlaps(value)) return MW_INVALID;
    Geometry g=p->geometry;
    auto base=static_cast<unsigned char *>(storage);
    void *pk=base+p->pk,*pv=base+p->pv;
    // Initialize alignment holes too. The byte tensor has deterministic contents.
    if(cudaMemsetAsync(storage,0,dst.size,stream)) return MW_LAUNCH;
    if(p->scratch) {
        mw_rotary_v1 rot{};
        void *ks=base+p->pks;
        void *avg[]={&g,&k,&storage};
        void *args[]={&g,&k,&storage,&pk,&ks,&rot};
        if(cudaLaunchKernel(p->pack.mean,p->mean_grid,dim3(256),avg,0,stream) ||
           cudaLaunchKernel(p->pack.key,p->key_grid,dim3(512),args,0,stream)) return MW_LAUNCH;
        pk=nullptr;
    }
    int width=p->d/8;
    void *args[]={&g,&k,&v,&pk,&pv,&width};
    return cudaLaunchKernel(p->copy,p->copy_grid,dim3(256),args,0,stream)==cudaSuccess ? MW_OK : MW_LAUNCH;
}

mw_status __cdecl mw_run_prepacked_v1(const mw_plan *p,const void *q,const void *storage,
                                      uint64_t length,void *o,void *work,uint64_t bytes,mw_stream_t s) {
    if(!p) return MW_INVALID;
    if(p->algorithm>=MW_INT8) return MW_UNSUPPORTED;
    if(!storage || p->kv.storage_bytes>INT64_MAX || length<p->kv.storage_bytes) return MW_WORKSPACE;
    return run(p,q,nullptr,nullptr,o,work,bytes,s,storage,nullptr);
}

mw_status __cdecl mw_run_v1(const mw_plan *p,const void *q,const void *k,const void *v,
                            void *o,void *work,uint64_t bytes,mw_stream_t s) {
    return run(p,q,k,v,o,work,bytes,s,nullptr,nullptr);
}

mw_status __cdecl mw_run_rotary_v1(const mw_plan *p,const void *q,const void *k,const void *v,
                                   void *o,void *work,uint64_t bytes,const mw_rotary_v1 *r,mw_stream_t s) {
    if(!r) return MW_INVALID;
    return run(p,q,k,v,o,work,bytes,s,nullptr,r);
}

mw_status __cdecl mw_destroy_plan_v1(mw_plan *p) {
    if (!p) return MW_INVALID;
    std::free(p);
    return MW_OK;
}

struct mw_sparse_plan {
    mw_plan *base;
    void *metadata;
    Geometry geometry;
    const void *kernel;
    unsigned work_items;
};

mw_status __cdecl magwing_attn_block_sparse_create(const mw_sparse_desc_v1 *x,mw_sparse_plan **out) {
    if(!out) return MW_INVALID;
    *out=nullptr;
    if(!x || uintptr_t(x)%8) return MW_INVALID;
    if(x->size_bytes!=sizeof(*x) || x->version!=1) return MW_BAD_ABI;
    if(x->broadcast>1 || x->schedule>1 || x->dense.algorithm!=MW_DENSE) return MW_INVALID;
    for(auto r:x->reserved) if(r) return MW_INVALID;
    mw_plan *base=nullptr;
    uint64_t bytes=0;
    auto status=mw_create_plan_v1(&x->dense,&base,&bytes);
    if(status) return status;
    auto fail=[&](mw_status s) { mw_destroy_plan_v1(base); return s; };
    const auto &d=x->dense;
    auto kernel=select_sparse(int(d.d),d.dtype);
    if(!kernel) return fail(MW_UNSUPPORTED);
    int64_t nq=(d.lq+63)/64, nk=(d.lkv+63)/64, total=nq*d.b*d.h;
    int64_t rows=x->broadcast ? nq : total;
    if(total>INT32_MAX || nk>INT32_MAX || x->row_count!=rows || x->nnz<0 || x->nnz>INT32_MAX ||
       !x->row_ptr || uintptr_t(x->row_ptr)%4 || (x->nnz && (!x->col_idx || uintptr_t(x->col_idx)%4))) return fail(MW_INVALID);
    if(x->row_ptr[0]!=0 || x->row_ptr[rows]!=x->nnz) return fail(MW_INVALID);
    for(int64_t r=0;r<rows;++r) {
        int lo=x->row_ptr[r],hi=x->row_ptr[r+1];
        if(lo<0 || hi<lo || hi>x->nnz) return fail(MW_INVALID);
        int order=0;
        for(int i=lo;i<hi;++i) {
            int c=x->col_idx[i];
            if(c<0 || c>=nk) return fail(MW_INVALID);
            if(i>lo) {
                int dir=c>x->col_idx[i-1] ? 1 : c<x->col_idx[i-1] ? -1 : 0;
                if(!dir || (order && order!=dir)) return fail(MW_INVALID);
                order=dir;
            }
        }
    }
    cudaStreamCaptureStatus capture;
    if(cudaStreamIsCapturing(nullptr,&capture) || capture!=cudaStreamCaptureStatusNone) return fail(MW_INVALID);
    auto p=static_cast<mw_sparse_plan *>(std::calloc(1,sizeof(mw_sparse_plan)));
    if(!p) return fail(MW_INIT);
    uint64_t words=rows+1+x->nnz+(x->schedule ? total : 0);
    if(cudaMalloc(&p->metadata,words*4)) { std::free(p); return fail(MW_INIT); }
    auto release=[&]() { cudaFree(p->metadata); std::free(p); return fail(MW_INIT); };
    auto ptr=static_cast<int32_t *>(p->metadata);
    p->geometry=base->geometry;
    p->geometry.row_ptr=ptr;
    p->geometry.col_idx=ptr+rows+1;
    p->geometry.qblocks=int(nq);
    p->geometry.heads=int(d.h);
    p->geometry.broadcast=x->broadcast!=0;
    if(cudaMemcpy(ptr,x->row_ptr,(rows+1)*4,cudaMemcpyHostToDevice) ||
       (x->nnz && cudaMemcpy(ptr+rows+1,x->col_idx,x->nnz*4,cudaMemcpyHostToDevice))) return release();
    if(x->schedule) {
        auto order=static_cast<int32_t *>(std::malloc(total*4));
        if(!order) return release();
        for(int i=0;i<total;++i) order[i]=i;
        // Tie-break by work index: deterministic without stable_sort allocation.
        auto cost=[&](int i) { int r=x->broadcast ? i%int(nq) : i; return x->row_ptr[r+1]-x->row_ptr[r]; };
        std::sort(order,order+total,[&](int a,int b) { int ca=cost(a),cb=cost(b); return ca==cb ? a<b : ca>cb; });
        auto target=ptr+rows+1+x->nnz;
        auto error=cudaMemcpy(target,order,total*4,cudaMemcpyHostToDevice);
        std::free(order);
        if(error) return release();
        p->geometry.schedule=target;
    }
    p->base=base;
    p->kernel=kernel;
    p->work_items=unsigned(total);
    *out=p;
    return MW_OK;
}

mw_status __cdecl magwing_attn_block_sparse_forward(const mw_sparse_plan *p,const void *q,const void *k,
    const void *v,void *out,float *lse,mw_stream_t stream) {
    if(!p) return MW_INVALID;
    Span o{out,p->base->span[3]}, l{lse,uint64_t(p->work_items/p->geometry.qblocks)*p->geometry.nq*4};
    if(!o.valid(16) || !l.valid(4) || o.overlaps(l)) return MW_INVALID;
    const void *inputs[]={q,k,v};
    for(int i=0;i<3;++i) {
        Span s{inputs[i],p->base->span[i]};
        if(!s.valid(16) || o.overlaps(s) || l.overlaps(s)) return MW_INVALID;
    }
    auto g=p->geometry;
    g.lse=lse;
    const void *qs=nullptr,*ks=nullptr,*vs=nullptr;
    mw_rotary_v1 rot{};
    void *args[]={&g,&q,&k,&v,&out,&qs,&ks,&rot,&vs};
    return cudaLaunchKernel(p->kernel,dim3(p->work_items),dim3(128),args,0,stream)==cudaSuccess ? MW_OK : MW_LAUNCH;
}

mw_status __cdecl magwing_attn_block_sparse_destroy(mw_sparse_plan *p) {
    if(!p) return MW_INVALID;
    int device=-1;
    if(cudaGetDevice(&device) || device!=p->base->device) return MW_INVALID;
    if(cudaFree(p->metadata)) return MW_INIT;
    mw_destroy_plan_v1(p->base);
    std::free(p);
    return MW_OK;
}
