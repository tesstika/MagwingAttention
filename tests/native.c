// SPDX-License-Identifier: Apache-2.0
#ifdef __cplusplus
#include <cuda_runtime_api.h>
#include "magwing_attn.h"
#include <type_traits>
static_assert(std::is_same_v<cudaStream_t, mw_stream_t>);
#else
#include "magwing_attn.h"
#include <cuda_runtime_api.h>
_Static_assert(_Generic((cudaStream_t)0, mw_stream_t: 1, default: 0), "stream ABI");
#endif
#include "magwing_ops.h"
#include "magwing_sparse.h"
#ifdef __cplusplus
static_assert(sizeof(mw_sparse_desc_v1)==320 && alignof(mw_sparse_desc_v1)==8);
static_assert(offsetof(mw_sparse_desc_v1,dense)==16 && offsetof(mw_sparse_desc_v1,row_ptr)==256);
#else
_Static_assert(sizeof(mw_sparse_desc_v1)==320 && _Alignof(mw_sparse_desc_v1)==8,"sparse ABI");
_Static_assert(offsetof(mw_sparse_desc_v1,dense)==16 && offsetof(mw_sparse_desc_v1,row_ptr)==256,"sparse offsets");
#endif
#include <stdio.h>
#include <string.h>
#include <math.h>

#define CHECK(test) do { if (!(test)) { fprintf(stderr, "line %d: %s\n", __LINE__, #test); return 1; } } while (0)
#define REJECT(field, value, code) do { mw_desc_v1 bad = x; bad.field = value; \
    CHECK(mw_create_plan_v1(&bad,&plan,&bytes) == code && !plan); } while (0)

static int exercise(int d, int dtype, cudaStream_t stream) {
    mw_desc_v1 x = {0};
    mw_plan *plan = NULL;
    uint64_t bytes = 7;
    x.size_bytes = sizeof x;
    x.abi_major = 1;
    x.b = x.h = 1;
    x.lq = 65;
    x.lkv = 33;
    x.d = d;
    x.dtype = dtype;
    x.algorithm = MW_DENSE;
    x.scale = 0.125f;
    for (int i=0; i<4; ++i) {
        x.stride[i][0] = x.stride[i][1] = (i == 0 || i == 3 ? x.lq : x.lkv)*d;
        x.stride[i][2] = d;
        x.stride[i][3] = 1;
    }
    REJECT(abi_major,2,MW_BAD_ABI);
    REJECT(size_bytes,239,MW_BAD_ABI);
    REJECT(abi_minor,1,MW_BAD_ABI);
    REJECT(algorithm,99,MW_UNSUPPORTED);
    REJECT(d,48,MW_UNSUPPORTED);
    REJECT(dtype,3,MW_UNSUPPORTED);
    REJECT(flags,1,MW_INVALID);
    REJECT(reserved0,1,MW_INVALID);
    REJECT(reserved1,1,MW_INVALID);
    REJECT(reserved[3],1,MW_INVALID);
    REJECT(scale,NAN,MW_INVALID);
    REJECT(scale,INFINITY,MW_INVALID);
    REJECT(stride[3][2],1,MW_INVALID);
    REJECT(stride[0][3],2,MW_INVALID);
    REJECT(stride[1][1],-1,MW_INVALID);
    REJECT(h,65536,MW_INVALID);
    REJECT(lq,0,MW_INVALID);
    REJECT(lkv,INT64_MAX,MW_INVALID);
    REJECT(b,0,MW_INVALID);
    if(d==64) {
        mw_desc_v1 huge=x;
        huge.lkv=INT64_MAX/2/d;
        for(int i=1;i<=2;++i) huge.stride[i][0]=huge.stride[i][1]=huge.lkv*d;
        mw_kv_layout_v1 impossible;
        CHECK(!mw_create_plan_v1(&huge,&plan,&bytes));
        CHECK(mw_kv_sizes_v1(plan,&impossible)==MW_INVALID);
        CHECK(!mw_destroy_plan_v1(plan));
    }
    CHECK(mw_create_plan_v1(&x,&plan,&bytes) == MW_OK && plan && !bytes);
    unsigned short *q, *v, *o, cpu[65*256];
    size_t size = 65*d*sizeof(*q);
    CHECK(!cudaMalloc((void **)&q,size));
    CHECK(!cudaMalloc((void **)&o,size));
    CHECK(!cudaMalloc((void **)&v,33*d*sizeof(*v)));
    CHECK(!cudaMemsetAsync(q,0,size,stream));
    CHECK(!cudaMemsetAsync(o,0x55,size,stream));
    unsigned short one = dtype == MW_FP16 ? 0x3c00 : 0x3f80;
    for (int i=0; i<33*d; ++i) cpu[i] = one;
    CHECK(!cudaMemcpyAsync(v,cpu,33*d*sizeof(*v),cudaMemcpyHostToDevice,stream));
    CHECK(mw_run_v1(plan,q,q,v,q+8,NULL,0,stream) == MW_INVALID);
    CHECK(mw_run_v1(plan,q,q,v,v,NULL,0,stream) == MW_INVALID);
    CHECK(mw_run_v1(plan,q+1,q,v,o,NULL,0,stream) == MW_INVALID);
    CHECK(mw_run_v1(plan,NULL,q,v,o,NULL,0,stream) == MW_INVALID);
    CHECK(mw_run_v1(plan,q,q,v,o,NULL,1,stream) == MW_WORKSPACE);
    CHECK(mw_run_v1(plan,q,q,v,o,q+1,0,stream) == MW_WORKSPACE);
    CHECK(!cudaMemcpyAsync(cpu,o,size,cudaMemcpyDeviceToHost,stream));
    CHECK(!cudaStreamSynchronize(stream));
    for (int i=0; i<65*d; ++i) CHECK(cpu[i] == 0x5555);
    CHECK(!mw_run_v1(plan,q,q,v,o,NULL,0,stream));
    CHECK(!cudaMemcpyAsync(cpu,o,size,cudaMemcpyDeviceToHost,stream));
    CHECK(!cudaStreamSynchronize(stream));
    for (int i=0; i<65*d; ++i) CHECK(cpu[i] == one);
    CHECK(!mw_destroy_plan_v1(plan));
    int major,minor;
    CHECK(!cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,0));
    CHECK(!cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,0));
    for(int alg=MW_INT8;alg<=MW_INT8_RHT_FIT;++alg) {
        if(alg==MW_INT8_FP8 && major*10+minor<89) {
            REJECT(algorithm,MW_INT8_FP8,MW_UNSUPPORTED);
            continue;
        }
        x.algorithm=alg;
        CHECK(!mw_create_plan_v1(&x,&plan,&bytes) && bytes && !(bytes%256));
        void *tmp;
        CHECK(!cudaMalloc(&tmp,bytes));
        CHECK(mw_run_v1(plan,q,q,v,o,tmp,bytes-1,stream)==MW_WORKSPACE);
        CHECK(mw_run_v1(plan,q,q,v,o,q,bytes,stream)==MW_WORKSPACE);
        CHECK(mw_run_v1(plan,q,q,v,o,(char*)tmp+1,bytes,stream)==MW_WORKSPACE);
        mw_kv_layout_v1 unsupported;
        CHECK(mw_kv_sizes_v1(plan,&unsupported)==MW_UNSUPPORTED);
        CHECK(!mw_run_v1(plan,q,q,v,o,tmp,bytes,stream));
        CHECK(!cudaMemcpyAsync(cpu,o,size,cudaMemcpyDeviceToHost,stream));
        CHECK(!cudaStreamSynchronize(stream));
        for(int i=0;i<65*d;++i) CHECK(cpu[i]==one);
        CHECK(!mw_destroy_plan_v1(plan) && !cudaFree(tmp));
    }
    x.algorithm=MW_E4M3;
    if(major*10+minor<89) {
        REJECT(algorithm,MW_E4M3,MW_STATUS_UNSUPPORTED);
        CHECK(!cudaFree(q) && !cudaFree(v) && !cudaFree(o));
        return 0;
    }
    CHECK(!mw_create_plan_v1(&x,&plan,&bytes) && bytes && !(bytes%256));
    void *work;
    CHECK(!cudaMalloc(&work,bytes));
    CHECK(!cudaMemsetAsync(o,0x55,size,stream));
    CHECK(mw_run_v1(plan,q,q,v,o,work,bytes-1,stream)==MW_STATUS_INSUFFICIENT_WORKSPACE);
    CHECK(mw_run_v1(plan,q,q,v,o,NULL,bytes,stream)==MW_WORKSPACE);
    CHECK(mw_run_v1(plan,q,q,v,o,(char*)work+1,bytes,stream)==MW_WORKSPACE);
    CHECK(mw_run_v1(plan,q,q,v,o,q,bytes,stream)==MW_WORKSPACE);
    CHECK(mw_run_v1(plan,q,q,v,o,o,bytes,stream)==MW_WORKSPACE);
    CHECK(!cudaMemcpyAsync(cpu,o,size,cudaMemcpyDeviceToHost,stream));
    CHECK(!cudaStreamSynchronize(stream));
    for (int i=0; i<65*d; ++i) CHECK(cpu[i] == 0x5555);
    CHECK(!mw_run_v1(plan,q,q,v,o,work,bytes,stream));
    CHECK(!cudaMemcpyAsync(cpu,o,size,cudaMemcpyDeviceToHost,stream));
    CHECK(!cudaStreamSynchronize(stream));
    for (int i=0; i<65*d; ++i) CHECK(cpu[i] == one);
    mw_kv_layout_v1 layout;
    CHECK(!mw_kv_sizes_v1(plan,&layout) && layout.storage_bytes%256==0);
    CHECK(layout.run_workspace_bytes<bytes && layout.run_workspace_bytes%256==0);
    void *data;
    CHECK(!cudaMalloc(&data,layout.storage_bytes));
    CHECK(mw_prepare_kv_v1(plan,q,v,data,layout.storage_bytes-1,stream)==MW_WORKSPACE);
    CHECK(mw_prepare_kv_v1(plan,q,v,q,layout.storage_bytes,stream)==MW_INVALID);
    CHECK(!mw_prepare_kv_v1(plan,q,v,data,layout.storage_bytes,stream));
    CHECK(mw_run_prepacked_v1(plan,q,data,layout.storage_bytes,o,work,
                              layout.run_workspace_bytes-1,stream)==MW_WORKSPACE);
    CHECK(mw_run_prepacked_v1(plan,q,data,layout.storage_bytes,o,data,bytes,stream)==MW_WORKSPACE);
    CHECK(mw_run_prepacked_v1(plan,q,data,layout.storage_bytes,data,work,bytes,stream)==MW_INVALID);
    CHECK(!mw_run_prepacked_v1(plan,q,data,layout.storage_bytes,o,work,bytes,stream));
    mw_rotary_v1 invalid={0};
    CHECK(mw_run_rotary_v1(plan,q,q,v,o,work,bytes,&invalid,stream)==
          ((d==64 || d==128) ? MW_INVALID : MW_UNSUPPORTED));
    CHECK(!cudaMemcpyAsync(cpu,o,size,cudaMemcpyDeviceToHost,stream));
    CHECK(!cudaStreamSynchronize(stream));
    for (int i=0; i<65*d; ++i) CHECK(cpu[i] == one);
    CHECK(!cudaFree(data));
    CHECK(!mw_destroy_plan_v1(plan));
    CHECK(!cudaFree(work));
    CHECK(!cudaFree(q) && !cudaFree(v) && !cudaFree(o));
    return 0;
}

int main(void) {
    const int widths[] = {64,80,96,128,160,256};
    mw_stream_t s;
    CHECK(mw_abi_version() == 65536);
    CHECK(!cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    for (size_t i=0; i<sizeof(widths)/sizeof(widths[0]); ++i)
        for (int t=1; t<=2; ++t) CHECK(!exercise(widths[i],t,s));
    CHECK(!cudaStreamDestroy(s));
    puts("native dense, INT8 and E4M3 capability tests passed");
    return 0;
}
