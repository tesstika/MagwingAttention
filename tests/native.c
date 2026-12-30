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
#include "magwing_e4m3.h"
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
    REJECT(algorithm,3,MW_UNSUPPORTED);
    REJECT(d,40,MW_UNSUPPORTED);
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
    CHECK(mw_create_plan_v1(&x,&plan,&bytes) == MW_OK && plan && !bytes);
    unsigned short *q, *v, *o, cpu[65*160];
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
    x.algorithm=MW_E4M3;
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
    CHECK(!mw_destroy_plan_v1(plan));
    CHECK(!cudaFree(work));
    CHECK(!cudaFree(q) && !cudaFree(v) && !cudaFree(o));
    return 0;
}

int main(void) {
    const int widths[] = {64,80,96,128,160};
    mw_stream_t s;
    CHECK(mw_abi_version() == 65536);
    CHECK(!cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    for (int i=0; i<5; ++i)
        for (int t=1; t<=2; ++t) CHECK(!exercise(widths[i],t,s));
    CHECK(!cudaStreamDestroy(s));
    puts("20 native variants passed");
    return 0;
}
