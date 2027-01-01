// SPDX-License-Identifier: Apache-2.0
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Python.h>
#include <windows.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/ops.h>
#include "magwing_ops.h"
#include "magwing_sparse.h"
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {
using torch::stable::Tensor;
using torch::headeronly::ScalarType;
namespace accel = torch::stable::accelerator;

struct Order {
    bool operator()(const mw_desc_v1 &a, const mw_desc_v1 &b) const {
        return std::memcmp(&a,&b,sizeof(a)) < 0;
    }
};
struct Entry { mw_plan *plan; uint64_t bytes; };
std::map<mw_desc_v1,Entry,Order> plans;
std::mutex gate;
decltype(&mw_create_plan_v1) create_plan;
decltype(&mw_destroy_plan_v1) destroy_plan;
decltype(&mw_run_v1) run_plan;
decltype(&mw_kv_sizes_v1) sizes;
decltype(&mw_prepare_kv_v1) pack_kv;
decltype(&mw_run_prepacked_v1) run_kv;
decltype(&mw_run_rotary_v1) run_rotary;
decltype(&magwing_attn_block_sparse_create) sparse_create;
decltype(&magwing_attn_block_sparse_forward) sparse_run;
decltype(&magwing_attn_block_sparse_destroy) sparse_destroy;
struct SparseEntry { mw_sparse_plan *plan; int device; };
std::map<std::string,SparseEntry> sparse_plans;

void check(bool valid, const char *why) {
    if (!valid) throw std::runtime_error(why);
}

// Bind once before dispatch. Retain the module for the lifetime of the process.
PyObject *bind_core(PyObject *, PyObject *path) {
    if (run_plan) {
        PyErr_SetString(PyExc_RuntimeError,"core already loaded");
        return nullptr;
    }
    wchar_t *file = PyUnicode_AsWideCharString(path,nullptr);
    if (!file) return nullptr;
    HMODULE dll = LoadLibraryExW(file,nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    PyMem_Free(file);
    if (!dll) return PyErr_SetFromWindowsErr(0);
    auto version = reinterpret_cast<decltype(&mw_abi_version)>(GetProcAddress(dll,"mw_abi_version"));
    create_plan = reinterpret_cast<decltype(create_plan)>(GetProcAddress(dll,"mw_create_plan_v1"));
    destroy_plan = reinterpret_cast<decltype(destroy_plan)>(GetProcAddress(dll,"mw_destroy_plan_v1"));
    run_plan = reinterpret_cast<decltype(run_plan)>(GetProcAddress(dll,"mw_run_v1"));
    sizes=reinterpret_cast<decltype(sizes)>(GetProcAddress(dll,"mw_kv_sizes_v1"));
    pack_kv=reinterpret_cast<decltype(pack_kv)>(GetProcAddress(dll,"mw_prepare_kv_v1"));
    run_kv=reinterpret_cast<decltype(run_kv)>(GetProcAddress(dll,"mw_run_prepacked_v1"));
    run_rotary=reinterpret_cast<decltype(run_rotary)>(GetProcAddress(dll,"mw_run_rotary_v1"));
    sparse_create=reinterpret_cast<decltype(sparse_create)>(GetProcAddress(dll,"magwing_attn_block_sparse_create"));
    sparse_run=reinterpret_cast<decltype(sparse_run)>(GetProcAddress(dll,"magwing_attn_block_sparse_forward"));
    sparse_destroy=reinterpret_cast<decltype(sparse_destroy)>(GetProcAddress(dll,"magwing_attn_block_sparse_destroy"));
    if (!sizes || !pack_kv || !run_kv || !run_rotary || !version || version()!=65536 || !create_plan || !destroy_plan || !run_plan) {
        run_plan = nullptr;
        FreeLibrary(dll);
        PyErr_SetString(PyExc_ImportError,"invalid attention ABI");
        return nullptr;
    }
    Py_RETURN_NONE;
}

Entry resolve(const mw_desc_v1 &desc, mw_stream_t stream) {
    std::lock_guard lock(gate);
    check(run_plan != nullptr,"load the core first");
    auto it = plans.find(desc);
    if (it != plans.end()) return it->second;
    cudaStreamCaptureStatus state;
    check(cudaStreamIsCapturing(stream,&state)==cudaSuccess &&
          state==cudaStreamCaptureStatusNone,"prewarm before capture");
    mw_plan *plan = nullptr;
    uint64_t bytes = 0;
    auto status = create_plan(&desc,&plan,&bytes);
    if (status == MW_UNSUPPORTED) return {};
    check(status==MW_OK,"invalid or unavailable attention plan");
    try {
        plans.emplace(desc,Entry{plan,bytes});
    } catch (...) {
        destroy_plan(plan);
        throw;
    }
    return {plan,bytes};
}

mw_stream_t current(int device) {
    return static_cast<mw_stream_t>(accel::getCurrentStream(device).nativeHandle());
}

mw_desc_v1 descriptor(const Tensor &q,const Tensor &k,const Tensor &v,double scale,int64_t algorithm) {
    check((algorithm>=MW_DENSE && algorithm<=MW_FUSED_RHT) && q.is_cuda() && q.dim()==4,"expected dense CUDA attention");
    auto dtype = q.scalar_type();
    check(dtype==ScalarType::Half || dtype==ScalarType::BFloat16,"unsupported dtype");
    auto shape = q.sizes();
    mw_desc_v1 x{};
    x.size_bytes = sizeof x;
    x.abi_major = 1;
    x.algorithm = int(algorithm);
    x.device = q.get_device();
    x.dtype = dtype==ScalarType::Half ? MW_FP16 : MW_BF16;
    x.scale = float(scale);
    x.b = shape[0];
    x.h = shape[1];
    x.lq = shape[2];
    x.d = shape[3];
    check(x.b>0 && x.h>0 && x.lq>0 && x.d>0,"empty tensor");
    int i = 0;
    for (const Tensor *a : {&q,&k,&v}) {
        check(a->is_cuda() && a->get_device()==x.device && a->scalar_type()==dtype &&
              a->dim()==4 && !a->is_neg() && a->has_storage(),"invalid input");
        auto sizes = a->sizes();
        if (i==1) x.lkv = sizes[2];
        check(sizes[0]==x.b && sizes[1]==x.h && sizes[2]==(i ? x.lkv : x.lq) &&
              sizes[3]==x.d,"shape mismatch");
        int64_t bytes = 0;
        STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_get_storage_size(a->get(),&bytes));
        auto strides = a->strides();
        int64_t available=bytes/2-a->storage_offset();
        check(available>0,"empty input storage");
        for (int j=0; j<4; ++j) {
            // A view into fused projection storage may have large row gaps.
            auto stride=strides[j];
            check(sizes[j]>0 && stride>0 && sizes[j]-1<=(available-1)/stride,"short input storage");
            available-=(sizes[j]-1)*stride;
            x.stride[i][j]=stride;
        }
        ++i;
    }
    x.stride[3][0] = q.numel()/x.b;
    x.stride[3][1] = x.lq*x.d;
    x.stride[3][2] = x.d;
    x.stride[3][3] = 1;
    return x;
}

Tensor execute(const Tensor &q,const Tensor &k,const Tensor &v,const mw_desc_v1 &x,const mw_rotary_v1 *r,bool blhd=false) {
    accel::DeviceGuard guard(x.device);
    auto stream = current(x.device);
    auto plan = resolve(x,stream);
    check(plan.plan!=nullptr,"unsupported plan");
    Tensor out = blhd ? torch::stable::new_empty(q,{x.b,x.lq,x.h,x.d}) : torch::stable::new_empty(q,q.sizes());
    Tensor work = plan.bytes ? torch::stable::new_empty(q,{int64_t(plan.bytes/2)}) : out;
    auto ptr=plan.bytes ? work.mutable_data_ptr() : nullptr;
    auto status=r ? run_rotary(plan.plan,q.const_data_ptr(),k.const_data_ptr(),v.const_data_ptr(),
                               out.mutable_data_ptr(),ptr,plan.bytes,r,stream)
                  : run_plan(plan.plan,q.const_data_ptr(),k.const_data_ptr(),v.const_data_ptr(),
                             out.mutable_data_ptr(),ptr,plan.bytes,stream);
    check(status==MW_OK,"attention enqueue failed");
    return out;
}

Tensor sdpa(Tensor q,Tensor k,Tensor v,double scale,int64_t algorithm) {
    return execute(q,k,v,descriptor(q,k,v,scale,algorithm),nullptr);
}

// Write the projection layout directly. Logical inputs still have shape [B,H,L,D].
Tensor sdpa_blhd(Tensor q,Tensor k,Tensor v,double scale,int64_t algorithm) {
    auto x=descriptor(q,k,v,scale,algorithm);
    x.stride[3][1]=x.d;
    x.stride[3][2]=x.h*x.d;
    return execute(q,k,v,x,nullptr,true);
}

std::tuple<Tensor,Tensor> block_sparse(Tensor q,Tensor k,Tensor v,Tensor rows,Tensor cols,
                                      double scale,bool broadcast,bool scheduled) {
    check(sparse_create && sparse_run && sparse_destroy,"core has no sparse extension");
    auto x=descriptor(q,k,v,scale,MW_DENSE);
    auto host_int=[](const Tensor &a) {
        check(!a.is_cuda() && a.scalar_type()==ScalarType::Int && a.dim()==1 &&
              a.is_contiguous() && !a.is_neg() && a.has_storage(),"CSR must be contiguous CPU int32");
        int64_t bytes=0;
        STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_get_storage_size(a.get(),&bytes));
        check(bytes/4-a.storage_offset()>=a.numel(),"short CSR storage");
    };
    host_int(rows); host_int(cols);
    int64_t count=(x.lq+63)/64*(broadcast ? 1 : x.b*x.h);
    check(rows.numel()==count+1 && cols.numel()<=INT32_MAX,"CSR extent");
    std::string key(reinterpret_cast<const char *>(&x),sizeof(x));
    key.push_back(char(broadcast)); key.push_back(char(scheduled));
    key.append(static_cast<const char *>(rows.const_data_ptr()),rows.numel()*4);
    if(cols.numel()) key.append(static_cast<const char *>(cols.const_data_ptr()),cols.numel()*4);
    accel::DeviceGuard guard(x.device);
    auto stream=current(x.device);
    mw_sparse_plan *plan=nullptr;
    {
        std::lock_guard lock(gate);
        auto it=sparse_plans.find(key);
        if(it!=sparse_plans.end()) plan=it->second.plan;
        else {
            cudaStreamCaptureStatus state;
            check(!cudaStreamIsCapturing(stream,&state) && state==cudaStreamCaptureStatusNone,"prewarm sparse before capture");
            mw_sparse_desc_v1 d{};
            d.size_bytes=sizeof d; d.version=1; d.broadcast=broadcast; d.schedule=scheduled;
            d.dense=x; d.row_count=count; d.nnz=cols.numel();
            d.row_ptr=static_cast<const int32_t *>(rows.const_data_ptr());
            d.col_idx=static_cast<const int32_t *>(cols.const_data_ptr());
            check(!sparse_create(&d,&plan),"sparse plan validation or initialization failed");
            try { sparse_plans.emplace(std::move(key),SparseEntry{plan,x.device}); }
            catch(...) { sparse_destroy(plan); throw; }
        }
    }
    auto out=torch::stable::new_empty(q,q.sizes());
    auto lse=torch::stable::new_empty(q,{x.b,x.h,x.lq},ScalarType::Float);
    check(!sparse_run(plan,q.const_data_ptr(),k.const_data_ptr(),v.const_data_ptr(),out.mutable_data_ptr(),
                     static_cast<float *>(lse.mutable_data_ptr()),stream),"sparse enqueue failed");
    return {out,lse};
}

void contiguous(const Tensor &t,int device,ScalarType dtype,int64_t item) {
    check(t.is_cuda() && t.get_device()==device && t.scalar_type()==dtype && !t.is_neg() &&
          t.has_storage() && t.is_contiguous(),"invalid auxiliary tensor");
    int64_t bytes=0;
    STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_get_storage_size(t.get(),&bytes));
    check(bytes/item-t.storage_offset()>=t.numel(),"short auxiliary tensor");
}

Tensor prepare_kv(Tensor k,Tensor v,int64_t algorithm) {
    auto x=descriptor(k,k,v,1.,algorithm);
    accel::DeviceGuard guard(x.device);
    auto stream=current(x.device);
    auto plan=resolve(x,stream);
    mw_kv_layout_v1 layout{};
    check(plan.plan && !sizes(plan.plan,&layout),"invalid packing plan");
    auto data=torch::stable::new_empty(k,{int64_t(layout.storage_bytes)},ScalarType::Byte);
    check(!pack_kv(plan.plan,k.const_data_ptr(),v.const_data_ptr(),data.mutable_data_ptr(),
                   layout.storage_bytes,stream),"KV preparation failed");
    return data;
}

Tensor prepacked(Tensor q,Tensor data,int64_t length,double scale,int64_t algorithm) {
    auto x=descriptor(q,q,q,scale,algorithm);
    check(length>0 && length<=INT64_MAX/x.d/x.h/x.b/2,"invalid key length");
    x.lkv=length;
    for(int i=1;i<=2;++i) {
        x.stride[i][0]=x.h*length*x.d;
        x.stride[i][1]=length*x.d;
        x.stride[i][2]=x.d;
    }
    contiguous(data,x.device,ScalarType::Byte,1);
    accel::DeviceGuard guard(x.device);
    auto stream=current(x.device);
    auto plan=resolve(x,stream);
    mw_kv_layout_v1 layout{};
    check(plan.plan && !sizes(plan.plan,&layout) && data.dim()==1 &&
          data.numel()==int64_t(layout.storage_bytes),"wrong KV storage");
    auto out=torch::stable::new_empty(q,q.sizes());
    uint64_t n=layout.run_workspace_bytes;
    auto work=n ? torch::stable::new_empty(q,{int64_t(n/2)}) : out;
    check(!run_kv(plan.plan,q.const_data_ptr(),data.const_data_ptr(),layout.storage_bytes,
                  out.mutable_data_ptr(),n ? work.mutable_data_ptr() : nullptr,n,stream),"KV enqueue failed");
    return out;
}

Tensor rotary(Tensor q,Tensor k,Tensor v,Tensor cq,Tensor sq,Tensor ck,Tensor sk,
              Tensor gq,Tensor gk,double eps,int64_t mode,double scale,int64_t algorithm) {
    auto x=descriptor(q,k,v,scale,algorithm);
    check((x.d==64 || x.d==128) && (mode==0 || mode==1),"rotary dimensions or pairing");
    mw_rotary_v1 r{};
    r.eps=float(eps);
    r.pairing=int(mode);
    check(cq.dim()==2 && cq.size(1)>0 && cq.size(1)<=x.d/2,"invalid rotary width");
    r.rotary_dim=int(2*cq.size(1));
    auto table=[&](const Tensor &t,int64_t length) {
        contiguous(t,x.device,ScalarType::Float,4);
        check(t.dim()==2 && t.size(0)==length && t.size(1)==cq.size(1),"invalid trig table");
        return static_cast<const float *>(t.const_data_ptr());
    };
    r.cos_q=table(cq,x.lq);
    r.sin_q=table(sq,x.lq);
    r.cos_k=table(ck,x.lkv);
    r.sin_k=table(sk,x.lkv);
    auto gamma=[&](const Tensor &t)->const void* {
        if(!t.numel()) return nullptr;
        auto dt=t.scalar_type();
        int code=dt==ScalarType::Float ? MW_FP32 : dt==ScalarType::Half ? MW_FP16 :
                 dt==ScalarType::BFloat16 ? MW_BF16 : 0;
        check(code && (!r.gamma_dtype || code==r.gamma_dtype) && t.dim()==1 && t.numel()==x.d,
              "expected matching gamma vectors");
        contiguous(t,x.device,dt,code==MW_FP32 ? 4 : 2);
        r.gamma_dtype=code;
        return t.const_data_ptr();
    };
    r.gamma_q=gamma(gq);
    r.gamma_k=gamma(gk);
    return execute(q,k,v,x,&r);
}

PyObject *prepare(PyObject *, PyObject *data) {
    char *ptr;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(data,&ptr,&size)) return nullptr;
    try {
        mw_desc_v1 x{};
        check(size==sizeof(x),"descriptor size");
        std::memcpy(&x,ptr,sizeof(x));
        check(x.device>=0 && x.device<128,"invalid device");
        accel::DeviceGuard guard(x.device);
        return PyBool_FromLong(resolve(x,current(x.device)).plan!=nullptr);
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError,e.what());
        return nullptr;
    }
}

// Call only after all users have joined and captured graphs are destroyed.
PyObject *clear(PyObject *, PyObject *) {
    try {
        std::lock_guard lock(gate);
        while(!sparse_plans.empty()) {
            auto it=sparse_plans.begin();
            accel::DeviceGuard guard(it->second.device);
            check(!sparse_destroy(it->second.plan),"sparse destroy failed");
            sparse_plans.erase(it);
        }
        while (!plans.empty()) {
            auto it = plans.begin();
            accel::DeviceGuard guard(it->first.device);
            check(!destroy_plan(it->second.plan),"destroy failed");
            plans.erase(it);
        }
        Py_RETURN_NONE;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError,e.what());
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"bind",bind_core,METH_O,nullptr},
    {"prepare",prepare,METH_O,nullptr},
    {"close",clear,METH_NOARGS,nullptr},
    {nullptr,nullptr,0,nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT,"_magwing_attn_torch",nullptr,-1,methods};
} // namespace

STABLE_TORCH_LIBRARY(magwing_attn,m) {
    m.def("block_sparse_forward(Tensor q, Tensor k, Tensor v, Tensor row_ptr, Tensor col_idx, float scale, bool broadcast, bool scheduled) -> (Tensor, Tensor)");
    m.def("prepare_kv(Tensor k, Tensor v, int algorithm) -> Tensor");
    m.def("sdpa_prepacked(Tensor q, Tensor data, int length, float scale, int algorithm) -> Tensor");
    m.def("rotary(Tensor q, Tensor k, Tensor v, Tensor cos_q, Tensor sin_q, Tensor cos_k, Tensor sin_k, Tensor gamma_q, Tensor gamma_k, float eps, int pairing, float scale, int algorithm) -> Tensor");
    m.def("sdpa_blhd(Tensor q, Tensor k, Tensor v, float scale, int algorithm) -> Tensor");
    m.def("sdpa(Tensor q, Tensor k, Tensor v, float scale, int algorithm) -> Tensor");
}
STABLE_TORCH_LIBRARY_IMPL(magwing_attn,CUDA,m) {
    m.impl("block_sparse_forward",TORCH_BOX(&block_sparse));
    m.impl("prepare_kv",TORCH_BOX(&prepare_kv));
    m.impl("sdpa_prepacked",TORCH_BOX(&prepacked));
    m.impl("rotary",TORCH_BOX(&rotary));
    m.impl("sdpa_blhd",TORCH_BOX(&sdpa_blhd));
    m.impl("sdpa",TORCH_BOX(&sdpa));
}

PyMODINIT_FUNC PyInit__magwing_attn_torch() {
    auto result=PyModule_Create(&module);
    if(result && PyModule_AddIntConstant(result,"max_algorithm",MW_FUSED_RHT)<0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
