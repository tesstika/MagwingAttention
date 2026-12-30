#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Python.h>
#include <windows.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/ops.h>
#include "magwing_e4m3.h"
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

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
    if (!version || version()!=65536 || !create_plan || !destroy_plan || !run_plan) {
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

Tensor sdpa(Tensor q, Tensor k, Tensor v, double scale, int64_t algorithm) {
    check((algorithm==MW_DENSE || algorithm==MW_E4M3) && q.is_cuda() && q.dim()==4,"expected dense CUDA attention");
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
        check(bytes/2-a->storage_offset() >= a->numel(),"short input storage");
        auto strides = a->strides();
        for (int j=0; j<4; ++j) x.stride[i][j] = strides[j];
        ++i;
    }
    x.stride[3][0] = q.numel()/x.b;
    x.stride[3][1] = x.lq*x.d;
    x.stride[3][2] = x.d;
    x.stride[3][3] = 1;
    accel::DeviceGuard guard(x.device);
    auto stream = current(x.device);
    auto plan = resolve(x,stream);
    check(plan.plan!=nullptr,"unsupported plan");
    Tensor out = torch::stable::new_empty(q,shape);
    Tensor work = plan.bytes ? torch::stable::new_empty(q,{int64_t(plan.bytes/2)}) : out;
    check(run_plan(plan.plan,q.const_data_ptr(),k.const_data_ptr(),v.const_data_ptr(),
                   out.mutable_data_ptr(),plan.bytes ? work.mutable_data_ptr() : nullptr,plan.bytes,stream)==MW_OK,"attention enqueue failed");
    return out;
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
    m.def("sdpa(Tensor q, Tensor k, Tensor v, float scale, int algorithm) -> Tensor");
}
STABLE_TORCH_LIBRARY_IMPL(magwing_attn,CUDA,m) {
    m.impl("sdpa",TORCH_BOX(&sdpa));
}

PyMODINIT_FUNC PyInit__magwing_attn_torch() {
    return PyModule_Create(&module);
}
