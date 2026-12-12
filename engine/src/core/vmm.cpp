#include "strata/core/vmm.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <mutex>

namespace strata::core {
namespace {

struct Api {
    bool ok = false;
    uint32_t fn_ptrs_ok = 0;   // resolved driver entry points, as a bitmask (see resolve_all)
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// The driver entry points are device-independent and resolved once.  Everything else (device support,
// granularity, allocation location) is queried against the device current at the call, so a layer split's
// second stage resolves against its own card instead of the card that happened to be current first.
const Api& api_fns() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) fn_attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) fn_gran = nullptr;
        a.fn_ptrs_ok = resolve("cuDeviceGetAttribute", fn_attr) && resolve("cuMemGetAllocationGranularity", fn_gran) &&
                       resolve("cuMemAddressReserve", a.reserve) && resolve("cuMemAddressFree", a.free_va) &&
                       resolve("cuMemCreate", a.create) && resolve("cuMemRelease", a.release) &&
                       resolve("cuMemMap", a.map) && resolve("cuMemUnmap", a.unmap) &&
                       resolve("cuMemSetAccess", a.access) ? 1u : 0u;
        (void) fn_attr;
        (void) fn_gran;
    });
    return a;
}

bool vmm_device_supported(int dev, uint64_t& gran) {
    gran = 0;
    if (!api_fns().fn_ptrs_ok || dev < 0) return false;
    // resolve the two query entry points again through the same table-less path (cheap, and keeps this
    // self-contained): they are the same function pointers api_fns() verified.
    decltype(&cuDeviceGetAttribute) attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
    if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity)) return false;
    int vmm = 0;
    if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) dev) != CUDA_SUCCESS || !vmm)
        return false;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t g = 0;
    if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return false;
    gran = g;
    return true;
}

}  // namespace

int vmm_current_device() {
    int dev = -1;
    return cudaGetDevice(&dev) == cudaSuccess ? dev : -1;
}

bool vmm_available() {
    uint64_t gran = 0;
    return vmm_device_supported(vmm_current_device(), gran);
}
uint64_t vmm_granularity() {
    uint64_t gran = 0;
    return vmm_device_supported(vmm_current_device(), gran) ? gran : 0;
}

VmmChunk vmm_chunk_new_for(int dev) {
    const Api& a = api_fns();
    if (!a.fn_ptrs_ok) return 0;
    if (dev < 0) dev = vmm_current_device();
    uint64_t gran = 0;
    if (!vmm_device_supported(dev, gran)) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

VmmChunk vmm_chunk_new() { return vmm_chunk_new_for(-1); }

void vmm_chunk_free(VmmChunk h) {
    const Api& a = api_fns();
    if (h != 0 && a.fn_ptrs_ok) a.release((CUmemGenericAllocationHandle) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api_fns();
    const int dev = vmm_current_device();
    uint64_t gran = 0;
    if (!a.fn_ptrs_ok || dev < 0 || bytes == 0 || !vmm_device_supported(dev, gran)) return false;
    const uint64_t n = (bytes + gran - 1) / gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    device_ = dev;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api_fns();
    const int keep = device_;
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    if (a.fn_ptrs_ok) {
        uint64_t gran = 0;
        const uint64_t g = vmm_device_supported(keep, gran) ? gran : 0;
        if (g != 0) a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * g));
    }
    base_ = 0;
    device_ = -1;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api_fns();
    uint64_t gran = 0;
    if (!a.fn_ptrs_ok || !vmm_device_supported(device_, gran)) return false;
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * gran), (size_t) gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api_fns();
    uint64_t gran = 0;
    if (!a.fn_ptrs_ok || !vmm_device_supported(device_, gran)) return false;
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = device_;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * gran), (size_t) ((uint64_t) (hi - lo) * gran), &d, 1) ==
           CUDA_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api_fns();
    uint64_t gran = 0;
    if (!a.fn_ptrs_ok || !vmm_device_supported(device_, gran)) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * gran), (size_t) gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    return h;
}

}  // namespace strata::core

#else  // not CUDA
// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;   // querying entry points resolved (support itself is per-device, see api_for)
    uint32_t fn_ptrs_ok = 0;
};
void fail(const char* what, hipError_t e) {
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    (void) hipGetLastError();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        const char* off = std::getenv("STRATA_HIP_VMM");
        a.fn_ptrs_ok = !(off != nullptr && off[0] == '0') ? 1u : 0u;
        a.ok = a.fn_ptrs_ok != 0;
    });
    return a;
}

bool hip_device_supported(int dev, uint64_t& gran) {
    gran = 0;
    if (!api().fn_ptrs_ok || dev < 0) return false;
    int vmm = 0;
    if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess || !vmm) {
        (void) hipGetLastError();
        return false;
    }
    const hipMemAllocationProp prop = alloc_prop(dev);
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
        (void) hipGetLastError();
        return false;
    }
    // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of the minimum)
    const uint64_t want = 2ull << 20;
    gran = g >= want ? g : (want + g - 1) / g * g;
    return true;
}
}  // namespace

int vmm_current_device() {
    int dev = -1;
    return hipGetDevice(&dev) == hipSuccess ? dev : -1;
}

bool vmm_available() {
    uint64_t gran = 0;
    return hip_device_supported(vmm_current_device(), gran);
}
uint64_t vmm_granularity() {
    uint64_t gran = 0;
    return hip_device_supported(vmm_current_device(), gran) ? gran : 0;
}

VmmChunk vmm_chunk_new_for(int dev) {
    if (!api().fn_ptrs_ok) return 0;
    if (dev < 0) dev = vmm_current_device();
    uint64_t gran = 0;
    if (!hip_device_supported(dev, gran)) return 0;
    const hipMemAllocationProp prop = alloc_prop(dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) gran, &prop, 0); e != hipSuccess) { fail("hipMemCreate", e); return 0; }
    return (VmmChunk) (uintptr_t) h;
}

VmmChunk vmm_chunk_new() { return vmm_chunk_new_for(-1); }

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().fn_ptrs_ok) (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    if (!api().fn_ptrs_ok || bytes == 0) return false;
    const int dev = vmm_current_device();
    uint64_t gran = 0;
    if (!hip_device_supported(dev, gran)) return false;
    const uint64_t n = (bytes + gran - 1) / gran;
    void* p = nullptr;
    if (const hipError_t e = hipMemAddressReserve(&p, (size_t) (n * gran), 0, nullptr, 0); e != hipSuccess) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    device_ = dev;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const int keep = device_;
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    uint64_t gran = 0;
    if (hip_device_supported(keep, gran))
        (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * gran));
    base_ = 0;
    device_ = -1;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    uint64_t gran = 0;
    if (!hip_device_supported(device_, gran)) return false;
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * gran), (size_t) gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    uint64_t gran = 0;
    if (!hip_device_supported(device_, gran)) return false;
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = device_;
    d.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * gran), (size_t) ((uint64_t) (hi - lo) * gran),
                                         &d, 1);
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    uint64_t gran = 0;
    if (!hip_device_supported(device_, gran)) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * gran), (size_t) gran) != hipSuccess) { (void) hipGetLastError(); return 0; }
    h_[(size_t) i] = 0;
    return h;
}
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available() { return false; }
int vmm_current_device() { return -1; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new_for(int) { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
#endif
