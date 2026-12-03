// Copyright (c) 2026
// Host-side DeepJIT launcher for the opt38 A / token_in_dispatch kernel.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <deep_ep/common/exception.hpp>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>

#include "runtime/jit.hpp"

namespace deep_ep {

// Must match the general LL dispatch flags so the JIT device code links the
// same SHMEM SDK identity (doorbell/PI mode) as the rest of the wheel.
inline std::vector<std::string> opt38a_flags()
{
#ifndef DEEPEP_JIT_PI_ON_CHIP
#error "DEEPEP_JIT_PI_ON_CHIP must be forwarded from the SHMEM SDK identity"
#endif
    static_assert(DEEPEP_JIT_PI_ON_CHIP == 0 || DEEPEP_JIT_PI_ON_CHIP == 1,
                  "DEEPEP_JIT_PI_ON_CHIP must be the SDK's recorded 0/1 doorbell mode");
    std::vector<std::string> flags = {
        "-std=c++17",
        "-DCATLASS_ARCH=3510",
        "-DUSE_SIMT",
        "-DL2_CACHE_HINT",
        "-DDEEPEP_LL_RDMA=1",
        "-DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1",
        "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=" + std::to_string(DEEPEP_JIT_PI_ON_CHIP),
        "--cce-auto-infer-kernel-type=false",
    };
    return flags;
}

struct Opt38aKernels {
    std::shared_ptr<deep_jit::Ascend::Kernel> dispatch;
    std::shared_ptr<deep_jit::Ascend::Kernel> prefill;
};

inline Opt38aKernels& opt38a_kernels()
{
    static Opt38aKernels kernels;
    if (kernels.dispatch && kernels.prefill) return kernels;

    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = opt38a_flags();

    const std::string dispatch_source = R"(
#include <deep_ep/impls/ep/opt38a_dispatch.hpp>
using namespace deep_ep;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void dispatch_opt38a_jit(
    __gm__ uint8_t* topk_in, __gm__ uint8_t* dense_in, __gm__ uint8_t* expand_x,
    __gm__ uint8_t* out_scales, __gm__ uint8_t* identities, __gm__ uint8_t* totals,
    __gm__ uint8_t* meta, __gm__ uint8_t* comm_args, int32_t rank, int32_t sample, int64_t ffts_val)
{
    opt38a::dispatch_impl(topk_in, dense_in, expand_x, out_scales, identities, totals, meta,
                          comm_args, rank, sample, ffts_val);
}
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&dispatch_opt38a_jit);
    (void)ptr;
}
)";

    const std::string prefill_source = R"(
#include <deep_ep/impls/ep/opt38a_dispatch.hpp>
using namespace deep_ep;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void prefill_opt38a_jit(
    __gm__ uint8_t* comm_args, int64_t ffts_val, int32_t num_samples)
{
    opt38a::prefill_impl(comm_args, ffts_val, num_samples);
}
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&prefill_opt38a_jit);
    (void)ptr;
}
)";

    kernels.dispatch = jit->compile("dispatch_opt38a", dispatch_source, options);
    kernels.prefill = jit->compile("prefill_opt38a", prefill_source, options);
    return kernels;
}

// Called once before the 113-sample batch, while no rank is sending. It fills
// every fresh slot with 0x7FFF7FFF so the first call cannot lose a peer PUT.
inline void prefill_opt38a(void* comm_args, int64_t ffts_val, int num_samples, void* stream)
{
    auto& kernels = opt38a_kernels();
    deep_jit::ascend::LaunchOptions prefill_options;
    prefill_options.stream = static_cast<aclrtStream>(stream);
    prefill_options.num_blocks = 56;
    prefill_options.num_ubuf_bytes = 65536;
    jit->launch(kernels.prefill, prefill_options, comm_args, ffts_val, num_samples);
}

// The caller owns the UB policy. The historical A launcher used the device
// query value as the dynamic launch request and did not reject on the explicit
// user-address ceiling; strict vs reference selection lives in the binding.
inline void launch_opt38a(void* topk_in, void* dense_in, void* expand_x, void* out_scales,
                          void* identities, void* totals, void* meta, void* comm_args,
                          int rank, int sample, int64_t ffts_val, int num_ub_bytes, void* stream)
{
    EP_HOST_ASSERT(num_ub_bytes > 0);
    auto& kernels = opt38a_kernels();

    deep_jit::ascend::LaunchOptions dispatch_options;
    dispatch_options.stream = static_cast<aclrtStream>(stream);
    dispatch_options.num_blocks = 56;
    dispatch_options.num_ubuf_bytes = num_ub_bytes;
    jit->launch(kernels.dispatch, dispatch_options, topk_in, dense_in, expand_x, out_scales,
                identities, totals, meta, comm_args, rank, sample, ffts_val);
}

}  // namespace deep_ep
