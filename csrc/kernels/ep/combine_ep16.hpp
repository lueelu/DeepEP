// Host JIT launcher for EP16 MTE UBX Combine.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <format>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>

#include "runtime/jit.hpp"

namespace deep_ep {

static uint32_t combine_ep16_optimization_mask() {
    uint32_t mask = 15U;
    if (const char* raw = std::getenv("DEEPEP_UBX_EP16_COMBINE_OPT_MASK")) {
        const std::string value(raw);
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("Combine optimization mask must be 0..15");
        const unsigned long parsed = std::stoul(value);
        if (parsed > 15UL) throw std::invalid_argument("Combine optimization mask must be 0..15");
        mask = uint32_t(parsed);
    }
    return mask;
}

static std::vector<std::string> combine_ep16_flags(uint32_t mask) {
#ifndef DEEPEP_JIT_PI_ON_CHIP
#error "DEEPEP_JIT_PI_ON_CHIP must be forwarded from the SHMEM SDK identity"
#endif
    static_assert(DEEPEP_JIT_PI_ON_CHIP == 0 || DEEPEP_JIT_PI_ON_CHIP == 1,
                  "DEEPEP_JIT_PI_ON_CHIP must be the SDK's recorded 0/1 doorbell mode");
    return {
        "-std=c++17",
        std::format("-DDEEPEP_UBX_EP16_COMBINE_OPT_MASK={}", mask),
        "-DCATLASS_ARCH=3510",
        "-DUSE_SIMT",
        "-DL2_CACHE_HINT",
        "-DDEEPEP_LL_RDMA=1",
        "-DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1",
        std::format("-DACLSHMEMI_HNS_1825_PI_ON_CHIP={}", DEEPEP_JIT_PI_ON_CHIP),
        "--cce-auto-infer-kernel-type=false",
    };
}

static void launch_combine_ep16(
    void* expert_out,
    void* send_counts,
    void* ubx_row_meta,
    void* ubx_source_plan,
    void* ubx_pair_plan,
    void* y_out,
    void* peer_ptrs,
    const int& rank_idx,
    const int& num_tokens,
    const int& capacity_rows,
    const int64_t& peer_mem_bytes,
    const int64_t& ffts_val,
    const int& num_vec_cores,
    const int& num_ub_bytes,
    const int& combine_mode,
    uint32_t optimization_mask,
    void* stream) {
    EP_HOST_ASSERT(num_vec_cores == int(ubx_combine_ep16::kCores) && num_ub_bytes > 0);
    EP_HOST_ASSERT(combine_mode >= 0 && combine_mode <= int(ubx_combine_ep16::kModePairBf16));
    EP_HOST_ASSERT(send_counts != nullptr && ubx_row_meta != nullptr &&
                   ubx_source_plan != nullptr && ubx_pair_plan != nullptr &&
                   y_out != nullptr && peer_ptrs != nullptr);

    const std::string shape = std::format("{}, {}", combine_mode, num_ub_bytes);
    const std::string source = std::format(R"(
#include <deep_ep/impls/ep/ubx_combine_ep16.hpp>

using namespace deep_ep;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_ep16_jit(
    __gm__ uint8_t* expert_out,
    __gm__ uint8_t* send_counts,
    __gm__ uint8_t* ubx_row_meta,
    __gm__ uint8_t* ubx_source_plan,
    __gm__ uint8_t* ubx_pair_plan,
    __gm__ uint8_t* y_out,
    __gm__ uint8_t* peer_ptrs,
    int32_t rank_idx,
    int32_t num_tokens,
    int32_t capacity_rows,
    int32_t reserved0,
    int64_t peer_mem_bytes,
    int64_t ffts_val)
{{
    ubx_combine_ep16::combine_ep16_body<{}>(
        expert_out, send_counts, ubx_row_meta, ubx_source_plan, ubx_pair_plan, y_out, peer_ptrs,
        rank_idx, num_tokens, capacity_rows, reserved0, peer_mem_bytes, ffts_val,
        OrdinaryCoreContext());
}}
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&combine_ep16_jit);
    (void)ptr;
}}
)", shape);

    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = combine_ep16_flags(optimization_mask);
    const auto kernel = jit->compile("combine_ep16", source, options);

    deep_jit::ascend::LaunchOptions launch_options;
    launch_options.stream = static_cast<aclrtStream>(stream);
    launch_options.num_blocks = num_vec_cores;
    launch_options.num_ubuf_bytes = num_ub_bytes;
    const int32_t reserved0 = 0;
    jit->launch(kernel, launch_options,
                expert_out, send_counts, ubx_row_meta, ubx_source_plan, ubx_pair_plan, y_out, peer_ptrs,
                rank_idx, num_tokens, capacity_rows, reserved0, peer_mem_bytes, ffts_val);
}

}  // namespace deep_ep
