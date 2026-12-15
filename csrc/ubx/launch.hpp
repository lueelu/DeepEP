// Copyright (c) 2026, Lu Lu
#pragma once
#include <format>
#include <string>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include "kernels/ep/dispatch.hpp"
#include "v2.hpp"
#include "kernels/combine_ep16_layout.h"

namespace deep_ep {
inline void launch_combine_put(void* stream, uint32_t cores, uint32_t world, uint32_t bs, uint32_t ub_bytes,
                               int h, int k, int e, bool bf16, const deepep::ubx::PutLaunchPlan& plan, void* comm, void* expert,
                               void* destination, void* counts, void* weights, void* types, void* relay, void* mask,
                               void* output, void* tiling, uint32_t pitch, void* deviceLengths)
{
    std::string source;
    const bool ep16 = world == 16U;
    if (ep16) {
        // A fixed graph can switch lengths on every replay. Only the available
        // UB bounds the compiled paths, never the local token count.
        std::string defines;
        if (ub_bytes >= UbxCombine::Ep16Layout::packedArenaBytes) defines += "#define DEEPEP_EP16_PACKED 1\n";
        if (ub_bytes >= UbxCombine::Ep16Layout::batchedArenaBytes) defines += "#define DEEPEP_EP16_BATCHED 1\n";
        source = std::format(R"(
{}#define DEEPEP_EP16_ROW_HIDDEN {}
#define DEEPEP_EP16_TOPK {}
#define DEEPEP_EP16_FP16 {}
#include <ubx/kernels/combine_ep16.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR plan, GM_ADDR output,
    uint32_t bs, uint32_t rowLimit, uint32_t pitch, GM_ADDR lengths)
{{
    UbxCombine::Ep16::RunDevice(comm, expert, destination, counts, plan, output, {}, bs, rowLimit, pitch, lengths);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)", defines, h, k, int(!bf16), e);
    } else {
        const auto group = LlGroupForWorld(world);
        source = std::format(R"(
#include <ubx/kernels/combine_entry.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR weights,
    GM_ADDR types, GM_ADDR relay, GM_ADDR mask, GM_ADDR output, GM_ADDR tiling, uint32_t rowLimit)
{{
    CombinePut<{}, {}, {}, {}, {}, {}, {}>(comm, expert, destination, counts, weights, types, relay, mask,
                                            output, tiling, rowLimit);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)",
                                    group, h, k, e, ub_bytes, plan.wholeTable, plan.remoteFirst);
    }
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = dispatch_flags();
    options.extra_bisheng_flags.emplace_back("-ffp-contract=off");
    options.extra_bisheng_flags.emplace_back("-I" + jit->backend.toolkit.asc_devkit_include.parent_path().string());
    const auto kernel = jit->compile("combine_put", source, options);
    auto launch = jit->default_launch_options;
    launch.stream = static_cast<aclrtStream>(stream);
    launch.num_blocks = cores;
    launch.num_ubuf_bytes = ub_bytes;
    if (ep16) {
        jit->launch(kernel, launch, comm, expert, destination, counts, relay, output, bs, plan.capacityRows, pitch, deviceLengths);
        return;
    }
    jit->launch(kernel, launch, comm, expert, destination, counts, weights, types, relay, mask, output, tiling,
                plan.capacityRows);
}
}  // namespace deep_ep
