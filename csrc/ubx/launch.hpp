// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string_view>
#include "kernels/ep/dispatch.hpp"
#include "ubx/kernels/combine_return_schedule.h"
#include "v2.hpp"

namespace deep_ep {
inline void launch_combine_put(void* stream, uint32_t cores, uint32_t world, uint32_t capacity, uint32_t ub_bytes,
                               int h, int k, int e, bool bf16, const deepep::ubx::PutLaunchPlan& plan, void* comm, void* expert,
                               void* destination, void* counts, void* weights, void* types, void* relay, void* mask,
                               void* output, void* tiling)
{
    const auto group = LlGroupForWorld(world);
    const bool localHierarchy = UbxCombine::CombineSplitLocal(group, world, EpServerDedupEnabled(capacity, world, true));
    std::string defines;
    if (localHierarchy && bf16 && (h == 3840 || h == 4096) && k == 8 && capacity <= 512) {
        const char* value = std::getenv("DEEPEP_EP16_COMBINE_DATA_AS_FLAG");
        const std::string_view mode = value ? value : "off";
        if (mode == "members" || mode == "all") {
            defines = std::format("#define DEEPEP_EP16_COMPACT_MEMBERS {}\n", h);
            if (mode == "all") defines += "#define DEEPEP_EP16_COMPACT_RETURNS 1\n";
        } else if (mode != "off") {
            throw std::invalid_argument("DEEPEP_EP16_COMBINE_DATA_AS_FLAG expects off, members or all");
        }
    }
    const auto source = defines + std::format(R"(
#include <ubx/kernels/combine_entry.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR weights,
    GM_ADDR types, GM_ADDR relay, GM_ADDR mask, GM_ADDR output, GM_ADDR tiling, uint32_t rowLimit)
{{
    CombinePut<{}, {}, {}, {}, {}, {}, {}, {}>(comm, expert, destination, counts, weights, types, relay, mask,
                                            output, tiling, rowLimit);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)",
                                    group, h, k, e, ub_bytes, plan.wholeTable, plan.remoteFirst, localHierarchy);
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = dispatch_flags();
    options.extra_bisheng_flags.emplace_back("-ffp-contract=off");
    options.extra_bisheng_flags.emplace_back("-I" + jit->backend.toolkit.asc_devkit_include.parent_path().string());
    const auto kernel = jit->compile("combine_put", source, options);
    auto launch = jit->default_launch_options;
    launch.stream = static_cast<aclrtStream>(stream);
    launch.num_blocks = cores;
    launch.num_ubuf_bytes = ub_bytes;
    jit->launch(kernel, launch, comm, expert, destination, counts, weights, types, relay, mask, output, tiling,
                plan.capacityRows);
}
}  // namespace deep_ep
