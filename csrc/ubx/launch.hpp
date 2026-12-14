// Copyright (c) 2026, Lu Lu
#pragma once
#include <format>
#include <string>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include "kernels/ep/dispatch.hpp"
#include "v2.hpp"

namespace deep_ep {
inline void launch_combine_put(void* stream, uint32_t cores, uint32_t world, uint32_t bs, uint32_t ub_bytes,
                               int h, int k, int e, bool bf16, const deepep::ubx::PutLaunchPlan& plan, void* comm, void* expert,
                               void* destination, void* counts, void* weights, void* types, void* relay, void* mask,
                               void* output, void* tiling, uint32_t peerBs, uint32_t pitch, uint32_t minBs, uint32_t maxBs)
{
    const auto group = LlGroupForWorld(world);
    std::string source;
    const bool pair8 = world == 16U;
    // All ranks must agree on the mailbox layout. Use the compact protocol
    // through thirteen 32-token bands and for all unequal rank lengths.
    constexpr uint32_t compactTokenLimit = 13U * 32U;
    const bool fullArena = ub_bytes >= 128U * 1024U;
    const bool pair8Urma = pair8 && minBs == maxBs && maxBs > compactTokenLimit && fullArena;
    if (pair8Urma) {
        // With two input banks, prefetch token i+32 while reducing token i.
        const char* defines = ub_bytes >= 192U * 1024U ? "#define DEEPEP_PAIR8_FINAL_PAIR 1\n" : "";
        source = std::format(R"(
{}#define DEEPEP_PAIR8_ROW_HIDDEN {}
#define DEEPEP_PAIR8_FP16 {}
#include <ubx/kernels/combine_pair8_urma.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR plan, GM_ADDR output, uint32_t bs, uint32_t rowLimit, uint32_t pitch)
{{
    UbxCombine::Pair8Urma::Kernel kernel;
    kernel.Run(comm, expert, destination, counts, plan, output, {}, bs, rowLimit, pitch);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)", defines, h, int(!bf16), e);
    } else if (pair8) {
        // Every rank uses the compact inbox for unequal lengths. Only the worker
        // split and the transport that publishes a subtotal vary between peers.
        std::string defines;
        if (minBs != maxBs && maxBs > 256U) {
            defines = "#define DEEPEP_PAIR8_PREFETCH 1\n";
            if (minBs * 2U <= maxBs) {
                uint32_t relays = 16U;
                if (peerBs > bs && peerBs >= 2U * bs) relays = 24U;
                else if (bs > peerBs && bs >= 2U * peerBs) relays = 8U;
                else if (bs >= 256U && peerBs >= 256U) relays = 20U;
                defines += std::format("#define DEEPEP_PAIR8_RELAY_COUNT {}\n", relays);
                // The narrower role can cache its plans if every worker
                // needs at most 32 records. Relay workers serve the peer.
                if ((relays < 16U && peerBs <= 32U * relays) ||
                    (relays > 16U && bs <= 32U * (32U - relays)))
                    defines += "#define DEEPEP_PAIR8_CACHE_NARROW 1\n";
                if (bs > 256U && fullArena) defines += "#define DEEPEP_PAIR8_URMA_STRIPE 1\n";
            }
        }
        source = std::format(R"(
{}#define DEEPEP_PAIR8_ROW_HIDDEN {}
#define DEEPEP_PAIR8_WAVES {}
#define DEEPEP_PAIR8_FP16 {}
#include <ubx/kernels/combine_pair8.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR plan, GM_ADDR output, uint32_t bs, uint32_t rowLimit, uint32_t peerBs, uint32_t pitch)
{{
    UbxCombine::Pair8::Kernel kernel;
    kernel.Run(comm, expert, destination, counts, plan, output, {}, bs, rowLimit, peerBs, pitch);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)", defines, h, maxBs <= 1U ? 0U : (maxBs + 31U) / 32U, int(!bf16), e);
    } else {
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
    if (pair8Urma) {
        jit->launch(kernel, launch, comm, expert, destination, counts, relay, output, bs, plan.capacityRows, pitch);
        return;
    }
    if (pair8) {
        jit->launch(kernel, launch, comm, expert, destination, counts, relay, output, bs, plan.capacityRows, peerBs, pitch);
        return;
    }
    jit->launch(kernel, launch, comm, expert, destination, counts, weights, types, relay, mask, output, tiling,
                plan.capacityRows);
}
}  // namespace deep_ep
