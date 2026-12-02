// Copyright (c) 2026, Lu Lu

#pragma once

#include <cstdint>
#include <memory>

namespace MegaMoeOptimized {
struct MegaMoeOptimizedTilingData;
}

namespace deepep::megamoe {

struct PlatformInfo;

struct OptimizedPlan {
    std::shared_ptr<const MegaMoeOptimized::MegaMoeOptimizedTilingData> tiling;
    int64_t workspace_bytes;
};

OptimizedPlan MakeOptimizedPlan(uint32_t bs, uint32_t h, uint32_t hidden_dim, uint32_t topk, uint32_t local_experts,
                                uint32_t world, uint32_t max_tokens, uint32_t max_recv, bool is_a8w4,
                                uint32_t shared_experts, uint32_t ranks_per_node, const PlatformInfo& platform,
                                bool route_weight_before_quant, bool variable_token_counts, bool enable_wave_ring);
int64_t OptimizedBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden);

}  // namespace deepep::megamoe
