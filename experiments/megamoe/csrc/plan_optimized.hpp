// Copyright (c) 2026, Lu Lu

#pragma once

#include <cstdint>
#include <memory>

namespace MegaMoeOptimized {
struct MegaMoeOptimizedTilingData;
}

namespace deepep::megamoe {

struct PlatformInfo;

// The plan and both Combine banks receive the local expert count.
constexpr bool IsFlashExpertPartition(int64_t world, int64_t local_experts)
{
    return world >= 2 && world <= 128 && local_experts >= 1 && local_experts <= 128 &&
           (world * local_experts == 384 || world * local_experts == 448);
}

struct OptimizedPlan {
    std::shared_ptr<const MegaMoeOptimized::MegaMoeOptimizedTilingData> tiling;
    int64_t workspace_bytes;
};

OptimizedPlan MakeOptimizedPlan(uint32_t bs, uint32_t h, uint32_t hidden_dim, uint32_t topk, uint32_t local_experts,
                                uint32_t world, uint32_t max_tokens, uint32_t max_recv, bool is_a8w4,
                                uint32_t shared_experts, uint32_t ranks_per_node, const PlatformInfo& platform,
                                bool route_weight_before_quant, bool variable_token_counts, bool is_a4w4 = false,
                                bool peer_put = false, bool early_reduce = false,
                                uint32_t wave_groups = 0, uint32_t dispatch_slots = 0, uint32_t external_shared_experts = 0,
                                uint32_t a4_mte_schedule = 0, uint32_t hybrid_schedule = 0);
int64_t OptimizedBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                            bool is_a4w4 = false, bool early_reduce = false);

}  // namespace deepep::megamoe
