// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

#include <cstdint>
#include "kernels/mega_moe_common/mega_moe_tiling.hpp"

namespace at { class Tensor; }

namespace deepep::megamoe {

struct PlatformInfo {
    uint32_t aic;
    uint32_t aiv;
    uint32_t ub;
    uint32_t block_dim;
    uint32_t system_workspace;
};

// Raw launches allocate the kernel-visible WorkspaceInfo regions,
// the AscendC system workspace, and a 50 MiB reserve.
constexpr int64_t kReservedWorkspaceBytes = 50LL * 1024LL * 1024LL;

template <typename T>
T CeilDiv(T value, T divisor)
{
    return (value + divisor - 1) / divisor;
}

template <typename T>
T AlignUp(T value, T alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

PlatformInfo GetPlatformInfo();
void CheckTensor(const at::Tensor& tensor, int64_t dims, const char* name);
uint32_t DefaultWaveGroups(uint32_t bs, uint32_t hidden_dim, uint32_t h, uint32_t aic, bool is_a8w4);
MegaMoeDispatchBufferConfig DispatchConfig(uint32_t max_tokens, uint32_t world, uint32_t local_experts,
                                          uint32_t copy_bytes, uint32_t ub, uint32_t min_route_items = 0);
uint32_t RouteSlotBytes(uint32_t items, uint32_t topk);
MegaMoeSendMaskBufferConfig SendMaskConfig(uint32_t max_tokens, uint32_t topk, uint32_t fixed, uint32_t owned_experts,
                                          uint32_t ub, bool packetized = false);
MegaMoeUnpermuteBufferConfig UnpermuteConfig(uint32_t h, uint32_t topk, uint32_t core_tokens, uint32_t ub);

template <typename Tiling>
void SetUnpermuteConfigs(Tiling& t, uint32_t jobs, uint32_t ub)
{
    const uint32_t full = CeilDiv(t.bs, jobs);
    const uint32_t active = CeilDiv(t.bs, full);
    const uint32_t tail = t.bs - (active - 1U) * full;
    const bool tail_full = tail == full;
    t.unpermuteFullTokenChunkCoreCount = tail_full ? active : active - 1U;
    t.unpermuteConfigForFullTokenChunk = UnpermuteConfig(t.h, t.topK, full, ub);
    t.unpermuteConfigForTailTokenChunk = tail_full ? MegaMoeUnpermuteBufferConfig{} : UnpermuteConfig(t.h, t.topK, tail, ub);
}

}  // namespace deepep::megamoe
