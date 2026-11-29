/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#pragma once

#include <cstdint>
#include "catlass/catlass.hpp"

namespace deepep::ep_gmm_fused::LargeEpPipeline {

// As on EP16, each mixed block has a producing AIC, a notifying AIV0 and an AIV1.
// A sole AIV1 can publish readiness, serve remote peers, then wait for their acknowledgements.
struct LanePlan {
    static constexpr uint32_t kUsualCursorSlots = 5;
    static constexpr uint32_t kMaxCursorSlots = 127;
    uint32_t rank, core, stride, selfWorker, peers;
    bool notifier, coordinator, selfOwner;

    CATLASS_HOST_DEVICE static uint32_t RemoteStride(uint32_t cores)
    {
        return cores > 1 ? cores - 1 : 1;
    }
    CATLASS_HOST_DEVICE static uint32_t MaxRemotePeers(uint32_t ranks, uint32_t cores)
    {
        return (ranks - 2) / RemoteStride(cores) + 1;
    }
    CATLASS_HOST_DEVICE LanePlan(uint32_t ranks, uint32_t rankIdx, uint32_t cores, uint32_t coreIdx,
                                 uint32_t subcore, uint32_t selfCores, bool highEp)
        : rank(rankIdx), core(coreIdx), stride(RemoteStride(cores)), peers(0),
          notifier(subcore == 0), coordinator(subcore == 1 && core == cores - 1)
    {
        // Preserve EP16's dedicated self-copy workers if AIV1 has room for them and the coordinator.
        const bool useNotifierForSelf = highEp || cores < ranks + selfCores;
        selfWorker = useNotifierForSelf ? core : core - (ranks - 1);
        selfOwner = useNotifierForSelf ? notifier && selfWorker < selfCores
                                      : subcore == 1 && core >= ranks - 1 && selfWorker < selfCores;
        if (selfOwner) {
            peers = 1;
        } else if (subcore == 1 && (!coordinator || cores == 1) && core < ranks - 1) {
            peers = 1 + (ranks - 2 - core) / stride;
        }
    }
    CATLASS_HOST_DEVICE uint32_t Peer(uint32_t slot) const
    {
        if (selfOwner) return rank;
        const uint32_t ordinal = core + slot * stride;
        return ordinal < rank ? ordinal : ordinal + 1;
    }
};

struct SignalLayout {
    static constexpr uint32_t kInlineCores = 32;
    static constexpr uint32_t kStages = 2;
    static constexpr uint32_t kMaxChunks = 4;
    static constexpr uint32_t kLineWords = 16;
    static constexpr uint32_t kControlWords = (kInlineCores + 2 * kStages + kStages * kMaxChunks) * kLineWords;
    static_assert(kControlWords * sizeof(int32_t) <= 4096, "pipeline control reservation");

    CATLASS_HOST_DEVICE static uint32_t CoreWord(uint32_t core, uint32_t stage) { return core * kLineWords + stage; }
    CATLASS_HOST_DEVICE static uint32_t ReadyWord(uint32_t stage) { return (kInlineCores + stage) * kLineWords; }
    CATLASS_HOST_DEVICE static uint32_t CompleteWord(uint32_t stage)
    {
        return (kInlineCores + kStages + stage) * kLineWords;
    }
    CATLASS_HOST_DEVICE static uint32_t OverflowWord(uint32_t stage, uint32_t chunk)
    {
        return (kInlineCores + 2 * kStages + stage * kMaxChunks + chunk) * kLineWords;
    }
    CATLASS_HOST_DEVICE static uint32_t OverflowTarget(uint32_t round, uint32_t cores)
    {
        return (round / kStages + 1) * (cores - kInlineCores);
    }
};

}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
