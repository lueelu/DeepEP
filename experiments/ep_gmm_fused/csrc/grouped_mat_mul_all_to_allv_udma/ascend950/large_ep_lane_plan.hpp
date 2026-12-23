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
    // Notify first. Keep the coordinator free and self-copy intact. Assign
    // local peers to idle notifiers, then optionally share the remote list
    // between remaining notifiers and subcore-1 workers. Each peer always
    // has a single owner and retains that owner's cursor until final drain.
    uint32_t nodeWidth{0}, world{0};
    CATLASS_HOST_DEVICE void SpreadSources(uint32_t ranks, uint32_t count, uint32_t selfCores,
                                          uint32_t width, bool allow, bool shareRemote)
    {
        if (!allow || width < 2 || ranks <= width || ranks % width ||
            count < 2 || ranks <= count || !selfCores || selfCores > count ||
            count - selfCores < width - 1 || selfOwner || coordinator) return;
        nodeWidth = width;
        world = ranks;
        const uint32_t remote = ranks - width;
        const uint32_t free = count - selfCores - (width - 1);
        if (notifier) {
            const uint32_t idx = core - selfCores;
            if (idx < width - 1) {
                core = remote + idx;
                peers = 1;
                return;
            }
            if (!shareRemote) return;
            core = count - 1 + idx - (width - 1);
        }
        stride = count - 1 + (shareRemote ? free : 0);
        peers = core >= remote ? 0 : 1 + (remote - 1 - core) / stride;
    }

    CATLASS_HOST_DEVICE uint32_t Source(uint32_t ordinal) const
    {
        if (ordinal < world - nodeWidth) {
            const uint32_t offset = nodeWidth + ordinal;
            if ((world & (world - 1)) == 0 && (nodeWidth & (nodeWidth - 1)) == 0)
                return rank ^ offset;
            return (rank / nodeWidth * nodeWidth + offset) % world;
        }
        const uint32_t peer = rank / nodeWidth * nodeWidth + ordinal - (world - nodeWidth);
        return peer + static_cast<uint32_t>(peer >= rank);
    }

    CATLASS_HOST_DEVICE uint32_t Peer(uint32_t slot) const
    {
        if (selfOwner) return rank;
        const uint32_t ordinal = core + slot * stride;
        if (nodeWidth) return Source(ordinal);
        return ordinal < rank ? ordinal : ordinal + 1;
    }
};

struct SignalLayout {
    static constexpr uint32_t kInlineCores = 32;
    static constexpr uint32_t kStages = 2;
    static constexpr uint32_t kMaxChunks = 5;  // Four expert bands plus the optional tail publication.
    static constexpr uint32_t kLineWords = 16;
    static constexpr uint32_t kDataSlots =
        4096U / (kLineWords * sizeof(int32_t)) - kInlineCores - kStages - kStages * kMaxChunks;
    static_assert(kDataSlots >= 4U, "insufficient room for legacy data slots");
    static constexpr uint32_t kControlWords =
        (kInlineCores + kStages + kDataSlots + kStages * kMaxChunks) * kLineWords;
    static_assert(kControlWords * sizeof(int32_t) <= 4096, "pipeline control reservation");

    CATLASS_HOST_DEVICE static uint32_t CoreWord(uint32_t core, uint32_t stage) { return core * kLineWords + stage; }
    CATLASS_HOST_DEVICE static uint32_t ReadyWord(uint32_t stage) { return (kInlineCores + stage) * kLineWords; }
    CATLASS_HOST_DEVICE static uint32_t CompleteWord(uint32_t slot)
    {
        return (kInlineCores + kStages + slot) * kLineWords;
    }
    CATLASS_HOST_DEVICE static uint32_t OverflowWord(uint32_t stage, uint32_t chunk)
    {
        return (kInlineCores + kStages + kDataSlots + stage * kMaxChunks + chunk) * kLineWords;
    }
    CATLASS_HOST_DEVICE static uint32_t OverflowTarget(uint32_t round, uint32_t cores)
    {
        return (round / kStages + 1) * (cores - kInlineCores);
    }
};

}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
