/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#pragma once
#include <algorithm>
#include <cstdint>

namespace deepep::ep_gmm_fused::LargeEpPipeline {

// Host only. A profile is validated by the original implementation first.
// Its stageRows/M0 is now the desired number of expert slices per peer,
// workspaceStages is the minimum ring depth, and M0 remains a GEMM choice.
struct ReverseResidency {
    uint32_t pitch;  // BF16 output rows per destination, per physical slot
    uint32_t slots;

    static ReverseResidency Plan(uint64_t bytes, uint32_t ranks, uint32_t columns, uint32_t experts,
                                 uint32_t maxSlice, uint32_t m0, uint32_t rows, uint32_t stages,
                                 uint32_t maxSlots)
    {
        // All inputs are collective-wide. In particular neither x.size(0)
        // nor the size of an individual rank's output participates in this.
        const uint64_t perPeer = bytes / sizeof(uint16_t) / columns / ranks;
        const uint64_t cells = rows / m0;
        const uint64_t peak = maxSlice ? (uint64_t(maxSlice) + 15U) / 16U * 16U
                                      : std::min<uint64_t>(m0, perPeer / experts / 16U * 16U);
        // Never amplify a hot edge into a pitch that violates the original
        // grid/transfer bounds. An outlier is segmented by the row cursors.
        const uint64_t pitch = peak && peak <= m0 ? peak * cells : rows;
        const uint64_t byBytes = perPeer / pitch;
        // Maximal complete residency needs ceil(experts/cells) slots.
        // Keep the requested minimum to preserve legal narrow schedules.
        const uint64_t useful = maxSlice && maxSlice <= m0
                              ? std::max<uint64_t>(stages, (experts + cells - 1) / cells) : maxSlots;
        const uint64_t depth = std::min<uint64_t>(maxSlots, std::min(byBytes, useful));
        if (depth < stages) return {rows, stages};
        return {static_cast<uint32_t>(pitch), static_cast<uint32_t>(depth)};
    }
};

}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
