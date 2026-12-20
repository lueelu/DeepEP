// Host and device must select the same completion and dispatch protocols.
#pragma once

#include "mega_moe_constants.hpp"

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_A4_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_A4_INLINE constexpr inline
#endif

namespace MegaMoeOptimizedImpl {
constexpr uint8_t A4_MTE_FULL_ROWS = 1U;
constexpr uint8_t A4_MTE_LEADING_DISPATCH = 2U;
constexpr uint8_t A4_MTE_SHARED_OVERLAP = 4U;

template <typename Tiling>
MEGAMOE_A4_INLINE uint8_t SelectA4MteSchedule(const Tiling& t)
{
    const uint32_t world = t.epWorldSize;
    const uint32_t experts = world * t.moeExpertPerRank;
    if (t.a4MteSchedule == 0U || t.groupedMatmulMode != GROUPED_MATMUL_MODE_A4W4 || t.peerPutMode != 0U ||
        (world != 8U && world != 16U && world != 32U) || (experts != 384U && experts != 448U) ||
        t.h != 5120U || t.hiddenDim != 4608U || t.topK != 6U || t.sharedExpertNum > 1U ||
        t.bs == 0U || t.bs > 1024U || t.numMaxTokensPerRank > 1024U || t.variableTokenCounts != 0U ||
        t.topkWeightsPrefetch != 1 || t.aicNum == 0U || t.blockAivNum != 2U * t.aicNum) {
        return 0U;
    }
    const uint8_t supported = A4_MTE_FULL_ROWS | A4_MTE_LEADING_DISPATCH |
                              (t.sharedExpertNum == 1U ? A4_MTE_SHARED_OVERLAP : 0U);
    return t.a4MteSchedule & supported;
}

// Split only the first nonempty M-group. The original wave budget still
// counts this group, including when its expert continues in the remainder.
MEGAMOE_A4_INLINE bool IssueA4LeadingGroup(uint8_t schedule, uint64_t firstRow, uint32_t groups)
{
    return (schedule & A4_MTE_LEADING_DISPATCH) != 0U && firstRow == 0U && groups > 1U;
}
}  // namespace MegaMoeOptimizedImpl

#undef MEGAMOE_A4_INLINE
