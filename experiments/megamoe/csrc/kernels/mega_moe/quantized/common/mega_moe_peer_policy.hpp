// EP64 BF16 Combine. Keep the slice protocol identical on AIC and both AIVs.
#pragma once

#include <cstdint>

namespace MegaMoeOptimizedImpl {

#if defined(__CCE_AICORE__)
#define MEGAMOE_PEER_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_PEER_INLINE constexpr inline
#endif

template <typename Tiling>
MEGAMOE_PEER_INLINE bool UseFlashPeerRows(const Tiling& t, uint32_t jobs)
{
    return t.peerPutMode == 1U && t.epWorldSize == 64U && t.aicNum == 32U && t.blockAivNum == 64U &&
           jobs == 32U && t.h == 5120U && t.hiddenDim == 4608U && t.topK == 6U && t.sharedExpertNum <= 1U &&
           (t.moeExpertPerRank == 6U || t.moeExpertPerRank == 7U) && t.variableTokenCounts == 0U &&
           t.bs > 0U && t.bs <= 1024U;
}

MEGAMOE_PEER_INLINE bool UseLocalCombine(uint32_t rank, uint32_t peer, uint32_t ranksPerNode)
{
    // Only an explicit node-major EP64 group establishes eight-rank host boundaries.
    return rank == peer || (ranksPerNode == 8U && rank / 8U == peer / 8U);
}

struct FlashPeerRange {
    uint32_t first;
    uint32_t count;
};

MEGAMOE_PEER_INLINE FlashPeerRange ClipFlashPeerRows(uint32_t lo, uint32_t hi, uint32_t first, uint32_t end)
{
    const uint32_t a = lo > first ? lo : first;
    const uint32_t b = hi < end ? hi : end;
    return {a, b > a ? b - a : 0U};
}

constexpr uint32_t FLASH_PEER_BATCH = 16U;

MEGAMOE_PEER_INLINE bool SubmitFlashPeerBatch(uint32_t issued, uint32_t count)
{
    return issued == count || issued % FLASH_PEER_BATCH == 0U;
}

#undef MEGAMOE_PEER_INLINE
}  // namespace MegaMoeOptimizedImpl
