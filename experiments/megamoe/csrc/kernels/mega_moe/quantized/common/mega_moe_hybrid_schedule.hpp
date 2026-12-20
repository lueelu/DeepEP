// Runtime choices for the dedicated EP64 transport. Queue ownership is unchanged.
#pragma once
#include "mega_moe_peer_policy.hpp"

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_HYBRID_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_HYBRID_INLINE constexpr inline
#endif

namespace MegaMoeOptimizedImpl {
constexpr uint8_t HYBRID_LEADING = 1U;
constexpr uint8_t HYBRID_PROGRESS = 2U;
constexpr uint16_t HYBRID_WINDOW = 4U;
constexpr uint16_t HYBRID_TRIPLE = 8U;
constexpr uint16_t HYBRID_SPLIT = 16U;
constexpr uint16_t HYBRID_PREFETCH_G1 = 32U;
constexpr uint16_t HYBRID_PREFETCH_G2 = 64U;
constexpr uint16_t HYBRID_INTERLEAVE = 128U;
constexpr uint16_t HYBRID_PREFIX = 256U;
constexpr uint16_t HYBRID_SHARED_SCAN = 512U;
constexpr uint16_t HYBRID_SEVEN_SPLIT = 1024U;
constexpr uint16_t HYBRID_SKIP_EMPTY = 2048U;
constexpr uint16_t HYBRID_QUIET_OVERLAP = 4096U;
constexpr uint16_t HYBRID_PREWEIGHTED = 8192U;
constexpr uint16_t HYBRID_ALL = 16383U;

// The ordinary post-weighted MTE API shares model shapes with Flash. The
// input contract or an explicit peer plan must opt in before any core changes
// the wave split, owner rotation or dispatch publication order.
template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool UseFlashA8W4Wave(const Tiling& t)
{
    return (t.topkWeightsPrefetch != 0U || t.peerPutMode != 0U) &&
           t.h == 5120U && t.hiddenDim == 4608U && t.topK == 6U &&
           t.bs > 0U && t.bs <= 1024U && t.variableTokenCounts == 0U &&
           ((t.epWorldSize == 64U && (t.moeExpertPerRank == 6U || t.moeExpertPerRank == 7U)) ||
            (t.epWorldSize == 8U && t.moeExpertPerRank == 48U));
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool ValidHybridSchedule(const Tiling& t)
{
    return UseFlashPeerRows(t, t.aicNum) && t.sharedExpertNum == 1U && t.dispatchRanksPerNode == 8U &&
           t.topkWeightsPrefetch == 1 && t.numMaxTokensPerRank <= 1024U && t.mGroupsPerWave > 1U;
}

template <typename Tiling>
constexpr inline uint16_t SelectHybridFeatures(const Tiling& t, bool a4, uint32_t requested)
{
    if (!requested || !ValidHybridSchedule(t)) return 0U;
    uint16_t allowed = 0U;
    if (a4) {
        if (t.bs == 32U) allowed |= HYBRID_SKIP_EMPTY;
        if (t.bs > 256U && t.earlyReduce) allowed |= HYBRID_QUIET_OVERLAP;
    } else if (t.bs <= 256U) {
        allowed = HYBRID_INTERLEAVE | HYBRID_PREFIX;
    } else {
        allowed = HYBRID_PREFETCH_G1 | HYBRID_PREFETCH_G2;
        if (t.bs == 1024U) {
            allowed |= HYBRID_TRIPLE | HYBRID_SPLIT;
            if (t.earlyReduce) allowed |= HYBRID_WINDOW;
            if (t.moeExpertPerRank == 7U) allowed |= HYBRID_SHARED_SCAN;
        }
        if (t.bs == 512U && t.moeExpertPerRank == 7U) allowed |= HYBRID_SEVEN_SPLIT;
    }
    if (t.bs > 256U) allowed |= HYBRID_PREWEIGHTED;
    return static_cast<uint16_t>(requested & allowed);
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridLeading(const Tiling& t)
{
    return ((t.hybridSchedule & HYBRID_LEADING) != 0U && t.bs <= 256U) ||
           (t.hybridFeatures & HYBRID_INTERLEAVE) != 0U;
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool SecondDispatchGroup(const Tiling& t, uint64_t wave, uint32_t used)
{
    return (t.hybridFeatures & HYBRID_INTERLEAVE) != 0U && wave == 0U && used == 1U;
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridProgress(const Tiling& t)
{
    return (t.hybridSchedule & HYBRID_PROGRESS) != 0U && t.bs > 256U;
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridPreweighted(const Tiling& t)
{
    return (t.hybridFeatures & HYBRID_PREWEIGHTED) != 0U;
}
template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridWindow(const Tiling& t) { return (t.hybridFeatures & HYBRID_WINDOW) != 0U; }
template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridTriple(const Tiling& t) { return (t.hybridFeatures & HYBRID_TRIPLE) != 0U; }
template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridPrefix(const Tiling& t) { return (t.hybridFeatures & HYBRID_PREFIX) != 0U; }
template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridSkipEmpty(const Tiling& t) { return (t.hybridFeatures & HYBRID_SKIP_EMPTY) != 0U; }
template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridQuietOverlap(const Tiling& t)
{
    return (t.hybridFeatures & HYBRID_QUIET_OVERLAP) != 0U;
}

// Resolve the shape once in AssignRoutedOrigins, outside the AIC and AIV cursors.
enum class DownPolicy : uint8_t { Whole, Single, Tail, Split };

template <typename Tiling>
MEGAMOE_HYBRID_INLINE DownPolicy SelectDownPolicy(const Tiling& t)
{
    if (t.bs <= 256U) return DownPolicy::Whole;
    if (t.bs <= 512U) {
        return t.moeExpertPerRank == 6U || (t.hybridFeatures & HYBRID_SEVEN_SPLIT) ?
            DownPolicy::Single : DownPolicy::Whole;
    }
    return (t.hybridFeatures & HYBRID_SPLIT) ? DownPolicy::Split : DownPolicy::Tail;
}

MEGAMOE_HYBRID_INLINE uint32_t ProjectionRows(DownPolicy policy, uint32_t expert, uint32_t experts, uint32_t rows)
{
    if (rows <= 256U || policy == DownPolicy::Whole) return rows;
    if (policy == DownPolicy::Single || expert + 2U >= experts) return 256U;
    return policy == DownPolicy::Split && rows > 512U ? 512U : rows;
}

// Prefetch at most one FP4 wave. A ready slice gets its turn before
// speculative dispatch, and a stalled slice can never starve dispatch.
MEGAMOE_HYBRID_INLINE bool CanPrefetchWave(bool prepared, uint32_t nextExpert, uint32_t localExperts)
{
    return !prepared && nextExpert < localExperts;
}
}  // namespace MegaMoeOptimizedImpl

#undef MEGAMOE_HYBRID_INLINE
