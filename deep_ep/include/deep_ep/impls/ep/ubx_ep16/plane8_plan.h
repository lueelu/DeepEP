// Pure plane8 routing contract. Device integration is opt-in and separate.
#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_PLANE8_INLINE __aicore__ inline
#else
#define DEEPEP_PLANE8_INLINE inline
#endif
namespace deep_ep::ubx_ep16::plane8 {
constexpr uint32_t kPlaneBit = 2U;
constexpr uint32_t kNoPartial = 8U;
struct TokenPlan {
    uint32_t valid_mask = 0U;
    uint32_t opposite_mask = 0U;
    uint32_t expected_mask = 0U;
    uint32_t owner_k = kNoPartial;
    uint32_t reducer_rank = 16U;
};
DEEPEP_PLANE8_INLINE constexpr uint32_t PlaneIndex(uint32_t rank) {
    return (rank & 1U) | ((rank >> 2U) << 1U);
}
DEEPEP_PLANE8_INLINE constexpr bool SamePlane(uint32_t a, uint32_t b) {
    return ((a ^ b) & kPlaneBit) == 0U;
}
// expert[k] is an unsigned global expert id; values >=384 are invalid.
// Elect among unique actual ranks, preferring ranks outside source's 4P group.
DEEPEP_PLANE8_INLINE TokenPlan BuildTokenPlan(
    uint32_t source, uint32_t token, const uint32_t* expert) {
    TokenPlan p;
    uint32_t candidates = 0U, fast = 0U, count = 0U;
    for (uint32_t k = 0U; k < 8U; ++k) {
        if (expert[k] >= 384U) continue;
        const uint32_t rank = expert[k] / 24U;
        p.valid_mask |= 1U << k;
        if (SamePlane(source, rank)) continue;
        p.opposite_mask |= 1U << k;
        ++count;
        candidates |= 1U << rank;
        if (source / 4U != rank / 4U) fast |= 1U << rank;
    }
    p.expected_mask = p.valid_mask;
    if (count < 2U) return p;
    if (fast != 0U) candidates = fast;
    uint32_t ranks = 0U;
    for (uint32_t rank = 0U; rank < 16U; ++rank) ranks += (candidates >> rank) & 1U;
    uint32_t select = token % ranks;
    for (uint32_t rank = 0U; rank < 16U; ++rank) {
        if ((candidates & (1U << rank)) == 0U) continue;
        if (select == 0U) { p.reducer_rank = rank; break; }
        --select;
    }
    for (uint32_t k = 0U; k < 8U; ++k) {
        if (expert[k] < 384U && expert[k] / 24U == p.reducer_rank) {
            p.owner_k = k;
            break;
        }
    }
    p.expected_mask = (p.valid_mask & ~p.opposite_mask) | (1U << p.owner_k);
    return p;
}
DEEPEP_PLANE8_INLINE uint32_t SourceWord(const TokenPlan& p) {
    return p.expected_mask | (p.owner_k << 8U);
}
DEEPEP_PLANE8_INLINE uint32_t RowWord(const TokenPlan& p, uint32_t k) {
    if (p.owner_k == kNoPartial) return p.opposite_mask;
    return p.opposite_mask | (p.owner_k << 8U) | (p.reducer_rank << 11U)
        | ((k == p.owner_k ? 1U : 0U) << 15U);
}
}  // namespace deep_ep::ubx_ep16::plane8
#undef DEEPEP_PLANE8_INLINE
