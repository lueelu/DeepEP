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
// Candidate masks contain at most eight bits. Keep population count portable
// across host C++ and the device Scalar compiler without compiler intrinsics.
DEEPEP_PLANE8_INLINE uint32_t CountRanks(uint32_t mask) {
    mask -= (mask >> 1U) & 0x55U;
    mask = (mask & 0x33U) + ((mask >> 2U) & 0x33U);
    return (mask + (mask >> 4U)) & 15U;
}
// Select the ordinal-th set bit in ascending index order (mask is nonzero).
DEEPEP_PLANE8_INLINE uint32_t SelectRank(uint32_t mask, uint32_t ordinal) {
    uint32_t index = 0U;
    uint32_t lower = CountRanks(mask & 15U);
    if (ordinal >= lower) { ordinal -= lower; mask >>= 4U; index = 4U; }
    lower = CountRanks(mask & 3U);
    if (ordinal >= lower) { ordinal -= lower; mask >>= 2U; index += 2U; }
    if ((mask & 1U) == 0U || ordinal != 0U) ++index;
    return index;
}
// expert[k] is an unsigned global expert id; values >=384 are invalid.
// Elect among unique actual ranks, preferring ranks outside source's 4P group.
DEEPEP_PLANE8_INLINE TokenPlan BuildTokenPlan(
    uint32_t source, uint32_t token, const uint32_t* expert) {
    TokenPlan p;
    uint32_t candidates = 0U, fast = 0U, count = 0U;
    uint32_t firstSlots = 0U;
    for (uint32_t k = 0U; k < 8U; ++k) {
        if (expert[k] >= 384U) continue;
        const uint32_t rank = expert[k] / 24U;
        p.valid_mask |= 1U << k;
        if (SamePlane(source, rank)) continue;
        p.opposite_mask |= 1U << k;
        ++count;
        const uint32_t index = PlaneIndex(rank), bit = 1U << index;
        if ((candidates & bit) == 0U) firstSlots |= k << (index * 4U);
        candidates |= bit;
        if (source / 4U != rank / 4U) fast |= bit;
    }
    p.expected_mask = p.valid_mask;
    if (count < 2U) return p;
    if (fast != 0U) candidates = fast;
    const uint32_t index = SelectRank(candidates, token % CountRanks(candidates));
    p.reducer_rank = ((index & 6U) << 1U) | (index & 1U) | ((source ^ kPlaneBit) & kPlaneBit);
    p.owner_k = (firstSlots >> (index * 4U)) & 7U;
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
