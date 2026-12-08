// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// PUT1 metadata: continuous four-rank groups, lowest TopK slot owns the partial.
#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define EP16_META_INLINE __aicore__ inline
#else
#define EP16_META_INLINE inline
#endif
namespace deep_ep::ep16_dispatch {
namespace metadata {

struct RowPlan {
    uint32_t mask = 0U, owner = 8U, reducer = 16U;
};
EP16_META_INLINE constexpr bool SameGroup(uint32_t a, uint32_t b)
{
    return (a >> 2U) == (b >> 2U);
}
EP16_META_INLINE void IncludeRow(RowPlan& p, uint32_t k, uint32_t rank)
{
    p.mask |= 1U << k;
    if (p.owner == 8U) {
        p.owner = k;
        p.reducer = rank;
    }
}
// PUT1 types are consumed directly by the existing Combine kernel.
struct PutRowMeta {
    uint32_t type, d0, d1, d2;
    bool isFirstHop;
};
EP16_META_INLINE uint32_t PopCount8(uint32_t mask)
{
    uint32_t count = 0U;
    for (; mask; mask &= mask - 1U) ++count;
    return count;
}
EP16_META_INLINE PutRowMeta BuildPutRowMeta(bool dedup, uint32_t localRank, uint32_t bs,
                                           uint32_t source, uint32_t token, uint32_t k, const RowPlan& plan)
{
    if (!dedup || SameGroup(source, localRank) || !(plan.mask & (plan.mask - 1U)))
        return {1U, source, token, k, false};
    if (k == plan.owner) return {2U, source, token, k, true};
    const uint32_t ordinal = PopCount8(plan.mask & ((1U << k) - 1U));
    return {3U, 0U, plan.reducer, (source * bs + token) * 8U + ordinal, false};
}
EP16_META_INLINE void PackRelayWeights(uint32_t* dst, uint32_t mask, const uint32_t* weights)
{
    for (uint32_t i = 0U; i < 16U; ++i) dst[i] = 0U;
    dst[0] = PopCount8(mask) - 1U;
    uint32_t member = 0U;
    for (uint32_t k = 0U; k < 8U; ++k)
        if (mask & (1U << k)) dst[2U * member++ + 1U] = weights[k];
}
// Returns false for routes the unmodified PUT1 consumer cannot receive.
// Input and output weight arrays may alias.
EP16_META_INLINE bool BuildSourceTables(bool dedup, uint32_t source, const uint32_t* experts,
                                        const uint32_t* weights, uint32_t& mask, uint32_t* outWeights)
{
    uint32_t masks[4] = {}, owners[4] = {8U, 8U, 8U, 8U};
    mask = 0U;
    for (uint32_t k = 0U; k < 8U; ++k) {
        const bool valid = experts[k] < 384U;
        outWeights[k] = valid ? weights[k] : 0U;
        if (!valid) continue;
        const uint32_t group = experts[k] / 96U;
        mask |= 1U << k;
        masks[group] |= 1U << k;
        if (owners[group] == 8U) owners[group] = k;
    }
    if (!dedup) return mask == 255U;
    if (!mask) return false;
    for (uint32_t group = 0U; group < 4U; ++group) {
        if (group == (source >> 2U) || !(masks[group] & (masks[group] - 1U))) continue;
        mask = (mask & ~masks[group]) | (1U << owners[group]);
        outWeights[owners[group]] = 0x3F800000U;
    }
    return true;
}

}  // namespace metadata
}  // namespace deep_ep::ep16_dispatch
#undef EP16_META_INLINE
