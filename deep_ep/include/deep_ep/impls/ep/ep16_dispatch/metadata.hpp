// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// Group4 v1 编码：连续四卡分组，最小有效 TopK 槽选主。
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
EP16_META_INLINE uint32_t RowWord(const RowPlan& p, uint32_t k)
{
    return p.owner == 8U ? p.mask : p.mask | (p.owner << 8U) | (p.reducer << 11U) | (uint32_t(k == p.owner) << 15U);
}
EP16_META_INLINE uint32_t SourceWord(uint32_t source, const uint32_t* expert)
{
    uint32_t masks[4] = {}, owners[4] = {8U, 8U, 8U, 8U}, valid = 0U;
    for (uint32_t k = 0; k < 8U; ++k) {
        if (expert[k] >= 384U) continue;
        const uint32_t group = expert[k] / 24U >> 2U;
        valid |= 1U << k;
        masks[group] |= 1U << k;
        if (owners[group] == 8U) owners[group] = k;
    }
    uint32_t expected = valid, partial = 0U;
    for (uint32_t group = 0; group < 4U; ++group) {
        if (group == (source >> 2U) || !(masks[group] & (masks[group] - 1U))) continue;
        const uint32_t owner = 1U << owners[group];
        expected = (expected & ~masks[group]) | owner;
        partial |= owner;
    }
    return expected | (partial << 8U);
}

}  // namespace metadata

}  // namespace deep_ep::ep16_dispatch

#undef EP16_META_INLINE
