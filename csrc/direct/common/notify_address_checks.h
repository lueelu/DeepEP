#pragma once
#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
#define DEEPEP_NOTIFY_CHECK_INLINE __aicore__ inline
#else
#define DEEPEP_NOTIFY_CHECK_INLINE inline
#endif
namespace ascend_deepep::notify_check {
struct Range {
    uint64_t base = 0;
    uint64_t bytes = 0;
};
enum Region : uint32_t {
    Workspace, RankCounts, ExpertCounts, Routes, RankPrefix, ChannelPrefix,
    RecvChannelPrefix, RecvTotal, RecvExperts, HostCounts, RegionCount
};
struct Config {
    uint32_t enabled = 0;
    uint32_t rank = 0;
    uint32_t instance = 0;
    uint32_t world = 0;
    uint64_t call = 0;
    uint64_t notify_offset = 0;
    Range allocation;
    Range regions[RegionCount];
};

// Subtraction-based checks also reject a wrapped allocation or access. UB can
// legitimately start at address zero; null GM is rejected by the caller.
DEEPEP_NOTIFY_CHECK_INLINE constexpr bool Contains(Range range, uint64_t address, uint64_t bytes) {
    return range.bytes <= UINT64_MAX - range.base && address >= range.base &&
           address - range.base <= range.bytes && bytes <= range.bytes - (address - range.base);
}
DEEPEP_NOTIFY_CHECK_INLINE constexpr bool Add(uint64_t a, uint64_t b, uint64_t& result) {
    if (b > UINT64_MAX - a) return false;
    result = a + b;
    return true;
}
DEEPEP_NOTIFY_CHECK_INLINE constexpr bool Mul(uint64_t a, uint64_t b, uint64_t& result) {
    // Avoid the division-based overflow idiom: CANN can lower it to a wide
    // multiply requiring __multi3, which is absent from the device runtime.
    // Every product below is 32 x 32 -> 64; test the upper limb before shifting.
    const uint64_t a_low = static_cast<uint32_t>(a), a_high = a >> 32;
    const uint64_t b_low = static_cast<uint32_t>(b), b_high = b >> 32;
    if (a_high && b_high) return false;
    const uint64_t low = a_low * b_low;
    // At most one cross term is nonzero, so their sum cannot wrap.
    const uint64_t cross = a_high * b_low + a_low * b_high;
    if (cross > uint64_t(UINT32_MAX) - (low >> 32)) return false;
    result = ((cross + (low >> 32)) << 32) | static_cast<uint32_t>(low);
    return true;
}
// ExtParams: GM stride is bytes; UB stride is 32-byte blocks. UB rows are
// rounded to 32 bytes, including explicit left/right padding where supplied.
DEEPEP_NOTIFY_CHECK_INLINE constexpr bool Extent(uint64_t length, uint64_t blocks, uint64_t stride,
                             bool ub, uint64_t padding, uint64_t& extent) {
    if (!blocks || !length) { extent = 0; return true; }
    uint64_t row = length, gap = stride, step = 0, preceding = 0;
    if (ub) {
        if (!Add(row, padding, row) || !Add(row, 31, row) || !Mul(stride, 32, gap)) return false;
        row = row / 32 * 32;
    }
    return Add(row, gap, step) && Mul(blocks - 1, step, preceding) && Add(preceding, row, extent);
}
} // namespace ascend_deepep::notify_check

#undef DEEPEP_NOTIFY_CHECK_INLINE
