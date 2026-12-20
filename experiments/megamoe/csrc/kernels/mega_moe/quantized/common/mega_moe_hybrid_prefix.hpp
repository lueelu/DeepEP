// Retry policy for the source-major, padded EP64 decode count snapshot.
#pragma once
#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_PREFIX_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_PREFIX_INLINE constexpr inline
#endif

namespace MegaMoeOptimizedImpl::hybrid_prefix {
constexpr uint32_t Ranks = 64U;
constexpr uint32_t Stride = 8U;

struct SnapshotRead {
    uint32_t offset;
    uint32_t words;
};

// Initial read and multi-source retries cover the whole 2 KiB table.
// Only a singleton SUM carries an unambiguous source index in its high bits.
MEGAMOE_PREFIX_INLINE SnapshotRead NextRead(uint32_t status)
{
    return (status & 0xffU) == 1U ? SnapshotRead{(status >> 8U) * Stride, Stride}
                                 : SnapshotRead{0U, Ranks * Stride};
}
}  // namespace MegaMoeOptimizedImpl::hybrid_prefix

#undef MEGAMOE_PREFIX_INLINE
