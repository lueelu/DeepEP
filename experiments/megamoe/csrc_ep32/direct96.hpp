// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

struct Ep32TilingData;
using Direct96Tiling = Ep32TilingData;

namespace deepep::megamoe_ep32 {
inline constexpr uint32_t kProtocol = 1;

// BF16 activations use the in-kernel MX quantizer. BF16 shared weights
// require the ordinary shared GEMM. Only prequantized input can bypass staging.
inline constexpr bool UseNativePlan(bool reserved, uint32_t shared, bool sharedFp8)
{
    return reserved && (!shared || sharedFp8);
}

inline constexpr uint32_t FixedBatch(uint32_t e, uint32_t t, uint32_t h, uint32_t i, uint32_t s)
{
    return e == 13 && t == 6 && h == 5120 && i == 2304 && s == 1 ? 96U : 0U;
}

struct DecodePlan {
    bool native, fixedBatch, fixedLayout;
};

inline constexpr DecodePlan SelectDecode(bool native, bool fp8, bool tiled, bool main96)
{
    const bool fixed = native && fp8 && main96;
#ifdef DEEPEP_MEGAMOE_TIMER
    tiled = false;
#endif
    return {native, fixed, fixed && tiled};
}

int64_t Direct96Bytes();
void PrepareDirect96(Direct96Tiling& plan, const Ep32TilingData& t);
}  // namespace deepep::megamoe_ep32
