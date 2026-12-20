// Copyright (c) 2026, Lu Lu
// Routed MX activation record shared by tiling, peer memory and device copies.
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_DISPATCH_RECORD_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_DISPATCH_RECORD_HPP

#include <cstdint>

namespace MegaMoeOptimizedImpl {

struct QuantProcessConfig {
    uint32_t quantTokenAlignBytes;
    uint32_t quantScaleAlignBytes;
    uint32_t quantTokenScaleAlignBytes;
    uint32_t quantScaleNumAlignPerToken;
    uint32_t payloadBytes;  // Unpadded source/destination stride, including both nibbles for FP4.
};

// Only the activation payload is packed. Both MXFP8 and MXFP4 have one
// E8M0 byte per 32 logical channels. Only pre-quant routing carries a weight
// block. Post-quant MTE must use the same stride as the compatibility kernel.
#if defined(__CCE_AICORE__)
__host__ __aicore__
#endif
constexpr inline QuantProcessConfig MakeMxDispatchRecord(uint32_t hidden, uint32_t elemsPerByte, bool withWeights = true)
{
    if (!hidden || (elemsPerByte != 1U && elemsPerByte != 2U) || hidden % elemsPerByte != 0U) return {};
    const uint32_t tokenBytes = (hidden / elemsPerByte + 255U) / 256U * 256U;
    const uint32_t scaleCount = (hidden + 31U) / 32U;
    const uint32_t scaleBytes = (scaleCount + 31U) / 32U * 32U;
    return {tokenBytes, scaleBytes, tokenBytes + scaleBytes + (withWeights ? 32U : 0U), scaleCount, hidden / elemsPerByte};
}

}  // namespace MegaMoeOptimizedImpl
#endif
