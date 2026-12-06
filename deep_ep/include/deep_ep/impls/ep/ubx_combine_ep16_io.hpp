// EP16 MTE Combine device IO, wire packing, exact flag probing, FP32 vector reduce, and exit barrier.
#pragma once
#include <kernel_operator.h>
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_pack.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>
#include <deep_ep/impls/ep/ubx_ep16/vector_epoch.h>

namespace deep_ep::ubx_combine_ep16 {

namespace u16 = deep_ep::ubx_ep16;
static_assert(kCombineVectorEpochBytes == u16::kVectorEpochBytes, "VectorEpoch size match");

struct CombineContext {
    const __gm__ uint64_t* peer_bases = nullptr;
    __gm__ uint8_t* expert_out = nullptr;
    __gm__ uint8_t* send_counts = nullptr;
    __gm__ uint8_t* ubx_row_meta = nullptr;
    __gm__ uint8_t* ubx_source_plan = nullptr;
    __gm__ uint8_t* ubx_pair_plan = nullptr;
    __gm__ uint8_t* y_out = nullptr;
    uint32_t rank = 0U;
    uint32_t bs = 0U;
    uint32_t capacity_rows = 0U;
    uint32_t core = 0U;
    uint32_t cores = 0U;
};

__aicore__ inline void CopyInGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
    AscendC::DataCopyPad(ub, gm, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U},
        AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
}

__aicore__ inline void CopyOutGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
    AscendC::DataCopyPad(gm, ub, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U});
}

__aicore__ inline void ReadGmSync(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    u16::Sync<AscendC::HardEvent::S_MTE2>();
    CopyInGm(address, ub, bytes);
    u16::Sync<AscendC::HardEvent::MTE2_S>();
}

__aicore__ inline void WriteGmSync(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    u16::Sync<AscendC::HardEvent::S_MTE3>();
    CopyOutGm(address, ub, bytes);
    u16::Sync<AscendC::HardEvent::MTE3_S>();
}

__aicore__ inline float BitsToFloat(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = bits;
    return v.f;
}

__aicore__ inline void WriteWireHeader(const AscendC::LocalTensor<uint8_t>& dst, const WireHeader& h) {
    const auto words = dst.ReinterpretCast<uint32_t>();
    words.SetValue(0U, h.version); words.SetValue(1U, h.source);
    words.SetValue(2U, h.token); words.SetValue(3U, h.covered_mask);
    words.SetValue(4U, h.kind); words.SetValue(5U, h.weight_bits);
    words.SetValue(6U, h.reserved0); words.SetValue(7U, h.reserved1);
}

__aicore__ inline WireHeader ReadWireHeader(const AscendC::LocalTensor<uint8_t>& src) {
    const auto words = src.ReinterpretCast<uint32_t>();
    return {words.GetValue(0U), words.GetValue(1U), words.GetValue(2U), words.GetValue(3U),
            words.GetValue(4U), words.GetValue(5U), words.GetValue(6U), words.GetValue(7U)};
}

// Pre-fill all 15 fragment epoch flags in a 7680 B raw wire staging slot.
__aicore__ inline void InitRawWireSlotFlags(const AscendC::LocalTensor<uint8_t>& slot, u16::VectorEpoch& epoch) {
    for (uint32_t f = 0U; f < kRawFragments; ++f) {
        epoch.Copy(slot[f * kFragmentBytes + kFragmentPayloadBytes].ReinterpretCast<uint32_t>(), kFlagWordsPerFragment);
    }
}

// Pre-fill all 30 fragment epoch flags and the 32 B padding in a 15360 B FP32 partial wire slot.
__aicore__ inline void InitPartialFp32WireSlotFlags(const AscendC::LocalTensor<uint8_t>& slot, u16::VectorEpoch& epoch) {
    AscendC::Duplicate(slot[kPartialFp32PadPhysical].ReinterpretCast<uint32_t>(), uint32_t(0U), kPartialFp32PadBytes / 4U);
    for (uint32_t f = 0U; f < kPartialFp32Fragments; ++f) {
        epoch.Copy(slot[f * kFragmentBytes + kFragmentPayloadBytes].ReinterpretCast<uint32_t>(), kFlagWordsPerFragment);
    }
}

// Nonblocking full-fragment flag probe for a 15-fragment raw BF16 wire slot (120 epoch words).
__aicore__ inline bool ProbeRawPacketReady(
    uint64_t wireAddr,
    const AscendC::LocalTensor<uint8_t>& flagSample,
    const AscendC::LocalTensor<uint8_t>& flagMask,
    u16::VectorEpoch& epoch) {
    const auto flags = flagSample.ReinterpretCast<uint32_t>();
    AscendC::Duplicate(flags, uint32_t(0U), kRawFlagPaddedWords);
    u16::Sync<AscendC::HardEvent::V_MTE2>();
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(wireAddr + kFragmentPayloadBytes),
                       kRawWireBytes - kFragmentPayloadBytes);
    AscendC::DataCopyPad(flagSample, gm,
                         AscendC::DataCopyExtParams{uint16_t(kRawFragments), kFlagBytes, kFragmentPayloadBytes, 0U, 0U},
                         AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    u16::Sync<AscendC::HardEvent::MTE2_V>();
    epoch.Match(flagMask, flags, kRawFlagPaddedWords);
    AscendC::PipeBarrier<PIPE_V>();
    u16::Sync<AscendC::HardEvent::V_S>();
    const auto maskWords = flagMask.ReinterpretCast<uint64_t>();
    return RawFlagMaskAllReady(maskWords.GetValue(0U), maskWords.GetValue(1U));
}

// Nonblocking full-fragment flag probe for a 30-fragment FP32 partial wire slot (240 epoch words).
__aicore__ inline bool ProbePartialFp32PacketReady(
    uint64_t wireAddr,
    const AscendC::LocalTensor<uint8_t>& flagSample,
    const AscendC::LocalTensor<uint8_t>& flagMask,
    u16::VectorEpoch& epoch) {
    const auto flags = flagSample.ReinterpretCast<uint32_t>();
    AscendC::Duplicate(flags, uint32_t(0U), kPartialFp32FlagPaddedWords);
    u16::Sync<AscendC::HardEvent::V_MTE2>();
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(wireAddr + kFragmentPayloadBytes),
                       kPartialFp32WireBytes - kFragmentPayloadBytes);
    AscendC::DataCopyPad(flagSample, gm,
                         AscendC::DataCopyExtParams{uint16_t(kPartialFp32Fragments), kFlagBytes, kFragmentPayloadBytes, 0U, 0U},
                         AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    u16::Sync<AscendC::HardEvent::MTE2_V>();
    epoch.Match(flagMask, flags, kPartialFp32FlagPaddedWords);
    AscendC::PipeBarrier<PIPE_V>();
    u16::Sync<AscendC::HardEvent::V_S>();
    const auto maskWords = flagMask.ReinterpretCast<uint64_t>();
    return PartialFp32FlagMaskAllReady(
        maskWords.GetValue(0U), maskWords.GetValue(1U), maskWords.GetValue(2U), maskWords.GetValue(3U));
}

// All pending raw slots plus the optional partial share one acquire sweep.
// Compact only pending slots: 128 words per raw/BF16 partial, 256 per FP32 partial.
__aicore__ inline uint32_t ProbeTokenPacketsReady(
    uint64_t rawBase, uint32_t rawMask, uint64_t partialAddress, uint32_t partialFragments,
    const AscendC::LocalTensor<uint8_t>& sample,
    const AscendC::LocalTensor<uint8_t>& masks, u16::VectorEpoch& epoch) {
    if constexpr (!kBatchProbe) {
        uint32_t ready = 0U;
        for (uint32_t k = 0U; k < kTopK; ++k)
            if ((rawMask & (1U << k)) && ProbeRawPacketReady(rawBase + uint64_t(k) * kRawWireBytes, sample, masks, epoch))
                ready |= 1U << k;
        if (partialAddress && (partialFragments == kRawFragments
                ? ProbeRawPacketReady(partialAddress, sample, masks, epoch)
                : ProbePartialFp32PacketReady(partialAddress, sample, masks, epoch))) ready |= 1U << kTopK;
        return ready;
    }
    uint32_t ordinal[kTopK], rawCount = 0U;
    for (uint32_t k = 0U; k < kTopK; ++k)
        if (rawMask & (1U << k)) ordinal[k] = rawCount++;
    const uint32_t partialWords = partialAddress ? (partialFragments == kRawFragments ? kRawFlagPaddedWords : kPartialFp32FlagPaddedWords) : 0U;
    const uint32_t probeWords = rawCount * kRawFlagPaddedWords + partialWords;
    if (probeWords == 0U) return 0U;
    AscendC::Duplicate(sample.ReinterpretCast<uint32_t>(), uint32_t(0), probeWords);
    u16::Sync<AscendC::HardEvent::V_MTE2>();
    for (uint32_t k = 0U; k < kTopK; ++k) {
        if (!(rawMask & (1U << k))) continue;
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(rawBase + uint64_t(k) * kRawWireBytes + kFragmentPayloadBytes), kRawWireBytes - kFragmentPayloadBytes);
        AscendC::DataCopyPad(sample[ordinal[k] * kRawFlagPaddedWords * 4U], gm,
            AscendC::DataCopyExtParams{uint16_t(kRawFragments), kFlagBytes, kFragmentPayloadBytes, 0U, 0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    }
    if (partialAddress) {
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(partialAddress + kFragmentPayloadBytes), partialFragments * kFragmentBytes - kFragmentPayloadBytes);
        AscendC::DataCopyPad(sample[rawCount * kRawFlagPaddedWords * 4U], gm,
            AscendC::DataCopyExtParams{uint16_t(partialFragments), kFlagBytes, kFragmentPayloadBytes, 0U, 0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    }
    u16::Sync<AscendC::HardEvent::MTE2_V>();
    epoch.Match(masks, sample.ReinterpretCast<uint32_t>(), probeWords);
    AscendC::PipeBarrier<PIPE_V>();
    u16::Sync<AscendC::HardEvent::V_S>();
    const auto words = masks.ReinterpretCast<uint64_t>();
    uint32_t ready = 0U;
    for (uint32_t k = 0U; k < kTopK; ++k)
        if ((rawMask & (1U << k)) && RawFlagMaskAllReady(words.GetValue(ordinal[k] * 2U), words.GetValue(ordinal[k] * 2U + 1U))) ready |= 1U << k;
    const uint32_t p = rawCount * 2U;
    if (partialAddress && (partialFragments == kRawFragments
            ? RawFlagMaskAllReady(words.GetValue(p), words.GetValue(p + 1U))
            : PartialFp32FlagMaskAllReady(words.GetValue(p), words.GetValue(p + 1U), words.GetValue(p + 2U), words.GetValue(p + 3U)))) ready |= 1U << kTopK;
    return ready;
}

// Load 7200 B stripped raw payload into UB: [0, 7168) BF16 data, [7168, 7200) WireHeader.
__aicore__ inline void LoadStrippedRawPayload(uint64_t wireAddr, const AscendC::LocalTensor<uint8_t>& dst) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(wireAddr), kRawWireBytes);
    AscendC::DataCopyPad(dst, gm,
                         AscendC::DataCopyExtParams{uint16_t(kRawFragments), kFragmentPayloadBytes, kFlagBytes, 0U, 0U},
                         AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
}

// Load 14400 B stripped FP32 partial payload into UB: [0, 14336) FP32 data, [14336, 14368) WireHeader.
__aicore__ inline void LoadStrippedPartialFp32Payload(uint64_t wireAddr, const AscendC::LocalTensor<uint8_t>& dst) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(wireAddr), kPartialFp32WireBytes);
    AscendC::DataCopyPad(dst, gm,
                         AscendC::DataCopyExtParams{uint16_t(kPartialFp32Fragments), kFragmentPayloadBytes, kFlagBytes, 0U, 0U},
                         AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
}

// Pack 7168 B BF16 expert_output[row] from GM directly into a pre-flagged 7680 B raw wire UB slot.
// Data-first layout lets fragments 0..13 load in a single strided DataCopyPad!
__aicore__ inline void LoadExpertRowIntoRawWireSlot(
    uint64_t rowAddr, const AscendC::LocalTensor<uint8_t>& wireSlot) {
    AscendC::GlobalTensor<uint8_t> gm0;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(rowAddr), kRawFullFragments * kFragmentPayloadBytes);
    AscendC::DataCopyPad(wireSlot, gm0,
                         AscendC::DataCopyExtParams{uint16_t(kRawFullFragments), kFragmentPayloadBytes, 0U, kFlagBytes / 32U, 0U},
                         AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    AscendC::GlobalTensor<uint8_t> gm1;
    gm1.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(rowAddr + kRawFullFragments * kFragmentPayloadBytes),
                        kRawTailDataBytes);
    AscendC::DataCopyPad(wireSlot[kRawFullFragments * kFragmentBytes], gm1,
                         AscendC::DataCopyExtParams{1U, kRawTailDataBytes, 0U, 0U, 0U},
                         AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
}

// Pack 14336 B FP32 accumulator from UB into a pre-flagged 15360 B partial wire UB slot (Vector copy).
__aicore__ inline void PackAccFp32IntoPartialWireSlot(
    const AscendC::LocalTensor<float>& accFp32,
    const AscendC::LocalTensor<uint8_t>& wireSlot) {
    if constexpr (kScatterPack) {
        PackPartialData(accFp32.ReinterpretCast<uint8_t>(), wireSlot, kPartialFp32DataBytes);
        return;
    }
    const auto dst = wireSlot.ReinterpretCast<float>();
    constexpr uint32_t kFragFloats = kFragmentPayloadBytes / 4U;  // 120 floats
    constexpr uint32_t kStrideFloats = kFragmentBytes / 4U;       // 128 floats
    constexpr uint32_t kTailFloats = kPartialFp32TailDataBytes / 4U;  // 104 floats
    for (uint32_t f = 0U; f < kPartialFp32FullFragments; ++f) {
        AscendC::Adds(dst[f * kStrideFloats], accFp32[f * kFragFloats], 0.0f, kFragFloats);
    }
    AscendC::Adds(dst[kPartialFp32FullFragments * kStrideFloats],
                  accFp32[kPartialFp32FullFragments * kFragFloats], 0.0f, kTailFloats);
    AscendC::PipeBarrier<PIPE_V>();
}

// Weighted FP32 accumulation: acc += fp32(rawBf16) * weight.
__aicore__ inline void AccumulateWeightedBf16(
    const AscendC::LocalTensor<float>& accFp32,
    const AscendC::LocalTensor<float>& convFp32,
    const AscendC::LocalTensor<bfloat16_t>& rawBf16,
    float weight,
    bool firstContribution) {
    AscendC::Cast(convFp32, rawBf16, AscendC::RoundMode::CAST_NONE, kHidden);
    AscendC::PipeBarrier<PIPE_V>();
    if (firstContribution) {
        AscendC::Muls(accFp32, convFp32, weight, kHidden);
    } else {
        AscendC::Muls(convFp32, convFp32, weight, kHidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(accFp32, accFp32, convFp32, kHidden);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Add an already-weighted FP32 partial into accFp32.
__aicore__ inline void AccumulatePartialFp32(
    const AscendC::LocalTensor<float>& accFp32,
    const AscendC::LocalTensor<float>& partialFp32,
    bool firstContribution) {
    if (firstContribution) {
        AscendC::Adds(accFp32, partialFp32, 0.0f, kHidden);
    } else {
        AscendC::Add(accFp32, accFp32, partialFp32, kHidden);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Credit is monotonic and bank-specific. A peer may already have stamped a
// newer generation, so equality would deadlock a slow rank with empty work.
__aicore__ inline void AcquireBankCredit(
    const CombineContext& ctx, const CombineBankLayout& mem, uint32_t generation,
    const AscendC::LocalTensor<uint8_t>& sample,
    const AscendC::LocalTensor<uint8_t>& masks) {
    if (generation >= 3U && ctx.core == 0U) {
        for (;;) {
            u16::Sync<AscendC::HardEvent::V_MTE2>();
            AscendC::GlobalTensor<uint8_t> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(ctx.peer_bases[ctx.rank] + mem.doneFlags), kRanks * 512U);
            AscendC::DataCopyPad(sample, gm,
                AscendC::DataCopyExtParams{uint16_t(kRanks), kFlagBytes, 512U - kFlagBytes, 0U, 0U},
                AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
            u16::Sync<AscendC::HardEvent::MTE2_V>();
            AscendC::Compares(masks, sample.ReinterpretCast<uint32_t>(), generation - 2U, AscendC::CMPMODE::GE, kRanks * kFlagWordsPerFragment);
            AscendC::PipeBarrier<PIPE_V>();
            u16::Sync<AscendC::HardEvent::V_S>();
            const auto words = masks.ReinterpretCast<uint64_t>();
            if (words.GetValue(0U) == UINT64_MAX && words.GetValue(1U) == UINT64_MAX) break;
        }
    }
    // Even the first two generations follow the same all-core entry protocol.
    AscendC::SyncAll<true>();
}

// All-core exit join, then either C1 parallel publication or the stage-one
// Core0 publication/acquire barrier. Entry credit supplies C1 bank reuse safety.
__aicore__ inline void RankCompletionBarrier(
    const CombineContext& ctx,
    const CombineBankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& flagSample,
    const AscendC::LocalTensor<uint8_t>& flagMask,
    u16::VectorEpoch& epoch) {
    // All 56 AIVs must reach SyncAll<true>() with all MTE2/MTE3/Vector operations drained.
    AscendC::SyncAll<true>();
    if constexpr (kDeferredCredit) {
        if (ctx.core < kRanks) {
            u16::Sync<AscendC::HardEvent::V_MTE3>();
            CopyOutGm(ctx.peer_bases[ctx.core] + mem.DoneFlagOffset(ctx.rank),
                      epoch.Values().ReinterpretCast<uint8_t>(), kFlagBytes);
            u16::Sync<AscendC::HardEvent::MTE3_S>();
        }
        return;
    }
    if (ctx.core != 0U) return;

    const auto stamp = epoch.Values().ReinterpretCast<uint8_t>();
    u16::Sync<AscendC::HardEvent::V_MTE3>();
    for (uint32_t peer = 0U; peer < kRanks; ++peer) {
        const uint64_t dst = ctx.peer_bases[peer] + mem.DoneFlagOffset(ctx.rank);
        CopyOutGm(dst, stamp, kFlagBytes);
    }
    u16::Sync<AscendC::HardEvent::MTE3_S>();

    const uint64_t localDone = ctx.peer_bases[ctx.rank] + mem.doneFlags;
    const auto flags = flagSample.ReinterpretCast<uint32_t>();
    for (;;) {
        u16::Sync<AscendC::HardEvent::V_MTE2>();
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(localDone), uint32_t(kRanks) * 512U);
        AscendC::DataCopyPad(flagSample, gm,
                             AscendC::DataCopyExtParams{uint16_t(kRanks), kFlagBytes, 512U - kFlagBytes, 0U, 0U},
                             AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
        u16::Sync<AscendC::HardEvent::MTE2_V>();
        epoch.Match(flagMask, flags, kRanks * kFlagWordsPerFragment);  // 16 x 8 = 128 u32 words
        AscendC::PipeBarrier<PIPE_V>();
        u16::Sync<AscendC::HardEvent::V_S>();
        const auto maskWords = flagMask.ReinterpretCast<uint64_t>();
        if (maskWords.GetValue(0U) == UINT64_MAX && maskWords.GetValue(1U) == UINT64_MAX) break;
    }
}

}  // namespace deep_ep::ubx_combine_ep16
