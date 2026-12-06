// EP16 MTE Combine Transit cores (24..55): V0 raw relay + V1/V2 pair incremental reduction.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_io.hpp>

namespace deep_ep::ubx_combine_ep16 {

template <uint32_t kMode>
__aicore__ inline void RunTransit(
    const CombineContext& ctx,
    const CombineBankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& w,
    u16::VectorEpoch& epoch) {
    using L = TransitUbLayout;
    const uint32_t tc = ctx.core - kEndpointCores;
    const WorkRange tokenRange = SplitRange(ctx.bs, tc, kTransitCores);
    if (tokenRange.count == 0U) return;

    const uint32_t s = ctx.rank ^ u16::kRelayPairedRankBit;
    const uint64_t local = ctx.peer_bases[ctx.rank];
    const uint64_t sourceBase = ctx.peer_bases[s];

    ReadGmSync(uint64_t(ctx.ubx_pair_plan), w[L::planBuf], ctx.bs);

    if constexpr (kMode == kModePairFp32) {
        InitPartialFp32WireSlotFlags(w[L::partialWire], epoch);
        AscendC::PipeBarrier<PIPE_V>();
        u16::Sync<AscendC::HardEvent::V_S>();
        u16::Sync<AscendC::HardEvent::V_MTE3>();
    } else if constexpr (kMode == kModePairBf16) {
        InitRawWireSlotFlags(w[L::partialWire], epoch);
        AscendC::PipeBarrier<PIPE_V>();
        u16::Sync<AscendC::HardEvent::V_S>();
        u16::Sync<AscendC::HardEvent::V_MTE3>();
    }

    const auto accFp32 = w[L::accFp32].ReinterpretCast<float>();
    const auto convFp32 = w[L::convFp32].ReinterpretCast<float>();
    const auto recvRawBf16 = w[L::recvRaw].ReinterpretCast<bfloat16_t>();

    for (uint32_t i = 0U; i < tokenRange.count; ++i) {
        const uint32_t t = tokenRange.begin + i;
        const uint32_t expected = uint32_t(w[L::planBuf].GetValue(t));
        if (expected == 0U) continue;

        if (ShouldReducePair(kMode, expected)) {
            uint32_t seen = 0U;
            bool anyContrib = false;
            while (seen != expected) {
                const uint32_t remaining = expected & ~seen;
                for (uint32_t k = 0U; k < kTopK; ++k) {
                    if (((remaining >> k) & 1U) == 0U) continue;
                    const uint64_t addr = local + mem.RelayRawOffset(t, k);
                    if (!ProbeRawPacketReady(addr, w[L::flagSample], w[L::flagMask], epoch)) continue;

                    u16::Sync<AscendC::HardEvent::V_MTE2>();
                    LoadStrippedRawPayload(addr, w[L::recvRaw]);
                    u16::Sync<AscendC::HardEvent::MTE2_S>();
                    u16::Sync<AscendC::HardEvent::MTE2_V>();

                    const WireHeader h = ReadWireHeader(w[L::recvRaw + kRawHeaderUbOffset]);
                    EP_DEVICE_ASSERT(ValidWireHeader(h, s, t, (1U << k), kKindRawBf16));

                    AccumulateWeightedBf16(accFp32, convFp32, recvRawBf16, BitsToFloat(h.weight_bits), !anyContrib);
                    seen |= (1U << k);
                    anyContrib = true;
                }
            }

            if constexpr (kMode == kModePairFp32) {
                PackAccFp32IntoPartialWireSlot(accFp32, w[L::partialWire]);
                const WireHeader ph{kWireVersion, s, t, expected, kKindPartialFp32, 0U, 0U, 0U};
                WriteWireHeader(w[L::partialWire + kPartialFp32HeaderPhysical], ph);
                u16::Sync<AscendC::HardEvent::V_MTE3>();
                u16::Sync<AscendC::HardEvent::S_MTE3>();
                CopyOutGm(sourceBase + mem.FinalPartialOffset(t), w[L::partialWire], kPartialFp32WireBytes);
                u16::Sync<AscendC::HardEvent::MTE3_V>();
                u16::Sync<AscendC::HardEvent::MTE3_S>();
            } else if constexpr (kMode == kModePairBf16) {
                const auto bf16Tmp = w[L::convFp32].ReinterpretCast<bfloat16_t>();
                AscendC::Cast(bf16Tmp, accFp32, AscendC::RoundMode::CAST_RINT, kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                // Pack 7168 B BF16 into 15-frag partialWire slot (14 x 480 B + 448 B).
                const auto dst16 = w[L::partialWire].ReinterpretCast<uint16_t>();
                const auto src16 = w[L::convFp32].ReinterpretCast<uint16_t>();
                constexpr uint32_t kFragU16 = kFragmentPayloadBytes / 2U;  // 240
                constexpr uint32_t kStrideU16 = kFragmentBytes / 2U;       // 256
                constexpr uint32_t kTailU16 = kRawTailDataBytes / 2U;      // 224
                for (uint32_t f = 0U; f < kRawFullFragments; ++f) {
                    AscendC::Adds(dst16[f * kStrideU16].ReinterpretCast<int16_t>(),
                                  src16[f * kFragU16].ReinterpretCast<int16_t>(), int16_t(0), kFragU16);
                }
                AscendC::Adds(dst16[kRawFullFragments * kStrideU16].ReinterpretCast<int16_t>(),
                              src16[kRawFullFragments * kFragU16].ReinterpretCast<int16_t>(), int16_t(0), kTailU16);
                AscendC::PipeBarrier<PIPE_V>();
                const WireHeader ph{kWireVersion, s, t, expected, kKindPartialBf16, 0U, 0U, 0U};
                WriteWireHeader(w[L::partialWire + kRawHeaderPhysical], ph);
                u16::Sync<AscendC::HardEvent::V_MTE3>();
                u16::Sync<AscendC::HardEvent::S_MTE3>();
                CopyOutGm(sourceBase + mem.FinalPartialOffset(t), w[L::partialWire], kRawWireBytes);
                u16::Sync<AscendC::HardEvent::MTE3_V>();
                u16::Sync<AscendC::HardEvent::MTE3_S>();
            }
        } else {
            // V0 raw relay OR V1/V2 below reduction threshold: forward raw wire packets in ready order.
            uint32_t seen = 0U;
            while (seen != expected) {
                const uint32_t remaining = expected & ~seen;
                for (uint32_t k = 0U; k < kTopK; ++k) {
                    if (((remaining >> k) & 1U) == 0U) continue;
                    const uint64_t addr = local + mem.RelayRawOffset(t, k);
                    if (!ProbeRawPacketReady(addr, w[L::flagSample], w[L::flagMask], epoch)) continue;

                    ReadGmSync(addr, w[L::recvRaw], kRawWireBytes);
                    const WireHeader h = ReadWireHeader(w[L::recvRaw + kRawHeaderPhysical]);
                    EP_DEVICE_ASSERT(ValidWireHeader(h, s, t, (1U << k), kKindRawBf16));
                    WriteGmSync(sourceBase + mem.FinalRawOffset(t, k), w[L::recvRaw], kRawWireBytes);
                    seen |= (1U << k);
                }
            }
        }
    }

    u16::Sync<AscendC::HardEvent::MTE3_S>();
}

}  // namespace deep_ep::ubx_combine_ep16
