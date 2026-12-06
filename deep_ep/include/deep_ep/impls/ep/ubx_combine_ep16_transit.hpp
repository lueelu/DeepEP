// EP16 MTE Combine Transit cores (24..55): V0 raw relay + V1/V2 pair incremental reduction.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_io.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_pipeline.hpp>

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

    RawReducePipeline rawPipe(w, L::recvRaw, L::recvRaw1);
    RawRelayPipeline relayPipe(w, L::recvRaw, L::recvRaw1);
    VectorSendPipeline<true> partialPipe(w, L::partialWire, L::partialWire1);
    if constexpr (kPipelined) { rawPipe.Init(); relayPipe.Init(); partialPipe.Init(); }
    if constexpr (kMode == kModePairFp32) {
        InitPartialFp32WireSlotFlags(w[L::partialWire], epoch);
        if constexpr (kPipelined) InitPartialFp32WireSlotFlags(w[L::partialWire1], epoch);
        AscendC::PipeBarrier<PIPE_V>();
        u16::Sync<AscendC::HardEvent::V_S>();
        u16::Sync<AscendC::HardEvent::V_MTE3>();
    } else if constexpr (kMode == kModePairBf16) {
        InitRawWireSlotFlags(w[L::partialWire], epoch);
        if constexpr (kPipelined) InitRawWireSlotFlags(w[L::partialWire1], epoch);
        AscendC::PipeBarrier<PIPE_V>();
        u16::Sync<AscendC::HardEvent::V_S>();
        u16::Sync<AscendC::HardEvent::V_MTE3>();
    }

    const auto accFp32 = w[L::accFp32].ReinterpretCast<float>();
    const auto convFp32 = w[L::convFp32].ReinterpretCast<float>();

    for (uint32_t i = 0U; i < tokenRange.count; ++i) {
        const uint32_t t = tokenRange.begin + i;
        const uint32_t expected = uint32_t(w[L::planBuf].GetValue(t));
        if (expected == 0U) continue;

        if (ShouldReducePair(kMode, expected)) {
            // Reduce and relay share receive UB; retire the other owner's sends.
            if constexpr (kPipelined) relayPipe.Drain();
            uint32_t seen = 0U;
            bool anyContrib = false;
            while (seen != expected) {
                const uint32_t remaining = expected & ~seen;
                const uint32_t ready = (kBatchProbe || kPipelined) ? ProbeTokenPacketsReady(local + mem.RelayRawOffset(t, 0U), remaining,
                    0U, 0U, w[L::batchFlagSample], w[L::batchFlagMask], epoch) : 0U;
                if constexpr (kPipelined) rawPipe.Begin(local + mem.RelayRawOffset(t, 0U), ready & remaining);
                for (uint32_t ri = 0U; ri < (kPipelined ? rawPipe.Count() : kTopK); ++ri) {
                    const uint32_t k = kPipelined ? rawPipe.Key(ri) : ri;
                    if (((remaining >> k) & 1U) == 0U) continue;
                    const uint64_t addr = local + mem.RelayRawOffset(t, k);
                    if constexpr (kBatchProbe || kPipelined) {
                    if (!(ready & (1U << k))) continue;
                } else if (!ProbeRawPacketReady(addr, w[L::flagSample], w[L::flagMask], epoch)) continue;

                    const auto payload = kPipelined ? rawPipe.Wait(ri) : w[L::recvRaw];
                    if constexpr (!kPipelined) {
                        u16::Sync<AscendC::HardEvent::V_MTE2>();
                        LoadStrippedRawPayload(addr, payload);
                        u16::Sync<AscendC::HardEvent::MTE2_S>();
                        u16::Sync<AscendC::HardEvent::MTE2_V>();
                    }
                    const WireHeader h = ReadWireHeader(payload[kRawHeaderUbOffset]);
                    EP_DEVICE_ASSERT(ValidWireHeader(h, s, t, (1U << k), kKindRawBf16));

                    AccumulateWeightedBf16(accFp32, convFp32, payload.ReinterpretCast<bfloat16_t>(), BitsToFloat(h.weight_bits), !anyContrib);
                    if constexpr (kPipelined) rawPipe.Retire(ri);
                    seen |= (1U << k);
                    anyContrib = true;
                }
            }

            const auto partial = kPipelined ? partialPipe.Acquire(i) : w[L::partialWire];
            if constexpr (kMode == kModePairFp32) {
                PackAccFp32IntoPartialWireSlot(accFp32, partial);
                const WireHeader ph{kWireVersion, s, t, expected, kKindPartialFp32, 0U, 0U, 0U};
                WriteWireHeader(partial[kPartialFp32HeaderPhysical], ph);
                if constexpr (kPipelined) partialPipe.Send(i, sourceBase + mem.FinalPartialOffset(t), kPartialFp32WireBytes);
                else {
                    u16::Sync<AscendC::HardEvent::V_MTE3>();
                    u16::Sync<AscendC::HardEvent::S_MTE3>();
                    CopyOutGm(sourceBase + mem.FinalPartialOffset(t), partial, kPartialFp32WireBytes);
                    u16::Sync<AscendC::HardEvent::MTE3_V>();
                    u16::Sync<AscendC::HardEvent::MTE3_S>();
                }
            } else if constexpr (kMode == kModePairBf16) {
                const auto bf16Tmp = w[L::convFp32].ReinterpretCast<bfloat16_t>();
                AscendC::Cast(bf16Tmp, accFp32, AscendC::RoundMode::CAST_RINT, kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (kScatterPack) {
                    PackPartialData(w[L::convFp32], partial, kRawDataBytes);
                } else {
                // Pack 7168 B BF16 into 15-frag partialWire slot (14 x 480 B + 448 B) as int32 words.
                const auto dst32 = partial.ReinterpretCast<int32_t>();
                const auto src32 = w[L::convFp32].ReinterpretCast<int32_t>();
                constexpr uint32_t kFragI32 = kFragmentPayloadBytes / 4U;  // 120
                constexpr uint32_t kStrideI32 = kFragmentBytes / 4U;       // 128
                constexpr uint32_t kTailI32 = kRawTailDataBytes / 4U;      // 112
                for (uint32_t f = 0U; f < kRawFullFragments; ++f) {
                    AscendC::Adds(dst32[f * kStrideI32], src32[f * kFragI32], int32_t(0), kFragI32);
                }
                AscendC::Adds(dst32[kRawFullFragments * kStrideI32],
                              src32[kRawFullFragments * kFragI32], int32_t(0), kTailI32);
                AscendC::PipeBarrier<PIPE_V>();
                }
                const WireHeader ph{kWireVersion, s, t, expected, kKindPartialBf16, 0U, 0U, 0U};
                WriteWireHeader(partial[kRawHeaderPhysical], ph);
                if constexpr (kPipelined) partialPipe.Send(i, sourceBase + mem.FinalPartialOffset(t), kRawWireBytes);
                else {
                    u16::Sync<AscendC::HardEvent::V_MTE3>();
                    u16::Sync<AscendC::HardEvent::S_MTE3>();
                    CopyOutGm(sourceBase + mem.FinalPartialOffset(t), partial, kRawWireBytes);
                    u16::Sync<AscendC::HardEvent::MTE3_V>();
                    u16::Sync<AscendC::HardEvent::MTE3_S>();
                }
            }
        } else {
            // V0 or below threshold; shared slots must be free of Vector consumers.
            if constexpr (kPipelined) rawPipe.Drain();
            uint32_t seen = 0U;
            while (seen != expected) {
                const uint32_t remaining = expected & ~seen;
                const uint32_t ready = (kBatchProbe || kPipelined) ? ProbeTokenPacketsReady(local + mem.RelayRawOffset(t, 0U), remaining,
                    0U, 0U, w[L::batchFlagSample], w[L::batchFlagMask], epoch) : 0U;
                if constexpr (kPipelined) relayPipe.Begin(local + mem.RelayRawOffset(t, 0U), ready & remaining);
                for (uint32_t ri = 0U; ri < (kPipelined ? relayPipe.Count() : kTopK); ++ri) {
                    const uint32_t k = kPipelined ? relayPipe.Key(ri) : ri;
                    if (((remaining >> k) & 1U) == 0U) continue;
                    const uint64_t addr = local + mem.RelayRawOffset(t, k);
                    if constexpr (kBatchProbe || kPipelined) {
                    if (!(ready & (1U << k))) continue;
                } else if (!ProbeRawPacketReady(addr, w[L::flagSample], w[L::flagMask], epoch)) continue;

                    const auto payload = kPipelined ? relayPipe.Wait(ri) : w[L::recvRaw];
                    if constexpr (!kPipelined) ReadGmSync(addr, payload, kRawWireBytes);
                    const WireHeader h = ReadWireHeader(payload[kRawHeaderPhysical]);
                    EP_DEVICE_ASSERT(ValidWireHeader(h, s, t, (1U << k), kKindRawBf16));
                    if constexpr (kPipelined) relayPipe.Forward(ri, sourceBase + mem.FinalRawOffset(t, k));
                    else WriteGmSync(sourceBase + mem.FinalRawOffset(t, k), payload, kRawWireBytes);
                    seen |= (1U << k);
                }
            }
        }
    }

    if constexpr (kPipelined) { rawPipe.Finish(); relayPipe.Finish(); partialPipe.Finish(); }
    u16::Sync<AscendC::HardEvent::MTE3_S>();
}

}  // namespace deep_ep::ubx_combine_ep16
