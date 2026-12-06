// EP16 MTE Combine Endpoint cores (0..23): Phase 1 pipelined raw send + Phase 2 final incremental reduce.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_io.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_send.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_pipeline.hpp>

namespace deep_ep::ubx_combine_ep16 {

template <uint32_t kMode>
__aicore__ inline void RunEndpoint(
    const CombineContext& ctx,
    const CombineBankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& w,
    u16::VectorEpoch& epoch) {
    using L = EndpointUbLayout;
    const uint64_t local = ctx.peer_bases[ctx.rank];

    // --- Phase 1: Send owned expert output rows (read actual local_rows from device send_counts[383]) ---
    ReadGmSync(uint64_t(ctx.send_counts) + uint64_t(kExperts - 1U) * sizeof(uint32_t), w[L::scalarScratch], sizeof(uint32_t));
    const uint32_t localRows = w[L::scalarScratch].ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(localRows <= ctx.capacity_rows);
    EP_DEVICE_ASSERT(localRows == 0U || ctx.expert_out != nullptr);

    const WorkRange rowRange = SplitRange(localRows, ctx.core, kEndpointCores);
    if constexpr (kPipelined) {
        SendEndpointRows4(ctx, mem, w, rowRange, epoch);
    } else if (rowRange.count > 0U) {
        InitRawWireSlotFlags(w[L::sendSlot0], epoch);
        InitRawWireSlotFlags(w[L::sendSlot1], epoch);
        AscendC::PipeBarrier<PIPE_V>();
        u16::Sync<AscendC::HardEvent::V_MTE2>();
        u16::Sync<AscendC::HardEvent::V_S>();
        u16::Sync<AscendC::HardEvent::V_MTE3>();

        int32_t reuseMte2[2] = {
            GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>(),
            GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>(),
        };
        int32_t reuseScalar[2] = {
            GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_S>(),
            GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_S>(),
        };
        int32_t loadReady[2] = {
            GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>(),
            GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>(),
        };
        uint32_t pendingMask = 0U;
        uint32_t issued = 0U;

        for (uint32_t base = 0U; base < rowRange.count; base += L::rowMetaBatchRows) {
            const uint32_t batchCount =
                (rowRange.count - base) < L::rowMetaBatchRows ? (rowRange.count - base) : L::rowMetaBatchRows;
            ReadGmSync(uint64_t(ctx.ubx_row_meta) + uint64_t(rowRange.begin + base) * sizeof(u16::zero::RowMeta),
                       w[L::rowMetaBatch], batchCount * sizeof(u16::zero::RowMeta));

            for (uint32_t j = 0U; j < batchCount; ++j) {
                const uint32_t row = rowRange.begin + base + j;
                u16::zero::RowMeta meta{};
                auto* metaDst = reinterpret_cast<uint32_t*>(&meta);
                const auto metaSrc = w[L::rowMetaBatch + j * sizeof(u16::zero::RowMeta)].ReinterpretCast<uint32_t>();
                for (uint32_t word = 0U; word < 8U; ++word) metaDst[word] = metaSrc.GetValue(word);
                EP_DEVICE_ASSERT(ValidRowMeta(meta, ctx.bs, ctx.rank));

                const uint32_t s = meta.source_rank;
                const uint32_t t = meta.token_id;
                const uint32_t k = meta.topk_slot;
                const uint32_t p = s ^ u16::kRelayPairedRankBit;
                const bool usePair = u16::zero::UsesPairPath(s, ctx.rank);
                const uint32_t target = usePair ? p : s;
                const uint64_t dstAddr =
                    ctx.peer_bases[target] + (usePair ? mem.RelayRawOffset(t, k) : mem.FinalRawOffset(t, k));

                const uint32_t slot = issued & 1U;
                if (pendingMask & (1U << slot)) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuseMte2[slot]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(reuseScalar[slot]);
                    pendingMask &= ~(1U << slot);
                }

                const uint32_t slotOff = slot == 0U ? L::sendSlot0 : L::sendSlot1;
                const auto wireSlot = w[slotOff];
                LoadExpertRowIntoRawWireSlot(uint64_t(ctx.expert_out) + uint64_t(row) * kRawDataBytes, wireSlot);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);

                const WireHeader header{
                    kWireVersion, s, t, (1U << k), kKindRawBf16, meta.weight_bits, 0U, 0U};
                WriteWireHeader(wireSlot[kRawHeaderPhysical], header);
                u16::Sync<AscendC::HardEvent::S_MTE3>();

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
                CopyOutGm(dstAddr, wireSlot, kRawWireBytes);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(reuseMte2[slot]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(reuseScalar[slot]);
                pendingMask |= (1U << slot);
                ++issued;
            }
        }

        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (pendingMask & (1U << slot)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuseMte2[slot]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(reuseScalar[slot]);
            }
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(reuseMte2[slot]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_S>(reuseScalar[slot]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
        }
        u16::Sync<AscendC::HardEvent::MTE3_S>();
    }

    // --- Phase 2: Final receive & incremental FP32 weighted reduction for owned source tokens ---
    const WorkRange tokenRange = SplitRange(ctx.bs, ctx.core, kEndpointCores);
    if (tokenRange.count == 0U) return;

    ReadGmSync(uint64_t(ctx.ubx_source_plan), w[L::planBuf], ctx.bs * sizeof(uint32_t));
    const auto plans = w[L::planBuf].ReinterpretCast<uint32_t>();
    const auto accFp32 = w[L::accFp32].ReinterpretCast<float>();
    const auto convFp32 = w[L::convFp32].ReinterpretCast<float>();
    const auto recvPartialFp32 = w[L::recvPartial].ReinterpretCast<float>();

    RawReducePipeline rawPipe(w, L::recvRaw, L::recvRaw1);
    VectorSendPipeline<false> outputPipe(w, L::outBf16, L::outBf161);
    if constexpr (kPipelined) { rawPipe.Init(); outputPipe.Init(); }
    for (uint32_t i = 0U; i < tokenRange.count; ++i) {
        const auto output = kPipelined ? outputPipe.Acquire(i) : w[L::outBf16];
        const auto outBf16 = output.ReinterpretCast<bfloat16_t>();
        const uint32_t t = tokenRange.begin + i;
        const uint32_t planWord = plans.GetValue(t);
        const uint32_t validMask = planWord & 0xFFU;
        const uint32_t pairMask = (planWord >> 8U) & 0xFFU;
        EP_DEVICE_ASSERT((pairMask & ~validMask) == 0U);

        if (validMask == 0U) {
            AscendC::Duplicate(output.ReinterpretCast<uint32_t>(), uint32_t(0U), kHidden / 2U);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (kPipelined) outputPipe.Send(i, uint64_t(ctx.y_out) + uint64_t(t) * kRawDataBytes, kRawDataBytes);
            else {
                u16::Sync<AscendC::HardEvent::V_MTE3>();
                CopyOutGm(uint64_t(ctx.y_out) + uint64_t(t) * kRawDataBytes, output, kRawDataBytes);
                u16::Sync<AscendC::HardEvent::MTE3_V>();
            }
            continue;
        }

        const bool hasPartial = ShouldReducePair(kMode, pairMask);
        const uint32_t rawExpected = hasPartial ? (validMask & ~pairMask) : validMask;
        uint32_t seenRaw = 0U;
        bool seenPartial = false;
        uint32_t consumedMask = 0U;
        bool anyContrib = false;

        while (seenRaw != rawExpected || (hasPartial && !seenPartial)) {
            const uint32_t remainingRaw = rawExpected & ~seenRaw;
            const uint32_t ready = (kBatchProbe || kPipelined) ? ProbeTokenPacketsReady(local + mem.FinalRawOffset(t, 0U), remainingRaw,
                hasPartial && !seenPartial ? local + mem.FinalPartialOffset(t) : 0U,
                kMode == kModePairFp32 ? kPartialFp32Fragments : kRawFragments,
                w[L::batchFlagSample], w[L::batchFlagMask], epoch) : 0U;
            if constexpr (kPipelined) rawPipe.Begin(local + mem.FinalRawOffset(t, 0U), ready & remainingRaw);
            for (uint32_t ri = 0U; ri < (kPipelined ? rawPipe.Count() : kTopK); ++ri) {
                const uint32_t k = kPipelined ? rawPipe.Key(ri) : ri;
                if (((remainingRaw >> k) & 1U) == 0U) continue;
                const uint64_t addr = local + mem.FinalRawOffset(t, k);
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
                EP_DEVICE_ASSERT(ValidWireHeader(h, ctx.rank, t, (1U << k), kKindRawBf16));
                EP_DEVICE_ASSERT((consumedMask & (1U << k)) == 0U);

                AccumulateWeightedBf16(accFp32, convFp32, payload.ReinterpretCast<bfloat16_t>(), BitsToFloat(h.weight_bits), !anyContrib);
                if constexpr (kPipelined) rawPipe.Retire(ri);
                seenRaw |= (1U << k);
                consumedMask |= (1U << k);
                anyContrib = true;
            }

            if (hasPartial && !seenPartial) {
                const uint64_t pAddr = local + mem.FinalPartialOffset(t);
                if constexpr (kMode == kModePairFp32) {
                    if ((kBatchProbe || kPipelined) ? (ready & (1U << kTopK)) : ProbePartialFp32PacketReady(pAddr, w[L::flagSample], w[L::flagMask], epoch)) {
                        u16::Sync<AscendC::HardEvent::V_MTE2>();
                        LoadStrippedPartialFp32Payload(pAddr, w[L::recvPartial]);
                        u16::Sync<AscendC::HardEvent::MTE2_S>();
                        u16::Sync<AscendC::HardEvent::MTE2_V>();

                        const WireHeader h = ReadWireHeader(w[L::recvPartial + kPartialFp32HeaderUbOffset]);
                        EP_DEVICE_ASSERT(ValidWireHeader(h, ctx.rank, t, pairMask, kKindPartialFp32));
                        EP_DEVICE_ASSERT((consumedMask & pairMask) == 0U);

                        AccumulatePartialFp32(accFp32, recvPartialFp32, !anyContrib);
                        seenPartial = true;
                        consumedMask |= pairMask;
                        anyContrib = true;
                    }
                } else if constexpr (kMode == kModePairBf16) {
                    if ((kBatchProbe || kPipelined) ? (ready & (1U << kTopK)) : ProbeRawPacketReady(pAddr, w[L::flagSample], w[L::flagMask], epoch)) {
                        u16::Sync<AscendC::HardEvent::V_MTE2>();
                        LoadStrippedRawPayload(pAddr, w[L::recvPartial]);
                        u16::Sync<AscendC::HardEvent::MTE2_S>();
                        u16::Sync<AscendC::HardEvent::MTE2_V>();

                        const WireHeader h = ReadWireHeader(w[L::recvPartial + kRawHeaderUbOffset]);
                        EP_DEVICE_ASSERT(ValidWireHeader(h, ctx.rank, t, pairMask, kKindPartialBf16));
                        EP_DEVICE_ASSERT((consumedMask & pairMask) == 0U);

                        AccumulateWeightedBf16(accFp32, convFp32, w[L::recvPartial].ReinterpretCast<bfloat16_t>(), 1.0f, !anyContrib);
                        seenPartial = true;
                        consumedMask |= pairMask;
                        anyContrib = true;
                    }
                }
            }
        }

        EP_DEVICE_ASSERT(consumedMask == validMask);
        AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, kHidden);
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (kPipelined) outputPipe.Send(i, uint64_t(ctx.y_out) + uint64_t(t) * kRawDataBytes, kRawDataBytes);
        else {
            u16::Sync<AscendC::HardEvent::V_MTE3>();
            CopyOutGm(uint64_t(ctx.y_out) + uint64_t(t) * kRawDataBytes, output, kRawDataBytes);
            u16::Sync<AscendC::HardEvent::MTE3_V>();
        }
    }

    if constexpr (kPipelined) { rawPipe.Finish(); outputPipe.Finish(); }
    u16::Sync<AscendC::HardEvent::MTE3_S>();
}

}  // namespace deep_ep::ubx_combine_ep16
