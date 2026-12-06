// Four-slot Endpoint sender. Scalar headers and MTE2 data occupy disjoint ranges.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_io.hpp>

namespace deep_ep::ubx_combine_ep16 {
__aicore__ inline void SendEndpointRows4(
    const CombineContext& ctx, const CombineBankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& w, WorkRange range, u16::VectorEpoch& epoch) {
    using L = EndpointUbLayout;
    if (range.count == 0U) return;
    int32_t reuseLoad[4], reuseHeader[4], loaded[4];
    for (uint32_t slot = 0U; slot < 4U; ++slot) {
        InitRawWireSlotFlags(w[L::SendSlot(slot)], epoch);
        reuseLoad[slot] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        reuseHeader[slot] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_S>();
        loaded[slot] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
    }
    u16::Sync<AscendC::HardEvent::V_MTE2>();
    u16::Sync<AscendC::HardEvent::V_S>();
    u16::Sync<AscendC::HardEvent::V_MTE3>();
    uint32_t pending = 0U, issued = 0U;
    for (uint32_t base = 0U; base < range.count; base += L::rowMetaBatchRows) {
        const uint32_t left = range.count - base;
        const uint32_t batch = left < L::rowMetaBatchRows ? left : L::rowMetaBatchRows;
        ReadGmSync(uint64_t(ctx.ubx_row_meta) + uint64_t(range.begin + base) * sizeof(u16::zero::RowMeta),
                   w[L::rowMetaBatch], batch * sizeof(u16::zero::RowMeta));
        for (uint32_t begin = 0U; begin < batch; begin += 4U) {
            const uint32_t count = batch - begin < 4U ? batch - begin : 4U;
            uint64_t destinations[4];
            for (uint32_t i = 0U; i < count; ++i) {
                const uint32_t slot = (issued + i) & 3U;
                if (pending & (1U << slot)) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuseLoad[slot]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(reuseHeader[slot]);
                    pending &= ~(1U << slot);
                }
                const auto words = w[L::rowMetaBatch + (begin + i) * 32U].ReinterpretCast<uint32_t>();
                const u16::zero::RowMeta meta{words.GetValue(0U), words.GetValue(1U), words.GetValue(2U),
                    words.GetValue(3U), words.GetValue(4U), {words.GetValue(5U), words.GetValue(6U), words.GetValue(7U)}};
                EP_DEVICE_ASSERT(ValidRowMeta(meta, ctx.bs, ctx.rank));
                const bool pair = u16::zero::UsesPairPath(meta.source_rank, ctx.rank);
                const uint32_t target = pair ? meta.source_rank ^ u16::kRelayPairedRankBit : meta.source_rank;
                destinations[i] = ctx.peer_bases[target] + (pair ? mem.RelayRawOffset(meta.token_id, meta.topk_slot)
                                                                : mem.FinalRawOffset(meta.token_id, meta.topk_slot));
                const auto wire = w[L::SendSlot(slot)];
                WriteWireHeader(wire[kRawHeaderPhysical], WireHeader{kWireVersion, meta.source_rank,
                    meta.token_id, 1U << meta.topk_slot, kKindRawBf16, meta.weight_bits, 0U, 0U});
                LoadExpertRowIntoRawWireSlot(uint64_t(ctx.expert_out) + uint64_t(range.begin + base + begin + i) * kRawDataBytes, wire);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loaded[slot]);
            }
            // One publication fence for all headers in this wave.
            u16::Sync<AscendC::HardEvent::S_MTE3>();
            for (uint32_t i = 0U; i < count; ++i) {
                const uint32_t slot = (issued + i) & 3U;
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loaded[slot]);
                CopyOutGm(destinations[i], w[L::SendSlot(slot)], kRawWireBytes);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(reuseLoad[slot]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(reuseHeader[slot]);
                pending |= 1U << slot;
            }
            issued += count;
        }
    }
    for (uint32_t slot = 0U; slot < 4U; ++slot) {
        if (pending & (1U << slot)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuseLoad[slot]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(reuseHeader[slot]);
        }
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(reuseLoad[slot]);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_S>(reuseHeader[slot]);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loaded[slot]);
    }
}
}  // namespace deep_ep::ubx_combine_ep16
