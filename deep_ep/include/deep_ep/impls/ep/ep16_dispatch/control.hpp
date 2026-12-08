// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// 发布和中转计数帧，等待完整 epoch 后构建控制快照。
#pragma once
#include <deep_ep/impls/ep/ep16_dispatch/sync.hpp>
#include <deep_ep/impls/ep/ep16_dispatch/metadata.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
namespace deep_ep::ep16_dispatch {
// Vector readers use 64 route lanes. Pad only UB, never the caller's GM.
__aicore__ inline void ReadRoutes(uint64_t address, const AscendC::LocalTensor<uint8_t>& w, uint32_t bs)
{
    if (bs % 8U) {
        AscendC::Duplicate(w.ReinterpretCast<uint32_t>(), UINT32_MAX, uint32_t(Align(bs * 32U, 256U)) / 4U);
        Sync<AscendC::HardEvent::V_MTE2>();
    }
    ReadGm(address, w, bs * 32U);
}

__aicore__ inline void CopyFlagBlocks(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t count,
                                      uint32_t bytes, uint32_t gmGap, uint32_t ubGap)
{
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), (count - 1U) * (bytes + gmGap) + bytes);
    AscendC::DataCopyPad(ub, gm, AscendC::DataCopyExtParams{uint16_t(count), bytes, gmGap, ubGap, 0U},
                         AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
}

__aicore__ inline bool TryPacketFlags(uint64_t slot, uint32_t count, const AscendC::LocalTensor<uint8_t>& scratch,
                                      VectorEpoch& epoch)
{
    const uint32_t words = count * 8U, lanes = (words + 63U) & ~63U;
    const auto flags = scratch.ReinterpretCast<uint32_t>();
    const uint32_t maskOffset = lanes * 4U > 512U ? uint32_t(Align(lanes * 4U, 256U)) : 512U;
    const uint32_t gatherOffset = maskOffset + uint32_t(Align(lanes / 8U, 256U));
    const auto mask = scratch[maskOffset];
    AscendC::Duplicate(flags, uint32_t(0), lanes);
    Sync<AscendC::HardEvent::V_MTE2>();
    CopyFlagBlocks(slot + 480U, scratch, count, 32U, 480U, 0U);
    Sync<AscendC::HardEvent::MTE2_V>();
    epoch.Match(mask, flags, lanes);
    AscendC::PipeBarrier<PIPE_V>();
    uint64_t ready = 0U;
    AscendC::GatherMask(scratch[gatherOffset].ReinterpretCast<uint32_t>(), flags, mask.ReinterpretCast<uint32_t>(),
                        true, words, AscendC::GatherMaskParams{1U, 1U, 8U, 0U}, ready);
    Sync<AscendC::HardEvent::V_S>();
    return ready == words;
}

__aicore__ inline void WaitPacketFlags(uint64_t slot, uint32_t count, const AscendC::LocalTensor<uint8_t>& scratch,
                                       VectorEpoch& epoch)
{
    const uint32_t words = count * 8U, lanes = (words + 63U) & ~63U;
    const auto flags = scratch.ReinterpretCast<uint32_t>();
    const uint32_t maskOffset = lanes * 4U > 512U ? uint32_t(Align(lanes * 4U, 256U)) : 512U;
    const uint32_t gatherOffset = maskOffset + uint32_t(Align(lanes / 8U, 256U));
    const auto mask = scratch[maskOffset];
    AscendC::Duplicate(flags, uint32_t(0), lanes);
    for (;;) {
        Sync<AscendC::HardEvent::V_MTE2>();
        CopyFlagBlocks(slot + 480U, scratch, count, 32U, 480U, 0U);
        Sync<AscendC::HardEvent::MTE2_V>();
        epoch.Match(mask, flags, lanes);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t ready = 0U;
        AscendC::GatherMask(scratch[gatherOffset].ReinterpretCast<uint32_t>(), flags, mask.ReinterpretCast<uint32_t>(),
                            true, words, AscendC::GatherMaskParams{1U, 1U, 8U, 0U}, ready);
        Sync<AscendC::HardEvent::V_S>();
        if (ready == words) return;
    }
}
__simd_callee__ inline void RelayExpertRank(AscendC::MicroAPI::RegTensor<uint32_t>& rank,
                                            AscendC::MicroAPI::RegTensor<uint32_t>& expert,
                                            AscendC::MicroAPI::MaskReg& valid)
{
    namespace R = AscendC::MicroAPI;
    static_assert(kExpertsPerRank == 12U || kExpertsPerRank == 24U, "send expert quotient");
    R::Muls(rank, expert, 683U, valid);
    R::ShiftRights(rank, rank, int16_t(kExpertsPerRank == 24U ? 14 : 13), valid);
}

__aicore__ inline void BuildRelayBitmap(const AscendC::LocalTensor<uint8_t>& routes, uint32_t bs, uint32_t source,
                                        const AscendC::LocalTensor<uint8_t>& bitmap)
{
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(routes.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(bitmap.GetPhyAddr());
    __VEC_SCOPE__
    {
        namespace R = AscendC::MicroAPI;
        auto all = R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;
        R::RegTensor<uint32_t> expert, rank, group, bit, two, zero, one, relay, index, offset, part, token, weights,
            doubled, weighted, sum, broadcast, word, destination, wrap;
        R::MaskReg valid, crossBit, crossGroup, match, tokens, first, weightMask;
        R::Arange(lane, 0);
        R::Duplicate(zero, 0U);
        R::Duplicate(one, 1U);
        R::Duplicate(two, 2U);
        R::Duplicate(wrap, 7U);
        R::Duplicate(weights, 1U);
        R::Compares<int32_t, AscendC::CMPMODE::LT>(tokens, lane, 8, all);
        R::Compares<int32_t, AscendC::CMPMODE::LT>(first, lane, 1, all);
        // Eight active lanes carry powers of two; no UB lookup table is needed.
        for (uint16_t b = 1U; b < 8U; ++b) {
            R::Compares<int32_t, AscendC::CMPMODE::GE>(weightMask, lane, int32_t(b), tokens);
            R::Muls(doubled, weights, 2U, all);
            R::Select(weights, doubled, weights, weightMask);
        }
        R::And(index, reinterpret_cast<R::RegTensor<uint32_t>&>(lane), wrap, all);
        R::ShiftLefts(index, index, int16_t(3), all);
        for (uint16_t w = 0U; w < (bs + 31U) / 32U; ++w) {
            R::Duplicate(word, 0U);
            for (uint16_t batch = 0U; batch < 4U; ++batch) {
                if (uint32_t(w) * 32U + uint32_t(batch) * 8U < bs) {
                    const uint32_t remaining = bs - uint32_t(w) * 32U - uint32_t(batch) * 8U;
                    R::Compares<int32_t, AscendC::CMPMODE::LT>(tokens, lane, int32_t(remaining < 8U ? remaining : 8U),
                                                               all);
                    R::DataCopy(expert, input + uint32_t(w) * 256U + uint32_t(batch) * 64U);
                    R::Compares<uint32_t, AscendC::CMPMODE::LT>(valid, expert, 384U, all);
                    RelayExpertRank(rank, expert, all);
                    R::And(bit, rank, two, all);
                    R::ShiftRights(group, rank, int16_t(2), all);
                    R::Compares<uint32_t, AscendC::CMPMODE::NE>(crossBit, bit, source & 2U, valid);
                    R::Compares<uint32_t, AscendC::CMPMODE::NE>(crossGroup, group, source / 4U, valid);
                    R::And(match, crossBit, crossGroup, all);
                    R::Select(relay, one, zero, match);
                    R::Duplicate(token, 0U);
                    for (uint16_t k = 0U; k < 8U; ++k) {
                        R::Adds(offset, index, uint32_t(k), all);
                        R::Gather(part, relay, offset);
                        R::Or(token, token, part, all);
                    }
                    R::Compares<uint32_t, AscendC::CMPMODE::NE>(match, token, 0U, tokens);
                    R::Select(weighted, weights, zero, match);
                    R::ReduceSum(sum, weighted, tokens);
                    R::Duplicate(broadcast, sum, all);
                    R::ShiftLefts(broadcast, broadcast, int16_t(batch * 8U), all);
                    R::Or(word, word, broadcast, all);
                }
            }
            R::Duplicate(destination, uint32_t(w));
            R::DataCopyScatter(output, word, destination, first);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void CountExpertHits(const AscendC::LocalTensor<uint8_t>& w, uint32_t bs, uint32_t target,
                                       const AscendC::LocalTensor<uint8_t>& body)
{
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(w.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(body.GetPhyAddr());
    const uint32_t lo = target * 24U;
    __VEC_SCOPE__
    {
        namespace R = AscendC::MicroAPI;
        auto all = R::CreateMask<uint32_t>();
        R::RegTensor<uint32_t> expert, local, invalid, counts;
        R::RegTensor<uint16_t> histogram, packed16;
        R::RegTensor<uint8_t> packed8;
        R::MaskReg lower, upper, match, valid;
        R::RegTensor<int32_t> lane;
        R::Arange(lane, 0);
        R::Compares<int32_t, AscendC::CMPMODE::LT>(valid, lane, 24, all);
        uint32_t n = 64U;
        auto packedMask = R::UpdateMask<uint8_t>(n);
        R::Duplicate(histogram, uint16_t(0));
        R::Duplicate(invalid, 255U);
        for (uint16_t batch = 0U; batch < (bs + 7U) / 8U; ++batch) {
            R::DataCopy(expert, input + batch * 64U);
            R::Compares<uint32_t, AscendC::CMPMODE::GE>(lower, expert, lo, all);
            R::Compares<uint32_t, AscendC::CMPMODE::LT>(upper, expert, lo + 24U, all);
            R::And(match, lower, upper, all);
            R::Adds(local, expert, 0U - lo, all);
            R::Select(local, local, invalid, match);
            R::Pack(packed16, local);
            R::Pack(packed8, packed16);
            R::Histograms<uint8_t, uint16_t, R::HistogramsBinType::BIN0, R::HistogramsType::FREQUENCY>(
                histogram, packed8, packedMask);
        }
        R::UnPack(counts, histogram);
        R::DataCopy(output, counts, valid);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Sample only flags until all sources published; acquire the full snapshot
// afterwards so an early body read cannot be accepted with a later flag read.
__aicore__ inline void WaitCounts(uint64_t address, const AscendC::LocalTensor<uint8_t>& snapshot,
                                  const AscendC::LocalTensor<uint8_t>& scratch, VectorEpoch& epoch)
{
    const auto flags = scratch.ReinterpretCast<uint32_t>();
    for (;;) {
        Sync<AscendC::HardEvent::V_MTE2>();
        CopyFlagBlocks(address + 480U, scratch, 16U, 32U, 480U, 0U);
        Sync<AscendC::HardEvent::MTE2_V>();
        epoch.Match(scratch[512U], flags, 128U);
        AscendC::PipeBarrier<PIPE_V>();
        Sync<AscendC::HardEvent::V_S>();
        const auto mask = scratch[512U].ReinterpretCast<uint64_t>();
        if (mask.GetValue(0U) == UINT64_MAX && mask.GetValue(1U) == UINT64_MAX) break;
    }
    ReadGm(address, snapshot, 8192U);
    Sync<AscendC::HardEvent::S_V>();
}
template <bool Dedup>
__aicore__ inline void PublishCounts(DispatchContext& ctx, uint32_t core, const BankLayout& mem,
                                     const AscendC::LocalTensor<uint8_t>& w, VectorEpoch& epoch)
{
    const uint32_t rank = ctx.view.rank, target = core - 24U, paired = rank ^ 2U;
    constexpr uint32_t frameOffset = kSenderMemory.counts;
    constexpr uint32_t maskOffset = frameOffset + 512U, weightOffset = maskOffset + 32U;
    static_assert(weightOffset + 256U <= ReceiverWorkspace::bytes);
    const auto frame = w[frameOffset];
    ReadRoutes(uint64_t(ctx.expert_ids), w, mem.bs);
    Sync<AscendC::HardEvent::S_V>();
    AscendC::Duplicate(frame.ReinterpretCast<uint32_t>(), uint32_t(0), 128U);
    AscendC::PipeBarrier<PIPE_V>();
    CountExpertHits(w, mem.bs, target, frame);
    if (target == paired) {
        BuildRelayBitmap(w, mem.bs, rank, frame[96U]);
    }
    epoch.Copy(frame[480U].ReinterpretCast<uint32_t>(), 8U);
    // Counts, mirror bitmap and epoch are produced in Vector.
    Sync<AscendC::HardEvent::V_MTE3>();
    const bool cross = wire::TwoHop(rank, target);
    const uint64_t address =
        cross ? uint64_t(ctx.view.peer_ptr(paired)) + mem.countRelay + wire::RelayIndex(rank, target) * 512U
              : uint64_t(ctx.view.peer_ptr(target)) + mem.countRecv + rank * 512U;
    // Issue remote count frame first to keep the peer critical path unaffected by local plan write.
    CopyOutGm(address, frame, 512U);
    Sync<AscendC::HardEvent::MTE3_S>();
    for (uint32_t first = target * 8U; first < mem.bs; first += 16U * 8U) {
        Sync<AscendC::HardEvent::V_S>();
        const auto routes = w.ReinterpretCast<uint32_t>();
        const auto out = w[maskOffset].ReinterpretCast<uint32_t>();
        const auto weights = w[weightOffset].ReinterpretCast<uint32_t>();
        const uint32_t count = mem.bs - first < 8U ? mem.bs - first : 8U;
        ReadGm(uint64_t(ctx.expert_scales) + uint64_t(first) * 32U, w[weightOffset], count * 32U);
        for (uint32_t i = 0U; i < count; ++i) {
            uint32_t experts[8], weightBits[8], mask;
            for (uint32_t k = 0U; k < 8U; ++k) {
                experts[k] = routes.GetValue((first + i) * 8U + k);
                weightBits[k] = weights.GetValue(i * 8U + k);
            }
            const bool valid = metadata::BuildSourceTables(Dedup, rank, experts, weightBits, mask, weightBits);
            EP_DEVICE_ASSERT(valid);
            out.SetValue(i, mask);
            for (uint32_t k = 0U; k < 8U; ++k) weights.SetValue(i * 8U + k, weightBits[k]);
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        CopyOutGm(uint64_t(ctx.source_mask) + uint64_t(first) * 4U, w[maskOffset], count * 4U);
        CopyOutGm(uint64_t(ctx.source_weights) + uint64_t(first) * 32U, w[weightOffset], count * 32U);
        Sync<AscendC::HardEvent::MTE3_S>();
    }
}
__aicore__ inline void ForwardCounts(DispatchContext& ctx, uint32_t core, const BankLayout& mem,
                                     const AscendC::LocalTensor<uint8_t>& w, VectorEpoch& epoch)
{
    const uint32_t index = core - 40U, paired = ctx.view.rank ^ 2U;
    const uint64_t incoming = uint64_t(ctx.view.local_ptr()) + mem.countRelay + index * 512U;
    WaitPacketFlags(incoming, 1U, w[8192U], epoch);
    ReadGm(incoming, w, 512U);
    WriteGm(uint64_t(ctx.view.peer_ptr(wire::TwoHopTargetRank(paired, index))) + mem.countRecv + paired * 512U, w,
            512U);
}

}  // namespace deep_ep::ep16_dispatch
