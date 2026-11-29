// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：各发送核在本核 UB 生成同一目标组的完整合包表，用寄存器计算包头与长度。 */
#ifndef DEEPEP_UBX_NATIVE_VECTOR_SENDER_PLAN_H
#define DEEPEP_UBX_NATIVE_VECTOR_SENDER_PLAN_H
#include <kernel_operator.h>
#include <deep_ep/impls/ep/ubx_native/sender_plan.h>
#include <deep_ep/impls/ep/ubx_native/vector_packet_shape.h>
#include <deep_ep/impls/ep/ubx_native/sync.hpp>

namespace deep_ep { namespace ubx_native {
constexpr uint32_t kRouteMaskBytes = kMaxBs * kTopK / 8U;
constexpr uint32_t kSenderHitWordsOffset = 4U * kRouteMaskBytes;
constexpr uint32_t kSenderCandidatesOffset = kSenderHitWordsOffset + kMaxBs * sizeof(uint32_t);
constexpr uint32_t kVectorPlanBytes = kSenderCandidatesOffset + kMaxBs * sizeof(SendTask);
constexpr uint32_t kNoPacketField = kMaxBs;
constexpr uint32_t kFullRouteBytes = kMaxBs * kTopK * 4U;

// 调用前 MTE2/S -> V；命中掩码由后续Vector规划消费，不在Scalar读取。
__aicore__ inline void CompareRouteMasks(uint32_t paddedTokens, uint32_t firstRank, uint32_t rankCount,
    const AscendC::LocalTensor<uint32_t>& routes,
    const AscendC::LocalTensor<uint8_t>& scratch)
{
    const auto lower = scratch, upper = scratch[kRouteMaskBytes];
    const auto hit = scratch[2U * kRouteMaskBytes];
    const uint32_t count = paddedTokens * kTopK;
    AscendC::Compares(lower, routes, firstRank * kExpertsPerRank, AscendC::CMPMODE::GE, count);
    AscendC::Compares(upper, routes, (firstRank + rankCount) * kExpertsPerRank, AscendC::CMPMODE::LT, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(hit.ReinterpretCast<uint16_t>(), lower.ReinterpretCast<uint16_t>(),
        upper.ReinterpretCast<uint16_t>(), static_cast<int32_t>(paddedTokens / 2U));
    AscendC::PipeBarrier<PIPE_V>();
}

// 每个有效包头写两个相邻候选字段，非包头写 sentinel，随后稳定压紧。
template <uint16_t Lanes, bool SaveCarry = false>
__simd_callee__ inline void StoreSenderPacketCandidates(__ubuf__ uint32_t* output, uint32_t blockStart,
    AscendC::Reg::RegTensor<uint32_t>& hit, AscendC::Reg::RegTensor<uint32_t>& nextBlockHead,
    AscendC::Reg::RegTensor<uint32_t>& carry) {
    namespace R = AscendC::Reg;
    R::RegTensor<int32_t> lanes;
    R::RegTensor<uint32_t> head, extra, token, length, index, sentinel;
    R::MaskReg valid, keep;
    auto all = R::CreateMask<uint32_t>();
    R::Arange(lanes, 0);
    auto& lane = reinterpret_cast<R::RegTensor<uint32_t>&>(lanes);
    BuildPacketShape<Lanes, SaveCarry>(blockStart, lane, hit, nextBlockHead, carry, head, extra);
    R::Compares<uint32_t, AscendC::CMPMODE::LT>(valid, lane, uint32_t(Lanes), all);
    R::Compares<uint32_t, AscendC::CMPMODE::NE>(keep, head, 0U, valid);
    R::Duplicate(sentinel, kNoPacketField);
    R::Adds(token, lane, blockStart, valid);
    R::Adds(length, extra, 1U, valid);
    R::Select(token, token, sentinel, keep);
    R::Select(length, length, sentinel, keep);
    R::ShiftLefts(index, lane, int16_t(1), valid);
    R::DataCopyScatter(output, token, index, valid);
    R::DataCopyScatter(output + 1U, length, index, valid);
}

__aicore__ inline void PackFullMasks(uint32_t bs,
    const AscendC::LocalTensor<uint8_t>& scratch,
    const AscendC::LocalTensor<uint32_t>& records, uint32_t& count) {
    const auto expanded = scratch[kSenderHitWordsOffset].ReinterpretCast<uint32_t>();
    const auto candidates = scratch[kSenderCandidatesOffset].ReinterpretCast<uint32_t>();
    AscendC::Cast(expanded, scratch[2U * kRouteMaskBytes], AscendC::RoundMode::CAST_NONE, bs);
    AscendC::PipeBarrier<PIPE_V>();
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(expanded.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(candidates.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R = AscendC::Reg;
        constexpr uint16_t lanes = register_scan::kLanes;
        R::RegTensor<uint32_t> hit, zero, carry, upper, upperHead;
        R::Duplicate(zero, 0U);
        R::Duplicate(carry, 0U);
        R::DataCopy(hit, input);
        if (bs == 32U) {
            StoreSenderPacketCandidates<32U>(output, 0U, hit, zero, carry);
        } else if (bs == kMaxBs) {
            R::DataCopy(upper, input + lanes);
            R::Gather(upperHead, upper, zero);
            StoreSenderPacketCandidates<lanes, true>(output, 0U, hit, upperHead, carry);
            StoreSenderPacketCandidates<lanes>(output + 2U * lanes, lanes, upper, zero, carry);
        } else {
            StoreSenderPacketCandidates<lanes>(output, 0U, hit, zero, carry);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares(scratch, candidates, kNoPacketField, AscendC::CMPMODE::NE, bs * 2U);
    AscendC::PipeBarrier<PIPE_V>();
    uint64_t keptFields = 0U;
    AscendC::GatherMask(records, candidates, scratch.ReinterpretCast<uint32_t>(), true, bs * 2U,
        AscendC::GatherMaskParams{1U, 1U, 8U, 0U}, keptFields);
    Sync<AscendC::HardEvent::V_S>();
    count = static_cast<uint32_t>(keptFields / 2U);
}
}} // namespace deep_ep::ubx_native
#endif
