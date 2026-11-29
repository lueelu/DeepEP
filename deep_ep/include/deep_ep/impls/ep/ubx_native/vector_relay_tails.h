// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：从发送端同口径的 token 命中掩码重建包尾槽及包内位置。 */
#ifndef DEEPEP_UBX_NATIVE_VECTOR_RELAY_TAILS_H
#define DEEPEP_UBX_NATIVE_VECTOR_RELAY_TAILS_H
#include <deep_ep/impls/ep/ubx_native/vector_sender_plan.h>

namespace deep_ep { namespace ubx_native {
namespace relay_plan {
template <uint16_t Lanes, bool SaveCarry = false>
__simd_callee__ inline void StorePacketTails(__ubuf__ uint32_t* output, uint32_t blockStart,
    uint32_t sourceSlot, AscendC::Reg::RegTensor<uint32_t>& hit,
    AscendC::Reg::RegTensor<uint32_t>& nextBlockHead,
    AscendC::Reg::RegTensor<uint32_t>& carry) {
    namespace R = AscendC::Reg;
    R::RegTensor<int32_t> lanes;
    R::RegTensor<uint32_t> head, extra, tail, kind, second;
    R::MaskReg valid, isSecond, hitMask;
    auto all = R::CreateMask<uint32_t>();
    R::Arange(lanes, 0);
    auto& lane = reinterpret_cast<R::RegTensor<uint32_t>&>(lanes);
    BuildPacketShape<Lanes, SaveCarry>(blockStart, lane, hit, nextBlockHead, carry, head, extra);
    R::Adds(tail, lane, sourceSlot + blockStart, all);
    R::Add(tail, tail, extra, all);
    // extra 只在双包首 token 为 1。命中但不是包头的 token 是双包第二个 token。
    R::Duplicate(second, kRelayDoubleSecond);
    R::Compares<uint32_t, AscendC::CMPMODE::NE>(hitMask, hit, 0U, all);
    R::Compares<uint32_t, AscendC::CMPMODE::EQ>(isSecond, head, 0U, hitMask);
    static_assert(kRelayDoubleFirst == 1U, "double head matches the length increment");
    R::Select(kind, second, extra, isSecond);
    R::ShiftLefts(kind, kind, int16_t(kRelayPacketKindShift), all);
    R::Or(tail, tail, kind, all);
    R::Compares<uint32_t, AscendC::CMPMODE::LT>(valid, lane, uint32_t(Lanes), all);
    R::DataCopy(output, tail, valid);
}
} // namespace relay_plan

__aicore__ inline void BuildRelayPacketTails(uint32_t bs, uint32_t sourceSlot,
    const AscendC::LocalTensor<uint8_t>& hitBytes, const AscendC::LocalTensor<uint32_t>& expanded,
    const AscendC::LocalTensor<uint32_t>& output) {
    AscendC::Cast(expanded, hitBytes, AscendC::RoundMode::CAST_NONE, bs);
    AscendC::PipeBarrier<PIPE_V>();
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(expanded.GetPhyAddr());
    auto* tails = reinterpret_cast<__ubuf__ uint32_t*>(output.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R = AscendC::Reg;
        using namespace relay_plan;
        R::RegTensor<uint32_t> hit, zero, carry, upper, upperHead;
        R::Duplicate(zero, 0U);
        R::Duplicate(carry, 0U);
        // BS32 也从独占的 expanded 区读取 64 lane，扫描和写回只使用前 32 lane。
        R::DataCopy(hit, input);
        if (bs == 32U) {
            StorePacketTails<32U>(tails, 0U, sourceSlot, hit, zero, carry);
        } else if (bs == kMaxBs) {
            R::DataCopy(upper, input + register_scan::kLanes);
            R::Gather(upperHead, upper, zero);
            StorePacketTails<register_scan::kLanes, true>(tails, 0U, sourceSlot, hit, upperHead, carry);
            StorePacketTails<register_scan::kLanes>(tails + register_scan::kLanes, register_scan::kLanes, sourceSlot,
                upper, zero, carry);
        } else {
            StorePacketTails<register_scan::kLanes>(tails, 0U, sourceSlot, hit, zero, carry);
        }
    }
}
}} // namespace deep_ep::ubx_native
#endif
