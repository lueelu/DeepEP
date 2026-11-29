// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：根据 token 命中掩码生成包头和包长增量。发送核和中转核共用跨块合包规则。 */
#ifndef DEEPEP_UBX_NATIVE_VECTOR_PACKET_SHAPE_H
#define DEEPEP_UBX_NATIVE_VECTOR_PACKET_SHAPE_H
#include "register_scan.h"

namespace deep_ep { namespace ubx_native {
template <uint16_t Lanes, bool SaveCarry>
__simd_callee__ inline void BuildPacketShape(uint32_t blockStart,
    AscendC::MicroAPI::RegTensor<uint32_t>& lane, AscendC::MicroAPI::RegTensor<uint32_t>& hit,
    AscendC::MicroAPI::RegTensor<uint32_t>& nextBlockHead, AscendC::MicroAPI::RegTensor<uint32_t>& carry,
    AscendC::MicroAPI::RegTensor<uint32_t>& packetHead, AscendC::MicroAPI::RegTensor<uint32_t>& extra) {
    namespace R = AscendC::MicroAPI;
    R::RegTensor<uint32_t> wrap, zero, one, token, prefix, nextIndex, nextHit;
    R::MaskReg miss, hasNextLane, nextMiss;
    auto all = R::CreateMask<uint32_t>();
    R::Duplicate(wrap, register_scan::kLaneMask);
    R::Duplicate(zero, 0U);
    R::Duplicate(one, 1U);
    R::Adds(token, lane, blockStart + 1U, all);
    // 未命中时记下该 token 的 1-based 位置，命中时从上一块的断点继续扫描。
    R::Compares<uint32_t, AscendC::CMPMODE::EQ>(miss, hit, 0U, all);
    R::Select(prefix, token, carry, miss);
    register_scan::Scan<1U, Lanes>::Run(prefix, lane, wrap, zero, all);
    if (SaveCarry) { R::Gather(carry, prefix, wrap); }
    R::Sub(packetHead, token, prefix, all);
    R::And(packetHead, packetHead, one, all);

    // 连续命中段的第 1、3、5… 个 token 是包头，紧邻的下一次命中使包长变为 2。
    R::Add(nextIndex, lane, one, all);
    R::And(nextIndex, nextIndex, wrap, all);
    R::Gather(nextHit, hit, nextIndex);
    R::Compares<uint32_t, AscendC::CMPMODE::LT>(hasNextLane, lane, uint32_t(Lanes - 1U), all);
    R::Select(nextHit, nextHit, nextBlockHead, hasNextLane);
    R::Compares<uint32_t, AscendC::CMPMODE::EQ>(nextMiss, nextHit, 0U, all);
    R::Select(extra, zero, packetHead, nextMiss);
}
}} // namespace deep_ep::ubx_native
#endif
