#pragma once
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_ep16/vector_send_addresses.h>
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>
namespace deep_ep::ubx_ep16 {
constexpr uint32_t kRelayFirstHopPosition = 1U << 31U;
// 每个 token 的八路专家在同一个寄存器块内。只保留首个需要跨 AB、跨 4P 的位置。
__simd_callee__ inline void KeepFirstAbHop(AscendC::MicroAPI::MaskReg& twoHop,
    AscendC::MicroAPI::RegTensor<uint32_t>& lanes, AscendC::MicroAPI::MaskReg& first) {
    namespace R = AscendC::MicroAPI;
    auto all = R::CreateMask<uint32_t>();
    R::RegTensor<uint32_t> tokenLane, mask, before, offset, prefix, zero, one;
    R::Duplicate(mask, kTopK - 1U);
    R::And(tokenLane, lanes, mask, all);
    R::Duplicate(mask, 64U - 1U);
    R::Duplicate(zero, 0U);
    R::Duplicate(one, 1U);
    R::Select(prefix, one, zero, twoHop);
    for (uint32_t distance = 1U; distance < kTopK; distance *= 2U) {
        R::MaskReg sameToken;
        R::Adds(offset, lanes, 64U - distance, all);
        R::And(offset, offset, mask, all);
        R::Gather(before, prefix, offset);
        R::Compares<uint32_t, AscendC::CMPMODE::GE>(sameToken, tokenLane, distance, all);
        R::Select(before, before, zero, sameToken);
        R::Or(prefix, prefix, before, all);
    }
    R::MaskReg sameToken;
    R::Adds(offset, lanes, 64U - 1U, all);
    R::And(offset, offset, mask, all);
    R::Gather(before, prefix, offset);
    R::Compares<uint32_t, AscendC::CMPMODE::NE>(sameToken, tokenLane, 0U, twoHop);
    R::Select(before, before, zero, sameToken);
    R::Compares<uint32_t, AscendC::CMPMODE::EQ>(first, before, 0U, twoHop);
}

// 高位标记首跳，其他保留项对应最终专家。先压缩，再分核，首跳只有一个写入者。
template<bool MaskTail=false>
__aicore__ inline void BuildAbPositions(const AscendC::LocalTensor<uint32_t>& routes,
    const AscendC::LocalTensor<uint32_t>& candidates, uint32_t count, uint32_t sourceLane, uint32_t server,
    bool fromPeer) {
    constexpr uint32_t lanesPerBlock = 64U;
    static_assert(lanesPerBlock % kTopK == 0U, "AB planning keeps a token in one lane block");
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(routes.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(candidates.GetPhyAddr());
    for (uint32_t base = 0U; base < count; base += lanesPerBlock) {
        const uint32_t remaining=count-base;
        __VEC_SCOPE__ {
            namespace R = AscendC::MicroAPI;
            auto all = R::CreateMask<uint32_t>();
            R::RegTensor<int32_t> index;
            R::Arange(index, 0);
            auto& lanes = reinterpret_cast<R::RegTensor<uint32_t>&>(index);
            R::RegTensor<uint32_t> expert, destination, value, position;
            R::MaskReg lower, valid, differentAb, different4p, twoHop;
            R::DataCopy(expert, input + base);
            auto routeLanes=R::CreateMask<uint32_t>();
            if(MaskTail) R::Compares<uint32_t, AscendC::CMPMODE::LT>(routeLanes,lanes,remaining,all);
            R::Compares<uint32_t, AscendC::CMPMODE::GE>(lower, expert, server * kRanksPerServer * kExpertsPerRank, routeLanes);
            R::Compares<uint32_t, AscendC::CMPMODE::LT>(valid, expert, (server + 1U) * kRanksPerServer * kExpertsPerRank, lower);
            RelayExpertRank(destination, expert, valid);
            R::Duplicate(value, kRelayPairedRankBit);
            R::And(value, destination, value, valid);
            R::Compares<uint32_t, AscendC::CMPMODE::NE>(differentAb, value, sourceLane & kRelayPairedRankBit, valid);
            R::ShiftRights(value, destination, int16_t(2), valid);
            R::Compares<uint32_t, AscendC::CMPMODE::NE>(different4p, value, (server * kRanksPerServer + sourceLane) / 4U, valid);
            R::And(twoHop, differentAb, different4p, valid);
            R::Adds(position, lanes, base, all);
            R::Duplicate(value, UINT32_MAX);
            if (fromPeer) {
                R::Select(position, position, value, twoHop);
            } else {
                R::MaskReg first;
                KeepFirstAbHop(twoHop, lanes, first);
                R::Select(position, value, position, twoHop);
                R::Adds(value, lanes, base + kRelayFirstHopPosition, all);
                R::Select(position, value, position, first);
                R::Duplicate(value, UINT32_MAX);
                R::Select(position, position, value, valid);
            }
            R::DataCopyScatter(output + base, position, lanes, all);
        }
    }
}

constexpr uint32_t kEp16SegmentTokens=(kLocalMaxBs+kSenderCount-1U)/kSenderCount;
constexpr uint32_t kEp16SegmentRoutes=kEp16SegmentTokens*kTopK;
constexpr uint32_t kEp16SegmentLanes=(kEp16SegmentRoutes+64U-1U)/
    64U*64U;
constexpr uint32_t kEp16SegmentBytes=kEp16SegmentLanes*sizeof(uint32_t);
constexpr uint32_t kEp16SourceRoutes=0U;
constexpr uint32_t kEp16RelayRoutes=kEp16SourceRoutes+kEp16SegmentBytes;
constexpr uint32_t kEp16SourceTasks=kEp16RelayRoutes+kEp16SegmentBytes;
constexpr uint32_t kEp16RelayTasks=kEp16SourceTasks+kEp16SegmentBytes;
constexpr uint32_t kEp16PlanPositions=kEp16RelayTasks+kEp16SegmentBytes;
constexpr uint32_t kEp16PlanMask=kEp16PlanPositions+kEp16SegmentBytes;
static_assert(kEp16PlanMask+32U<=kLocalIndexOffset,"EP16 segment plan UB budget");

template<bool Relay>
__aicore__ inline uint32_t BuildEp16SegmentTasks(const AscendC::LocalTensor<uint8_t>& workspace,
    const AscendC::LocalTensor<uint32_t>& routes,const AscendC::LocalTensor<uint32_t>& tasks,
    Ep16Segment segment,uint32_t source) {
    const uint32_t routeCount=segment.count*kTopK;
    const uint32_t lanes=(routeCount+64U-1U)/64U*64U;
    const auto positions=workspace[kEp16PlanPositions].ReinterpretCast<uint32_t>();
    const auto mask=workspace[kEp16PlanMask];
    BuildAbPositions<true>(routes,positions,routeCount,source,0U,Relay);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares(mask,positions,UINT32_MAX,AscendC::CMPMODE::NE,lanes);
    AscendC::PipeBarrier<PIPE_V>();
    uint64_t count=0U;
    AscendC::GatherMask(tasks,positions,mask.ReinterpretCast<uint32_t>(),true,lanes,
        AscendC::GatherMaskParams{1U,1U,8U,0U},count);
    Sync<AscendC::HardEvent::V_S>();
    return uint32_t(count);
}

}
