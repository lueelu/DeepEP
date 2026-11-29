// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：在本卡GM分组汇总源rank计数及prefix，并发布全局专家边界及各组起点。 */
#ifndef DEEPEP_UBX_NATIVE_DENSE_RECEIVER_PLAN_H
#define DEEPEP_UBX_NATIVE_DENSE_RECEIVER_PLAN_H
#include "vector_receiver_plan.h"

namespace deep_ep { namespace ubx_native {
namespace receiver_plan {
// 路由和规划小表在开始搬payload前使用token槽；互不覆盖。
constexpr uint32_t kDenseUbCounts=kMaxBs*kTopK*sizeof(uint32_t);
constexpr uint32_t kDenseUbPrefixes=kDenseUbCounts+kDenseCountBytes;
constexpr uint32_t kDenseUbControl=kDenseUbPrefixes+kDensePrefixBytes;
constexpr uint32_t kDenseUbFlags=kDenseUbControl+sizeof(DispatchOutputSegment);
constexpr uint32_t kDenseUbMask=kDenseUbFlags+kDenseCountReadyBytes;
constexpr uint32_t kDenseUbCompact=kDenseUbMask+32U;
constexpr uint32_t kDenseUbTotals=kDenseUbCompact+kDenseCountReadyBytes;
constexpr uint32_t kDenseUbBases=kDenseUbTotals+kServers*kDenseGroupBasesBytes;
constexpr uint32_t kDenseUbMatches=kDenseUbBases+kServers*kDenseGroupBasesBytes;
static_assert(kDenseUbMatches+kMaxBs*kTopK*sizeof(uint32_t)<=kReceiverSlots*kSlotBytes,"dense planning scratch");
static_assert(kStatsStride==kDenseStatsStride,"dense histogram stride");

template<class IO>
__aicore__ inline void PublishDenseReady(IO& io,uint64_t address,
    const AscendC::LocalTensor<uint8_t>& w,VectorEpoch& epoch) {
    epoch.Copy(w[kDenseUbFlags].ReinterpretCast<uint32_t>(),8U);
    io.VectorToMte3();
    io.Write(address,kDenseUbFlags,32U);
}

template<class IO>
__aicore__ inline void WaitDenseReady(IO& io,uint64_t address,uint32_t bytes,
    const AscendC::LocalTensor<uint8_t>& w,VectorEpoch& epoch) {
    const auto flags=w[kDenseUbFlags].ReinterpretCast<uint32_t>();
    const auto mask=w[kDenseUbMask];
    const uint32_t words=bytes/4U,lanes=(words+63U)&~63U;
    do {
        if(words!=lanes) epoch.Copy(flags[words],lanes-words);
        io.VectorToMte2();
        io.ReadVector(address,kDenseUbFlags,bytes);
        epoch.Match(mask,flags,lanes);
        Barrier();
    } while(Compact(w[kDenseUbCompact].ReinterpretCast<uint32_t>(),flags,mask,lanes)!=lanes);
}

__aicore__ inline uint64_t DenseGroupPlan(const ReceiverLaunchArgs& a,uint32_t group) {
    return ReceiverEpochAddress(a)+32U+group*kDenseGroupPlanBytes;
}

template<class IO,class Trace>
__aicore__ inline void PublishDenseCount(IO& io,const ReceiverLaunchArgs& a,
    const AscendC::LocalTensor<uint8_t>& w,const ReceiverUbLayout& layout,
    uint32_t source,VectorEpoch& epoch,Trace trace) {
    const uint32_t lane=source%kRanksPerServer;
    const uint64_t plan=DenseGroupPlan(a,source/kRanksPerServer);
    trace.Mark(profile::ReceiverEncodeBegin,source);
    CountSource<true>(w,a.bs,a.rank,0U,0U,layout,kDenseUbMatches);
    trace.Mark(profile::ReceiverEncodeEnd,source);
    trace.Mark(profile::ReceiverCountPublishBegin);
    io.VectorToMte3();
    io.Write(plan+lane*kDenseStatsStride*4U,layout.work,kDenseStatsStride*4U);
    PublishDenseReady(io,plan+kDenseCountReady+lane*32U,w,epoch);
    trace.Mark(profile::ReceiverCountPublishEnd);
}
// 对16个源rank做四级Gather/Add。
template<uint16_t Step> struct RegisterScan {
__simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>& value,
    AscendC::MicroAPI::RegTensor<int32_t>& lane,AscendC::MicroAPI::RegTensor<uint32_t>& wrap,
    AscendC::MicroAPI::RegTensor<uint32_t>& zero,AscendC::MicroAPI::MaskReg& all) {
    namespace R=AscendC::MicroAPI;
    R::RegTensor<uint32_t> index,shifted;R::MaskReg active;
    R::Adds(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),64U-Step,all);
    R::And(index,index,wrap,all);R::Gather(shifted,value,index);
    R::Compares<int32_t,AscendC::CMPMODE::GE>(active,lane,int32_t(Step),all);
    R::Select(shifted,shifted,zero,active);R::Add(value,value,shifted,all);
    RegisterScan<Step*2U>::Run(value,lane,wrap,zero,all);
}
};
template<> struct RegisterScan<kRanksPerServer> {
__simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>&,
    AscendC::MicroAPI::RegTensor<int32_t>&,AscendC::MicroAPI::RegTensor<uint32_t>&,
    AscendC::MicroAPI::RegTensor<uint32_t>&,AscendC::MicroAPI::MaskReg&) {}
};
// AIV40按专家Gather计数，按源rank写回前缀，每个接收核只读自己的64 B记录。
__aicore__ inline void BuildDensePrefixes(const AscendC::LocalTensor<uint8_t>& w,uint32_t group) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(w[kDenseUbCounts].GetPhyAddr());
    auto* prefix=reinterpret_cast<__ubuf__ uint32_t*>(w[kDenseUbPrefixes].GetPhyAddr());
    auto* groupTotals=reinterpret_cast<__ubuf__ uint32_t*>(w[kDenseUbTotals+group*kDenseGroupBasesBytes].GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        R::RegTensor<int32_t> lane;
        R::RegTensor<uint32_t> index,offset,count,scan,exclusive,sum,broadcast,totals,zero,wrap;
        auto all=R::CreateMask<uint32_t>();R::MaskReg sources,column,basesMask;
        R::Arange(lane,0);R::Duplicate(zero,0U);R::Duplicate(wrap,63U);R::Duplicate(totals,0U);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(sources,lane,int32_t(kRanksPerServer),all);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(basesMask,lane,int32_t(kChannels),all);
        R::Muls(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),kStatsStride,all);
        for(uint16_t e=0U;e<kChannels;++e) {
            R::Adds(offset,index,uint32_t(e),all);
            R::DataCopyGather(count,input,offset,sources);R::Select(count,count,zero,sources);
            scan=count;RegisterScan<1>::Run(scan,lane,wrap,zero,all);
            R::Sub(exclusive,scan,count,all);R::DataCopyScatter(prefix,exclusive,offset,sources);
            R::ReduceSum(sum,count,sources);R::Duplicate(broadcast,sum,all);
            R::Compares<int32_t,AscendC::CMPMODE::EQ>(column,lane,int32_t(e),all);
            R::Select(totals,broadcast,totals,column);
        }
        R::DataCopy(groupTotals,totals,basesMask);
    }
    Barrier();
}

template<class IO,class Trace>
__aicore__ inline void PublishDenseGroup(IO& io,const ReceiverLaunchArgs& a,
    const AscendC::LocalTensor<uint8_t>& w,uint32_t group,VectorEpoch& epoch,Trace trace) {
    const uint64_t plan=DenseGroupPlan(a,group);
    WaitDenseReady(io,plan+kDenseCountReady,kDenseCountReadyBytes,w,epoch);
    trace.Mark(profile::ReceiverStatsReadBegin);
    io.ReadVector(plan,kDenseUbCounts,kDenseCountBytes);
    trace.Mark(profile::ReceiverStatsReadEnd);
    trace.Mark(profile::ReceiverStatsPrefixBegin);
    AscendC::Duplicate(w[kDenseUbPrefixes].ReinterpretCast<uint32_t>(),0U,kDensePrefixBytes/4U);
    Barrier();
    BuildDensePrefixes(w,group);
    trace.Mark(profile::ReceiverStatsPrefixEnd);
    trace.Mark(profile::ReceiverPrefixPublishBegin);
    io.VectorToMte3();
    io.Write(plan+kDensePrefixes,kDenseUbPrefixes,kDensePrefixBytes);
    trace.Mark(profile::ReceiverPrefixPublishEnd);
}

template<class IO,class Trace>
__aicore__ inline void PublishDenseOutput(IO& io,const ReceiverLaunchArgs& a,
    const AscendC::LocalTensor<uint8_t>& w,VectorEpoch& epoch,Trace trace) {
    // Totals按全局server编号保存，物理本机可能属于任一组。
    io.VectorToScalar();
    const auto lower=w[kDenseUbTotals].ReinterpretCast<uint32_t>();
    const auto upper=w[kDenseUbTotals+kDenseGroupBasesBytes].ReinterpretCast<uint32_t>();
    const auto bases0=w[kDenseUbBases].ReinterpretCast<uint32_t>();
    const auto bases1=w[kDenseUbBases+kDenseGroupBasesBytes].ReinterpretCast<uint32_t>();
    const auto descriptor=w[kDenseUbControl].ReinterpretCast<uint64_t>();
    const auto prefix=w[kDenseUbControl+16U].ReinterpretCast<uint32_t>();
    uint32_t rows=0U;
    for(uint32_t expert=0U;expert<kExpertsPerRank;++expert) {
        const uint32_t group1=rows+lower.GetValue(expert);
        prefix.SetValue(expert,rows);
        bases0.SetValue(expert,rows);
        bases1.SetValue(expert,group1);
        rows=group1+upper.GetValue(expert);
    }
    for(uint32_t expert=kExpertsPerRank;expert<kDenseStatsStride;++expert) {
        bases0.SetValue(expert,rows);
        bases1.SetValue(expert,rows);
    }
    descriptor.SetValue(0U,a.output);
    descriptor.SetValue(1U,a.output+uint64_t(rows)*kReceiverRowBytes);
    prefix.SetValue(kExpertsPerRank,rows);
    for(uint32_t word=kExpertsPerRank+1U;word<(sizeof(DispatchOutputSegment)-16U)/4U;++word)
        prefix.SetValue(word,0U);
    const uint64_t plan=ReceiverEpochAddress(a);
    io.Write(plan+kDenseGroupBases,kDenseUbBases,kServers*kDenseGroupBasesBytes);
    if(rows<=a.capacityRows) {
        trace.Mark(profile::ReceiverSegmentPublishBegin);
        io.Write(a.outputSegments,kDenseUbControl,sizeof(DispatchOutputSegment));
        trace.Mark(profile::ReceiverSegmentPublishEnd);
    }
    PublishDenseReady(io,plan+kDenseGlobalReady,w,epoch);
}

template<class IO>
__aicore__ inline bool ReadDensePlan(IO& io,const AscendC::LocalTensor<uint8_t>& w,
    uint32_t source,uint32_t* rows,VectorEpoch& epoch,const ReceiverLaunchArgs& a) {
    const uint32_t group=source/kRanksPerServer,lane=source%kRanksPerServer;
    WaitDenseReady(io,ReceiverEpochAddress(a)+kDenseGlobalReady,32U,w,epoch);
    io.Read(ReceiverEpochAddress(a)+kDenseGroupBases+group*kDenseGroupBasesBytes,kDenseUbBases,kDenseGroupBasesBytes);
    const auto groupBases=w[kDenseUbBases].ReinterpretCast<uint32_t>();
    if(groupBases.GetValue(kExpertsPerRank)>a.capacityRows) return false;
    io.Read(DenseGroupPlan(a,group)+kDensePrefixes+lane*kDenseStatsStride*4U,kDenseUbPrefixes,kDenseStatsStride*4U);
    const auto sourcePrefix=w[kDenseUbPrefixes].ReinterpretCast<uint32_t>();
    for(uint32_t expert=0U;expert<kExpertsPerRank;++expert)
        rows[expert]=groupBases.GetValue(expert)+sourcePrefix.GetValue(expert);
    return true;
}
}
}}
#endif
