// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205.
/* 功能：按源rank统计路由并构建UB目录；完整入口在一次路由扫描中生成命中项和计数，再构建源内目录。 */
#ifndef DEEPEP_UBX_EP16_VECTOR_RECEIVER_PLAN_H
#define DEEPEP_UBX_EP16_VECTOR_RECEIVER_PLAN_H
#include "deep_ep/impls/ep/ubx_ep16/receiver_plan.h"
#include "deep_ep/impls/ep/ubx_ep16/sender_profile.h"
#include "deep_ep/impls/ep/ubx_ep16/vector_local_plan.h"
#include "deep_ep/impls/ep/ubx_ep16/vector_epoch.h"
namespace deep_ep::ubx_ep16 {
namespace receiver_plan {
constexpr uint32_t kChannels=kExpertsPerRank,kStatsStride=ActiveTopology::prefixWidth;
constexpr uint32_t kRoutes=0U;
__aicore__ inline void Barrier() { AscendC::PipeBarrier<PIPE_V>(); }
__aicore__ inline void AddConstant(const AscendC::LocalTensor<uint32_t>& dst,
    const AscendC::LocalTensor<uint32_t>& src,uint32_t value,uint32_t n) {
    AscendC::Adds(dst.ReinterpretCast<int32_t>(),src.ReinterpretCast<int32_t>(),int32_t(value),int32_t(n));
}
__aicore__ inline uint32_t Compact(const AscendC::LocalTensor<uint32_t>& dst,
    const AscendC::LocalTensor<uint32_t>& src,const AscendC::LocalTensor<uint8_t>& mask,uint32_t n) {
    uint64_t kept=0U;
    AscendC::GatherMask(dst,src,mask.ReinterpretCast<uint32_t>(),true,n,
        AscendC::GatherMaskParams{1U,1U,8U,0U},kept);
    deep_ep::ubx_ep16::Sync<AscendC::HardEvent::V_S>();
    return uint32_t(kept);
}
// 完整入口把命中项编码为“局部专家 × 最大路由项数 + TopK位置”。
constexpr uint32_t kEncodedRouteShift=kReceiverMaxBs==256U?11U:10U;
constexpr uint32_t kEncodedRouteSlots=1U<<kEncodedRouteShift;
static_assert(kEncodedRouteSlots==kReceiverMaxBs*kTopK,"encoded route slot width");
template<bool CollectMatches=false>
__aicore__ inline void CountSource(const AscendC::LocalTensor<uint8_t>& w,uint32_t bs,uint32_t rank,
    uint32_t offset,uint32_t sourceOffset,const ReceiverUbLayout& layout,uint32_t matchesOffset=0U) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(w[kRoutes+sourceOffset].GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(w[layout.work+offset].GetPhyAddr());
    auto* matches=reinterpret_cast<__ubuf__ uint32_t*>(w[matchesOffset].GetPhyAddr());
    const uint32_t lo=rank*kChannels;
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        R::RegTensor<uint32_t> expert,local,invalid,counts;
        R::UnalignRegForStore append;
        R::RegTensor<uint16_t> histogram,packed16;
        R::RegTensor<uint8_t> packed8;
        R::MaskReg lower,upper,match,valid;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;R::Arange(lane,0);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(valid,lane,int32_t(kStatsStride),all);
        uint32_t n=64U;auto packedMask=R::UpdateMask<uint8_t>(n);
        if(CollectMatches) R::ClearSpr<AscendC::SpecialPurposeReg::AR>();
        R::Duplicate(histogram,uint16_t(0));R::Duplicate(invalid,255U);
        for(uint16_t batch=0U;batch<bs/8U;++batch) {
            R::DataCopy(expert,input+batch*64U);
            R::Compares<uint32_t,AscendC::CMPMODE::GE>(lower,expert,lo,all);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(upper,expert,lo+kChannels,all);
            R::And(match,lower,upper,all);
            R::Adds(local,expert,0U-lo,all);
            if(CollectMatches) {
                R::RegTensor<uint32_t> position,encoded,compact;
                R::Adds(position,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),batch*64U,all);
                R::ShiftLefts(encoded,local,int16_t(kEncodedRouteShift),all);
                R::Add(encoded,encoded,position,all);
                R::Squeeze<uint32_t,R::GatherMaskMode::STORE_REG>(compact,encoded,match);
                R::StoreUnAlign(matches,compact,append);
            }
            R::Select(local,local,invalid,match);
            R::Pack(packed16,local);R::Pack(packed8,packed16);
            R::Histograms<uint8_t,uint16_t,R::HistogramsBinType::BIN0,R::HistogramsType::FREQUENCY>(histogram,packed8,packedMask);
        }
        if(CollectMatches) R::StoreUnAlignPost(matches,append);
        R::UnPack(counts,histogram);R::DataCopy(output,counts,valid);
    }
    Barrier();
}
// Squeeze稳定压紧top-k位置；追加缓冲独占layout.slots，目录生成前完成全部Vector存取。
__aicore__ inline void CompactSource(const AscendC::LocalTensor<uint8_t>& w,uint32_t bs,uint32_t expert,
    uint32_t sourceOffset,const ReceiverUbLayout& layout) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(w[kRoutes+sourceOffset].GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(w[layout.slots].GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();R::RegTensor<int32_t> lane;
        R::RegTensor<uint32_t> value,position,compact;R::UnalignRegForStore append;
        R::ClearSpr<AscendC::SpecialPurposeReg::AR>();R::Arange(lane,0);
        for(uint16_t batch=0U;batch<bs/8U;++batch) {
            R::MaskReg match;R::DataCopy(value,input+batch*64U);
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(match,value,expert,all);
            R::Adds(position,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),batch*64U,all);
            R::Squeeze<uint32_t,R::GatherMaskMode::STORE_REG>(compact,position,match);
            R::StoreUnAlign(output,compact,append);
        }
        R::StoreUnAlignPost(output,append);
    }
    Barrier();
}
// 对紧凑命中列表按专家稳定筛选，无需再扫描路由正文。
__aicore__ inline void CompactDenseExpert(const AscendC::LocalTensor<uint8_t>& w,uint32_t hits,
    uint32_t expert,uint32_t matchesOffset,const ReceiverUbLayout& layout) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(w[matchesOffset].GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(w[layout.slots].GetPhyAddr());
    const uint16_t batches=uint16_t((hits+63U)/64U);
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;
        R::RegTensor<uint32_t> value,localExpert,slot,compact,slotMask;
        R::UnalignRegForStore append;
        R::ClearSpr<AscendC::SpecialPurposeReg::AR>();
        R::Arange(lane,0);
        R::Duplicate(slotMask,kEncodedRouteSlots-1U);
        for(uint16_t batch=0U;batch<batches;++batch) {
            const uint32_t base=batch*64U;
            R::MaskReg active,match;
            R::DataCopy(value,input+base);
            R::Compares<int32_t,AscendC::CMPMODE::LT>(active,lane,int32_t(hits-base),all);
            R::ShiftRights(localExpert,value,int16_t(kEncodedRouteShift),all);
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(match,localExpert,expert,active);
            R::And(slot,value,slotMask,all);
            R::Squeeze<uint32_t,R::GatherMaskMode::STORE_REG>(compact,slot,match);
            R::StoreUnAlign(output,compact,append);
        }
        R::StoreUnAlignPost(output,append);
    }
    Barrier();
}
// 四个字段直接Scatter到16 B紧凑UB目录；不生成GM目录，也无需逐记录32 B对齐。
__aicore__ inline void StoreDirectory(const AscendC::LocalTensor<uint8_t>& w,uint32_t task,
    uint32_t count,uint32_t row,uint32_t expert,uint32_t source,uint32_t bs,const ReceiverUbLayout& layout) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(w[layout.slots].GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(w[layout.directory+task*kReceiverRecordBytes].GetPhyAddr());
    for(uint32_t base=0U;base<count;base+=64U) {
        uint32_t remaining=count-base;
        __VEC_SCOPE__ {
            namespace R=AscendC::MicroAPI;
            R::RegTensor<int32_t> lane;R::RegTensor<uint32_t> index,p,token,value,offset,mask;
            auto all=R::CreateMask<uint32_t>();auto active=R::UpdateMask<uint32_t>(remaining);
            R::Arange(lane,0);R::Adds(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),base,all);
            R::DataCopyGather(p,input,index,active);R::ShiftRights(token,p,int16_t(3),active);
            R::Adds(value,token,(expert*kRanks+source)*bs,active);
            R::Adds(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),base,all);
            R::ShiftLefts(offset,index,int16_t(2),all);R::DataCopyScatter(output,value,offset,active);
            R::Adds(value,index,row,active);R::DataCopyScatter(output+1,value,offset,active);
            R::Adds(value,token,source*bs,active);R::DataCopyScatter(output+2,value,offset,active);
            R::Duplicate(mask,7U);R::And(value,p,mask,active);R::DataCopyScatter(output+3,value,offset,active);
        }
    }
    Barrier();
}
} // namespace receiver_plan
// 每个源的路由在UB中紧排，各核独立建表。
template<class IO,class Trace=NoSenderProfile>
__aicore__ inline uint32_t BuildReceiverPlan(IO& io,const ReceiverLaunchArgs& a,ReceiverSources sources,
    const AscendC::LocalTensor<uint8_t>& w,const ReceiverUbLayout& layout,uint32_t& tasks,Trace trace={}) {
    using namespace receiver_plan;
    for(uint32_t index=0U;index<sources.count;++index) {
        const uint32_t source=sources.first+index*kRanksPerServer;
        trace.Mark(profile::ReceiverRouteReadBegin,source);trace.Mark(profile::ReceiverRouteReadEnd,a.bs);
        trace.Mark(profile::ReceiverEncodeBegin,source);
        CountSource(w,a.bs,a.rank,index*kStatsStride*4U,index*a.bs*32U,layout);
        trace.Mark(profile::ReceiverEncodeEnd,source);
    }
    io.VectorToScalar();
    const auto counts=w[layout.work].ReinterpretCast<uint32_t>();
    trace.Mark(profile::ReceiverDirectoryBuildBegin);
    tasks=0U;
    for(uint32_t e=0U;e<kChannels;++e) {
        for(uint32_t index=0U;index<sources.count;++index) {
            const uint32_t count=counts.GetValue(index*kStatsStride+e);
            if(!count) continue;
            const uint32_t source=sources.first+index*kRanksPerServer;
            CompactSource(w,a.bs,a.rank*kChannels+e,index*a.bs*32U,layout);
            StoreDirectory(w,tasks,count,tasks,e,source,a.bs,layout);
            tasks+=count;
        }
    }
    trace.Mark(profile::ReceiverDirectoryBuildEnd,tasks);
    trace.Mark(profile::ReceiverStateInitBegin);
    if(tasks) AscendC::CreateVecIndex(w[layout.pending].ReinterpretCast<int32_t>(),int32_t(0),tasks);
    io.VectorToScalar();trace.Mark(profile::ReceiverStateInitEnd,tasks);
    return 0U;
}
template<class IO,class Trace>
__aicore__ inline uint32_t BuildDenseDirectory(IO& io,const ReceiverLaunchArgs& a,uint32_t source,
    const AscendC::LocalTensor<uint8_t>& w,const ReceiverUbLayout& layout,uint32_t matchesOffset,Trace trace,
    uint32_t expertBegin,uint32_t expertEnd) {
    using namespace receiver_plan;
    io.VectorToScalar();
    const auto counts=w[layout.work].ReinterpretCast<uint32_t>();
    uint32_t hits=0U;
    for(uint32_t expert=0U;expert<kChannels;++expert) hits+=counts.GetValue(expert);
    trace.Mark(profile::ReceiverDirectoryBuildBegin);
    uint32_t tasks=0U;
    for(uint32_t expert=expertBegin;expert<expertEnd;++expert) {
        const uint32_t count=counts.GetValue(expert);
        if(!count) continue;
        CompactDenseExpert(w,hits,expert,matchesOffset,layout);
        StoreDirectory(w,tasks,count,0U,expert,source,a.bs,layout);
        tasks+=count;
    }
    trace.Mark(profile::ReceiverDirectoryBuildEnd,tasks);
    trace.Mark(profile::ReceiverStateInitBegin);
    if(tasks) AscendC::CreateVecIndex(w[layout.pending].ReinterpretCast<int32_t>(),int32_t(0),tasks);
    io.VectorToScalar();
    trace.Mark(profile::ReceiverStateInitEnd,tasks);
    return tasks;
}
template<class IO,class Trace=NoSenderProfile>
__aicore__ inline uint32_t BuildReceiverLocalPlan(IO& io,const ReceiverLaunchArgs& a,uint32_t core,
    const AscendC::LocalTensor<uint8_t>& w,uint32_t& tasks,Trace trace={}) {
    return BuildReceiverPlan(io,a,{core,kServers,core},w,ReceiverUbLayout(a.bs),tasks,trace);
}
}
#endif
