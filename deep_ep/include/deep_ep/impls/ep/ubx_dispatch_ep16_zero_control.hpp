// S2b-Zero control plane: 16 independent count producers and six relays.
#pragma once
#if defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#endif
#if defined(DEEPEP_UBX_EP16_PLANE8_META)
#include <deep_ep/impls/ep/ubx_ep16/plane8_plan.h>
#endif
#include <deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp>
#include <deep_ep/impls/ep/ubx_ep16/zero_bitmap.h>
namespace deep_ep::ubx_dispatch_ep16 {
__aicore__ inline void CountZeroDestination(const AscendC::LocalTensor<uint8_t>& w,
    uint32_t bs,uint32_t target,const AscendC::LocalTensor<uint8_t>& body) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(w.GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(body.GetPhyAddr());
    const uint32_t lo=target*24U;
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<uint32_t> expert,local,invalid,counts;
        R::RegTensor<uint16_t> histogram,packed16;
        R::RegTensor<uint8_t> packed8;
        R::MaskReg lower,upper,match,valid;
        R::RegTensor<int32_t> lane;R::Arange(lane,0);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(valid,lane,24,all);
        uint32_t n=64U;auto packedMask=R::UpdateMask<uint8_t>(n);
        R::Duplicate(histogram,uint16_t(0));R::Duplicate(invalid,255U);
        for(uint16_t batch=0U;batch<bs/8U;++batch) {
            R::DataCopy(expert,input+batch*64U);
            R::Compares<uint32_t,AscendC::CMPMODE::GE>(lower,expert,lo,all);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(upper,expert,lo+24U,all);
            R::And(match,lower,upper,all);
            R::Adds(local,expert,0U-lo,all);
            R::Select(local,local,invalid,match);
            R::Pack(packed16,local);R::Pack(packed8,packed16);
            R::Histograms<uint8_t,uint16_t,R::HistogramsBinType::BIN0,R::HistogramsType::FREQUENCY>(histogram,packed8,packedMask);
        }
        R::UnPack(counts,histogram);R::DataCopy(output,counts,valid);
    }
    AscendC::PipeBarrier<PIPE_V>();
}


// Sample only flags until all sources published; acquire the full snapshot
// afterwards so an early body read cannot be accepted with a later flag read.
__aicore__ inline void WaitZeroCounts(uint64_t address,
    const AscendC::LocalTensor<uint8_t>& snapshot,const AscendC::LocalTensor<uint8_t>& scratch,
    u::VectorEpoch& epoch) {
    const auto flags=scratch.ReinterpretCast<uint32_t>();
    for(;;) {
        u::Sync<AscendC::HardEvent::V_MTE2>();
        CopyLocalRouteBlocks(address+480U,scratch,16U,32U,480U,0U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        u::MatchEpoch(scratch[512U],flags,128U,UINT32_MAX,&epoch);
        AscendC::PipeBarrier<PIPE_V>();
        u::Sync<AscendC::HardEvent::V_S>();
        const auto mask=scratch[512U].ReinterpretCast<uint64_t>();
        if(mask.GetValue(0U)==UINT64_MAX && mask.GetValue(1U)==UINT64_MAX) break;
    }
    ReadGm(address,snapshot,8192U);
    u::Sync<AscendC::HardEvent::S_V>();
}
__aicore__ inline void ProduceZeroCounts(DispatchContext& ctx,uint32_t core,
    const u::ZeroBankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    const uint32_t rank=ctx.view.rank,target=core-24U,paired=rank^2U;
    constexpr uint32_t frameOffset=4096U;
    const auto frame=w[frameOffset];
    ReadGm(uint64_t(ctx.expert_ids),w,mem.bs*32U);
    u::Sync<AscendC::HardEvent::S_V>();
    AscendC::Duplicate(frame.ReinterpretCast<uint32_t>(),uint32_t(0),128U);
    AscendC::PipeBarrier<PIPE_V>();
    CountZeroDestination(w,mem.bs,target,frame);
    if(target==paired) u::BuildZeroBitmap(w,mem.bs,rank,frame[96U]);
    epoch.Copy(frame[480U].ReinterpretCast<uint32_t>(),8U);
    // Publish Vector histogram, bitmap, and epoch flags before the frame write.
    u::Sync<AscendC::HardEvent::S_MTE3>();
    u::Sync<AscendC::HardEvent::V_MTE3>();
    const bool cross=u::zero::TwoHop(rank,target);
    const uint64_t address=cross?uint64_t(ctx.view.peer_ptr(paired))+mem.countRelay+
        u::zero::RelayIndex(rank,target)*512U:
        uint64_t(ctx.view.peer_ptr(target))+mem.countRecv+rank*512U;
    CopyOutGm(address,frame,512U);
    u::Sync<AscendC::HardEvent::MTE3_S>();
}
__aicore__ inline void ProduceZeroCountsWithCombineMeta(DispatchContext& ctx,uint32_t core,
    const u::ZeroBankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    const uint32_t rank=ctx.view.rank,target=core-24U,paired=rank^2U;
    constexpr uint32_t frameOffset=4096U;
    constexpr uint32_t sourcePlanOffset=4608U;
    const auto frame=w[frameOffset];
    ReadGm(uint64_t(ctx.expert_ids),w,mem.bs*32U);
    u::Sync<AscendC::HardEvent::S_V>();
    AscendC::Duplicate(frame.ReinterpretCast<uint32_t>(),uint32_t(0),128U);
    AscendC::PipeBarrier<PIPE_V>();
    CountZeroDestination(w,mem.bs,target,frame);
    if(target==paired) {
        u::BuildZeroBitmap(w,mem.bs,rank,frame[96U]);
        u::BuildCombinePlansVector(w,mem.bs,rank,w[sourcePlanOffset],frame[u::zero::kCountFramePairMaskOffset]);
    }
    epoch.Copy(frame[480U].ReinterpretCast<uint32_t>(),8U);
    // All frame/plan contents (histogram, bitmap, pair_mask, source_plan, epoch) are produced in Vector.
    u::Sync<AscendC::HardEvent::V_MTE3>();
    const bool cross=u::zero::TwoHop(rank,target);
    const uint64_t address=cross?uint64_t(ctx.view.peer_ptr(paired))+mem.countRelay+
        u::zero::RelayIndex(rank,target)*512U:
        uint64_t(ctx.view.peer_ptr(target))+mem.countRecv+rank*512U;
    // Issue remote count frame first to keep the peer critical path unaffected by local plan write.
    CopyOutGm(address,frame,512U);
    if(target==paired) {
        CopyOutGm(uint64_t(ctx.ubx_source_plan),w[sourcePlanOffset],mem.bs*4U);
    }
    u::Sync<AscendC::HardEvent::MTE3_S>();
#if defined(DEEPEP_UBX_EP16_PLANE8_META)
    // Disjoint aligned 8-token blocks: 4 / 8 / 16 count producers participate.
    // Keep original Pair source plan and remote count publication unchanged.
    if(target<mem.bs/8U) {
        u::Sync<AscendC::HardEvent::V_S>();
        const auto routes=w.ReinterpretCast<uint32_t>();
        const auto out=w[sourcePlanOffset].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<8U;++i) {
            const uint32_t token=target*8U+i;
            uint32_t experts[8];
            for(uint32_t k=0U;k<8U;++k) experts[k]=routes.GetValue(token*8U+k);
            out.SetValue(i,u::plane8::SourceWord(u::plane8::BuildTokenPlan(rank,token,experts)));
        }
        WriteGm(uint64_t(ctx.ubx_plane8_source_plan)+uint64_t(target)*32U,
            w[sourcePlanOffset],32U);
    }
#elif defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
    if(target<mem.bs/8U){
        u::Sync<AscendC::HardEvent::V_S>();
        const auto routes=w.ReinterpretCast<uint32_t>();
        const auto out=w[sourcePlanOffset].ReinterpretCast<uint32_t>();
        for(uint32_t i=0;i<8U;++i){
            const uint32_t token=target*8U+i;
            uint32_t experts[8];
            for(uint32_t k=0;k<8U;++k)experts[k]=routes.GetValue(token*8U+k);
#if (DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK & 1)
            out.SetValue(i,u::group4_fast::SourceWordFast(rank,experts));
#else
            out.SetValue(i,u::group4_fast::SourceWord(rank,experts));
#endif
        }
        WriteGm(uint64_t(ctx.ubx_group4_source_plan)+uint64_t(target)*32U,w[sourcePlanOffset],32U);
    }
#endif
}
__aicore__ inline void RelayZeroCounts(DispatchContext& ctx,uint32_t core,
    const u::ZeroBankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    const uint32_t index=core-40U,paired=ctx.view.rank^2U;
    const uint64_t incoming=uint64_t(ctx.view.local_ptr())+mem.countRelay+index*512U;
    WaitLocalRoute(incoming,1U,w[8192U],epoch);
    ReadGm(incoming,w,512U);
    WriteGm(uint64_t(ctx.view.peer_ptr(u::zero::TwoHopTargetRank(paired,index)))+
        mem.countRecv+paired*512U,w,512U);
}
}
