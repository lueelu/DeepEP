#pragma once
#if defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#endif
#include <deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_control.hpp>
#include <deep_ep/impls/ep/ubx_ep16/zero_receiver_plan.h>
namespace deep_ep::ubx_dispatch_ep16 {
constexpr uint32_t kZeroReceiverUbBytes=u::ZeroReceiverUbLayout::bytes;
template<bool kEmitCombineMeta=false>
struct ZeroReceiverPayloadIo {
    ReceiverDeviceIo& io;
    AscendC::LocalTensor<uint8_t> w;
    u::VectorEpoch& epoch;
    uint64_t recv;
    uint32_t localRank=0U,bs=0U,beginRow=0U;
    uint32_t pendingOffset=u::ZeroReceiverUbLayout::pending,nextOffset=u::ZeroReceiverUbLayout::nextPending;
    uint32_t slotTask[u::kReceiverSlots]={};
#if defined(DEEPEP_UBX_EP16_PLANE8_META) || defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
    __gm__ uint8_t* ownerWeights=nullptr;
#endif
    using L=u::ZeroReceiverUbLayout;
    __aicore__ inline void InitPending(uint32_t tasks) {
        const auto p=w[pendingOffset].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<tasks;++i) p.SetValue(i,i);
    }
    __aicore__ inline uint32_t TaskSlot(uint32_t i) {return w[L::taskSlots].ReinterpretCast<uint32_t>().GetValue(i);}
    __aicore__ inline uint32_t Pending(uint32_t i) {return w[pendingOffset].ReinterpretCast<uint32_t>().GetValue(i);}
    __aicore__ inline void Retain(uint32_t i,uint32_t task) {w[nextOffset].ReinterpretCast<uint32_t>().SetValue(i,task);}
    __aicore__ inline void SwapPending() {const uint32_t old=pendingOffset;pendingOffset=nextOffset;nextOffset=old;}
    __aicore__ inline uint64_t Address(uint32_t taskSlot) const {
        return recv+uint64_t(taskSlot)*4096U;
    }
    __aicore__ inline uint64_t Check(const uint32_t* taskSlots,uint32_t count) {
        io.VectorToMte2();
        for(uint32_t i=0U;i<count;++i) io.Sample(Address(taskSlots[i]),L::flags+i*256U);
        io.SampleToVector();
        const auto mask=w[L::mask];
        const auto flags=w[L::flags].ReinterpretCast<uint32_t>();
        const auto words=w[L::flagWords].ReinterpretCast<uint32_t>();
        u::MatchEpoch(mask,flags,512U,UINT32_MAX,&epoch);u::receiver_plan::Barrier();
        AscendC::Cast(words,mask,AscendC::RoundMode::CAST_NONE,64U);u::receiver_plan::Barrier();
        AscendC::Compares(w[L::flagMask],words,uint32_t(255),AscendC::CMPMODE::EQ,64U);
        io.VectorToScalar();return w[L::flagMask].ReinterpretCast<uint64_t>().GetValue(0U);
    }
    __aicore__ inline void Acquire(uint32_t slot) {io.Acquire(slot);}
    __aicore__ inline void LoadTask(uint32_t taskSlot,uint32_t slot) {
        slotTask[slot]=taskSlot;
        io.Load(Address(taskSlot),slot*4096U,slot);
    }
    __aicore__ inline void WaitLoad(uint32_t slot) {io.WaitLoad(slot);}
    __aicore__ inline void OutputRow(uint32_t slot,uint32_t row) {
        io.OutputDense(0U,slot*4096U,1U,&row);
    }
    __aicore__ inline void DecodeRowMetaBatch(
        const uint32_t* readySlots,const uint32_t* readyRows,const uint32_t* readyTasks,uint32_t readyCount) {
        // One wave MTE2_S wait for up to 8 disjoint UB slots, overlapped while MTE3 drains OutputDense to GM.
        u::Sync<AscendC::HardEvent::MTE2_S>();
#if defined(DEEPEP_UBX_EP16_GROUP4_FAST_META) && (DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK & 2)
        uint32_t ownerRows[8],ownerCount=0U;
#endif
        for(uint32_t j=0U;j<readyCount;++j) {
            const uint32_t slot=readySlots[j],row=readyRows[j],taskSlot=readyTasks[j];
            const uint32_t bucket=taskSlot/bs;
            const uint32_t localExpert=bucket/16U;
            const uint32_t source=bucket%16U;
            const uint32_t expert=localRank*u::zero::kExpertsPerRankEp16+localExpert;
            const auto trailerSrc=w[slot*4096U+u::zero::kIdentityTrailerUbOffset].ReinterpretCast<uint32_t>();
            const auto weightSrc=w[slot*4096U+u::zero::kWeightsUbOffset].ReinterpretCast<uint32_t>();
            const uint32_t tokenId=trailerSrc.GetValue(0U);
            const uint32_t srcRank=trailerSrc.GetValue(5U);
            const uint32_t version=trailerSrc.GetValue(6U);
            const uint32_t reserved=trailerSrc.GetValue(7U);
            EP_DEVICE_ASSERT(version==u::zero::kCombineMetaVersion && srcRank==source &&
                             tokenId<bs && localExpert<u::zero::kExpertsPerRankEp16);
#if defined(DEEPEP_UBX_EP16_PLANE8_META)
            EP_DEVICE_ASSERT((reserved>>15U)==0U);
#else
            EP_DEVICE_ASSERT(reserved==0U);
#endif
            uint32_t matchedK=u::zero::kTopKEp16,matchCount=0U;
#if defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
            u::group4_fast::RowPlan groupPlan;
#endif
            for(uint32_t p=0U;p<4U;++p) {
                const uint32_t pair=trailerSrc.GetValue(1U+p);
                if((pair&0xFFFFU)==expert) {matchedK=2U*p;++matchCount;}
                if((pair>>16U)==expert) {matchedK=2U*p+1U;++matchCount;}
#if defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
                // One scan serves both row association and the local 4P plan.
                for(uint32_t half=0;half<2U;++half){
                    const uint32_t e=half?pair>>16U:pair&65535U;
                    const uint32_t k=p*2U+half;
#if (DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK & 1)
                    u::group4_fast::IncludeExpertFast(groupPlan,source,localRank,k,e);
#else
                    if(e>=384U || (e/24U>>2U)!=(localRank>>2U))continue;
                    u::group4_fast::IncludeRow(groupPlan,source,k,e/24U);
#endif
                }
#endif
            }
            EP_DEVICE_ASSERT(matchCount==1U && matchedK<u::zero::kTopKEp16);
            // Read only the matched top-k weight word instead of all 8 weights.
            const uint32_t weightBits=weightSrc.GetValue(matchedK);
            const uint32_t localIdx=row-beginRow;
            const auto metaDst=w[L::rowMeta+localIdx*32U].ReinterpretCast<uint32_t>();
            metaDst.SetValue(0U,source);
            metaDst.SetValue(1U,tokenId);
            metaDst.SetValue(2U,matchedK);
            metaDst.SetValue(3U,weightBits);
            metaDst.SetValue(4U,expert);
#if defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
            if(u::group4_fast::SameGroup(source,localRank) || !(groupPlan.mask&(groupPlan.mask-1U))){
                groupPlan.owner=8U;groupPlan.reducer=16U;
            }
            const bool isOwner=groupPlan.owner==matchedK;
            metaDst.SetValue(5U,u::group4_fast::RowWord(groupPlan,matchedK));
#elif defined(DEEPEP_UBX_EP16_PLANE8_META)
            const uint32_t opposite=reserved&255U;
            const bool hasPartial=(opposite&(opposite-1U))!=0U;
            const bool isOwner=hasPartial && matchedK==((reserved>>8U)&7U);
            metaDst.SetValue(5U,reserved|(uint32_t(isOwner)<<15U));
#endif
#if defined(DEEPEP_UBX_EP16_PLANE8_META) || defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
            if(isOwner) {
                // MTE2->MTE3 dependency for this slot was already consumed by
                // OutputRow. Record its reuse event only after this extra read.
#if defined(DEEPEP_UBX_EP16_GROUP4_FAST_META) && (DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK & 2)
                const auto snapshot=w[L::ownerSnapshot+ownerCount*32U].ReinterpretCast<uint32_t>();
                for(uint32_t k=0U;k<8U;++k)snapshot.SetValue(k,weightSrc.GetValue(k));
                ownerRows[ownerCount++]=row;
#else
                CopyOutGm(uint64_t(ownerWeights)+uint64_t(row)*32U,
                    w[slot*4096U+u::zero::kWeightsUbOffset],32U);
#endif
            }
#else
            metaDst.SetValue(5U,0U);
#endif
            metaDst.SetValue(6U,0U);
            metaDst.SetValue(7U,0U);
#if defined(DEEPEP_UBX_EP16_PLANE8_META) || defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
            io.Record(slot);
#endif
        }
#if defined(DEEPEP_UBX_EP16_GROUP4_FAST_META) && (DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK & 2)
        if(ownerCount){
            // Snapshot records are disjoint from all eight receive slots and
            // RowMeta. Retire the whole write batch before reusing this frame.
            u::Sync<AscendC::HardEvent::S_MTE3>();
            for(uint32_t i=0U;i<ownerCount;++i)
                CopyOutGm(uint64_t(ownerWeights)+uint64_t(ownerRows[i])*32U,w[L::ownerSnapshot+i*32U],32U);
            u::Sync<AscendC::HardEvent::MTE3_S>();
        }
#endif
        // Release UB read ownership before the next batch's MTE2 loads can reuse any of these slots.
        u::Sync<AscendC::HardEvent::S_MTE2>();
    }
    __aicore__ inline void Record(uint32_t slot) {
#if !defined(DEEPEP_UBX_EP16_PLANE8_META) && !defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
        io.Record(slot);
#else
        (void)slot; // DecodeRowMetaBatch records after the owner-weight DMA.
#endif
    }
};
template<class IO>
__aicore__ inline void CopyZeroReceiverPayloadsWithCombineMeta(IO& io,uint32_t begin,uint32_t tasks) {
    io.InitPending(tasks);uint32_t remaining=tasks,issued=0U;
    while(remaining) {
        uint32_t waiting=0U;
        for(uint32_t batch=0U;batch<remaining;batch+=8U) {
            const uint32_t count=remaining-batch<8U?remaining-batch:8U;
            uint32_t ids[8],slots[8];
            for(uint32_t i=0U;i<count;++i) {ids[i]=io.Pending(batch+i);slots[i]=io.TaskSlot(ids[i]);}
            const uint64_t flags=io.Check(slots,count);
            uint32_t readySlots[8],readyRows[8],readyTasks[8],readyCount=0U;
            for(uint32_t i=0U;i<count;++i) {
                if(((flags>>(8U*i))&255U)!=255U) {io.Retain(waiting++,ids[i]);continue;}
                const uint32_t slot=issued%8U;
                const uint32_t row=begin+ids[i];
                io.Acquire(slot);io.LoadTask(slots[i],slot);io.WaitLoad(slot);
                io.OutputRow(slot,row);io.Record(slot);
                readySlots[readyCount]=slot;readyRows[readyCount]=row;readyTasks[readyCount]=slots[i];
                ++readyCount;++issued;
            }
            if(readyCount) io.DecodeRowMetaBatch(readySlots,readyRows,readyTasks,readyCount);
        }
        io.SwapPending();remaining=waiting;
    }
}
template<bool kEmitCombineMeta=false,class Trace>
__aicore__ inline void RunZeroReceiver(DispatchContext& ctx,uint32_t core,const u::ZeroBankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace trace) {
    using L=u::ZeroReceiverUbLayout;
    EP_DEVICE_ASSERT(core>=24U && core<56U);
    WaitZeroCounts(uint64_t(ctx.view.local_ptr())+mem.countRecv,w,w[L::control],epoch);
    u::SmallCountPrefix384(w,w[L::prefix]);
    u::Sync<AscendC::HardEvent::V_S>();
    const auto prefix=w[L::prefix].ReinterpretCast<uint32_t>();
    const uint32_t total=prefix.GetValue(383U);
    EP_DEVICE_ASSERT(total<=16U*mem.bs*8U);
    if(core==24U) {
        const auto totals=w[L::totals].ReinterpretCast<int64_t>();
        uint32_t previous=0U;
        for(uint32_t e=0U;e<24U;++e) {
            const uint32_t inclusive=prefix.GetValue(e*16U+15U);
            totals.SetValue(e,int64_t(inclusive-previous));previous=inclusive;
        }
        WriteGm(uint64_t(ctx.send_counts),w[L::prefix],1536U);
        WriteGm(uint64_t(ctx.expert_token_nums),w[L::totals],192U);
        if constexpr (kEmitCombineMeta) {
            const uint32_t paired=ctx.view.rank^u::kRelayPairedRankBit;
            WriteGm(uint64_t(ctx.ubx_pair_plan),
                w[paired*512U+u::zero::kCountFramePairMaskOffset],mem.bs);
        }
    }
    const u::ZeroReceiverRange range(total,core-24U);
    EP_DEVICE_ASSERT(range.tasks<=L::maxTasks);
    u::SmallReceiveTasks384(w[L::prefix],w[L::taskSlots],range.begin,range.tasks,mem.bs);
    u::Sync<AscendC::HardEvent::V_S>();
    epoch.ReleaseInput();
    ReceiverDeviceIo io{w,GetTPipePtr(),&ctx,&mem};io.Init();io.BeginTokens();
    ZeroReceiverPayloadIo<kEmitCombineMeta> payload{
        io,w,epoch,uint64_t(ctx.view.local_ptr())+mem.recv,ctx.view.rank,mem.bs,range.begin};
#if defined(DEEPEP_UBX_EP16_PLANE8_META)
    payload.ownerWeights=ctx.ubx_owner_weights;
#elif defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)
    payload.ownerWeights=ctx.ubx_group4_owner_weights;
#endif
    trace.Mark(u::profile::PlanEnd,range.tasks,range.tasks);
    if constexpr (kEmitCombineMeta) CopyZeroReceiverPayloadsWithCombineMeta(payload,range.begin,range.tasks);
    else u::CopyZeroReceiverPayloads(payload,range.begin,range.tasks);
    if constexpr (kEmitCombineMeta) {
        if(range.tasks>0U) {
            u::Sync<AscendC::HardEvent::S_MTE3>();
            CopyOutGm(uint64_t(ctx.ubx_row_meta)+uint64_t(range.begin)*32U,
                w[L::rowMeta],range.tasks*32U);
        }
    }
    io.Finish();
}
}
