#pragma once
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
        if constexpr (kEmitCombineMeta) {
            // Establish MTE2->Scalar visibility on the stripped 3840 B UB payload before reading trailer/weights.
            u::Sync<AscendC::HardEvent::MTE2_S>();
            u::zero::IdentityTrailer trailer{};
            uint32_t weights[u::zero::kTopKEp16];
            auto* trailerDst=reinterpret_cast<uint32_t*>(&trailer);
            const auto trailerSrc=w[slot*4096U+u::zero::kIdentityTrailerUbOffset].ReinterpretCast<uint32_t>();
            const auto weightSrc=w[slot*4096U+u::zero::kWeightsUbOffset].ReinterpretCast<uint32_t>();
            for(uint32_t i=0U;i<8U;++i) {
                trailerDst[i]=trailerSrc.GetValue(i);
                weights[i]=weightSrc.GetValue(i);
            }
            u::zero::RowMeta meta{};
            const bool ok=u::zero::DecodeRowMeta(localRank,bs,slotTask[slot],trailer,weights,meta);
            EP_DEVICE_ASSERT(ok);
            // Store into a unique per-task UB slot (no slot reuse, no MTE3_S race); flushed once at end.
            const uint32_t localIdx=row-beginRow;
            const auto metaDst=w[L::rowMeta+localIdx*32U].ReinterpretCast<uint32_t>();
            const auto* metaSrc=reinterpret_cast<const uint32_t*>(&meta);
            for(uint32_t i=0U;i<8U;++i) metaDst.SetValue(i,metaSrc[i]);
        }
        io.OutputDense(0U,slot*4096U,1U,&row);
    }
    __aicore__ inline void Record(uint32_t slot) {io.Record(slot);}
};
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
    trace.Mark(u::profile::PlanEnd,range.tasks,range.tasks);
    u::CopyZeroReceiverPayloads(payload,range.begin,range.tasks);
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
