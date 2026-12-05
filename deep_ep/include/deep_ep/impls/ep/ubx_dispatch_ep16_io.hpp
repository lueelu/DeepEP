// Copyright (c) 2026, Lu Lu
// EP16 MTE adapters: TileXR 42b69e3 plans with DeepEP separate tensors.
// Original slot/event pipelines; SHMEM addresses and LL Tensor writes adapted.
#pragma once
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>
#include <deep_ep/impls/ep/ubx_ep16/vector_local_plan.h>
#include <deep_ep/impls/ep/ubx_ep16/vector_send_addresses.h>
#include <deep_ep/impls/ep/ubx_ep16/local_sender_engine.h>
#include <deep_ep/impls/ep/ubx_ep16/receiver_engine.h>
namespace deep_ep::ubx_dispatch_ep16 {
namespace u = deep_ep::ubx_ep16;
__aicore__ inline void CopyInGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes, bool zeroPad=false) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
    AscendC::DataCopyPad(ub, gm, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U},
        AscendC::DataCopyPadExtParams<uint8_t>{zeroPad, 0U,
            static_cast<uint8_t>(zeroPad ? (32U-bytes%32U)%32U : 0U), 0U});
}
__aicore__ inline void ReadGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes, bool zeroPad=false) {
    u::Sync<AscendC::HardEvent::S_MTE2>();
    CopyInGm(address,ub,bytes,zeroPad);
    u::Sync<AscendC::HardEvent::MTE2_S>();
}
__aicore__ inline void ReadGmVector(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    // 目标UB的旧Vector使用由调用方V_MTE2保护；不存在Scalar写入待发布的数据。
    CopyInGm(address,ub,bytes);
    u::Sync<AscendC::HardEvent::MTE2_V>();
}
__aicore__ inline void CopyOutGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
    AscendC::DataCopyPad(gm, ub, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U});
}
__aicore__ inline void WriteGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    u::Sync<AscendC::HardEvent::S_MTE3>();
    CopyOutGm(address,ub,bytes);
    u::Sync<AscendC::HardEvent::MTE3_S>();
}
struct LocalSenderIo {
    AscendC::LocalTensor<uint8_t> workspace;
    AscendC::LocalTensor<uint8_t> tokens;
    const deep_ep::ubx_ep16::BankLayout* mem;
    u::VectorEpoch* epoch; // 每核用本轮 epoch 初始化发送槽。
    int32_t addressEvent=-1;
    int32_t reuse[u::kLocalBatchTokens]={},loadReady[u::kLocalBatchTokens]={};
    uint32_t pending=0U;
    __aicore__ inline void BeginTokens() {
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot) {
            reuse[slot]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            loadReady[slot]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
        }
    }
    __aicore__ inline uint32_t PlanLocal(uint32_t bs, uint32_t rank, uint32_t core) {
        return u::BuildLocalTaskPlan(bs, rank, core, workspace, u::kSenderCount);
    }
    __aicore__ inline void PlanAddresses(uint32_t count,uint32_t rank,uint32_t bs) {
        u::Sync<AscendC::HardEvent::S_V>();
        u::BuildLocalSendAddresses(workspace,count,rank,bs);
        // 地址计算后立即通知，不把后续token初始化纳入Scalar等待；空任务不发送事件。
        if(count!=0U) {
            addressEvent=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_S>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(addressEvent);
        }
    }
    __aicore__ inline void AddressesReady() {
        // 首次读取描述前消费通知，Scalar已确认完成后才归还独占编号。
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(addressEvent);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_S>(addressEvent);
    }
    __aicore__ inline void Acquire(uint32_t slot) {
        // 首次初始化后只由MTE2覆盖payload；本槽最后一份输出完成后才允许搬入。
        if(pending&(1U<<slot)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
            pending&=~(1U<<slot);
        }
    }
    __aicore__ inline void Record(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);pending|=1U<<slot;
    }
    __aicore__ inline void FinishTokenLoads() {
        u::Sync<AscendC::HardEvent::MTE2_S>();
    }
    __aicore__ inline void FinishTokenWrites() {
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot)
            if(pending&(1U<<slot)) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
        // MTE2消费完回执后，复用已被MTE3消费的通知0接回MTE3，不申请第9个同方向编号。
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        u::Sync<AscendC::HardEvent::MTE3_S>();
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot) {
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
        }
    }
    __aicore__ inline uint32_t Load32(uint32_t offset) const {
        return workspace[offset].ReinterpretCast<uint32_t>().GetValue(0U);
    }
    __aicore__ inline uint64_t Load64(uint32_t offset) const {
        return workspace[offset].ReinterpretCast<uint64_t>().GetValue(0U);
    }
    __aicore__ inline void Store32(uint32_t offset, uint32_t value) {
        workspace[offset].ReinterpretCast<uint32_t>().SetValue(0U, value);
    }
    __aicore__ inline void Read(uint64_t address, uint32_t offset, uint32_t bytes) {
        ReadGm(address, workspace[offset], bytes);
    }
    __aicore__ inline void ReadVector(uint64_t address, uint32_t offset, uint32_t bytes) {
        ReadGmVector(address, workspace[offset], bytes);
        if (offset == u::kLocalPeerBases) {
            u::Sync<AscendC::HardEvent::V_S>();
            const auto peers = workspace[offset].ReinterpretCast<uint64_t>();
            for (uint32_t p = 0; p < 16U; ++p) peers.SetValue(p, peers.GetValue(p) + mem->recv);
            u::Sync<AscendC::HardEvent::S_V>();
        }
    }
    __aicore__ inline void InitializeToken(uint32_t offset) {
        const auto token=tokens[offset-u::kLocalTokenOffset];
        // 每轮每槽只初始化一次：尾部96 B保持零、Flag保持本轮epoch；有效数据全部由MTE2覆盖。
        AscendC::Duplicate(token[u::kFlagOffset - u::kZeroPaddingBytes].ReinterpretCast<uint32_t>(),
            0U, u::kZeroPaddingBytes / 4U);
        for (uint32_t fragment = 0U; fragment < u::kLocalFragments; ++fragment) {
            u::CopyEpoch(token[u::LocalFragmentFlagOffset(fragment)].ReinterpretCast<uint32_t>(),
                u::kFlagBytes / 4U,UINT32_MAX,epoch);
        }
    }
    __aicore__ inline void TokenInitReady(uint32_t) {
        u::Sync<AscendC::HardEvent::V_MTE2>();
    }
    __aicore__ inline void ReadTokenBlocks(uint64_t address, uint32_t offset,
        uint16_t blocks, uint32_t bytes, uint32_t dstStride, uint8_t rightPadding) {
        AscendC::GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), uint32_t(blocks) * bytes);
        // GM连续、UB步长单位32 B；padding仅写UB，不扩大GM读取范围，不在每条搬运后等待。
        AscendC::DataCopyPad(tokens[offset-u::kLocalTokenOffset], source,
            AscendC::DataCopyExtParams{blocks, bytes, 0U, dstStride, 0U},
            AscendC::DataCopyPadExtParams<uint8_t>{rightPadding != 0U, 0U, rightPadding, 0U});
    }
    __aicore__ inline void TokenLoaded(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
    __aicore__ inline void WaitLoad(uint32_t slot) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
    __aicore__ inline void Write(uint64_t address, uint32_t offset, uint32_t bytes) {
        WriteGm(address, workspace[offset], bytes);
    }
    template <class Trace>
    __aicore__ inline void Issue(uint64_t address, uint32_t offset, uint32_t bytes,
        Trace&, uint32_t, uint32_t, uint32_t) {
        AscendC::GlobalTensor<uint8_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
        // payload只由Vector/MTE2写入，逐槽MTE2_MTE3已保护源，不逐片重发S_MTE3。
        // 引擎统一记录地址计算及本次提交；不再为不存在的逐片同步产生空窗口。
        AscendC::DataCopyPad(target, tokens[offset-u::kLocalTokenOffset], AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U});
    }
};
__aicore__ inline void CopyRouteIn(uint64_t address,const AscendC::LocalTensor<uint8_t>& ub,uint32_t bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),bytes);
    AscendC::DataCopy(ub,gm,bytes);
}
// 仅写路由协议的32 B轮次槽；准备完成、排空及doorbell顺序由原调用方管理。
__aicore__ inline void CopyRouteOut(uint64_t address,const AscendC::LocalTensor<uint8_t>& ub,uint32_t bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),bytes);
    AscendC::DataCopy(gm,ub,bytes);
}
// 机内复制使用与token相同的512 B片内可见性协议。
__aicore__ inline void CopyLocalRouteBlocks(uint64_t address,const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t count,uint32_t bytes,uint32_t gmGap,uint32_t ubGap) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),(count-1U)*(bytes+gmGap)+bytes);
    AscendC::DataCopyPad(ub,gm,AscendC::DataCopyExtParams{uint16_t(count),bytes,gmGap,ubGap,0U},
        AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
}
template<class Trace>
__aicore__ inline void PublishLocalRoute(uint64_t input,uint64_t localTarget,uint64_t pairedTarget,uint32_t bs,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace trace) {
    trace.Mark(u::profile::LocalRoutePublishBegin);
    const uint32_t count=u::LocalRouteFragmentCount(bs),tail=u::LocalRouteTailBytes(bs);
    const uint32_t last=(count-1U)*u::kLocalRouteFragmentBytes;
    CopyLocalRouteBlocks(input,w,count-1U,u::kLocalRouteFragmentDataBytes,0U,1U);
    CopyRouteIn(input+(count-1U)*u::kLocalRouteFragmentDataBytes,w[last],tail);
    u::Sync<AscendC::HardEvent::MTE2_V>();
    AscendC::Duplicate(w[last+tail].ReinterpretCast<uint32_t>(),uint32_t(0),
        (u::kLocalRouteFragmentDataBytes-tail)/4U);
    AscendC::PipeBarrier<PIPE_V>();
    for(uint32_t fragment=0U;fragment<count;++fragment)
        epoch.Copy(w[fragment*u::kLocalRouteFragmentBytes+u::kLocalRouteFragmentDataBytes]
            .ReinterpretCast<uint32_t>(),8U);
    u::Sync<AscendC::HardEvent::V_MTE3>();
    // Both MTE3 writes consume this same immutable fragmented route.
    CopyRouteOut(localTarget,w,u::LocalRouteCopySlotBytes(bs));
    CopyRouteOut(pairedTarget,w,u::LocalRouteCopySlotBytes(bs));
    // Drain both destinations before the receiver reuses its route workspace.
    u::Sync<AscendC::HardEvent::MTE3_S>();
    trace.Mark(u::profile::LocalRoutePublishEnd);
}
// One complete epoch sample; never wait for remote publication here.
__aicore__ inline bool TryLocalRoute(uint64_t slot,uint32_t count,
    const AscendC::LocalTensor<uint8_t>& scratch,u::VectorEpoch& epoch) {
    const uint32_t words=count*8U,lanes=(words+63U)&~63U;
    const auto flags=scratch.ReinterpretCast<uint32_t>();
    const auto mask=scratch[512U];
    AscendC::Duplicate(flags,uint32_t(0),lanes);
    u::Sync<AscendC::HardEvent::V_MTE2>();
    CopyLocalRouteBlocks(slot+u::kLocalRouteFragmentDataBytes,scratch,count,32U,
        u::kLocalRouteFragmentDataBytes,0U);
    u::Sync<AscendC::HardEvent::MTE2_V>();
    u::MatchEpoch(mask,flags,lanes,UINT32_MAX,&epoch);
    AscendC::PipeBarrier<PIPE_V>();
    uint64_t ready=0U;
    AscendC::GatherMask(scratch[768U].ReinterpretCast<uint32_t>(),flags,
        mask.ReinterpretCast<uint32_t>(),true,words,AscendC::GatherMaskParams{1U,1U,8U,0U},ready);
    u::Sync<AscendC::HardEvent::V_S>();
    return ready==words;
}
__aicore__ inline void WaitLocalRoute(uint64_t slot,uint32_t count,
    const AscendC::LocalTensor<uint8_t>& scratch,u::VectorEpoch& epoch) {
    const uint32_t words=count*8U,lanes=(words+63U)&~63U;
    const auto flags=scratch.ReinterpretCast<uint32_t>();
    const auto mask=scratch[512U];
    AscendC::Duplicate(flags,uint32_t(0),lanes);
    for(;;) {
        u::Sync<AscendC::HardEvent::V_MTE2>();
        CopyLocalRouteBlocks(slot+u::kLocalRouteFragmentDataBytes,scratch,count,32U,
            u::kLocalRouteFragmentDataBytes,0U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        u::MatchEpoch(mask,flags,lanes,UINT32_MAX,&epoch);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t ready=0U;
        AscendC::GatherMask(scratch[768U].ReinterpretCast<uint32_t>(),flags,
            mask.ReinterpretCast<uint32_t>(),true,words,AscendC::GatherMaskParams{1U,1U,8U,0U},ready);
        u::Sync<AscendC::HardEvent::V_S>();
        if(ready==words) return;
    }
}
template<class Trace>
__aicore__ inline void ReadLocalRoute(uint64_t original,uint64_t incoming,uint32_t bs,uint32_t lane,
    uint32_t sourceLane,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace trace) {
    trace.Mark(u::profile::LocalRouteReceiveBegin);
    epoch.Prepare();
    if(sourceLane==lane) {
        CopyRouteIn(original,w,u::LocalRouteBytes(bs));
    } else {
        const uint64_t slot=incoming+uint64_t(sourceLane)*u::LocalRouteCopySlotBytes(bs);
        const uint32_t count=u::LocalRouteFragmentCount(bs);
        WaitLocalRoute(slot,count,w,epoch);
        CopyLocalRouteBlocks(slot,w,count-1U,u::kLocalRouteFragmentDataBytes,32U,0U);
        CopyRouteIn(slot+uint64_t(count-1U)*u::kLocalRouteFragmentBytes,
            w[(count-1U)*u::kLocalRouteFragmentDataBytes],u::LocalRouteTailBytes(bs));
    }
    u::Sync<AscendC::HardEvent::MTE2_V>();
    u::Sync<AscendC::HardEvent::V_S>();
    trace.Mark(u::profile::LocalRouteReceiveEnd,sourceLane);
}
// LL dense-only adapter: callers must disable PrepareIdentity before using
// direct MTE2->MTE3 payload notifications. Flag sampling remains on Vector.
struct ReceiverDeviceIo {
    AscendC::LocalTensor<uint8_t> workspace;
    AscendC::TPipe* pipe;
    DispatchContext* ctx;
    const u::BankLayout* mem;
    bool llCountsPending=false;
    // EP16每槽、EP32每组各自持有搬出完成事件，保护槽和输入通知的复用。
    int32_t ids[u::kReceiverGroups]={};uint32_t pending=0U;
    int32_t tailReady[u::kReceiverSlotsPerGroup==1U?u::kReceiverSlots:1U]={};
    int32_t tailConsumed=-1;bool tailPending=false;
    int32_t loadReady[u::kReceiverLoadChannels]={};
    int32_t sampleReady=-1;
    uint32_t loadOwner[u::kReceiverLoadChannels]={};
    __aicore__ inline void Init() {
        for(uint32_t group=0U;group<u::kReceiverGroups;++group)
            ids[group]=pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        if(u::kReceiverSlotsPerGroup>1U) {
            tailReady[0]=pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
            tailConsumed=pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        }
    }
    __aicore__ inline void BeginTokens() {
        static_assert(u::kReceiverSlotsPerGroup==1U,"direct payload events require per-slot output");
        sampleReady=pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        for(uint32_t channel=0U;channel<u::kReceiverLoadChannels;++channel) {
            loadReady[channel]=pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
            if(u::kReceiverSlotsPerGroup>1U) loadOwner[channel]=u::kReceiverGroups;
        }
        if(u::kReceiverSlotsPerGroup==1U) {
            // 路由和目录已完成，之后每槽独占一个Vector到MTE3的通知。
            for(uint32_t slot=0U;slot<u::kReceiverSlots;++slot)
                tailReady[slot]=pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        }
    }
    __aicore__ inline void SampleToVector() {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(sampleReady);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(sampleReady);
    }
    __aicore__ inline void ScalarToVector() { u::Sync<AscendC::HardEvent::S_V>(); }
    __aicore__ inline void VectorToScalar() { u::Sync<AscendC::HardEvent::V_S>(); }
    __aicore__ inline void VectorToMte2() { u::Sync<AscendC::HardEvent::V_MTE2>(); }
    __aicore__ inline void VectorToMte3() { u::Sync<AscendC::HardEvent::V_MTE3>(); }
    __aicore__ inline void Mte2ToVector() { u::Sync<AscendC::HardEvent::MTE2_V>(); }
    __aicore__ inline void Read(uint64_t address,uint32_t offset,uint32_t bytes) { ReadGm(address,workspace[offset],bytes); }
    __aicore__ inline void ReadVector(uint64_t address,uint32_t offset,uint32_t bytes) { ReadGmVector(address,workspace[offset],bytes); }
    __aicore__ inline void Write(uint64_t address,uint32_t offset,uint32_t bytes) {
        if (address == uint64_t(ctx->view.local_ptr()) + mem->descriptor) {
            // Product statistics are not consumed by the receiver pipeline.
            llCountsPending=true;
            return;
        }
        WriteGm(address,workspace[offset],bytes);
        if (llCountsPending && address == uint64_t(ctx->view.local_ptr()) +
                mem->plan + u::kDenseGlobalReady) {
            // WriteGm drains MTE3: all receiver bases and GlobalReady are visible
            // before the LL conversion. This core has not begun payload IO;
            // its conversion scratch remains disjoint from the live directory.
            llCountsPending=false;
            EmitLlCounts();
        }
    }
    // Convert the original vector planner's counts/exclusive prefixes to LL's
    // inclusive expert/source prefix. No independent Count exchange or plan.
    __aicore__ inline void EmitLlCounts() {
        // Count conversion runs before payload IO; scratch is below the live directory.
        constexpr uint32_t countsOffset=16384U, prefixOffset=18432U, basesOffset=20480U;
        constexpr uint32_t outputOffset=24576U, totalsOffset=26624U;
        const auto counts=workspace[countsOffset].ReinterpretCast<uint32_t>();
        const auto prefix=workspace[prefixOffset].ReinterpretCast<uint32_t>();
        const auto bases=workspace[basesOffset].ReinterpretCast<uint32_t>();
        const auto output=workspace[outputOffset].ReinterpretCast<uint32_t>();
        const auto totals=workspace[totalsOffset].ReinterpretCast<int64_t>();
        const uint64_t plan=uint64_t(ctx->view.local_ptr())+mem->plan;
        ReadGm(plan+32U,workspace[countsOffset],u::kDenseCountBytes);
        ReadGm(plan+32U+u::kDensePrefixes,workspace[prefixOffset],u::kDensePrefixBytes);
        ReadGm(plan+u::kDenseGroupBases,workspace[basesOffset],u::kDenseGroupBasesBytes);
        // Each ReadGm has joined MTE2 to Scalar. Publish that dependency to
        // Vector before gathering the source-major plan into expert-major LL rows.
        u::Sync<AscendC::HardEvent::S_V>();
        auto* countPtr=reinterpret_cast<__ubuf__ uint32_t*>(counts.GetPhyAddr());
        auto* prefixPtr=reinterpret_cast<__ubuf__ uint32_t*>(prefix.GetPhyAddr());
        auto* basePtr=reinterpret_cast<__ubuf__ uint32_t*>(bases.GetPhyAddr());
        auto* outputPtr=reinterpret_cast<__ubuf__ uint32_t*>(output.GetPhyAddr());
        auto* totalPtr=reinterpret_cast<__ubuf__ uint32_t*>(totals.GetPhyAddr());
        __VEC_SCOPE__ {
            namespace R=AscendC::MicroAPI;
            auto all=R::CreateMask<uint32_t>();
            R::RegTensor<int32_t> indices;R::Arange(indices,0);
            auto& lane=reinterpret_cast<R::RegTensor<uint32_t>&>(indices);
            R::RegTensor<uint32_t> position,expert,source,index,mask,n,prefixValue,base,value;
            R::Duplicate(mask,15U);
            for(uint16_t batch=0U;batch<6U;++batch) {
                R::Adds(position,lane,batch*64U,all);
                R::ShiftRights(expert,position,int16_t(4),all);
                R::And(source,position,mask,all);
                R::ShiftLefts(index,source,int16_t(5),all);
                R::Add(index,index,expert,all);
                R::DataCopyGather(n,countPtr,index,all);
                R::DataCopyGather(prefixValue,prefixPtr,index,all);
                R::DataCopyGather(base,basePtr,expert,all);
                R::Add(value,n,prefixValue,all);
                R::Add(value,value,base,all);
                R::DataCopy(outputPtr+batch*64U,value,all);
            }
            // Last-source exclusive prefix + count is the expert total.
            // Store explicit low/high words to preserve the int64 LL output ABI.
            R::MaskReg valid;
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(valid,lane,24U,all);
            R::Adds(index,lane,15U*32U,all);
            R::DataCopyGather(n,countPtr,index,valid);
            R::DataCopyGather(prefixValue,prefixPtr,index,valid);
            R::Add(value,n,prefixValue,valid);
            R::ShiftLefts(index,lane,int16_t(1),valid);
            R::DataCopyScatter(totalPtr,value,index,valid);
            R::Adds(index,index,1U,valid);
            R::Duplicate(value,0U);
            R::DataCopyScatter(totalPtr,value,index,valid);
        }
        // WriteGm publishes Scalar->MTE3; join Vector first, keeping the same
        // drained output lifetime and GlobalReady ordering as the scalar path.
        u::Sync<AscendC::HardEvent::V_S>();
        WriteGm(uint64_t(ctx->send_counts),workspace[outputOffset],384U*4U);
        WriteGm(uint64_t(ctx->expert_token_nums),workspace[totalsOffset],24U*8U);
    }
    __aicore__ inline void Sample(uint64_t address,uint32_t offset) {
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address+480U),4096U-480U);
        AscendC::DataCopyPad(workspace[offset],gm,AscendC::DataCopyExtParams{8U,32U,480U,0U,0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    }
    __aicore__ inline void Acquire(uint32_t group) {
        const uint32_t bit=1U<<group;
        // 覆盖UB组或复用其输入事件前等待本组搬出；其他组不排空，短批也按整组回收。
        if(pending&bit) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);pending&=~bit;
            if(u::kReceiverSlotsPerGroup>1U) {
                for(uint32_t channel=0U;channel<u::kReceiverLoadChannels;++channel)
                    if(loadOwner[channel]==group) loadOwner[channel]=u::kReceiverGroups;
            }
        }
    }
    __aicore__ inline void Load(uint64_t address,uint32_t offset,uint32_t channel) {
        if(u::kReceiverSlotsPerGroup>1U) {
            // 短批也按通知实际归属等待旧组搬出。
            if(loadOwner[channel]<u::kReceiverGroups) Acquire(loadOwner[channel]);
            loadOwner[channel]=offset/(u::kReceiverSlotsPerGroup*u::kSlotBytes);
        }
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),4096U);
        // 固定TileXR的输入模式：每512 B读480 B，UB紧排3840 B并保留weights[8]。
        AscendC::DataCopyPad(workspace[offset],gm,AscendC::DataCopyExtParams{8U,480U,32U,0U,0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[channel]);
    }
    __aicore__ inline void WaitLoad(uint32_t channel) {
        // LL payload has no Vector consumer after identity preparation is disabled.
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[channel]);
    }
    __aicore__ inline void BeforeTail() {
        if(tailPending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(tailConsumed);tailPending=false;
        }
    }
    __aicore__ inline void BeginOutput(uint32_t offset) {
        const uint32_t index=u::kReceiverSlotsPerGroup==1U?offset/u::kSlotBytes:0U;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tailReady[index]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tailReady[index]);
        if(u::kReceiverSlotsPerGroup>1U) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(tailConsumed);tailPending=true;
        }
    }
    __aicore__ inline void CopyOutput(uint64_t address,uint32_t offset,uint32_t rows) {
        AscendC::GlobalTensor<uint8_t> gm;
        const uint32_t bytes=rows*u::kReceiverRowBytes;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),bytes);
        AscendC::DataCopy(gm,workspace[offset],bytes);
    }
    __aicore__ inline void Output(uint64_t address,uint32_t offset,uint32_t rows) {
        BeginOutput(offset);
        CopyOutput(address,offset,rows);
    }
    __aicore__ inline void OutputDense(uint64_t,uint32_t offset,uint32_t count,const uint32_t* rows) {
        // WaitLoad connects MTE2 directly to MTE3; no Vector writes these payload bytes.
        for(uint32_t i=0U;i<count;++i) {
            const auto token=workspace[offset+i*u::kSlotBytes];
            CopyOutGm(uint64_t(ctx->expand_x)+uint64_t(rows[i])*u::kHiddenBytes,token,u::kHiddenBytes);
            CopyOutGm(uint64_t(ctx->dynamic_scales)+uint64_t(rows[i])*u::kScaleBytes,
                token[u::kHiddenBytes],u::kScaleBytes);
        }
    }
    __aicore__ inline void Record(uint32_t group) {
        // 完成通知位于整组DMA之后，下一次覆盖组中任意槽前消费。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);pending|=1U<<group;
    }
    __aicore__ inline void Flush() { u::Sync<AscendC::HardEvent::MTE3_S>(); }
    __aicore__ inline void Finish() {
        if(tailPending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(tailConsumed);tailPending=false;
            // 最后一条回执先由Vector消费，再连接到MTE3排空，随后才能归还编号。
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tailReady[0]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tailReady[0]);
        }
        for(uint32_t group=0U;group<u::kReceiverGroups;++group)
            if(pending&(1U<<group)) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);
        // 全部组完成经MTE2连接到MTE3_S；组DMA完成也保证其输入通知已被Vector消费。
        // Reuse an owned event: all eight MTE2_MTE3 IDs are allocated above.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        Flush();pending=0U;
        for(uint32_t group=0U;group<u::kReceiverGroups;++group)
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(ids[group]);
        for(uint32_t channel=0U;channel<u::kReceiverLoadChannels;++channel) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loadReady[channel]);
        }
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(sampleReady);
        for(const int32_t event:tailReady)
            pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(event);
        if(u::kReceiverSlotsPerGroup>1U)
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(tailConsumed);
    }
};

} // namespace deep_ep::ubx_dispatch_ep16
