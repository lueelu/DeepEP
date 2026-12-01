// Copyright (c) 2026, Lu Lu
// TileXR UBX complete dispatch@443c0696: original roles, plans and MTE pipelines.
// Adaptations: SHMEM contiguous sources, LL double banks/Tensors, per-core epoch.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_io.hpp>
#include <deep_ep/comm/rdma.hpp>
#include <deep_ep/comm/rdma_batch_encode.hpp>
namespace deep_ep::ubx_dispatch {
constexpr uint32_t kMaskOffset=u::kFullRouteBytes;
constexpr uint32_t kTaskOffset=kMaskOffset+u::kVectorPlanBytes;
constexpr uint32_t kPackOffset=ubx::Align(kTaskOffset+u::kMaxTasks*sizeof(u::SendTask));
constexpr uint32_t kSendScratch=kPackOffset+u::kDoubleRelayBytes;
constexpr uint32_t kLocalBegin=16U, kRelayBegin=24U, kReceiverBegin=40U;
constexpr uint32_t kRelayWorkers=24U;
static_assert(kSendScratch+rdma::kScratchBytes < u::ReceiverUbLayout(32U,1U).bytes,"sender scratch fits receiver UB");

// P6-validated queue machinery; all application QPs remain exclusively owned
// by this layer for the Session lifetime. QP0 belongs to SHMEM controls.
__aicore__ inline void CheckRdma(rdma::Status status) {
    EP_DEVICE_ASSERT(status==rdma::Status::success);
}
__aicore__ inline void BindRdma(const DispatchContext& ctx,uint32_t peer,uint32_t qp,
                               rdma::QueueContext& queue) {
    auto* stage=comm::Stage(ctx.view,rdma::kCoreBytes);
    const uint64_t control=uint64_t(ctx.view.rdma_stage_base)+ubx::QueueControlOffset(ctx.core.count);
    const uint32_t gid=rdma::detail::read_u32(control);
    const uint64_t state=control+512U+uint64_t(ctx.core.index)*ubx::kQueueStateStride;
    CheckRdma(rdma::bind_queue(queue,peer,qp,stage,rdma::kCoreBytes,
        comm::RemoteAddress(ctx.view,peer,0),ctx.view.peer_mem_bytes,state,state+64U,gid));
}
static_assert(512U+ubx::kCores*ubx::kQueueStateStride<=ubx::kQueueControlBytes);
// Fixed independent staging bands. A short packet leaves unused gaps; the NIC
// gathers only the valid H / padded scales / weights / epoch segments.
constexpr uint32_t kStageScales=ubx::SglPacketLayout::scales;
constexpr uint32_t kStageWeights=ubx::SglPacketLayout::weights;
constexpr uint32_t kStageFlag=ubx::SglPacketLayout::flag;
constexpr uint32_t kStageStride=ubx::SglPacketLayout::stride;
static_assert(u::kMaxOwnedTasks*kStageStride<=rdma::kCoreBytes);

__aicore__ inline uint64_t IncomingRoute(const DispatchContext& ctx,const ubx::BankLayout& mem,uint32_t lane) {
    const uint32_t peer=ctx.view.rank/16U*16U+(ctx.view.rank%16U/4U)*4U+lane%4U;
    return uint64_t(ctx.view.peer_ptr(peer))+mem.RouteRx(lane);
}
// Pack int32 routing to the original uint16 wire. Invalid -1 remains 0xffff.
__aicore__ inline void PackRoute(uint32_t bs,const AscendC::LocalTensor<uint8_t>& w) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(w.GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(w[u::kFullRouteBytes].GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::Reg;
        R::RegTensor<int32_t> lanes;
        R::RegTensor<uint32_t> even,odd,lower,upper,mask,packed;
        auto all=R::CreateMask<uint32_t>();
        R::Arange(lanes,0);
        R::ShiftLefts(even,reinterpret_cast<R::RegTensor<uint32_t>&>(lanes),int16_t(1),all);
        R::Adds(odd,even,1U,all);R::Duplicate(mask,65535U);
        for(uint16_t block=0U;block<bs/16U;++block) {
            R::DataCopyGather(lower,input+block*128U,even,all);
            R::DataCopyGather(upper,input+block*128U,odd,all);
            R::And(lower,lower,mask,all);R::ShiftLefts(upper,upper,int16_t(16),all);
            R::Or(packed,lower,upper,all);R::DataCopy(output+block*64U,packed,all);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
__aicore__ inline uint32_t SendRoute(const DispatchContext& ctx,const ubx::BankLayout& mem,
    uint32_t worker,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,
    rdma::QueueContext& queue) {
    ReadGmVector(uint64_t(ctx.expert_ids),w,u::LocalRouteBytes(mem.bs));
    PackRoute(mem.bs,w);
    const auto packet=w[u::kFullRouteBytes];
    epoch.Copy(packet[u::RouteFlagOffset(mem.bs)].ReinterpretCast<uint32_t>(),8U);
    u::Sync<AscendC::HardEvent::V_MTE3>();
    auto* source=comm::Stage(ctx.view,u::RouteSlotBytes(mem.bs));
    CopyOutGm(uint64_t(source),packet,u::RouteSlotBytes(mem.bs));
    u::Sync<AscendC::HardEvent::MTE3_S>();
    const uint32_t peer=(1U-ctx.view.rank/16U)*16U+worker*4U+ctx.view.rank%4U;
    BindRdma(ctx,peer,9U,queue);
    CheckRdma(rdma::post_send(queue,mem.RouteRx(ctx.view.rank%16U),0,
                              u::RouteSlotBytes(mem.bs),w));
    return peer;
}
__aicore__ inline void ReadPeerRoute(const DispatchContext& ctx,const ubx::BankLayout& mem,uint32_t lane,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    const uint64_t slot=IncomingRoute(ctx,mem,lane);
    WaitRouteFlag(slot+u::RouteFlagOffset(mem.bs),w,epoch);
    ReadRdmaRoute(slot,mem.bs,w[u::ReceiverUbLayout(mem.bs,1U).flags],w);
    u::Sync<AscendC::HardEvent::V_S>();
}
__aicore__ inline void ReadRelayRoutes(const DispatchContext& ctx,const ubx::BankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch) {
    for(uint32_t group=0U;group<2U;++group) {
        const uint32_t lane=ctx.view.rank%8U+group*8U;
        const uint64_t slot=IncomingRoute(ctx,mem,lane);
        WaitRouteFlag(slot+u::RouteFlagOffset(mem.bs),w[u::kRelayPlanIndices],epoch);
        ReadRdmaRoute(slot,mem.bs,w[u::kRelayPlanIndices],w[u::kRelayRoutesOffset+group*u::kFullRouteBytes]);
    }
}

// Preserve UBX vector plan and contiguous OwnedTasks assignment. Only source
// gathering changes: registered source bands form one four-SGE remote packet.
__aicore__ inline bool SendPayload(const DispatchContext& ctx,const ubx::BankLayout& mem,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,uint32_t peer,
    rdma::QueueContext& queue) {
    ReadGmVector(uint64_t(ctx.expert_ids),w,mem.bs*8U*4U);
    u::Sync<AscendC::HardEvent::S_V>();
    const uint32_t group=ctx.core.index/8U;
    u::CompareRouteMasks(mem.bs,(1U-ctx.view.rank/16U)*16U+group*8U,8U,
        w.ReinterpretCast<uint32_t>(),w[kMaskOffset]);
    const auto records=w[kTaskOffset].ReinterpretCast<uint32_t>();
    uint32_t count=0U;
    u::PackFullMasks(mem.bs,w[kMaskOffset],records,count);
    const auto owned=u::OwnedTasks(count,ctx.core.index%8U);
    BindRdma(ctx,peer,ctx.core.index%8U+1U,queue);
    const auto scratch=w[kSendScratch];
    rdma::detail::DeviceIo io(scratch);
    uint32_t batch=0U;
    for(uint32_t task=owned.first;task<owned.first+owned.count;++task) {
        const uint32_t token=records.GetValue(task*2U),n=records.GetValue(task*2U+1U);
        const uint32_t body=n*u::kPayloadBytes;
        const auto packet=w[kPackOffset];
        u::Sync<AscendC::HardEvent::V_MTE2>();
        CopyInGm(uint64_t(ctx.x)+uint64_t(token)*u::kHiddenBytes,packet,n*u::kHiddenBytes);
        for(uint32_t i=0U;i<n;++i)
            CopyInGm(uint64_t(ctx.input_scales)+uint64_t(token+i)*u::kScaleBytes,
                packet[n*u::kHiddenBytes+i*u::kPaddedScaleBytes],u::kScaleBytes,true);
        CopyInGm(uint64_t(ctx.expert_scales)+uint64_t(token)*u::kWeightBytes,
            packet[n*(u::kHiddenBytes+u::kPaddedScaleBytes)],n*u::kWeightBytes);
        epoch.Copy(packet[body].ReinterpretCast<uint32_t>(),8U);
        u::Sync<AscendC::HardEvent::MTE2_MTE3>();
        u::Sync<AscendC::HardEvent::V_MTE3>();
        const uint32_t offset=(task-owned.first)*kStageStride;
        auto* source=comm::Stage(ctx.view,offset+kStageStride)+offset;
        CopyOutGm(uint64_t(source),packet,n*u::kHiddenBytes);
        CopyOutGm(uint64_t(source)+kStageScales,packet[n*u::kHiddenBytes],n*u::kPaddedScaleBytes);
        CopyOutGm(uint64_t(source)+kStageWeights,packet[n*(u::kHiddenBytes+u::kPaddedScaleBytes)],n*u::kWeightBytes);
        CopyOutGm(uint64_t(source)+kStageFlag,packet[body],32U);
        // Reusing the packet UB requires completion; registered staging remains
        // untouched until Quiet after local receive, even across batch publishes.
        u::Sync<AscendC::HardEvent::MTE3_S>();
        const bool commit=batch==1U || task+1U==owned.first+owned.count;
        ++batch;
        if(commit) {
            u::Sync<AscendC::HardEvent::S_V>();
            rdma::encode_four_sge_batch(queue.queue,queue.state,scratch,records,
                task+1U-batch,batch,(task+1U-batch-owned.first)*kStageStride,kStageStride,
                mem.Landing(ctx.view.rank),u::kRelaySlotBytes,u::kHiddenBytes,
                u::kPaddedScaleBytes,u::kWeightBytes,kStageScales,kStageWeights,kStageFlag);
            u::Sync<AscendC::HardEvent::V_MTE3>();
            CheckRdma(rdma::post_send_batch(queue.queue,queue.state,io,0,batch,batch*2U));
            rdma::detail::save_state(queue.state_address,queue.state);
            batch=0U;
        }
    }
    return owned.count!=0U;
}

__aicore__ inline u::ReceiverLaunchArgs ReceiverArgs(const DispatchContext& ctx,const ubx::BankLayout& mem) {
    const uint64_t local=uint64_t(ctx.view.local_ptr());
    return {local+mem.recv,uint64_t(ctx.expand_x),local+mem.descriptor,0U,
        32U*mem.bs*8U,ctx.view.rank,mem.bs,local+mem.plan};
}
template<class Layout>
__aicore__ inline void Run(DispatchContext& ctx,__ubuf__ Layout*) {
    EP_DEVICE_ASSERT(ubx::Supported(ctx.view.num_ranks,ctx.core.count,ctx.num_tokens,
        Layout::kNumHiddenElems,Layout::kNumTopk,Layout::kNumExperts,Layout::kPrequantizedMode));
    static_assert(u::ReceiverUbLayout(128U,1U).bytes+u::kVectorEpochBytes <= Layout::kNumUbBytes,
        "UBX per-core workspace fits the configured UB");
    const uint32_t core=ctx.core.index,rank=ctx.view.rank;
    const ubx::BankLayout mem(ctx.num_tokens,uint32_t(ctx.window_offset/ubx::kWindowBytes));
    const uint32_t workBytes=core>=kLocalBegin && core<kReceiverBegin ? u::kRelayWorkspaceBytes :
        u::ReceiverUbLayout(mem.bs,1U).bytes;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,workBytes+u::kVectorEpochBytes);
    const auto w=buffer.Get<uint8_t>();
    u::VectorEpoch epoch(w[workBytes]);
    const uint64_t epochAddress=uint64_t(ctx.view.local_ptr())+core*512U+ubx::kEpochOffset;
    epoch.Begin(epochAddress);
    u::NoSenderProfile trace;
    const auto receiver=ReceiverArgs(ctx,mem);
    const uint64_t peerTable=uint64_t(ctx.view.peer_words+rank/16U*16U);
    if(core<kLocalBegin) {
        const uint32_t peer=(1U-rank/16U)*16U+(core/8U)*8U+rank%8U;
        rdma::QueueContext queue{};
        const bool pending=SendPayload(ctx,mem,w,epoch,peer,queue);
        // Original overlap: receive this source from the local host before CQ drain.
        ReadLocalRoute(uint64_t(ctx.expert_ids),uint64_t(ctx.view.local_ptr())+mem.localRoutes,
            mem.bs,rank%16U,core,w,epoch,trace);
        ReceiverDeviceIo io{w,&pipe,&ctx,&mem};io.Init();
        const auto status=u::ReceiveDenseSource<false>(io,receiver,rank/16U*16U+core,w,trace,epoch);
        EP_DEVICE_ASSERT(status==0U);
        if(pending) CheckRdma(rdma::quiet(queue,w));
        epoch.Join();
    } else if(core<kReceiverBegin) {
        const bool localSender=core<kRelayBegin;
        const uint32_t worker=localSender ? 16U+core-kLocalBegin : core-kRelayBegin;
        LocalSenderIo localIo{w[u::kRelayRoutesOffset],w,&mem,&epoch};
        if(localSender) {
            u::LocalSenderLaunchArgs args{uint64_t(ctx.expert_ids),uint64_t(ctx.x),uint64_t(ctx.input_scales),
                uint64_t(ctx.expert_scales),peerTable,rank,mem.bs,u::kScaleBytes};
            u::SendLocalTokens(localIo,args,core-kLocalBegin,trace);
            localIo.FinishTokenLoads();
        }
        uint32_t routePeer=UINT32_MAX;
        rdma::QueueContext routeQueue{};
        if(worker<4U) routePeer=SendRoute(ctx,mem,worker,w,epoch,routeQueue);
        ReadRelayRoutes(ctx,mem,w,epoch);
        const uint32_t source=(1U-rank/16U)*16U+rank%8U;
        u::RelayLaunchArgs args{};
        args.relayBuffer=uint64_t(ctx.view.local_ptr())+mem.Landing(source);
        args.upperSourceBuffer=uint64_t(ctx.view.local_ptr())+mem.Landing(source+8U);
        args.recvBases=peerTable;args.rank=rank;args.bs=mem.bs;
        RelayDeviceIo io{w,&pipe,&mem};u::RelayProfile profile{};
        u::PrepareRelayWork<kRelayWorkers>(io,args,worker,w,profile,trace);
        if(localSender) localIo.FinishTokenWrites();
        io.Init();
        const auto status=u::RunPreparedRelay(io,args,worker,w,profile,trace,UINT32_MAX,&epoch);
        EP_DEVICE_ASSERT(status==0U);
        if(routePeer!=UINT32_MAX) CheckRdma(rdma::quiet(routeQueue,w));
    } else {
        const uint32_t lane=core-kReceiverBegin;
        ReceiverDeviceIo io{w,&pipe,&ctx,&mem};io.Init();
        if(lane!=rank%16U) {
            const uint32_t target=rank/16U*16U+lane;
            PublishLocalRoute(uint64_t(ctx.expert_ids),uint64_t(ctx.view.peer_ptr(target))+mem.LocalRoute(rank%16U),
                mem.bs,w,epoch,trace);
        }
        if(lane==0U) u::receiver_plan::PublishDenseGroup(io,receiver,w,rank/16U,epoch,trace);
        ReadPeerRoute(ctx,mem,lane,w,epoch);
        const uint32_t source=(1U-rank/16U)*16U+lane;
        const auto status=u::ReceiveDenseSource<true>(io,receiver,source,w,trace,epoch);
        EP_DEVICE_ASSERT(status==0U);
        epoch.Join();
    }
    // All original per-core pipelines are drained. No SyncAll, rank barrier,
    // or cross-core epoch publisher: the next launch follows this kernel.
    CopyOutGm(epochAddress,epoch.Values().ReinterpretCast<uint8_t>(),32U);
    u::Sync<AscendC::HardEvent::MTE3_S>();
    epoch.ReleaseJoin();
}
} // namespace deep_ep::ubx_dispatch
