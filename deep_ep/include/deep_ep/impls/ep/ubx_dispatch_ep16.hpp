// EP16 MTE path adapted from TileXR 42b69e3. EP32 is compiled separately.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_send.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
template<class Layout>
__aicore__ inline void Run(DispatchContext& ctx,__ubuf__ Layout*) {
    EP_DEVICE_ASSERT(ctx.view.num_ranks==16U && ctx.view.ranks_per_host==16U);
    EP_DEVICE_ASSERT(ubx::Supported(ctx.view.num_ranks,ctx.core.count,ctx.num_tokens,
        Layout::kNumHiddenElems,Layout::kNumTopk,Layout::kNumExperts,Layout::kPrequantizedMode));
    static_assert(u::ReceiverUbLayout(128U,1U).bytes+u::kVectorEpochBytes<=Layout::kNumUbBytes,
        "EP16 receiver UB capacity");
    static_assert(u::kLocalWorkspaceBytes+u::kVectorEpochBytes<=Layout::kNumUbBytes,
        "EP16 sender UB capacity");
    const uint32_t core=ctx.core.index,rank=ctx.view.rank;
    const u::BankLayout mem(ctx.num_tokens,uint32_t(ctx.window_offset/ubx::kWindowBytes));
    const uint32_t bytes=u::IsSender(core)?u::kLocalWorkspaceBytes:u::ReceiverUbLayout(mem.bs,1U).bytes;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,bytes+u::kVectorEpochBytes);
    const auto w=buffer.Get<uint8_t>();
    u::VectorEpoch epoch(w[bytes]);
    const uint64_t local=uint64_t(ctx.view.local_ptr());
    const uint64_t epochAddress=local+core*512U+ubx::kEpochOffset;
    epoch.Begin(epochAddress);
    u::NoSenderProfile trace;
    if(u::IsSender(core)) {
        const u::LocalSenderLaunchArgs args{uint64_t(ctx.expert_ids),uint64_t(ctx.x),
            uint64_t(ctx.input_scales),uint64_t(ctx.expert_scales),uint64_t(ctx.view.peer_words),rank,mem.bs};
        const uint32_t paired=rank^u::kRelayPairedRankBit;
        const Ep16RouteArgs routes{local+mem.LocalRoute(paired),
            uint64_t(ctx.view.peer_ptr(paired))+mem.mirror,local+mem.mirror};
        const auto plan=PrepareEp16Send(args,routes,core,w,epoch,trace);
        SendEp16Mem(args,routes,mem,plan,w,epoch,trace);
    } else {
        const uint32_t source=u::ReceiverSource(core);
        const bool upper=core>=u::kUpperReceiverBegin;
        // DeepEP routes are ordinary input tensors, not IPC allocations. Publish
        // epoch-protected copies locally and to the pair before either side waits.
        if(!upper && source==(rank^u::kRelayPairedRankBit)) {
            PublishLocalRoute(uint64_t(ctx.expert_ids),local+mem.LocalRoute(rank),
                uint64_t(ctx.view.peer_ptr(rank^u::kRelayPairedRankBit))+mem.LocalRoute(rank),
                mem.bs,w,epoch,trace);
        }
        const uint64_t owner=uint64_t(ctx.view.peer_ptr(u::RouteOwner(rank,source)));
        // Own-rank routes remain live in the input tensor for this launch.
        // Other sources still use the epoch-protected symmetric copy.
        ReadLocalRoute(uint64_t(ctx.expert_ids),owner+mem.localRoutes,mem.bs,rank,source,w,epoch,trace);
        const u::ReceiverLaunchArgs args{local+mem.recv,uint64_t(ctx.expand_x),local+mem.descriptor,
            0U,16U*mem.bs*8U,rank,mem.bs,local+mem.plan};
        ReceiverDeviceIo io{w,&pipe,&ctx,&mem};io.Init();
        // Upper half publishes full counts; only source0 aggregates prefixes.
        // Separate hidden/scales outputs do not consume the appended identity words.
        const uint32_t status=upper?
            u::ReceiveDenseSource<true,true,false>(io,args,source,w,trace,epoch,12U,24U):
            u::ReceiveDenseSource<false,false,false>(io,args,source,w,trace,epoch,0U,12U);
        EP_DEVICE_ASSERT(status==0U);
    }
    // DeepEP launches are stream ordered; all local IO is drained before epoch reuse.
    // Per-core epochs preserve the existing EP32 launch contract (no RDMA barrier).
    epoch.Join();
    CopyOutGm(epochAddress,epoch.Values().ReinterpretCast<uint8_t>(),32U);
    u::Sync<AscendC::HardEvent::MTE3_S>();
    epoch.ReleaseJoin();
    if(u::IsSender(core)) epoch.ReleaseInput();
}
}
