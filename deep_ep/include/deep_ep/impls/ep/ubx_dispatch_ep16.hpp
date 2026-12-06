// EP16 MTE path adapted from TileXR 42b69e3. EP32 is compiled separately.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_send.hpp>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_recv.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
template<class Layout,bool kEmitCombineMeta=false>
__aicore__ inline void Run(DispatchContext& ctx,__ubuf__ Layout*) {
    EP_DEVICE_ASSERT(ctx.view.num_ranks==16U && ctx.view.ranks_per_host==16U);
    EP_DEVICE_ASSERT(ubx::Supported(ctx.view.num_ranks,ctx.core.count,ctx.num_tokens,
        Layout::kNumHiddenElems,Layout::kNumTopk,Layout::kNumExperts,Layout::kPrequantizedMode));
    if constexpr (kEmitCombineMeta) {
        EP_DEVICE_ASSERT(ctx.ubx_row_meta!=nullptr && ctx.ubx_source_plan!=nullptr && ctx.ubx_pair_plan!=nullptr);
    }
    static_assert(kZeroReceiverUbBytes+u::kVectorEpochBytes<=Layout::kNumUbBytes,
        "S2b receiver UB capacity");
    static_assert(kZeroSenderUbBytes+u::kVectorEpochBytes<=Layout::kNumUbBytes,
        "S2b sender UB capacity");
    const uint32_t core=ctx.core.index,rank=ctx.view.rank;
    const u::ZeroBankLayout mem(ctx.num_tokens,uint32_t(ctx.window_offset/ubx::kWindowBytes));
    const uint32_t bytes=u::IsSender(core)?kZeroSenderUbBytes:kZeroReceiverUbBytes;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,bytes+u::kVectorEpochBytes);
    const auto w=buffer.Get<uint8_t>();
    u::VectorEpoch epoch(w[bytes]);
    const uint64_t local=uint64_t(ctx.view.local_ptr());
    const uint64_t epochAddress=local+core*512U+ubx::kEpochOffset;
    epoch.Begin(epochAddress);
    u::NoSenderProfile trace;
    epoch.Prepare();
    u::Sync<AscendC::HardEvent::V_S>();
    // This protocol refuses epoch exhaustion instead of reusing an old identity.
    EP_DEVICE_ASSERT(w[bytes].ReinterpretCast<uint32_t>().GetValue(0U)!=UINT32_MAX);
    if(u::IsSender(core)) {
        const u::LocalSenderLaunchArgs args{uint64_t(ctx.expert_ids),uint64_t(ctx.x),
            uint64_t(ctx.input_scales),uint64_t(ctx.expert_scales),uint64_t(ctx.view.peer_words),rank,mem.bs};
        RunZeroSender<kEmitCombineMeta>(args,core,mem,w,epoch,trace);
    } else {
        if(core<40U) {
            if constexpr (kEmitCombineMeta) ProduceZeroCountsWithCombineMeta(ctx,core,mem,w,epoch);
            else ProduceZeroCounts(ctx,core,mem,w,epoch);
        } else if(core<46U) RelayZeroCounts(ctx,core,mem,w,epoch);
        RunZeroReceiver<kEmitCombineMeta>(ctx,core,mem,w,epoch,trace);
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
