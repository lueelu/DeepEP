#pragma once
#include <kernels/common/core_context.h>
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_send.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_recv.hpp>
namespace deep_ep::ubx_combine_ep16::group4_fast {
template<uint32_t kMemberCores,uint32_t kNumUbBytes>
__aicore__ inline void RunGroup4Fast(
    __gm__ uint8_t* expert_out,__gm__ uint8_t* send_counts,__gm__ uint8_t* row_meta,
    __gm__ uint8_t* source_plan,__gm__ uint8_t* source_weights,__gm__ uint8_t* owner_weights,
    __gm__ uint8_t* y_out,__gm__ uint8_t* peer_ptrs,int32_t rank,int32_t bs,int32_t capacity_rows,
    int64_t peer_bytes,CoreContext core){
    EP_STATIC_ASSERT(kMemberCores==20U || kMemberCores==21U || kMemberCores==22U,"Qualified member splits");
    EP_STATIC_ASSERT(direct::kSendWires==16U,"Group4Fast uses the qualified 16-wire sender");
    EP_STATIC_ASSERT(kUbBytes<=kNumUbBytes,"Group4Fast UB exceeds SDK capacity");
    EP_DEVICE_ASSERT(core.count==56U && core.index<56U && rank>=0 && rank<16);
    EP_DEVICE_ASSERT((bs==32 || bs==64 || bs==128) && capacity_rows>=0 && uint64_t(peer_bytes)>=2U*ubx::kWindowBytes);
    EP_DEVICE_ASSERT(send_counts && row_meta && source_plan && source_weights && owner_weights && y_out && peer_ptrs);
    Context ctx{reinterpret_cast<const __gm__ uint64_t*>(peer_ptrs),expert_out,send_counts,row_meta,
        source_plan,source_weights,owner_weights,y_out,uint32_t(rank),uint32_t(bs),uint32_t(capacity_rows),core.index,kMemberCores,0U,0U};
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,kUbBytes);const auto w=buffer.Get<uint8_t>();
    const uint64_t state=ctx.peer_bases[ctx.rank]+State(ctx.core);
    sync::Sync<AscendC::HardEvent::S_MTE2>();
    Load(state,w,32U);
    AscendC::DataCopyPad(w[d::SendLayout::scratch],Input(uint64_t(send_counts)+383U*4U),
        AscendC::DataCopyExtParams{1U,4U,0U,0U,0U},AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    sync::Sync<AscendC::HardEvent::MTE2_S>();
    ctx.local_rows=w[d::SendLayout::scratch].ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(ctx.local_rows<=ctx.capacity_rows && ctx.local_rows<=d::kMaxLocalRows);
    const uint32_t previous=w.ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(previous!=UINT32_MAX);ctx.generation=previous+1U;
    const Bank bank(ctx.generation,ctx.rank);
    if(ctx.generation>=3U)
        Load(ctx.peer_bases[ctx.rank]+bank.BankReady(0U),w[d::SendLayout::creditFrame],512U);
    PublishPreviousBank(ctx,w);AcquireBank(ctx,bank,w,ctx.generation>=3U);
    constexpr uint32_t kFinalCores=kRecvCores+kSendCores-kMemberCores;
    if(core.index<kSendCores){
        RunSend(ctx,bank,w);
        if(core.index>=kMemberCores){
            Receiver receiver(ctx,bank,w);receiver.Init();
            receiver.FinalStage(kRecvCores+core.index-kMemberCores,kFinalCores);
            receiver.Finish();
        }
    }else{
        Receiver receiver(ctx,bank,w);receiver.Init();
        receiver.PartialStage(core.index-kSendCores);
        receiver.FinalStage(core.index-kSendCores,kFinalCores);
        receiver.Finish();
    }
    // Every local role drains before the next invocation can publish its credit.
    const auto stamp=w.ReinterpretCast<uint32_t>();
    for(uint32_t i=0;i<8U;++i)stamp.SetValue(i,ctx.generation);
    Write(state,w,32U);
}
} // namespace deep_ep::ubx_combine_ep16::group4_fast
