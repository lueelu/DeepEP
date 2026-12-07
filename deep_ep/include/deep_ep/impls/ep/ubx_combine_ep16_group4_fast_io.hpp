#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16_group4_fast.hpp>
namespace deep_ep::ubx_combine_ep16::group4_fast {
namespace d=direct;
namespace sync=deep_ep::ubx_ep16;
using d::Input;using d::Output;using d::Load;using d::Store;using d::Read;using d::Write;
struct Context {
    const __gm__ uint64_t* peer_bases;
    __gm__ uint8_t *expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*owner_weights,*y_out;
    uint32_t rank,bs,capacity_rows,core,member_cores,generation,local_rows;
};
__aicore__ inline void PublishPreviousBank(const Context& ctx,AscendC::LocalTensor<uint8_t> w){
    if(ctx.generation<2U || ctx.core>=16U)return;
    auto stamp=w[kBankStamp].ReinterpretCast<uint32_t>();
    for(uint32_t i=0;i<8U;++i)stamp.SetValue(i,ctx.generation-1U);
    sync::Sync<AscendC::HardEvent::S_MTE3>();
    const Bank previous(ctx.generation-1U,ctx.rank);
    Store(ctx.peer_bases[ctx.core]+previous.BankReady(ctx.rank),w[kBankStamp],32U);
}
// Every core can write packets (M4 partials included). Credit covers both inboxes.
__aicore__ inline void AcquireBank(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t> w,bool prefetched=false){
    if(ctx.generation<3U)return;
    const auto frame=w[d::SendLayout::creditFrame];
    const auto mask=w[d::SendLayout::creditMask];
    if(!prefetched)Load(ctx.peer_bases[ctx.rank]+bank.BankReady(0U),frame,512U);
    for(;;){
        sync::Sync<AscendC::HardEvent::MTE2_V>();
        AscendC::Compares(mask,frame.ReinterpretCast<uint32_t>(),ctx.generation-2U,AscendC::CMPMODE::GE,128U);
        sync::Sync<AscendC::HardEvent::V_S>();
        bool ready=true;
        for(uint32_t i=0;i<16U;++i)if(mask.GetValue(i)!=0xffU)ready=false;
        if(ready)return;
        sync::Sync<AscendC::HardEvent::V_MTE2>();
        Load(ctx.peer_bases[ctx.rank]+bank.BankReady(0U),frame,512U);
    }
}
} // namespace deep_ep::ubx_combine_ep16::group4_fast
