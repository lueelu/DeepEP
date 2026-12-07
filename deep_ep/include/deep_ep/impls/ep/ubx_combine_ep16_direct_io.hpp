#pragma once
#include <kernel_operator.h>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <deep_ep/impls/ep/ubx_ep16/sync.hpp>
namespace deep_ep::ubx_combine_ep16::direct {
namespace sync=deep_ep::ubx_ep16;
struct Context {
    const __gm__ uint64_t* peer_bases;
    __gm__ uint8_t *expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*y_out;
    uint32_t rank,bs,capacity_rows,core,send_cores,recv_cores,generation;
};
__aicore__ inline AscendC::GlobalTensor<uint8_t> Input(uint64_t address){
    AscendC::GlobalTensor<uint8_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address));
    gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);return gm;
}
__aicore__ inline AscendC::GlobalTensor<uint8_t> Output(uint64_t address){return Input(address);}
__aicore__ inline void Load(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    AscendC::DataCopy(ub,Input(address),bytes);
}
__aicore__ inline void Store(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    AscendC::DataCopy(Output(address),ub,bytes);
}
__aicore__ inline void Read(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    sync::Sync<AscendC::HardEvent::S_MTE2>();
    if(bytes%32U==0U)Load(address,ub,bytes);
    else {
        EP_DEVICE_ASSERT(bytes==4U);
        AscendC::DataCopyPad(ub,Input(address),AscendC::DataCopyExtParams{1U,4U,0U,0U,0U},AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    }
    sync::Sync<AscendC::HardEvent::MTE2_S>();
}
// State and immutable send_counts can share one entry MTE2 completion.
// Separate destinations preserve the state until Scalar extracts its epoch.
__aicore__ inline void ReadEntry(const Context& ctx,uint64_t state,AscendC::LocalTensor<uint8_t> w){
    if constexpr(kBatchEntry){
        if(ctx.core<ctx.send_cores){
            sync::Sync<AscendC::HardEvent::S_MTE2>();
            Load(state,w,32U);
            AscendC::DataCopyPad(w[SendLayout::scratch],Input(uint64_t(ctx.send_counts)+383U*4U),
                AscendC::DataCopyExtParams{1U,4U,0U,0U,0U},AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
            sync::Sync<AscendC::HardEvent::MTE2_S>();
            return;
        }
    }
    Read(state,w,32U);
}
__aicore__ inline void Write(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    sync::Sync<AscendC::HardEvent::S_MTE3>();Store(address,ub,bytes);sync::Sync<AscendC::HardEvent::MTE3_S>();
}
// Entry g is reached only after every local core of g-1 has retired all
// payload reads and ClearFlags stores. Core0..15 each notify one producer.
// The dedicated stamp stays immutable until this core's final MTE3 drain.
__aicore__ inline void PublishPreviousBank(const Context& ctx,AscendC::LocalTensor<uint8_t> w){
    if(ctx.generation<2U || ctx.core>=16U)return;
    const auto stamp=w[kBankStamp].ReinterpretCast<uint32_t>();
    for(uint32_t word=0U;word<8U;++word)stamp.SetValue(word,ctx.generation-1U);
    sync::Sync<AscendC::HardEvent::S_MTE3>();
    const Bank previous(ctx.generation-1U);
    Store(ctx.peer_bases[ctx.core]+previous.BankReady(ctx.rank),w[kBankStamp],32U);
}
// First use has no previous Vector reader of this disjoint credit buffer.
// Metadata's subsequent Read shares MTE2; Acquire supplies MTE2_V before Compare.
__aicore__ inline bool PrefetchBankCredits(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t> w){
    if constexpr(kEarlyCredit){
        if(ctx.generation>=3U){
            Load(ctx.peer_bases[ctx.rank]+bank.BankReady(0U),w[SendLayout::creditFrame],512U);
            return true;
        }
    }
    return false;
}
// A posted release may not have arrived at entry. Common case: one local512B
// probe. GE accepts a faster empty peer's newer completion without epoch wrap.
__aicore__ inline void AcquireBankCredits(const Context& ctx,const Bank& bank,uint32_t targets,AscendC::LocalTensor<uint8_t> w,bool prefetched=false){
    if(ctx.generation<3U || !targets)return;
    for(;;){
        if(!prefetched){
            sync::Sync<AscendC::HardEvent::V_MTE2>();
            Load(ctx.peer_bases[ctx.rank]+bank.BankReady(0U),w[SendLayout::creditFrame],512U);
        }
        prefetched=false; // Retries must wait for the preceding Compare's UB read.
        sync::Sync<AscendC::HardEvent::MTE2_V>();
        AscendC::Compares(w[SendLayout::creditMask],w[SendLayout::creditFrame].ReinterpretCast<uint32_t>(),
            ctx.generation-2U,AscendC::CMPMODE::GE,128U);
        sync::Sync<AscendC::HardEvent::V_S>();
        uint32_t ready=0U;
        for(uint32_t source=0U;source<16U;++source)
            if(w[SendLayout::creditMask].GetValue(source)==0xffU)ready|=1U<<source;
        if((ready&targets)==targets)return;
    }
}
} // namespace deep_ep::ubx_combine_ep16::direct
