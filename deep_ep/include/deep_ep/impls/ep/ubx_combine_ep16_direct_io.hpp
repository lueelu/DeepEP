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
__aicore__ inline void Write(uint64_t address,AscendC::LocalTensor<uint8_t> ub,uint32_t bytes){
    sync::Sync<AscendC::HardEvent::S_MTE3>();Store(address,ub,bytes);sync::Sync<AscendC::HardEvent::MTE3_S>();
}
// Populates SendLayout::creditMask[t]==0xff iff all eight credit words match N-2.
__aicore__ inline void LoadCreditFrame(const Context& ctx,const Bank& bank,uint32_t target,AscendC::LocalTensor<uint8_t> w){
    if(ctx.generation<3U)return;
    sync::Sync<AscendC::HardEvent::V_MTE2>();
    // The consumer pushes N-2 acknowledgments into this producer's local
    // inbox. No MTE2 credit read traverses a peer link.
    Load(ctx.peer_bases[ctx.rank]+bank.Credit(0U,target),w[SendLayout::creditFrame],ctx.bs*32U);
    sync::Sync<AscendC::HardEvent::MTE2_V>();
    AscendC::Compares(w[SendLayout::creditMask],w[SendLayout::creditFrame].ReinterpretCast<uint32_t>(),ctx.generation-2U,AscendC::CMPMODE::EQ,ctx.bs*8U);
    sync::Sync<AscendC::HardEvent::V_S>();
}
} // namespace deep_ep::ubx_combine_ep16::direct
