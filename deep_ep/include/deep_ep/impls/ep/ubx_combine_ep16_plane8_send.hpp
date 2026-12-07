// Role-separated sender: member traffic first, then same4P direct; cross4P
// direct uses dedicated cores from entry. All reducer-local rows stay local.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_plane8_io.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_send.hpp>
namespace deep_ep::ubx_combine_ep16::plane8 {
enum class SendKind : uint32_t {Skip,Member,LocalDirect,CrossDirect};
struct SendRoute {SendKind kind;uint32_t target;};
__aicore__ inline SendRoute ClassifySend(uint32_t rank,uint32_t source,uint32_t word){
    const bool opposite=((rank^source)&2U)!=0U;
    if(opposite && Popcount8(word&255U)>=2U){
        const uint32_t reducer=(word>>11U)&15U;
        return {reducer==rank?SendKind::Skip:SendKind::Member,reducer};
    }
    return {source/4U==rank/4U?SendKind::LocalDirect:SendKind::CrossDirect,source};
}

__aicore__ inline void SendPhase(const Context& ctx,const Bank& bank,
    AscendC::LocalTensor<uint8_t>w,WorkRange range,SendKind phase,d::SendPipeline& pipe){
    using L=d::SendLayout;
    constexpr uint32_t batchRows=512U;
    for(uint32_t base=0U;base<range.count;base+=batchRows){
        const uint32_t count=range.count-base<batchRows?range.count-base:batchRows;
        Read(uint64_t(ctx.row_meta)+uint64_t(range.begin+base)*32U,w[L::metadata],count*32U);
        const auto meta=w[L::metadata].ReinterpretCast<uint32_t>();
        uint32_t heads[16],tails[16];
        for(uint32_t rank=0U;rank<16U;++rank)heads[rank]=tails[rank]=kNoRow;
        for(uint32_t i=0U;i<count;++i){
            const uint32_t b=i*8U,source=meta.GetValue(b),token=meta.GetValue(b+1U),k=meta.GetValue(b+2U);
            EP_DEVICE_ASSERT(source<16U && token<ctx.bs && k<8U);
#if defined(DEEPEP_UBX_EP16_DIRECT_VALIDATE_METADATA)
            const uint32_t expert=meta.GetValue(b+4U);
            EP_DEVICE_ASSERT(expert>=ctx.rank*24U && expert<(ctx.rank+1U)*24U);
            EP_DEVICE_ASSERT(meta.GetValue(b+6U)==0U && meta.GetValue(b+7U)==0U);
#endif
            const auto route=ClassifySend(ctx.rank,source,meta.GetValue(b+5U));
            if(route.kind!=phase)continue;
            meta.SetValue(b+7U,kNoRow);
            if(heads[route.target]==kNoRow)heads[route.target]=i;
            else meta.SetValue(tails[route.target]*8U+7U,i);
            tails[route.target]=i;
        }
        for(uint32_t step=0U;step<16U;++step){
            const uint32_t target=d::Target(ctx.rank,ctx.core,step);
            for(uint32_t i=heads[target];i!=kNoRow;i=meta.GetValue(i*8U+7U)){
                const uint32_t b=i*8U,source=meta.GetValue(b),token=meta.GetValue(b+1U),k=meta.GetValue(b+2U);
                const uint64_t offset=phase==SendKind::Member?bank.Member(source,token,k):bank.Raw(token,k);
                pipe.Queue(uint64_t(ctx.expert_out)+uint64_t(range.begin+base+i)*kRawDataBytes,
                           ctx.peer_bases[target]+offset);
            }
        }
    }
}

__aicore__ inline void RunSend(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t>w){
    EP_DEVICE_ASSERT(ctx.member_cores>0U && ctx.member_cores<kSendCores && ctx.core<kSendCores);
    const uint32_t rows=ctx.local_rows;
    EP_DEVICE_ASSERT(rows<=ctx.capacity_rows && rows<=d::kMaxLocalRows);
    const bool member=ctx.core<ctx.member_cores;
    const uint32_t ordinal=member?ctx.core:ctx.core-ctx.member_cores;
    const uint32_t cores=member?ctx.member_cores:kSendCores-ctx.member_cores;
    const WorkRange range=SplitRange(rows,ordinal,cores);
    if(!range.count)return;
    EP_DEVICE_ASSERT(ctx.expert_out!=nullptr);
    d::SendPipeline pipe(w);pipe.Init();
    if(member){
        SendPhase(ctx,bank,w,range,SendKind::Member,pipe);
        // Flush the prefetched tail before queuing same4P direct traffic;
        // asynchronous member sends may continue while the direct rows load.
        pipe.Flush();
        SendPhase(ctx,bank,w,range,SendKind::LocalDirect,pipe);
    }else SendPhase(ctx,bank,w,range,SendKind::CrossDirect,pipe);
    pipe.Finish();
}
} // namespace deep_ep::ubx_combine_ep16::plane8
