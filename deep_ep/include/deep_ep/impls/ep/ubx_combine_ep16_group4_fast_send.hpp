// One metadata pass, with compact route records separate from pre-init DMA staging.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_send.hpp>
namespace deep_ep::ubx_combine_ep16::group4_fast {
enum class SendKind:uint32_t {Skip,Member,LocalDirect,ClosDirect};
struct SendRoute{SendKind kind;uint32_t target;};
__aicore__ inline SendRoute ClassifySend(uint32_t rank,uint32_t source,uint32_t word){
    if(rank/4U==source/4U)return {SendKind::LocalDirect,source};
    const uint32_t mask=word&255U;
    if(mask && (mask&(mask-1U))){
        const uint32_t reducer=(word>>11U)&15U;
        EP_DEVICE_ASSERT(reducer/4U==rank/4U);
        return {reducer==rank?SendKind::Skip:SendKind::Member,reducer};
    }
    return {SendKind::ClosDirect,source};
}
__aicore__ inline uint32_t MemberTarget(uint32_t rank,uint32_t core,uint32_t step){
    return (rank&~3U)|((rank+1U+(core+step)%3U)&3U);
}
__aicore__ inline uint32_t ClosTarget(uint32_t rank,uint32_t groupStep,uint32_t laneStep){
    return (((rank/4U+1U+groupStep)&3U)<<2U)|((rank+laneStep)&3U);
}
__aicore__ inline void SendList(const Context& ctx,const Bank& bank,
    AscendC::LocalTensor<uint32_t> records,uint32_t head,d::SendPipeline& pipe){
    for(uint32_t i=head;i!=UINT32_MAX;i=records.GetValue(i*3U+2U)){
        const uint32_t row=records.GetValue(i*3U),packed=records.GetValue(i*3U+1U);
        const uint32_t source=packed&15U,target=(packed>>4U)&15U,token=(packed>>8U)&127U,k=(packed>>15U)&7U;
        const auto kind=SendKind((packed>>18U)&3U);
        const uint64_t offset=kind==SendKind::Member?bank.Member(source,token,k):bank.Raw(token,k);
        pipe.Queue(uint64_t(ctx.expert_out)+uint64_t(row)*kRawDataBytes,ctx.peer_bases[target]+offset);
    }
}
__aicore__ inline void RunSend(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t>w){
    EP_DEVICE_ASSERT(ctx.member_cores>=20U && ctx.member_cores<=22U && ctx.core<28U);
    const uint32_t rows=ctx.local_rows;
    EP_DEVICE_ASSERT(rows<=ctx.capacity_rows && rows<=d::kMaxLocalRows);
    const bool fm=ctx.core<ctx.member_cores;
    const WorkRange range=SplitRange(rows,fm?ctx.core:ctx.core-ctx.member_cores,fm?ctx.member_cores:28U-ctx.member_cores);
    if(!range.count)return;
    EP_DEVICE_ASSERT(ctx.expert_out!=nullptr);
    // Before pipe.Init no input or wire operation exists. Use 16KiB of the wire
    // arena as temporary DMA staging and compact selected rows to12B records.
    // FM owns at most820 rows. Clos selected rows are remote-group singletons,
    // at most12*BS=1536 globally, hence18432B fits the qualified22KiB metadata.
    static_assert(d::kSendWires==16U,"group4_fast uses the qualified16-wire pipeline");
    constexpr uint32_t batch=512U;
    uint32_t heads[16],tails[16],count=0U;
    for(uint32_t i=0;i<16U;++i)heads[i]=tails[i]=UINT32_MAX;
    const auto records=w[d::SendLayout::metadata].ReinterpretCast<uint32_t>();
    for(uint32_t begin=0U;begin<range.count;begin+=batch){
        const uint32_t n=range.count-begin<batch?range.count-begin:batch;
        Read(uint64_t(ctx.row_meta)+uint64_t(range.begin+begin)*32U,w[d::SendLayout::wire],n*32U);
        const auto meta=w[d::SendLayout::wire].ReinterpretCast<uint32_t>();
        for(uint32_t i=0U;i<n;++i){
            const uint32_t b=i*8U,source=meta.GetValue(b),token=meta.GetValue(b+1U),k=meta.GetValue(b+2U);
            EP_DEVICE_ASSERT(source<16U && token<ctx.bs && k<8U);
            const auto route=ClassifySend(ctx.rank,source,meta.GetValue(b+5U));
            if(fm ? (route.kind!=SendKind::Member && route.kind!=SendKind::LocalDirect) : route.kind!=SendKind::ClosDirect)continue;
            EP_DEVICE_ASSERT((count+1U)*12U<=d::SendLayout::input);
            const uint32_t bucket=fm?((route.kind==SendKind::Member?0U:4U)+(route.target&3U)):route.target;
            records.SetValue(count*3U,range.begin+begin+i);
            records.SetValue(count*3U+1U,source|(route.target<<4U)|(token<<8U)|(k<<15U)|(uint32_t(route.kind)<<18U));
            records.SetValue(count*3U+2U,UINT32_MAX);
            if(heads[bucket]==UINT32_MAX)heads[bucket]=count;
            else records.SetValue(tails[bucket]*3U+2U,count);
            tails[bucket]=count++;
        }
    }
    if(!count)return;
    d::SendPipeline pipe(w);pipe.Init();
    if(fm){
        for(uint32_t step=0U;step<3U;++step)SendList(ctx,bank,records,heads[MemberTarget(ctx.rank,ctx.core,step)&3U],pipe);
        pipe.Flush();
        for(uint32_t step=0U;step<4U;++step)SendList(ctx,bank,records,heads[4U+((ctx.rank+ctx.core+step)&3U)],pipe);
    }else{
        for(uint32_t g=0U;g<3U;++g)for(uint32_t t=0U;t<4U;++t)SendList(ctx,bank,records,heads[ClosTarget(ctx.rank,g,t)],pipe);
    }
    pipe.Finish();
}
} // namespace deep_ep::ubx_combine_ep16::group4_fast
