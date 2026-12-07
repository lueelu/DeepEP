// Independent input and wire rings; target rotation and credits never block a fixed peer.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp>
namespace deep_ep::ubx_combine_ep16::direct {
class SendPipeline {
public:
    __aicore__ inline explicit SendPipeline(AscendC::LocalTensor<uint8_t> w):w_(w){}
    __aicore__ inline void Init(){
        uint64_t mask[2]={0xffU,0U};
        for(uint32_t s=0;s<kSendInputs;++s){
            freeInput_[s]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
            loaded_[s]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
            AscendC::Duplicate(w_[SendLayout::input+s*kInputStride+kRawDataBytes].ReinterpretCast<uint32_t>(),uint32_t(0),8U);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(freeInput_[s]);
        }
        for(uint32_t s=0;s<kSendWires;++s){
            if(s%kWireRetireWidth==0U){
                const uint32_t group=s/kWireRetireWidth;
                freeWire_[group]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(freeWire_[group]);
            }
            if(s<kPackedEvents)packed_[s]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
            AscendC::Duplicate<float>(w_[SendLayout::wire+s*kPacketBytes+480U].ReinterpretCast<float>(),1.0f,mask,uint8_t(15U),1U,16U);
        }
        // Per-input release orders padding before MTE2; per-wire packed orders
        // flag initialization and Copy before MTE3. No global initialization drain.
    }
    __aicore__ inline void Queue(uint64_t input,uint64_t destination){
        const uint32_t lane=queued_++%kSendInputs;
        destinations_[lane]=destination;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(freeInput_[lane]);
        Load(input,w_[SendLayout::input+lane*kInputStride],kRawDataBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded_[lane]);
        // Two prefetched inputs; wire slots retire independently of input reuse.
        if(queued_-sent_>=2U)SendOldest();
    }
    __aicore__ inline void Flush(){while(sent_!=queued_)SendOldest();}
    __aicore__ inline void Finish(){
        Flush();
        // A short tail may have filled only the first wire of a retirement pair.
        if(sent_%kWireRetireWidth)
            PostPair(((sent_-1U)%kSendWires)/kWireRetireWidth,0U,false);
        for(uint32_t s=0;s<kSendInputs;++s){
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(freeInput_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(freeInput_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(loaded_[s]);
        }
        for(uint32_t s=0;s<kWireRetireGroups;++s){
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(freeWire_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_V>(freeWire_[s]);
        }
        for(uint32_t s=0;s<kPackedEvents;++s)
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE3>(packed_[s]);
        sync::Sync<AscendC::HardEvent::MTE3_S>();
    }
private:
    __aicore__ inline void SendOldest(){
        const uint32_t member=sent_++;
        const uint32_t lane=member%kSendInputs,wireLane=member%kSendWires;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded_[lane]);
        const uint32_t group=wireLane/kWireRetireWidth;
        if(wireLane%kWireRetireWidth==0U)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(freeWire_[group]);
        const auto src=w_[SendLayout::input+lane*kInputStride].ReinterpretCast<int32_t>();
        const auto dst=w_[SendLayout::wire+wireLane*kPacketBytes].ReinterpretCast<int32_t>();
        AscendC::Copy(dst,src,uint64_t(64U),uint8_t(15U),{1U,1U,16U,15U});
        AscendC::Copy(dst[64U],src[64U],uint64_t(56U),uint8_t(15U),{1U,1U,16U,15U});
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(freeInput_[lane]);
        if constexpr(kWireRetireWidth==2U){
            if(wireLane%2U==0U)pairDestination_=destinations_[lane];
            else PostPair(group,destinations_[lane],true);
        }else{
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(packed_[group]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(packed_[group]);
            Store(destinations_[lane],w_[SendLayout::wire+wireLane*kPacketBytes],kPacketBytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(freeWire_[group]);
        }
    }
    __aicore__ inline void PostPair(uint32_t group,uint64_t second,bool hasSecond){
        // One packed event covers both consecutive Vector writes. Reusing it
        // is protected by the same pair's MTE3_V retirement, never by a second
        // unacknowledged Set on the same event ID.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(packed_[group]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(packed_[group]);
        Store(pairDestination_,w_[SendLayout::wire+group*2U*kPacketBytes],kPacketBytes);
        if(hasSecond)Store(second,w_[SendLayout::wire+(group*2U+1U)*kPacketBytes],kPacketBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(freeWire_[group]);
    }
    AscendC::LocalTensor<uint8_t>w_;
    int32_t freeInput_[kSendInputs],loaded_[kSendInputs],freeWire_[kWireRetireGroups],packed_[kPackedEvents];
    uint64_t destinations_[kSendInputs],pairDestination_=0U;uint32_t queued_=0U,sent_=0U;
};

__aicore__ inline uint32_t ValidateSendRow(const Context& ctx,AscendC::LocalTensor<uint32_t> meta,uint32_t i){
    const uint32_t b=i*8U,s=meta.GetValue(b),t=meta.GetValue(b+1U),k=meta.GetValue(b+2U);
        // Retain address bounds in production; ownership/reserved-word checks
        // diagnose metadata generation and are optional in the hot path.
        EP_DEVICE_ASSERT(s<16U && t<ctx.bs && k<8U);
#if defined(DEEPEP_UBX_EP16_DIRECT_VALIDATE_METADATA)
        const uint32_t e=meta.GetValue(b+4U);
        EP_DEVICE_ASSERT(e>=ctx.rank*24U && e<(ctx.rank+1U)*24U);
        EP_DEVICE_ASSERT(meta.GetValue(b+5U)==0U && meta.GetValue(b+6U)==0U && meta.GetValue(b+7U)==0U);
#endif
    return s;
}

__aicore__ inline void RunSend(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t>w){
    if constexpr(!kBatchEntry)Read(uint64_t(ctx.send_counts)+383U*4U,w[SendLayout::scratch],4U);
    const uint32_t rows=w[SendLayout::scratch].ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(rows<=ctx.capacity_rows && rows<=kMaxLocalRows);
    const WorkRange range=SplitRange(rows,ctx.core,ctx.send_cores);
    if(!range.count)return;
    EP_DEVICE_ASSERT(ctx.expert_out!=nullptr && range.count<=kMaxRowsPerSender);
    const bool creditPrefetched=PrefetchBankCredits(ctx,bank,w);
    // Initialize disjoint input/wire buffers before the metadata DMA.
    // Vector initialization can overlap MTE2 and Scalar bucket construction.
    SendPipeline pipe(w);pipe.Init();
    Read(uint64_t(ctx.row_meta)+uint64_t(range.begin)*32U,w[SendLayout::metadata],range.count*32U);
    const auto meta=w[SendLayout::metadata].ReinterpretCast<uint32_t>();
    if constexpr(kFlatSend){
        EP_DEVICE_ASSERT(ctx.bs==32U);
        uint32_t targets=0U;
        for(uint32_t i=0U;i<range.count;++i)targets|=1U<<ValidateSendRow(ctx,meta,i);
        AcquireBankCredits(ctx,bank,targets,w,creditPrefetched);
        // No UB linked list: a rank/core rotation spreads the first row, while
        // every immutable local row is still sent exactly once.
        const uint32_t first=(ctx.rank+ctx.core)%range.count;
        for(uint32_t step=0U;step<range.count;++step){
            uint32_t i=first+step;if(i>=range.count)i-=range.count;
            const uint32_t source=meta.GetValue(i*8U),token=meta.GetValue(i*8U+1U),k=meta.GetValue(i*8U+2U);
            pipe.Queue(uint64_t(ctx.expert_out)+uint64_t(range.begin+i)*kRawDataBytes,
                       ctx.peer_bases[source]+bank.Raw(token,k));
        }
        pipe.Finish();return;
    }
    uint32_t head[16],tail[16];
    for(uint32_t s=0;s<16;++s)head[s]=tail[s]=kNoToken;
    for(uint32_t i=0;i<range.count;++i){
        const uint32_t b=i*8U,s=ValidateSendRow(ctx,meta,i);
        meta.SetValue(b+5U,kNoToken);
        if(head[s]==kNoToken)head[s]=i;
        else meta.SetValue(tail[s]*8U+5U,i);
        tail[s]=i;
    }
    uint32_t targets=0U;
    for(uint32_t source=0U;source<16U;++source)if(head[source]!=kNoToken)targets|=1U<<source;
    AcquireBankCredits(ctx,bank,targets,w,creditPrefetched);
    for(uint32_t step=0U;step<16U;++step){
        const uint32_t source=Target(ctx.rank,ctx.core,step);
        for(uint32_t i=head[source];i!=kNoToken;i=meta.GetValue(i*8U+5U)){
            const uint32_t token=meta.GetValue(i*8U+1U),k=meta.GetValue(i*8U+2U);
            pipe.Queue(uint64_t(ctx.expert_out)+uint64_t(range.begin+i)*kRawDataBytes,
                       ctx.peer_bases[source]+bank.Raw(token,k));
        }
    }
    pipe.Finish();
}
} // namespace deep_ep::ubx_combine_ep16::direct
