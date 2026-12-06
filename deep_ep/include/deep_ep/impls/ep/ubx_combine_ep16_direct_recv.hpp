// Pending tokens remain unstarted until all valid slots are ready. Each token
// has one owner, including a token transferred once to its designated helper.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp>
namespace deep_ep::ubx_combine_ep16::direct {

__aicore__ inline bool StampIs(AscendC::LocalTensor<uint8_t> bytes,uint32_t generation){
    const auto words=bytes.ReinterpretCast<uint32_t>();
    for(uint32_t i=0U;i<8U;++i)if(words.GetValue(i)!=generation)return false;
    return true;
}

class Receiver {
public:
    __aicore__ inline Receiver(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t> w)
        :ctx_(ctx),bank_(bank),w_(w){}
    __aicore__ inline void Init(){
        using L=RecvLayout;
        Read(uint64_t(ctx_.source_plan),w_[L::plans],ctx_.bs*4U);
        Read(uint64_t(ctx_.source_weights),w_[L::weights],ctx_.bs*32U);
        AscendC::Duplicate(w_[L::zero].ReinterpretCast<float>(),0.0f,kFlagWords);
        AscendC::Duplicate(w_[L::readyFrame].ReinterpretCast<uint32_t>(),ctx_.generation,kMaxBs*8U);
        sync::Sync<AscendC::HardEvent::V_MTE3>();
        for(uint32_t lane=0U;lane<kLanes;++lane){
            inputFree_[lane]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
            inputReady_[lane]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
        }
        probeFree_=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        for(uint32_t lane=0U;lane<2U;++lane){
            outputFree_[lane]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputFree_[lane]);
        }
    }
    // Inactive t>=BS must also advance credit, otherwise BS32 -> BS128 can
    // permanently wait for a generation that never acknowledged those tokens.
    __aicore__ inline void PublishInactive(uint32_t ordinal){
        const WorkRange r=SplitRange(kMaxBs,ordinal,ctx_.recv_cores);
        const uint32_t begin=r.begin<ctx_.bs?ctx_.bs:r.begin;
        if(begin<r.begin+r.count)for(uint32_t producer=0U;producer<16U;++producer)
            Store(ctx_.peer_bases[producer]+bank_.Credit(begin,ctx_.rank),
                w_[RecvLayout::readyFrame+begin*32U],(r.begin+r.count-begin)*32U);
    }
    __aicore__ inline uint32_t Valid(uint32_t token)const{
        return w_[RecvLayout::plans].ReinterpretCast<uint32_t>().GetValue(token)&255U;
    }
    __aicore__ inline bool Ready(uint32_t token){
        const uint32_t valid=Valid(token);
        if(!valid)return true;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        AscendC::DataCopy(w_[RecvLayout::flags],Input(ctx_.peer_bases[ctx_.rank]+bank_.Raw(token,0U)+480U),
            AscendC::DataCopyParams{uint16_t(kFlagBlocks),1U,15U,0U});
        sync::Sync<AscendC::HardEvent::MTE2_V>();
        // All960 words are binary0/1 under token credits. No truncated mask,
        // generation checksum or first-word-only flag check is used here.
        AscendC::ReduceSum(w_[RecvLayout::sum].ReinterpretCast<float>(),
            w_[RecvLayout::flags].ReinterpretCast<float>(),w_[RecvLayout::work].ReinterpretCast<float>(),
            uint32_t(64U),uint32_t(kFlagWords/64U),uint32_t(8U));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        sync::Sync<AscendC::HardEvent::V_S>();
        return w_[RecvLayout::sum].ReinterpretCast<float>().GetValue(0U)==float(Popcount8(valid)*120U);
    }
    __aicore__ inline void Reduce(uint32_t token){
        using L=RecvLayout;
        const uint32_t valid=Valid(token);
        uint32_t keys[kTopK],count=0U;
        for(uint32_t k=0U;k<kTopK;++k)if(valid&(1U<<k))keys[count++]=k;
        for(uint32_t i=0U;i<count && i<kLanes;++i)Issue(token,keys[i],i);
        const auto cast=w_[L::cast].ReinterpretCast<float>();
        const auto acc=w_[L::acc].ReinterpretCast<float>();
        const auto product=w_[L::product].ReinterpretCast<float>();
        for(uint32_t i=0U;i<count;++i){
            const uint32_t lane=(inputSequence_+i)%kLanes;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady_[lane]);
            AscendC::Cast(cast,w_[L::input+lane*kInputStride].ReinterpretCast<bfloat16_t>(),AscendC::RoundMode::CAST_NONE,kHidden);
            // Input UB has no header/Scalar reader. Cast is its last consumer;
            // recycle before Muls/Add, allowing the next GM load to overlap.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
            if(i+kLanes<count)Issue(token,keys[i+kLanes],i+kLanes);
            AscendC::PipeBarrier<PIPE_V>();
            const float weight=w_[L::weights].ReinterpretCast<float>().GetValue(token*kTopK+keys[i]);
            if(i==0U)AscendC::Muls(acc,cast,weight,kHidden);
            else {
                AscendC::Muls(product,cast,weight,kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(acc,acc,product,kHidden);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        inputSequence_+=count;
        // Every GM input read has retired. Clear -> drain -> credit may run
        // before output Vector work completes because that work is UB-only.
        Complete(token);
        const uint32_t out=completed_++&1U;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputFree_[out]);
        const auto output=w_[L::output+out*kRawDataBytes];
        if(count)AscendC::Cast(output.ReinterpretCast<bfloat16_t>(),acc,AscendC::RoundMode::CAST_RINT,kHidden);
        else AscendC::Duplicate(output.ReinterpretCast<uint32_t>(),uint32_t(0U),kHidden/2U);
        sync::Sync<AscendC::HardEvent::V_MTE3>();
        Store(uint64_t(ctx_.y_out)+uint64_t(token)*kRawDataBytes,output,kRawDataBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputFree_[out]);
    }
    __aicore__ inline void Respond(uint32_t helper,uint32_t token){
        using L=RecvLayout;
        // Publish assignment body completely before its generation stamp.
        const auto payload=w_[L::scratch].ReinterpretCast<uint32_t>();
        payload.SetValue(0U,token);
        Write(ctx_.peer_bases[ctx_.rank]+Assignment(helper),w_[L::scratch],32U);
        Store(ctx_.peer_bases[ctx_.rank]+Response(helper),w_[L::readyFrame],32U);
        sync::Sync<AscendC::HardEvent::MTE3_S>();
    }
    __aicore__ inline bool Requested(uint32_t helper){
        Read(ctx_.peer_bases[ctx_.rank]+Request(helper),w_[RecvLayout::scratch+32U],32U);
        return StampIs(w_[RecvLayout::scratch+32U],ctx_.generation);
    }
    __aicore__ inline void Finish(){
        for(uint32_t lane=0U;lane<kLanes;++lane){
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReady_[lane]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(probeFree_);
        for(uint32_t lane=0U;lane<2U;++lane){
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputFree_[lane]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_V>(outputFree_[lane]);
        }
        sync::Sync<AscendC::HardEvent::MTE3_S>();
    }
private:
    __aicore__ inline void Issue(uint32_t token,uint32_t k,uint32_t member){
        const uint32_t lane=(inputSequence_+member)%kLanes;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
        AscendC::DataCopy(w_[RecvLayout::input+lane*kInputStride],
            Input(ctx_.peer_bases[ctx_.rank]+bank_.Raw(token,k)),AscendC::DataCopyParams{15U,15U,1U,0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady_[lane]);
    }
    __aicore__ inline void Complete(uint32_t token){
        AscendC::DataCopy(Output(ctx_.peer_bases[ctx_.rank]+bank_.Raw(token,0U)+480U),w_[RecvLayout::zero],
            AscendC::DataCopyParams{uint16_t(kFlagBlocks),1U,0U,15U});
        sync::Sync<AscendC::HardEvent::MTE3_S>();
        // Route writers may change between Dispatch handles, so acknowledge all
        // possible producers. The token owner is the sole writer of this row.
        for(uint32_t producer=0U;producer<16U;++producer)
            Store(ctx_.peer_bases[producer]+bank_.Credit(token,ctx_.rank),
                w_[RecvLayout::readyFrame+token*32U],32U);
    }
    const Context& ctx_;const Bank& bank_;AscendC::LocalTensor<uint8_t> w_;
    uint32_t inputSequence_=0U,completed_=0U;
    int32_t inputFree_[kLanes],inputReady_[kLanes],outputFree_[2],probeFree_;
};

__aicore__ inline void RunReceive(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t> w,uint32_t ordinal){
    Receiver recv(ctx,bank,w);recv.Init();recv.PublishInactive(ordinal);
    const WorkRange range=SplitRange(ctx.bs,ordinal,ctx.recv_cores);
    auto pending=w[RecvLayout::pending].ReinterpretCast<uint32_t>();
    for(uint32_t i=0U;i<range.count;++i)pending.SetValue(i,range.begin+i);
    uint32_t left=range.count,scan=0U,polls=0U;
    bool responded=false;
    while(left){
        // A ready token can still be delegated before it is started. Removing
        // it from the owner's list before publication guarantees unique owner.
        if(!responded && ordinal<ctx.send_cores && ((polls++&7U)==0U) && recv.Requested(ordinal)){
            const uint32_t token=pending.GetValue(left-1U);--left;
            recv.Respond(ordinal,token);responded=true;
            if(!left)break;
            if(scan>=left)scan=0U;
        }
        const uint32_t token=pending.GetValue(scan);
        if(recv.Ready(token)){
            recv.Reduce(token);
            pending.SetValue(scan,pending.GetValue(left-1U));--left;
        }else ++scan;
        if(scan>=left)scan=0U;
    }
    // Publish DONE even without a request: a late helper must never wait for
    // an owner that already exited. A real assignment is never overwritten.
    if(ordinal<ctx.send_cores && !responded)recv.Respond(ordinal,kNoToken);
    recv.Finish();
}

__aicore__ inline void RunHelp(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t> w){
    const uint64_t local=ctx.peer_bases[ctx.rank];
    auto scratch=w[SendLayout::scratch];
    Read(local+Response(ctx.core),scratch,32U);
    if(!StampIs(scratch,ctx.generation)){
        AscendC::Duplicate(scratch.ReinterpretCast<uint32_t>(),ctx.generation,8U);
        sync::Sync<AscendC::HardEvent::V_MTE3>();
        Store(local+Request(ctx.core),scratch,32U);
        // Request source is reused as a polling destination only after DMA.
        sync::Sync<AscendC::HardEvent::MTE3_MTE2>();
        for(;;){
            Read(local+Response(ctx.core),scratch,32U);
            if(StampIs(scratch,ctx.generation))break;
        }
    }
    Read(local+Assignment(ctx.core),scratch,32U);
    const uint32_t token=scratch.ReinterpretCast<uint32_t>().GetValue(0U);
    if(token==kNoToken)return;
    EP_DEVICE_ASSERT(token<ctx.bs);
    Receiver recv(ctx,bank,w);recv.Init();
    while(!recv.Ready(token)){}
    recv.Reduce(token);recv.Finish();
}
} // namespace deep_ep::ubx_combine_ep16::direct
