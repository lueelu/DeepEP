#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp>
#if (DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK & 2)
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_receiver_plan.h>
#endif
namespace deep_ep::ubx_combine_ep16::group4_fast {
// One set of input/output events spans M4 and M5; output slots retire lazily.
class Receiver {
public:
    __aicore__ inline Receiver(const Context& ctx,const Bank& bank,AscendC::LocalTensor<uint8_t> w)
        :ctx_(ctx),bank_(bank),w_(w){}
    __aicore__ inline void Init(){
        using L=RecvLayout;
        Read(uint64_t(ctx_.source_plan),w_[L::plans],ctx_.bs*4U);
        Read(uint64_t(ctx_.source_weights),w_[L::weights],ctx_.bs*32U);
        AscendC::Duplicate(w_[L::zero].ReinterpretCast<float>(),0.0f,kFlagWords);
        AscendC::Duplicate(w_[L::bf16+kRawDataBytes].ReinterpretCast<uint32_t>(),uint32_t(0),8U);
        uint64_t mask[2]={0xffU,0U};
        for(uint32_t i=0;i<kOutputSlots;++i){
            AscendC::Duplicate<float>(w_[L::output+i*kPacketBytes+480U].ReinterpretCast<float>(),1.0f,mask,uint8_t(15U),1U,16U);
            outputFree_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputFree_[i]);
        }
        for(uint32_t i=0;i<kLanes;++i){
            inputFree_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
            inputReady_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputFree_[i]);
        }
        probeFree_=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
    }
    __aicore__ inline void PartialStage(uint32_t ordinal){
        using L=RecvLayout;
        AscendC::Duplicate(w_[L::rows].ReinterpretCast<uint32_t>(),kNoRow,kTaskSlots*8U);
        AscendC::Duplicate(w_[L::owners].ReinterpretCast<uint32_t>(),kNoRow,kTaskSlots);
        sync::Sync<AscendC::HardEvent::V_S>();
        const uint32_t rows=ctx_.local_rows;
        EP_DEVICE_ASSERT(rows<=ctx_.capacity_rows && rows<=direct::kMaxLocalRows);
        const auto table=w_[L::rows].ReinterpretCast<uint32_t>();
        const auto owners=w_[L::owners].ReinterpretCast<uint32_t>();
        const auto words=w_[L::words].ReinterpretCast<uint32_t>();
        for(uint32_t begin=0;begin<rows;begin+=kMetadataBatch){
            const uint32_t count=rows-begin<kMetadataBatch?rows-begin:kMetadataBatch;
            Read(uint64_t(ctx_.row_meta)+uint64_t(begin)*32U,w_[L::metadata],count*32U);
#if (DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK & 2)
            sync::Sync<AscendC::HardEvent::S_V>();
            deep_ep::ubx_ep16::BuildGroup4ReceiverRows(w_[L::metadata],count,begin,ctx_.bs,ctx_.rank,ordinal,
                w_[L::rows],w_[L::owners],w_[L::words],w_[L::scratch]);
            // Also retire the Vector metadata reader before the next MTE2
            // load. Read's S_MTE2 carries this dependency to that overwrite.
            sync::Sync<AscendC::HardEvent::V_S>();
            EP_DEVICE_ASSERT(w_[L::scratch].ReinterpretCast<uint32_t>().GetValue(0U)==0U);
#else
            const auto meta=w_[L::metadata].ReinterpretCast<uint32_t>();
            for(uint32_t i=0;i<count;++i){
                const uint32_t s=meta.GetValue(i*8U),t=meta.GetValue(i*8U+1U),k=meta.GetValue(i*8U+2U),word=meta.GetValue(i*8U+5U);
                EP_DEVICE_ASSERT(s<16U && t<ctx_.bs && k<8U);
                const uint32_t opposite=word&255U;
                if(plan::SameGroup(s,ctx_.rank) || !(opposite&(opposite-1U)) || ((word>>11U)&15U)!=ctx_.rank)continue;
                const uint32_t task=plan::RemoteIndex(s,ctx_.rank)*ctx_.bs+t;
                if(task%kRecvCores!=ordinal)continue;
                const uint32_t slot=task/kRecvCores;
                EP_DEVICE_ASSERT(slot<kTaskSlots);
                table.SetValue(slot*8U+k,begin+i);
                if(word&0x8000U){owners.SetValue(slot,begin+i);words.SetValue(slot,word);}
            }
#endif
        }
        const auto pending=w_[L::pending].ReinterpretCast<uint32_t>();
        uint32_t left=0U;
        if constexpr(kPlanMask&1U){
            left=plan::BuildPending(owners,pending,ordinal,ctx_.bs,ctx_.rank);
        }else{
            // Same destination group/lane order as Clos singleton senders.
            for(uint32_t groupStep=0;groupStep<3U;++groupStep)for(uint32_t laneStep=0;laneStep<4U;++laneStep){
                const uint32_t source=plan::ClosTarget(ctx_.rank,groupStep,laneStep);
                const uint32_t sourceIndex=plan::RemoteIndex(source,ctx_.rank);
                for(uint32_t token=0;token<ctx_.bs;++token){
                    const uint32_t task=sourceIndex*ctx_.bs+token;
                    if(task%kRecvCores!=ordinal)continue;
                    const uint32_t slot=task/kRecvCores;
                    if(owners.GetValue(slot)!=kNoRow)pending.SetValue(left++,slot);
                }
            }
        }
        // All owner weights are independent 32B reads, one completion batch.
        if(left){
            sync::Sync<AscendC::HardEvent::S_MTE2>();
            for(uint32_t i=0;i<left;++i){
                const uint32_t slot=pending.GetValue(i);
                Load(uint64_t(ctx_.owner_weights)+uint64_t(owners.GetValue(slot))*32U,
                    w_[L::ownerWeights+slot*32U],32U);
            }
            sync::Sync<AscendC::HardEvent::MTE2_S>();
        }
        uint32_t scan=0U;
        while(left){
            const uint32_t slot=pending.GetValue(scan),task=ordinal+slot*kRecvCores;
            const uint32_t source=SourceRank(task/ctx_.bs,ctx_.rank),token=task%ctx_.bs;
            const uint32_t opposite=words.GetValue(slot)&255U;
            uint32_t remote=0U;
            for(uint32_t k=0;k<8U;++k)if((opposite&(1U<<k)) && table.GetValue(slot*8U+k)==kNoRow)remote|=1U<<k;
            if(Ready(ctx_.peer_bases[ctx_.rank]+bank_.Member(source,token,0U),remote)){
                Reduce(source,token,opposite,slot,true,remote!=0U);
                // Stable removal preserves the prescribed group/lane order.
                for(uint32_t i=scan+1U;i<left;++i)pending.SetValue(i-1U,pending.GetValue(i));
                --left;
            }else ++scan;
            if(scan>=left)scan=0U;
        }
    }
    __aicore__ inline void FinalStage(uint32_t ordinal,uint32_t cores){
        using L=RecvLayout;
        const WorkRange range=SplitRange(ctx_.bs,ordinal,cores);
        auto pending=w_[L::pending].ReinterpretCast<uint32_t>();
        for(uint32_t i=0;i<range.count;++i)pending.SetValue(i,range.begin+i);
        uint32_t left=range.count,scan=0U;
        while(left){
            const uint32_t token=pending.GetValue(scan);
            const uint32_t valid=w_[L::plans].ReinterpretCast<uint32_t>().GetValue(token)&255U;
            if(Ready(ctx_.peer_bases[ctx_.rank]+bank_.Raw(token,0U),valid)){
                Reduce(ctx_.rank,token,valid,0U,false);
                pending.SetValue(scan,pending.GetValue(--left));
            }else ++scan;
            if(scan>=left)scan=0U;
        }
    }
    __aicore__ inline void Finish(){
        for(uint32_t i=0;i<kLanes;++i){
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputFree_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(inputFree_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReady_[i]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(probeFree_);
        for(uint32_t i=0;i<kOutputSlots;++i){
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputFree_[i]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_V>(outputFree_[i]);
        }
        sync::Sync<AscendC::HardEvent::MTE3_S>();
    }
private:
    __aicore__ inline bool Ready(uint64_t address,uint32_t valid){
        if(!valid)return true;
        using L=RecvLayout;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        const FlagSpan span=kTightProbe?TightSpan(valid):FlagSpan{0U,8U};
        AscendC::DataCopy(w_[L::flags],Input(address+uint64_t(span.low)*kPacketBytes+480U),
            AscendC::DataCopyParams{uint16_t(span.count*15U),1U,15U,0U});
        sync::Sync<AscendC::HardEvent::MTE2_V>();
        // Gap slots have no producer in this generation and were cleared by
        // their prior consumer before whole-bank release. Eight words per
        // fragment are checked; the tight masked-repeat load has a256B guard.
        if constexpr(kTightProbe)
            AscendC::ReduceSum(w_[L::sum].ReinterpretCast<float>(),w_[L::flags].ReinterpretCast<float>(),
                w_[L::work].ReinterpretCast<float>(),uint32_t(8U),span.count*15U,uint32_t(1U));
        else
            AscendC::ReduceSum(w_[L::sum].ReinterpretCast<float>(),w_[L::flags].ReinterpretCast<float>(),
                w_[L::work].ReinterpretCast<float>(),uint32_t(64U),uint32_t(kFlagWords/64U),uint32_t(8U));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(probeFree_);
        sync::Sync<AscendC::HardEvent::V_S>();
        return w_[L::sum].ReinterpretCast<float>().GetValue(0U)==float(Popcount8(valid)*120U);
    }
    __aicore__ inline void Issue(uint32_t source,uint32_t token,uint32_t k,uint32_t slot,bool partial,uint32_t sequence){
        const uint32_t lane=(inputSequence_+sequence)%kLanes;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
        const auto input=w_[RecvLayout::input+lane*kInputStride];
        const uint32_t row=partial?w_[RecvLayout::rows].ReinterpretCast<uint32_t>().GetValue(slot*8U+k):kNoRow;
        if(row!=kNoRow)Load(uint64_t(ctx_.expert_out)+uint64_t(row)*kRawDataBytes,input,kRawDataBytes);
        else {
            const uint64_t address=ctx_.peer_bases[ctx_.rank]+(partial?bank_.Member(source,token,k):bank_.Raw(token,k));
            AscendC::DataCopy(input,Input(address),AscendC::DataCopyParams{15U,15U,1U,0U});
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady_[lane]);
    }
    __aicore__ inline void Reduce(uint32_t source,uint32_t token,uint32_t valid,uint32_t slot,bool partial,bool clearMembers=true){
        using L=RecvLayout;
        uint32_t keys[8],count=0U;
        for(uint32_t k=0;k<8U;++k)if(valid&(1U<<k))keys[count++]=k;
        for(uint32_t i=0;i<count && i<kLanes;++i)Issue(source,token,keys[i],slot,partial,i);
        auto cast=w_[L::cast].ReinterpretCast<float>();
        auto acc=w_[L::acc].ReinterpretCast<float>();
        auto product=w_[L::product].ReinterpretCast<float>();
        const uint32_t partialMask=partial?0U:(w_[L::plans].ReinterpretCast<uint32_t>().GetValue(token)>>8U)&255U;
        for(uint32_t i=0;i<count;++i){
            const uint32_t lane=(inputSequence_+i)%kLanes;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady_[lane]);
            AscendC::Cast(cast,w_[L::input+lane*kInputStride].ReinterpretCast<bfloat16_t>(),AscendC::RoundMode::CAST_NONE,kHidden);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputFree_[lane]);
            if(i+kLanes<count)Issue(source,token,keys[i+kLanes],slot,partial,i+kLanes);
            AscendC::PipeBarrier<PIPE_V>();
            const float weight=partial?w_[L::ownerWeights+slot*32U].ReinterpretCast<float>().GetValue(keys[i]):
                ((partialMask&(1U<<keys[i]))!=0U?1.0f:w_[L::weights].ReinterpretCast<float>().GetValue(token*8U+keys[i]));
            if(i==0U)AscendC::Muls(acc,cast,weight,kHidden);
            else {
                AscendC::Muls(product,cast,weight,kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(acc,acc,product,kHidden);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        inputSequence_+=count;
        const uint32_t out=completed_++%kOutputSlots;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputFree_[out]);
        const auto output=w_[L::output+out*kPacketBytes];
        uint64_t clearAddress;
        if(partial){
            EP_DEVICE_ASSERT(count>0U);
            const auto bf16=w_[L::bf16];
            AscendC::Cast(bf16.ReinterpretCast<bfloat16_t>(),acc,AscendC::RoundMode::CAST_RINT,kHidden);
            AscendC::PipeBarrier<PIPE_V>();
            auto dst=output.ReinterpretCast<int32_t>();auto src=bf16.ReinterpretCast<int32_t>();
            AscendC::Copy(dst,src,uint64_t(64U),uint8_t(15U),{1U,1U,16U,15U});
            AscendC::Copy(dst[64U],src[64U],uint64_t(56U),uint8_t(15U),{1U,1U,16U,15U});
            sync::Sync<AscendC::HardEvent::V_MTE3>();
            const uint32_t owner=(w_[L::words].ReinterpretCast<uint32_t>().GetValue(slot)>>8U)&7U;
            Store(ctx_.peer_bases[source]+bank_.Raw(token,owner),output,kPacketBytes);
            clearAddress=ctx_.peer_bases[ctx_.rank]+bank_.Member(source,token,0U)+480U;
        }else{
            if(count)AscendC::Cast(output.ReinterpretCast<bfloat16_t>(),acc,AscendC::RoundMode::CAST_RINT,kHidden);
            else AscendC::Duplicate(output.ReinterpretCast<uint32_t>(),uint32_t(0),kHidden/2U);
            sync::Sync<AscendC::HardEvent::V_MTE3>();
            Store(uint64_t(ctx_.y_out)+uint64_t(token)*kRawDataBytes,output,kRawDataBytes);
            clearAddress=ctx_.peer_bases[ctx_.rank]+bank_.Raw(token,0U)+480U;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputFree_[out]);
        if(!partial || clearMembers){
            if constexpr(kTightProbe){
                uint32_t clearMask=valid;
                if(partial){
                    clearMask=0U;
                    const auto table=w_[L::rows].ReinterpretCast<uint32_t>();
                    for(uint32_t k=0U;k<8U;++k)
                        if((valid&(1U<<k)) && table.GetValue(slot*8U+k)==kNoRow)clearMask|=1U<<k;
                }
                const auto span=TightSpan(clearMask);
                if(span.count)AscendC::DataCopy(Output(clearAddress+uint64_t(span.low)*kPacketBytes),w_[L::zero],
                    AscendC::DataCopyParams{uint16_t(span.count*15U),1U,0U,15U});
            }else AscendC::DataCopy(Output(clearAddress),w_[L::zero],AscendC::DataCopyParams{uint16_t(kFlagBlocks),1U,0U,15U});
        }
    }
    const Context& ctx_;const Bank& bank_;AscendC::LocalTensor<uint8_t> w_;
    uint32_t inputSequence_=0U,completed_=0U;
    int32_t inputFree_[kLanes],inputReady_[kLanes],outputFree_[kOutputSlots],probeFree_;
};
} // namespace deep_ep::ubx_combine_ep16::group4_fast
