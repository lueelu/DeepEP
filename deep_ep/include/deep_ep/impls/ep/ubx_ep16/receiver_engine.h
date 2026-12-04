// Adapted from LingquLab/TileXR 42b69e3020c0c44031280b47a6faaf44417b6a3b.
/* 功能：独立专家任务的紧凑待处理表、按独立区或全局密排行号流水搬出与排空。 */
#ifndef DEEPEP_UBX_EP16_RECEIVER_ENGINE_H
#define DEEPEP_UBX_EP16_RECEIVER_ENGINE_H
#include <deep_ep/impls/ep/ubx_ep16/dense_receiver_plan.h>
#include <deep_ep/impls/ep/ubx_ep16/sender_profile.h>
#include <deep_ep/impls/ep/ubx_ep16/vector_epoch.h>
namespace deep_ep::ubx_ep16 {
// 每个token占一个结果字节，8片Flag均匹配时为0xFF。
__aicore__ inline void ReceiverCheckFlags(const AscendC::LocalTensor<uint8_t>& w,const ReceiverUbLayout& layout,
    uint32_t epoch=UINT32_MAX,VectorEpoch* vectorEpoch=nullptr) {
    using namespace receiver_plan;
    const auto mask=w[layout.mask];
    const auto flags=w[layout.flags].ReinterpretCast<uint32_t>();
    const auto words=w[layout.flagWords].ReinterpretCast<uint32_t>();
    MatchEpoch(mask,flags,kReceiverFlagWords,epoch,vectorEpoch); Barrier();
    AscendC::Cast(words,mask,AscendC::RoundMode::CAST_NONE,kReceiverCompareBytes); Barrier();
    AscendC::Compares(w[layout.flagMask],words,uint32_t(255),AscendC::CMPMODE::EQ,kReceiverCompareBytes);
}
__aicore__ inline void PrepareReceiverTail(const AscendC::LocalTensor<uint8_t>& payload,
    uint32_t sourceRank,uint32_t sourceToken,uint32_t k,uint32_t expertId) {
    // 原payload及8个weights保持原位；仅写追加的四个身份字，不访问或清零padding。
    auto* words=reinterpret_cast<__ubuf__ uint32_t*>(payload.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        R::RegTensor<int32_t> indices;
        R::Arange(indices,0);
        auto& lane=reinterpret_cast<R::RegTensor<uint32_t>&>(indices);
        R::RegTensor<uint32_t> index,value,field;
        auto all=R::CreateMask<uint32_t>();R::MaskReg active,selected;
        R::Compares<uint32_t,AscendC::CMPMODE::LT>(active,lane,4U,all);
        R::Duplicate(value,expertId);
        R::Duplicate(field,sourceRank);
        R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,lane,1U,active);
        R::Select(value,field,value,selected);
        R::Duplicate(field,sourceToken);
        R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,lane,2U,active);
        R::Select(value,field,value,selected);
        R::Duplicate(field,k);
        R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,lane,3U,active);
        R::Select(value,field,value,selected);
        R::Adds(index,lane,kReceiverIdentityOffset/4U,active);
        R::DataCopyScatter(words,value,index,active);
    }
}
// 每批采样共用一个MTE2_V通知，V_S返回后即可处理本批就绪任务。
template<class IO>
__aicore__ inline uint64_t CheckReceiverTasks(IO& io,const ReceiverLaunchArgs& a,
    const AscendC::LocalTensor<uint8_t>& w,const AscendC::LocalTensor<uint32_t>& pending,
    uint32_t count,uint32_t epoch,VectorEpoch* vectorEpoch,const ReceiverUbLayout& layout) {
    const auto directory=w[layout.directory].ReinterpretCast<uint32_t>();
    // 复用输入通知0时，先让Vector消费既有通知；采样在独立UB区完成。
    io.VectorToMte2();
    for(uint32_t i=0U;i<count;++i) {
        const uint32_t record=pending.GetValue(i)*kReceiverRecordWords;
        io.Sample(a.recvBuffer+uint64_t(directory.GetValue(record))*kSlotBytes,layout.flags+i*256U);
    }
    io.SampleToVector();
    ReceiverCheckFlags(w,layout,epoch,vectorEpoch);
    io.VectorToScalar();
    return w[layout.flagMask].ReinterpretCast<uint64_t>().GetValue(0U);
}
template<class IO>
struct AppendReceiverOutput {
    IO& io;
    uint64_t begin;
    __aicore__ inline uint32_t Row(uint32_t,uint32_t relative) const { return relative; }
    __aicore__ inline void operator()(uint32_t issued,uint32_t offset,uint32_t count,const uint32_t*) {
        io.Output(begin+uint64_t(issued)*kReceiverRowBytes,offset,count);
    }
};

template<class IO>
struct DenseReceiverOutput {
    IO& io;
    uint64_t begin;
    const uint32_t* bases;
    __aicore__ inline uint32_t Row(uint32_t expert,uint32_t relative) const { return bases[expert]+relative; }
    __aicore__ inline void operator()(uint32_t,uint32_t offset,uint32_t count,const uint32_t* rows) {
        io.OutputDense(begin,offset,count,rows);
    }
};

// 复用payload流水；完整入口按目录行号写入，独立入口按就绪顺序追加。
template<bool PrepareIdentity=true,class IO,class Trace,class Output>
__aicore__ inline void CopyReceiverPayloads(IO& io,const ReceiverLaunchArgs& a,
    const AscendC::LocalTensor<uint8_t>& w,const ReceiverUbLayout& layout,uint32_t tasks,Trace trace,
    uint32_t epoch,VectorEpoch* vectorEpoch,Output output) {
    const auto directory=w[layout.directory].ReinterpretCast<uint32_t>();
    const auto ready=w[layout.ready].ReinterpretCast<uint32_t>();
    uint32_t pendingOffset=layout.pending,nextOffset=layout.nextPending;
    uint32_t remaining=tasks,issued=0U,groupsIssued=0U;
    trace.Mark(profile::WatchBegin);
    while(remaining) {
        const auto pending=w[pendingOffset].ReinterpretCast<uint32_t>();
        const auto next=w[nextOffset].ReinterpretCast<uint32_t>();
        uint32_t waiting=0U;
        for(uint32_t batch=0U;batch<remaining;batch+=kReceiverSampleCopies) {
            const uint32_t count=remaining-batch<kReceiverSampleCopies?remaining-batch:kReceiverSampleCopies;
            const auto sampled=pending[batch];
            const uint64_t flags=CheckReceiverTasks(io,a,w,sampled,count,epoch,vectorEpoch,layout);
            uint32_t readyCount=0U;
            for(uint32_t i=0U;i<count;++i) {
                const uint32_t task=sampled.GetValue(i);
                if(((flags>>(8U*i))&0xffU)==0xffU) { ready.SetValue(readyCount++,task); }
                else { next.SetValue(waiting++,task); }
            }
            if (readyCount && !issued) trace.Mark(profile::ReceiverFirstDataReady);
            for(uint32_t first=0U;first<readyCount;first+=kReceiverBatchRows) {
                const uint32_t n=readyCount-first<kReceiverBatchRows?readyCount-first:kReceiverBatchRows;
                const uint32_t group=groupsIssued%kReceiverGroups,baseSlot=group*kReceiverSlotsPerGroup;
                if(kReceiverSlotsPerGroup>1U) {
                    // 短批占整组，复用组之前等本组搬出完成。
                    io.Acquire(group);
                    io.BeforeTail();
                }
                trace.Mark(profile::LocalIssueBegin,issued,n);
                uint32_t rows[kReceiverBatchRows];
                for(uint32_t index=0U;index<n;++index) {
                    const uint32_t record=ready.GetValue(first+index)*kReceiverRecordWords;
                    const uint32_t input=directory.GetValue(record);
                    const uint32_t expert=input/(kRanks*a.bs);
                    rows[index]=output.Row(expert,directory.GetValue(record+1U));
                    const uint32_t channel=(issued+index)%kReceiverLoadChannels;
                    const uint32_t slot=kReceiverSlotsPerGroup==1U?channel:baseSlot+index;
                    if(kReceiverSlotsPerGroup==1U) io.Acquire(slot);
                    io.Load(a.recvBuffer+uint64_t(input)*kSlotBytes,slot*kSlotBytes,channel);
                    trace.Mark(profile::ReceiverLoadIssued,input,slot,channel);
                    io.WaitLoad(channel);
                    if constexpr (PrepareIdentity) {
                        const uint32_t source=directory.GetValue(record+2U);
                        const uint32_t topk=directory.GetValue(record+3U);
                        PrepareReceiverTail(w[slot*kSlotBytes],source/a.bs,source%a.bs,topk,
                            a.rank*kExpertsPerRank+expert);
                    }
                    if(kReceiverSlotsPerGroup==1U) {
                        output(issued+index,slot*kSlotBytes,1U,rows+index);
                        io.Record(slot);
                    }
                }
                if(kReceiverSlotsPerGroup>1U) {
                    output(issued,baseSlot*kSlotBytes,n,rows);
                    io.Record(group);
                }
                trace.Mark(profile::LocalIssueEnd,issued,n);
                issued+=n;++groupsIssued;
            }
        }
        remaining=waiting;
        const uint32_t old=pendingOffset;pendingOffset=nextOffset;nextOffset=old;
    }
    trace.Mark(profile::ReceiverPayloadsIssued,issued);
    trace.Mark(profile::WatchEnd);
}
template<class IO,class Trace>
__aicore__ inline uint32_t RunReceiverWork(IO& io,const ReceiverLaunchArgs& a,ReceiverSources sources,
    const AscendC::LocalTensor<uint8_t>& w,const ReceiverUbLayout& layout,uint32_t& tasks,Trace trace,
    uint32_t epoch,VectorEpoch* vectorEpoch) {
    trace.Mark(profile::PlanBegin);
    BuildReceiverPlan(io,a,sources,w,layout,tasks,trace);
    if(vectorEpoch) vectorEpoch->ReleaseInput();
    io.BeginTokens();
    if(tasks>a.capacityRows) return 1U;
    trace.Mark(profile::PlanEnd,tasks,tasks);
    const uint64_t begin=ReceiverSegmentBegin(a,sources.segment);
    CopyReceiverPayloads(io,a,w,layout,tasks,trace,epoch,vectorEpoch,
        AppendReceiverOutput<IO>{io,begin});
    return 0U;
}
template<bool Peer,bool PublishCount=true,bool PrepareIdentity=true,class IO,class Trace>
__aicore__ inline uint32_t ReceiveDenseSource(IO& io,const ReceiverLaunchArgs& a,uint32_t source,
    const AscendC::LocalTensor<uint8_t>& w,Trace trace,VectorEpoch& epoch,
    uint32_t expertBegin=0U,uint32_t expertEnd=kExpertsPerRank) {
    using namespace receiver_plan;
    const ReceiverUbLayout layout(a.bs,1U);
    const uint32_t group=source/kRanksPerServer;
    trace.Mark(profile::PlanBegin);
    trace.Mark(profile::ReceiverInfoSyncBegin);
    PrepareDenseCount<PublishCount>(io,a,w,layout,source,epoch,trace);
    const uint32_t tasks=BuildDenseDirectory(io,a,source,w,layout,kDenseUbMatches,trace,expertBegin,expertEnd);
    if(Peer && source%kRanksPerServer==0U) {
        PublishDenseGroup(io,a,w,group,epoch,trace);
        PublishDenseOutput(io,a,w,epoch,trace);
    }
    uint32_t bases[kExpertsPerRank];
    const bool fits=ReadDensePlan(io,w,source,bases,epoch,a);
    trace.Mark(profile::ReceiverInfoSyncEnd);
    epoch.ReleaseInput();
    io.BeginTokens();
    if(fits) {
        trace.Mark(profile::PlanEnd,tasks,tasks);
        CopyReceiverPayloads<PrepareIdentity>(io,a,w,layout,tasks,trace,UINT32_MAX,&epoch,
            DenseReceiverOutput<IO>{io,a.output,bases});
    }
    trace.Mark(profile::ReceiverDrainBegin);
    io.Finish();
    trace.Mark(profile::ReceiverDrainEnd);
    return fits?0U:1U;
}
template<class IO,class Trace=NoSenderProfile>
__aicore__ inline uint32_t RunReceiverWork(IO& io,const ReceiverLaunchArgs& a,uint32_t core,
    const AscendC::LocalTensor<uint8_t>& w,uint32_t& tasks,Trace trace={},uint32_t epoch=UINT32_MAX,
    VectorEpoch* vectorEpoch=nullptr) {
    return RunReceiverWork(io,a,{core,kServers,core},w,ReceiverUbLayout(a.bs),tasks,trace,epoch,vectorEpoch);
}
// 本段写完后发布描述符，由入口决定何时参加轮末汇合。
template<class IO,class Trace>
__aicore__ inline uint32_t ReceiveSegment(IO& io,const ReceiverLaunchArgs& a,ReceiverSources sources,
    const AscendC::LocalTensor<uint8_t>& w,Trace trace,uint32_t epoch,VectorEpoch* vectorEpoch) {
    const ReceiverUbLayout layout(a.bs,sources.count);
    uint32_t tasks=0U;
    const uint32_t status=RunReceiverWork(io,a,sources,w,layout,tasks,trace,epoch,vectorEpoch);
    trace.Mark(profile::ReceiverDrainBegin);
    io.Finish();
    trace.Mark(profile::ReceiverDrainEnd);
    if(!status) {
        const uint64_t begin=ReceiverSegmentBegin(a,sources.segment);
        const auto descriptor=w[layout.control].ReinterpretCast<uint64_t>();
        descriptor.SetValue(0U,begin);descriptor.SetValue(1U,begin+uint64_t(tasks)*kReceiverRowBytes);
        descriptor.SetValue(2U,0U);descriptor.SetValue(3U,0U);
        trace.Mark(profile::ReceiverSegmentPublishBegin);
        io.Write(a.outputSegments+uint64_t(sources.segment)*kOutputSegmentBytes,layout.control,kOutputSegmentBytes);
        trace.Mark(profile::ReceiverSegmentPublishEnd);
    }
    return status;
}
template<class IO,class Trace=NoSenderProfile>
__aicore__ inline uint32_t RunReceiver(IO& io,const ReceiverLaunchArgs& a,uint32_t core,
    const AscendC::LocalTensor<uint8_t>& w,Trace trace={},uint32_t epoch=UINT32_MAX,VectorEpoch* vectorEpoch=nullptr) {
    const uint32_t status=ReceiveSegment(io,a,{core,kServers,core},w,trace,epoch,vectorEpoch);
    trace.Mark(profile::RoundSyncBegin);
    io.WaitRound(status);
    trace.Mark(profile::RoundSyncEnd);
    return status;
}
}
#endif
