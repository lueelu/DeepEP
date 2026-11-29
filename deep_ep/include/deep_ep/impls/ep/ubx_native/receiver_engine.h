// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：独立专家任务的紧凑待处理表、按独立区或全局密排行号写出，16槽逐token搬入、分批搬出与排空。 */
#ifndef DEEPEP_UBX_NATIVE_RECEIVER_ENGINE_H
#define DEEPEP_UBX_NATIVE_RECEIVER_ENGINE_H
#include <deep_ep/impls/ep/ubx_native/dense_receiver_plan.h>
#include <deep_ep/impls/ep/ubx_native/sender_profile.h>
#include <deep_ep/impls/ep/ubx_native/vector_epoch.h>
namespace deep_ep { namespace ubx_native {
// 检查一个采样段的8片Flag，结果每任务一个255/0；不逐段读回Scalar。
__aicore__ inline void ReceiverCheckFlags(const AscendC::LocalTensor<uint8_t>& w,const ReceiverUbLayout& layout,
    uint32_t copies,uint32_t epoch=UINT32_MAX,VectorEpoch* vectorEpoch=nullptr) {
    using namespace receiver_plan;
    const auto mask=w[layout.mask];
    const auto flags=w[layout.flags].ReinterpretCast<uint32_t>();
    const auto words=w[layout.flagWords].ReinterpretCast<uint32_t>();
    const auto ready=w[layout.copyReady].ReinterpretCast<uint32_t>();
    const uint32_t aligned=(copies+7U)&~7U,maskBytes=aligned*8U;
    MatchEpoch(mask,flags,aligned*64U,epoch,vectorEpoch); Barrier();
    AscendC::Cast(words,mask,AscendC::RoundMode::CAST_NONE,maskBytes); Barrier();
    AscendC::Compares(w[layout.flagMask],words,uint32_t(255),AscendC::CMPMODE::EQ,maskBytes); Barrier();
    AscendC::Cast(ready,w[layout.flagMask],AscendC::RoundMode::CAST_NONE,kReceiverSampleCopies); Barrier();
}
// 一轮只遍历pending；MTE2/Vector分段复用采样区，整轮仅一次V_S返回ready数量。
template<class IO>
__aicore__ inline uint32_t CheckReceiverTasks(IO& io,const ReceiverLaunchArgs& a,
    const AscendC::LocalTensor<uint8_t>& w,const AscendC::LocalTensor<uint32_t>& pending,
    const AscendC::LocalTensor<uint32_t>& next,uint32_t count,uint32_t epoch,VectorEpoch* vectorEpoch,
    const ReceiverUbLayout& layout) {
    using namespace receiver_plan;
    const auto directory=w[layout.directory].ReinterpretCast<uint32_t>();
    const auto status=w[layout.state].ReinterpretCast<uint32_t>();
    // 采样复用Load 0通知；下面的V_MTE2先确认此前Vector消费完成，无需等待槽0搬出。
    for(uint32_t first=0U;first<count;first+=kReceiverSampleCopies) {
        const uint32_t n=count-first<kReceiverSampleCopies?count-first:kReceiverSampleCopies;
        io.VectorToMte2();
        for(uint32_t b=0U;b<n;++b) {
            const uint32_t d=pending.GetValue(first+b);
            io.Sample(a.recvBuffer+uint64_t(directory.GetValue(d*kReceiverRecordWords))*kSlotBytes,
                layout.flags+b*256U);
        }
        io.SampleToVector();
        ReceiverCheckFlags(w,layout,n,epoch,vectorEpoch);
        AddConstant(status[first],w[layout.copyReady].ReinterpretCast<uint32_t>(),0U,n); Barrier();
    }
    uint64_t readyCount=0U,waitingCount=0U;
    const uint32_t lanes=(count+63U)&~63U;
    AscendC::Compares(w[layout.mask],status,uint32_t(255),AscendC::CMPMODE::EQ,lanes); Barrier();
    AscendC::GatherMask(w[layout.ready].ReinterpretCast<uint32_t>(),pending,
        w[layout.mask].ReinterpretCast<uint32_t>(),true,count,AscendC::GatherMaskParams{1U,1U,8U,0U},readyCount); Barrier();
    AscendC::Compares(w[layout.mask],status,uint32_t(255),AscendC::CMPMODE::NE,lanes); Barrier();
    AscendC::GatherMask(next,pending,w[layout.mask].ReinterpretCast<uint32_t>(),true,count,
        AscendC::GatherMaskParams{1U,1U,8U,0U},waitingCount);
    io.VectorToScalar();
    return uint32_t(readyCount);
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
template<class IO,class Trace,class Output>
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
        const uint32_t readyCount=CheckReceiverTasks(io,a,w,pending,next,remaining,epoch,vectorEpoch,layout);
        if (readyCount && !issued) trace.Mark(profile::ReceiverFirstDataReady);
        for(uint32_t first=0U;first<readyCount;first+=kReceiverBatchRows) {
            const uint32_t n=readyCount-first<kReceiverBatchRows?readyCount-first:kReceiverBatchRows;
            // 组号独立于有效行数递增，短批保留整组，任何一次搬出都不跨UB环尾。
            const uint32_t group=groupsIssued%kReceiverGroups,baseSlot=group*kReceiverBatchRows;
            io.Acquire(group);
            // 上一组ready被MTE3消费后才可重发；每条搬入后立即下发等待及尾字段计算。
            io.BeforeTail();
            trace.Mark(profile::LocalIssueBegin,issued,n);
            uint32_t rows[kReceiverBatchRows];
            for(uint32_t index=0U;index<n;++index) {
                const uint32_t record=ready.GetValue(first+index)*kReceiverRecordWords;
                const uint32_t input=directory.GetValue(record);

                const uint32_t expert=input/(kRanks*a.bs);
                rows[index]=output.Row(expert,directory.GetValue(record+1U));

                const uint32_t channel=(issued+index)%kReceiverLoadChannels;
                io.Load(a.recvBuffer+uint64_t(input)*kSlotBytes,(baseSlot+index)*kSlotBytes,channel);
                trace.Mark(profile::ReceiverLoadIssued,input,baseSlot+index,channel);
                // LL writes hidden/scales directly; no UBX identity tail is generated.
                io.WaitLoad(channel);
            }
            output(issued,baseSlot*kSlotBytes,n,rows);
            io.Record(group);
            trace.Mark(profile::LocalIssueEnd,issued,n);
            issued+=n;++groupsIssued;
        }
        remaining-=readyCount;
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
template<bool Peer,class IO,class Trace>
__aicore__ inline uint32_t ReceiveDenseSource(IO& io,const ReceiverLaunchArgs& a,uint32_t source,
    const AscendC::LocalTensor<uint8_t>& w,Trace trace,VectorEpoch& epoch) {
    using namespace receiver_plan;
    const ReceiverUbLayout layout(a.bs,1U);
    const uint32_t group=source/kRanksPerServer;
    trace.Mark(profile::PlanBegin);
    trace.Mark(profile::ReceiverInfoSyncBegin);
    PublishDenseCount(io,a,w,layout,source,epoch,trace);
    const uint32_t tasks=BuildDenseDirectory(io,a,source,w,layout,kDenseUbMatches,trace);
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
        CopyReceiverPayloads(io,a,w,layout,tasks,trace,UINT32_MAX,&epoch,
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
}}
#endif
