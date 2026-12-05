// Adapted from TileXR 42b69e3020c0c44031280b47a6faaf44417b6a3b.
#pragma once
#include <deep_ep/impls/ep/ubx_ep16/ep16_send_plan.h>
#include <deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
struct Ep16RouteArgs { uint64_t relayRoute,mirrorTarget,mirrorLocal; };
__aicore__ inline void LoadEp16Token(LocalSenderIo& io,const u::LocalSenderLaunchArgs& args,
    uint32_t token,uint32_t slot,bool firstUse) {
    const uint32_t offset=u::kLocalTokenOffset+slot*u::kLocalSlotBytes;
    io.Acquire(slot);
    if(firstUse) {
        io.InitializeToken(offset);
        // 各槽首次装载共用临时事件，给 flag 轮询保留 V_MTE2 编号。
        u::Sync<AscendC::HardEvent::V_MTE2>();
    }
    u::ReadLocalToken(io,args,token,offset);
}

__aicore__ inline uint64_t Ep16RecvAddress(const __gm__ uint64_t* bases,uint32_t expert,
    uint32_t source,uint32_t token,uint32_t bs,uint64_t recv) {
    return bases[expert/u::kExpertsPerRank]+recv+
        u::LocalSlotOffset(expert%u::kExpertsPerRank,source,token,bs);
}

enum class Ep16MemPhase { FirstHop, Direct, Relay, SourceFused };

struct Ep16SourcePacketCache {
    uint32_t tokens[u::kLocalBatchTokens];
    __aicore__ inline void Init() {
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot) tokens[slot]=UINT32_MAX;
    }
    __aicore__ inline uint32_t Find(uint32_t token) const {
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot)
            if(tokens[slot]==token) return slot;
        return u::kLocalBatchTokens;
    }
};

struct Ep16NoAfterToken { __aicore__ inline void Run() {} };

template<Ep16MemPhase Phase,class Trace,class AfterToken=Ep16NoAfterToken>
__aicore__ inline void IssueEp16MemTasks(const u::LocalSenderLaunchArgs& args,
    const Ep16RouteArgs& routes,uint32_t source,uint32_t firstToken,uint32_t count,
    const AscendC::LocalTensor<uint32_t>& experts,const AscendC::LocalTensor<uint32_t>& tasks,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,LocalSenderIo& io,
    uint32_t& nextSlot,Trace& trace,Ep16SourcePacketCache* cache=nullptr,AfterToken* afterToken=nullptr) {
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    constexpr bool firstHop=Phase==Ep16MemPhase::FirstHop;
    constexpr bool relay=Phase==Ep16MemPhase::Relay;
    constexpr bool fused=Phase==Ep16MemPhase::SourceFused;
    for(uint32_t begin=0U;begin<count;) {
        const uint32_t first=tasks.GetValue(begin);
        const bool mirror=(first&u::kRelayFirstHopPosition)!=0U;
        if(!relay && !fused && mirror!=firstHop) {
            ++begin;
            continue;
        }
        const uint32_t segmentToken=(first&~u::kRelayFirstHopPosition)/u::kTopK;
        const uint32_t token=firstToken+segmentToken;
        const uint64_t mirrorOffset=uint64_t(token)*u::kLocalSlotBytes;
        const uint32_t cached=(!relay && !fused && cache)?cache->Find(token):u::kLocalBatchTokens;
        const bool reuse=cached<u::kLocalBatchTokens;
        const bool firstUse=nextSlot<u::kLocalBatchTokens;
        const uint32_t slot=reuse?cached:nextSlot++%u::kLocalBatchTokens;
        const uint32_t offset=u::kLocalTokenOffset+slot*u::kLocalSlotBytes;
        const auto packet=w[offset];
        if(relay) {
            trace.Mark(u::profile::WatchBegin,token);
            WaitLocalRoute(routes.mirrorLocal+mirrorOffset,u::kLocalFragments,w[u::kLocalIndexOffset],epoch);
            trace.Mark(u::profile::WatchEnd,token);
            io.Acquire(slot);
            CopyInGm(routes.mirrorLocal+mirrorOffset,packet,u::kLocalSlotBytes);
        } else if(reuse) {
            // Retain the MTE3->MTE2->MTE3 round-trip before rearming Record.
            // Only the source reads are skipped; the packet remains immutable.
            io.Acquire(slot);
        } else {
            LoadEp16Token(io,args,token,slot,firstUse);
        }
        io.TokenLoaded(slot);
        io.WaitLoad(slot);
        if(cache) cache->tokens[slot]=relay?UINT32_MAX:token;
        if(relay) trace.Mark(u::profile::LocalIssueBegin,token);
        if(firstHop) {
            CopyOutGm(routes.mirrorTarget+mirrorOffset,packet,u::kLocalSlotBytes);
            ++begin;
        } else {
            const uint32_t tokenBegin=begin;
            do {
                const uint32_t task=tasks.GetValue(begin++);
                if(relay || (task&u::kRelayFirstHopPosition)==0U) {
                    const uint64_t target=Ep16RecvAddress(bases,experts.GetValue(task),source,token,args.bs,io.mem->recv);
                    CopyOutGm(target,packet,u::kLocalSlotBytes);
                }
            } while(begin<count && (tasks.GetValue(begin)&~u::kRelayFirstHopPosition)/u::kTopK==segmentToken);
            if constexpr(fused) {
                // Direct destinations have been submitted; send this token's first hop last.
                // One immutable packet stays live until all its MTE3 submissions precede Record.
                for(uint32_t probe=tokenBegin;probe<count;++probe) {
                    const uint32_t task=tasks.GetValue(probe);
                    if((task&~u::kRelayFirstHopPosition)/u::kTopK!=segmentToken) break;
                    if((task&u::kRelayFirstHopPosition)!=0U) {
                        CopyOutGm(routes.mirrorTarget+mirrorOffset,packet,u::kLocalSlotBytes);
                        break;
                    }
                }
            }
        }
        io.Record(slot);
        if constexpr(fused) { if(afterToken) afterToken->Run(); }
        if(relay) trace.Mark(u::profile::LocalIssueEnd,token);
    }
}

__aicore__ inline void CopyEp16RelaySegment(const Ep16RouteArgs& routes,u::Ep16Segment segment,
    const AscendC::LocalTensor<uint8_t>& dest) {
    constexpr uint32_t tokensPerFragment=u::kLocalRouteFragmentDataBytes/u::LocalRouteBytes(1U);
    uint32_t token=segment.first, copied=0U;
    while(copied<segment.count) {
        const uint32_t inFragment=token%tokensPerFragment;
        uint32_t count=tokensPerFragment-inFragment;
        if(count>segment.count-copied) count=segment.count-copied;
        CopyRouteIn(routes.relayRoute+uint64_t(token/tokensPerFragment)*u::kLocalRouteFragmentBytes+
            u::LocalRouteBytes(inFragment),dest[u::LocalRouteBytes(copied)],u::LocalRouteBytes(count));
        token+=count;
        copied+=count;
    }
}

// 跨区路由副本每片存 15 个 token，只读取本段覆盖的片。
template<class Trace>
__aicore__ inline void ReadEp16RelaySegment(const Ep16RouteArgs& routes,
    u::Ep16Segment segment,const AscendC::LocalTensor<uint8_t>& dest,
    const AscendC::LocalTensor<uint8_t>& scratch,u::VectorEpoch& epoch,Trace& trace) {
    constexpr uint32_t tokensPerFragment=u::kLocalRouteFragmentDataBytes/u::LocalRouteBytes(1U);
    const uint32_t first=segment.first/tokensPerFragment;
    const uint32_t last=(segment.first+segment.count-1U)/tokensPerFragment;
    const uint64_t slot=routes.relayRoute+uint64_t(first)*u::kLocalRouteFragmentBytes;
    trace.Mark(u::profile::LocalRouteReceiveBegin);
    WaitLocalRoute(slot,last-first+1U,scratch,epoch);
    CopyEp16RelaySegment(routes,segment,dest);
    u::Sync<AscendC::HardEvent::MTE2_S>();
    trace.Mark(u::profile::LocalRouteReceiveEnd);
}

struct Ep16SendPlan { u::Ep16Segment segment; uint32_t sourceCount; };

// A source callback attempts one early read; task planning stays at the original use site.
struct Ep16RelayReadAhead {
    const Ep16RouteArgs& routes;
    u::Ep16Segment segment;
    const AscendC::LocalTensor<uint8_t>& w;
    u::VectorEpoch& epoch;
    bool attempted=false;
    int32_t event=-1;
    __aicore__ inline void Run() {
        if(attempted) return;
        attempted=true;
        constexpr uint32_t perFragment=u::kLocalRouteFragmentDataBytes/u::LocalRouteBytes(1U);
        const uint32_t first=segment.first/perFragment;
        const uint32_t last=(segment.first+segment.count-1U)/perFragment;
        if(!TryLocalRoute(routes.relayRoute+uint64_t(first)*u::kLocalRouteFragmentBytes,
            last-first+1U,w[u::kLocalIndexOffset],epoch)) return;
        event=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();
        CopyEp16RelaySegment(routes,segment,w[u::kEp16RelayRoutes]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(event);
    }
    __aicore__ inline bool Complete() {
        if(event<0) return false;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event);
        event=-1;
        return true;
    }
};

template<class Trace>
__aicore__ inline Ep16SendPlan PrepareEp16Source(const u::LocalSenderLaunchArgs& args,
    uint32_t worker,const AscendC::LocalTensor<uint8_t>& w,Trace& trace) {
    const auto segment=u::Ep16TokenSegment(args.bs,worker);
    const auto sourceRoutes=w[u::kEp16SourceRoutes];
    const auto sourceExperts=sourceRoutes.ReinterpretCast<uint32_t>();
    const auto sourceTasks=w[u::kEp16SourceTasks].ReinterpretCast<uint32_t>();
    trace.Mark(u::profile::LocalPlanBegin);
    ReadGm(args.expertIds+u::LocalRouteBytes(segment.first),sourceRoutes,u::LocalRouteBytes(segment.count));
    const uint32_t sourceCount=u::BuildEp16SegmentTasks<false>(w,sourceExperts,sourceTasks,segment,args.rank);
    trace.Mark(u::profile::LocalPlanEnd);
    return {segment,sourceCount};
}

template<class Trace>
__aicore__ inline uint32_t PrepareEp16Relay(const u::LocalSenderLaunchArgs& args,
    const Ep16RouteArgs& routes,u::Ep16Segment segment,const AscendC::LocalTensor<uint8_t>& w,
    u::VectorEpoch& epoch,Trace& trace,bool routesReady=false) {
    // Route planning and polling scratch are below kLocalTokenOffset.
    // Live source packets remain protected by their existing slot events.
    const auto relayRoutes=w[u::kEp16RelayRoutes];
    const auto relayExperts=relayRoutes.ReinterpretCast<uint32_t>();
    const auto relayTasks=w[u::kEp16RelayTasks].ReinterpretCast<uint32_t>();
    trace.Mark(u::profile::PlanBegin);
    if(!routesReady) ReadEp16RelaySegment(routes,segment,relayRoutes,w[u::kLocalIndexOffset],epoch,trace);
    const uint32_t relayCount=u::BuildEp16SegmentTasks<true>(w,relayExperts,relayTasks,segment,
        args.rank^u::kRelayPairedRankBit);
    trace.Mark(u::profile::PlanEnd);
    return relayCount;
}

// Complete route preparation after the first source packet is submitted.
// A stale probe never enters the remote wait; the original use site is the fallback.
template<class Trace>
struct Ep16RelayPrepareAhead {
    Ep16RelayReadAhead read;
    const u::LocalSenderLaunchArgs& args;
    Trace& trace;
    bool planned=false;
    uint32_t count=0U;
    __aicore__ inline void Run() {
        if(read.attempted) return;
        read.Run();
        if(!read.Complete()) return;
        count=PrepareEp16Relay(args,read.routes,read.segment,read.w,read.epoch,trace,true);
        planned=true;
    }
};

template<class Trace>
__aicore__ inline void SendEp16Mem(const u::LocalSenderLaunchArgs& args,const Ep16RouteArgs& routes,
    const u::BankLayout& mem,const Ep16SendPlan& plan,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace& trace) {
    LocalSenderIo io{w,w[u::kLocalTokenOffset],&mem,&epoch};
    const auto sourceExperts=w[u::kEp16SourceRoutes].ReinterpretCast<uint32_t>();
    const auto relayExperts=w[u::kEp16RelayRoutes].ReinterpretCast<uint32_t>();
    const auto sourceTasks=w[u::kEp16SourceTasks].ReinterpretCast<uint32_t>();
    const auto relayTasks=w[u::kEp16RelayTasks].ReinterpretCast<uint32_t>();
    const uint32_t paired=args.rank^u::kRelayPairedRankBit;

    io.BeginTokens();
    uint32_t nextSlot=0U;
    Ep16RelayPrepareAhead<Trace> relayPrepare{{routes,plan.segment,w,epoch},args,trace};
    trace.Mark(u::profile::LocalIssueBegin);
    IssueEp16MemTasks<Ep16MemPhase::SourceFused>(args,routes,args.rank,plan.segment.first,
        plan.sourceCount,sourceExperts,sourceTasks,w,epoch,io,nextSlot,trace,nullptr,&relayPrepare);
    trace.Mark(u::profile::LocalIssueEnd);
    const uint32_t relayCount=relayPrepare.planned?relayPrepare.count:
        PrepareEp16Relay(args,routes,plan.segment,w,epoch,trace);
    IssueEp16MemTasks<Ep16MemPhase::Relay>(args,routes,paired,plan.segment.first,
        relayCount,relayExperts,relayTasks,w,epoch,io,nextSlot,trace,nullptr);
    trace.Mark(u::profile::LocalSenderDrainBegin);
    io.FinishTokenLoads();
    io.FinishTokenWrites();
    trace.Mark(u::profile::LocalSenderDrainEnd);
}
}
