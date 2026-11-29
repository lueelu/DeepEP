// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：按参与核数均分专家转发任务，各核独立监听包尾、搬运并执行轮末同步。 */
#ifndef DEEPEP_UBX_NATIVE_RELAY_ENGINE_H
#define DEEPEP_UBX_NATIVE_RELAY_ENGINE_H
#include <deep_ep/impls/ep/ubx_native/relay_plan.h>
#include <deep_ep/impls/ep/ubx_native/sender_profile.h>
#include <deep_ep/impls/ep/ubx_native/vector_epoch.h>
#include <deep_ep/impls/ep/ubx_native/vector_relay_addresses.h>
#include <deep_ep/impls/ep/ubx_native/vector_relay_tails.h>
namespace deep_ep { namespace ubx_native {
static_assert(4U * kRouteMaskBytes + kMaxBs * sizeof(uint32_t) <= kRelayScratchBytes,
    "relay planning scratch fits the hit masks and expanded hits");

// 每个 source 的完整 BS 分别重建；压缩表保持 source/token/route 顺序，允许专家列表跨核。
template <uint32_t Workers, class IO>
__aicore__ inline void BuildRelayPlan(IO& io, const RelayLaunchArgs& args, uint32_t core,
    const AscendC::LocalTensor<uint8_t>& w, uint32_t& directories, uint32_t& ownedCount,
    uint32_t& totalCount) {
    const auto scratch = w[kRelayScratchOffset];
    const auto positions = w[kRelayPositionsOffset].ReinterpretCast<uint32_t>();
    const auto tails = w[kRelayTailsOffset].ReinterpretCast<uint32_t>();
    const auto hitBytes = scratch[2U * kRouteMaskBytes];
    const auto expandedHits = scratch[4U * kRouteMaskBytes].ReinterpretCast<uint32_t>();
    const auto index = w[kRelayPlanIndices].ReinterpretCast<int32_t>();
    const uint32_t firstRank = args.rank / kRanksPerServer * kRanksPerServer +
        PayloadGroup(args.rank) * kPayloadGroupRanks;
    uint32_t counts[kPayloadRankGroups] = {};
    totalCount = 0U; directories = 0U; ownedCount = 0U;
    for (uint32_t group = 0U; group < kPayloadRankGroups; ++group) {
        const auto routes = w[kRelayRoutesOffset + group * kFullRouteBytes].ReinterpretCast<uint32_t>();
        // EP32入口已等待本卡入站路由Flag并搬入独占UB，规划仅消费该对端快照。
        io.ScalarToVector();
        CompareRouteMasks(args.bs, firstRank, kPayloadGroupRanks, routes, scratch);
        AscendC::CreateVecIndex(index, int32_t(0), args.bs * kTopK);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t kept = 0U;
        AscendC::GatherMask(positions[group * kMaxBs * kTopK], index.ReinterpretCast<uint32_t>(),
            hitBytes.ReinterpretCast<uint32_t>(), true, args.bs * kTopK,
            AscendC::GatherMaskParams{1U, 1U, 8U, 0U}, kept);
        BuildRelayPacketTails(args.bs, group * args.bs, hitBytes, expandedHits, tails[group * kMaxBs]);
        io.VectorToScalar();
        counts[group] = uint32_t(kept); totalCount += counts[group];
    }
    static_assert(Workers >= kRelayCores, "relay tasks fit the per-core workspace");
    const uint32_t begin = core * totalCount / Workers;
    const uint32_t end = (core + 1U) * totalCount / Workers;
    const auto directory = w[kRelayDirectoryOffset].ReinterpretCast<uint32_t>();
    const auto targets = w[kRelayTargetsOffset].ReinterpretCast<uint32_t>();
    const auto active = w[kRelayActiveOffset].ReinterpretCast<uint32_t>();
    uint32_t preceding = 0U, lastSlot = UINT32_MAX;
    for (uint32_t group = 0U; group < kPayloadRankGroups; ++group) {
        const auto routes = w[kRelayRoutesOffset + group * kFullRouteBytes].ReinterpretCast<uint32_t>();
        // 压缩表按源组连续排列，本核只遍历该组与自身任务区间的交集。
        const uint32_t sourceEnd = preceding + counts[group];
        const uint32_t first = begin > preceding ? begin : preceding;
        const uint32_t last = end < sourceEnd ? end : sourceEnd;
        const auto sourcePositions = positions[group * kMaxBs * kTopK];
        for (uint32_t ordinal = first; ordinal < last; ++ordinal) {
            const uint32_t pos = sourcePositions.GetValue(ordinal - preceding);
            const uint32_t token = pos / kTopK, slot = group * args.bs + token;
            if (slot != lastSlot) {
                const uint32_t d = directories++;
                directory.SetValue(d * 4U, slot);
                directory.SetValue(d * 4U + 1U, tails.GetValue(group * kMaxBs + token));
                directory.SetValue(d * 4U + 2U, ownedCount);
                directory.SetValue(d * 4U + 3U, 0U);
                active.SetValue(d, 1U); lastSlot = slot;
            }
            const uint32_t d = directories - 1U;
            directory.SetValue(d * 4U + 3U, directory.GetValue(d * 4U + 3U) + 1U);
            // 在已有任务生成循环中保留源slot，Vector不必再按目录范围展开专家。
            w[kRelaySourceSlots].ReinterpretCast<uint32_t>().SetValue(ownedCount,slot);
            targets.SetValue(ownedCount++, routes.GetValue(pos));
        }
        preceding = sourceEnd;
    }
    for (uint32_t i = directories; i < kRelayMaxDeliveries; ++i) { active.SetValue(i, 0U); }
    io.ReadVector(args.recvBases, kRelayPeerOffset, kRanksPerServer * 8U);
}

// 规划的输入、目录和地址都在token环形区之后，可在本地发送排空前完成。
template <uint32_t Workers, class IO,class Trace>
__aicore__ inline void PrepareRelayWork(IO& io, const RelayLaunchArgs& args, uint32_t core,
    const AscendC::LocalTensor<uint8_t>& w, RelayProfile& profile, Trace trace) {
    const bool diagnostics=args.profiles || args.detail;
    profile.schema = 2U; profile.enter = diagnostics?io.Now():0U; profile.workspaceBytes = kRelayWorkspaceBytes;
    uint32_t directories = 0U, owned = 0U, total = 0U;
    trace.Mark(profile::PlanBegin);
    BuildRelayPlan<Workers>(io, args, core, w, directories, owned, total);
    profile.totalDeliveries = total; profile.ownedDeliveries = owned; profile.tokens = directories;
    io.ScalarToVector();
    BuildRelaySendAddresses(w,args,directories,owned);
    trace.Mark(profile::PlanEnd,directories,owned);
    profile.planDone = diagnostics?io.Now():0U;
}

template <class IO,class Trace>
__aicore__ inline uint32_t RunRelayWork(IO& io, const RelayLaunchArgs& args, uint32_t core,
    const AscendC::LocalTensor<uint8_t>& w, RelayProfile& profile,Trace trace,uint32_t epoch,VectorEpoch* vectorEpoch) {
    const bool diagnostics=args.profiles || args.detail;
    const uint32_t directories=uint32_t(profile.tokens),owned=uint32_t(profile.ownedDeliveries);
    const auto directory = w[kRelayDirectoryOffset].ReinterpretCast<uint32_t>();
    const auto targets = w[kRelaySendTargets].ReinterpretCast<uint64_t>();
    const auto loadAddresses = w[kRelayLoadAddresses].ReinterpretCast<uint64_t>();
    const auto flagAddresses = w[kRelayFlagAddresses].ReinterpretCast<uint64_t>();
    const auto active = w[kRelayActiveOffset].ReinterpretCast<uint32_t>();
    const auto indices = w[kRelayIndexOffset].ReinterpretCast<int32_t>();
    const auto selected = w[kRelaySelectedOffset].ReinterpretCast<uint32_t>();
    const auto readyIndices = w[kRelayBatchOffset].ReinterpretCast<uint32_t>();
    const auto mask = w[kRelayMaskOffset];
    const auto ready = w[kRelayReadyOffset].ReinterpretCast<uint32_t>();
    const auto detail = w[kRelayScratchOffset].ReinterpretCast<uint64_t>();
    // 仅显式诊断需要逐目录时间和同包计数；普通转发只依赖active/directory。
    if(diagnostics) for (uint32_t d = 0U; d < directories; ++d) {
        detail.SetValue(d * 8U, directory.GetValue(d * 4U));
        detail.SetValue(d * 8U + 1U, directory.GetValue(d * 4U + 1U) & kRelayTailMask);
        for (uint32_t f = 2U; f < 8U; ++f) { detail.SetValue(d * 8U + f, 0U); }
    }
    profile.detailCount = args.detail ? directories : 0U;
    const uint32_t capacity = kRelayMaxDeliveries;
    AscendC::CreateVecIndex(indices, int32_t(0), capacity);
    // 固定64个Flag字偏移一次性并行生成：512*(i/8)+480+4*(i%8)。
    const auto flagIndices = w[kRelayFlagIndices].ReinterpretCast<uint32_t>();
    const auto flagValues = w[kRelayFlagValues].ReinterpretCast<uint32_t>();
    AscendC::CreateVecIndex(flagIndices.ReinterpretCast<int32_t>(), int32_t(0), 64U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(flagValues, flagIndices, uint32_t(2U), 64U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(flagIndices, flagIndices, uint32_t(3U), 64U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(flagIndices, flagIndices, uint32_t(5U), 64U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(flagValues.ReinterpretCast<int32_t>(), flagValues.ReinterpretCast<int32_t>(), flagIndices.ReinterpretCast<int32_t>(), 64U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(flagIndices, flagIndices, uint32_t(4U), 64U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(flagIndices.ReinterpretCast<int32_t>(), flagIndices.ReinterpretCast<int32_t>(), flagValues.ReinterpretCast<int32_t>(), 64U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(flagIndices.ReinterpretCast<int32_t>(), flagIndices.ReinterpretCast<int32_t>(), int32_t(480U), 64U);
    CopyEpoch(flagValues,64U,epoch,vectorEpoch);
    // 初始化沿用前一个S_V；首个payload的V_MTE3一并保护这些模板，不能连续重发同一事件。
    profile.watchBegin = diagnostics?io.Now():0U;
    trace.Mark(profile::WatchBegin);
    trace.Mark(profile::RelayWatchArmBegin);
    io.Armed(args.armed, core, owned == 0U ? 2U : 1U);
    trace.Mark(profile::RelayWatchArmEnd);
    uint32_t remaining = directories, loaded = 0U;
    while (remaining != 0U) {
        ++profile.scans;
        trace.Mark(profile::RelayWatchActiveBegin,uint32_t(profile.scans));
        // 首次扫描沿用初始化的S_V；后续扫描才需发布上一轮Scalar更新的active。
        if (profile.scans != 1U) { io.ScalarToVector(); }
        AscendC::Compares(mask, active, uint32_t(0U), AscendC::CMPMODE::NE, capacity);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t activeCount = 0U;
        AscendC::GatherMask(selected, indices.ReinterpretCast<uint32_t>(), mask.ReinterpretCast<uint32_t>(),
            true, capacity, AscendC::GatherMaskParams{1U, 1U, 8U, 0U}, activeCount);
        trace.Mark(profile::RelayWatchActiveEnd,uint32_t(profile.scans));
        trace.Mark(profile::RelayWatchActiveWaitBegin,uint32_t(profile.scans));
        io.VectorToScalar();
        trace.Mark(profile::RelayWatchActiveWaitEnd,uint32_t(profile.scans),uint32_t(activeCount));
        if(profile.scans==1U) {
            trace.Mark(profile::RelayWatchSlotsBegin);
            // 首次既有V_S已确认模板消费，归还epoch搬入事件后再分配8槽通知。
            if(vectorEpoch) vectorEpoch->ReleaseInput();
            io.BeginTokens();
            trace.Mark(profile::RelayWatchSlotsEnd);
        }
        for (uint32_t first = 0U; first < uint32_t(activeCount); first += 32U) {
            // 采样复用通知0；下面的V_MTE2确认此前Vector消费完成，不等待payload搬出。
            const uint32_t count = uint32_t(activeCount) - first < 32U ? uint32_t(activeCount) - first : 32U;
            trace.Mark(profile::RelayWatchSampleSetupBegin,uint32_t(profile.scans),first,count);
            io.ScalarToVector();
            AscendC::Duplicate(w[kRelayFlagsOffset].ReinterpretCast<uint32_t>(), uint32_t(0U), 512U);
            io.VectorToMte2();
            trace.Mark(profile::RelayWatchSampleSetupEnd,uint32_t(profile.scans),first,count);
            trace.Mark(profile::RelayWatchSampleBegin,uint32_t(profile.scans),first,count);
            for (uint32_t b = 0U; b < count; ++b) {
                const uint32_t d = selected.GetValue(first + b);
                io.CopyIn(flagAddresses.GetValue(d),
                    kRelayFlagsOffset + b * kFlagBytes, kFlagBytes);
            }
            trace.Mark(profile::RelayWatchSampleEnd,uint32_t(profile.scans),first,count);
            trace.Mark(profile::RelayWatchFilterBegin,uint32_t(profile.scans),first,count);
            io.SampleToVector();
            // 每 Flag 的八个 uint32 比较结果压成一字节；字节全 0xFF 才表示完整 32 B 就绪。
            MatchEpoch(mask,w[kRelayFlagsOffset].ReinterpretCast<uint32_t>(),512U,epoch,vectorEpoch);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ready, mask, AscendC::RoundMode::CAST_NONE, 64U);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compares(mask, ready, uint32_t(255U), AscendC::CMPMODE::EQ, 64U);
            AscendC::PipeBarrier<PIPE_V>();
            uint64_t readyCount = 0U;
            AscendC::GatherMask(readyIndices, indices.ReinterpretCast<uint32_t>(), mask.ReinterpretCast<uint32_t>(),
                true, 64U, AscendC::GatherMaskParams{1U, 1U, 8U, 0U}, readyCount);
            trace.Mark(profile::RelayWatchFilterEnd,uint32_t(profile.scans),first,count);
            trace.Mark(profile::RelayWatchReadyWaitBegin,uint32_t(profile.scans),first,count);
            io.VectorToScalar();
            trace.Mark(profile::RelayWatchReadyWaitEnd,uint32_t(profile.scans),first,uint32_t(readyCount));
            for(uint32_t base=0U;base<uint32_t(readyCount);base+=kRelaySlots) {
                const uint32_t n=uint32_t(readyCount)-base<kRelaySlots?uint32_t(readyCount)-base:kRelaySlots;
                // 先预发最多8个独立槽的搬入，再逐槽下发Vector准备和MTE3搬出。
                trace.Mark(profile::RelayWatchLoadBatchBegin,loaded,n);
                for(uint32_t r=base;r<base+n;++r) {
                    const uint32_t d = selected.GetValue(first + readyIndices.GetValue(r));
                    const uint32_t slot = directory.GetValue(d * 4U);
                    const uint32_t packet = directory.GetValue(d * 4U + 1U);
                    const uint32_t tail = packet & kRelayTailMask;
                    if (diagnostics && detail.GetValue(d * 8U + 2U) == 0U) {
                        const uint64_t detected = io.Now(); ++profile.packets;
                        // 本核相同包只记首次发现时间，目录条目保持稳定，不再建一套包任务表。
                        for (uint32_t j = d; j < directories; ++j) {
                            if ((directory.GetValue(j * 4U + 1U) & kRelayTailMask) == tail) { detail.SetValue(j * 8U + 2U, detected); }
                        }
                        if (profile.firstDetected == 0U) { profile.firstDetected = detected; }
                        profile.lastDetected = detected;
                    }
                    const uint32_t ubSlot = (loaded + r - base) % kRelaySlots, buffer = ubSlot * kSlotBytes;
                    trace.Mark(profile::ReuseBegin,slot);
                    if (loaded + r - base >= kRelaySlots) {
                        const uint64_t reuseBegin = diagnostics?io.Now():0U;
                        io.Acquire(ubSlot); if(diagnostics) profile.reuseTicks += io.Now() - reuseBegin; ++profile.reuses;
                    } else { io.Acquire(ubSlot); }
                    trace.Mark(profile::ReuseEnd,slot);
                    const uint64_t loadBegin = diagnostics?io.Now():0U;
                    trace.Mark(profile::LocalPayloadBegin,slot);
                    io.Load(loadAddresses.GetValue(d), buffer, ubSlot, packet >> kRelayPacketKindShift);
                    trace.Mark(profile::LocalPayloadEnd,slot);
                    const uint64_t loadDone = diagnostics?io.Now():0U;
                    profile.loadTicks += loadDone - loadBegin;
                    if(args.detail) {
                        detail.SetValue(d * 8U + 3U, loadBegin);detail.SetValue(d * 8U + 4U, loadDone);
                    }
                    active.SetValue(d, 0U); --remaining;
                }
                trace.Mark(profile::RelayWatchLoadBatchEnd,loaded,n);
                trace.Mark(profile::RelayWatchForwardBatchBegin,loaded,n);
                for(uint32_t r=base;r<base+n;++r) {
                    trace.Mark(profile::RelayWatchTaskReadBegin,loaded+r-base);
                    const uint32_t d=selected.GetValue(first+readyIndices.GetValue(r));
                    const uint32_t slot=directory.GetValue(d*4U);
                    const uint32_t targetBegin=directory.GetValue(d*4U+2U),targetCount=directory.GetValue(d*4U+3U);
                    const uint32_t ubSlot=(loaded+r-base)%kRelaySlots,buffer=ubSlot*kSlotBytes;
                    trace.Mark(profile::RelayWatchTaskReadEnd,loaded+r-base);
                    trace.Mark(profile::RelayWatchHandoffBegin,slot,ubSlot);
                    io.WaitLoad(ubSlot);io.BeforeTail();
                    trace.Mark(profile::RelayWatchHandoffEnd,slot,ubSlot);
                    trace.Mark(profile::PrepareBegin,slot);
                    // MTE2已完成且旧MTE3源已释放；批量填满八片Flag与末片96 B零，不逐字节重排。
                    AscendC::Duplicate(w[buffer + kFlagOffset - kZeroPaddingBytes].ReinterpretCast<uint32_t>(),
                        uint32_t(0U), kZeroPaddingBytes / 4U);
                    AscendC::Scatter(w[buffer].ReinterpretCast<uint32_t>(), flagValues, flagIndices, 0U, 64U);
                    trace.Mark(profile::PrepareEnd,slot);
                    const uint64_t issueBegin = diagnostics?io.Now():0U;
                    trace.Mark(profile::LocalIssueBegin,slot,targetCount);
                    // 仅测依赖指令下发；MTE3_V/V_MTE3的Wait位于消费者流水，不是Scalar完成等待。
                    trace.Mark(profile::SendDependencyBegin,slot,targetCount);
                    io.VectorToMte3();
                    trace.Mark(profile::SendDependencyEnd,slot,targetCount);
                    if (profile.firstIssue == 0U) { profile.firstIssue = issueBegin; }
                    for (uint32_t t = 0U; t < targetCount; ++t) {
                        trace.Mark(profile::SendDescriptorBegin,slot,t);
                        const uint64_t address = targets.GetValue(targetBegin + t);
                        trace.Mark(profile::SendDescriptorEnd,slot,t);
                        // 八片已在连续UB槽中，目标GM同样连续；每个专家只下发一次整槽搬运。
                        trace.Mark(profile::SendTokenMte3Begin,slot,t);
                        io.Issue(address,buffer);
                        trace.Mark(profile::SendTokenMte3End,slot,t);
                    }
                    const uint64_t issueEnd = diagnostics?io.Now():0U;
                    trace.Mark(profile::LocalIssueEnd,slot,targetCount);
                    profile.lastIssue = issueEnd; profile.issueTicks += issueEnd - issueBegin;
                    if(args.detail) {
                        detail.SetValue(d * 8U + 5U, issueBegin); detail.SetValue(d * 8U + 6U, issueEnd);
                        detail.SetValue(d * 8U + 7U, targetCount);
                    }
                    trace.Mark(profile::RelayWatchRecordBegin,slot,ubSlot);
                    io.Record(ubSlot); // 本token最后一个专家搬运之后才记录该槽完成。
                    trace.Mark(profile::RelayWatchRecordEnd,slot,ubSlot);
                }
                trace.Mark(profile::RelayWatchForwardBatchEnd,loaded,n);
                loaded+=n;
            }
        }
    }
    trace.Mark(profile::WatchEnd);
    return 0U;
}

// 每核（含空任务核）仅排空自己的搬运；不参加全核或跨rank同步。
template <class IO,class Trace>
__aicore__ inline uint32_t RunPreparedRelay(IO& io, const RelayLaunchArgs& args, uint32_t core,
    const AscendC::LocalTensor<uint8_t>& w, RelayProfile& profile,Trace trace={},uint32_t epoch=UINT32_MAX,VectorEpoch* vectorEpoch=nullptr) {
    const uint32_t status = RunRelayWork(io, args, core, w, profile,trace,epoch,vectorEpoch);
    if(vectorEpoch) vectorEpoch->Join();
    trace.Mark(profile::PayloadDrainBegin);
    io.Finish();
    // 空任务核没有进入首轮扫描，在最终MTE3_S后归还epoch输入事件。
    if(vectorEpoch && profile.tokens==0U) vectorEpoch->ReleaseInput();
    trace.Mark(profile::PayloadDrainEnd);
    profile.syncTicks = 0U;
    return status;
}
template <uint32_t Workers=kRelayCores, class IO,class Trace=NoSenderProfile>
__aicore__ inline uint32_t RunRelay(IO& io, const RelayLaunchArgs& args, uint32_t core,
    const AscendC::LocalTensor<uint8_t>& w, RelayProfile& profile,Trace trace={},uint32_t epoch=UINT32_MAX,VectorEpoch* vectorEpoch=nullptr) {
    PrepareRelayWork<Workers>(io,args,core,w,profile,trace);
    return RunPreparedRelay(io,args,core,w,profile,trace,epoch,vectorEpoch);
}

}}
#endif
