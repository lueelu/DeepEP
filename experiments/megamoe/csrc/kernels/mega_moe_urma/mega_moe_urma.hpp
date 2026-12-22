// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

// Device execution entry: ProcessRouted (S0) and ProcessShared (S1).
// AIC computes; AIV0 prepares routes/weights; AIV1 overlaps communication,
// activation and reorder. Stage headers contain the individual mechanisms.
// Read these two entry functions for sequencing; the stages are not serial.

#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_gmm.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_shared_expert.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_pack.hpp"

#include "kernels/mega_moe_urma/stage/mega_moe_reduce.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_reorder.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_timer.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_route_prepare.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_dispatch_combine.hpp"

namespace MegaMoeUrma {
using namespace AscendC;

// Peer-start publication uses scratch above Pack's live buffers.
constexpr uint32_t kCommunicationSignalOffset = kPackUbBase + kPackUbBytes;
static_assert(kCommunicationSignalOffset % 32U == 0U);

__aicore__ inline void TraceLocalSync(Timer& timer, uint32_t stage)
{
    TraceMeta meta;
    meta.cv = stage;  // 0=two-round startup pack, 3=local invocation completion.
    const uint64_t start = timer.TraceBegin();
    const auto coarsePhase = stage == 0U ? CoarsePhase::SyncStart : CoarsePhase::SyncEnd;
    timer.CoarseBegin(coarsePhase);
    SyncAll<false>();
    timer.CoarseEnd(coarsePhase);
    timer.TraceEnd(TraceEvent::LocalSync, start, meta);
}

// Publish before packing so remote startup can overlap local DMA. Do not
// wait here: all workers must reach the two-round startup join. Previous-call
// receive/return consumers finished at the prior local join, and this call's
// counter resets completed before the first local route join. Self pack and remote
// PUTs address disjoint source intervals in receive storage.
template <class S>
__aicore__ inline void PublishPeerStart(const Arguments& args, uint32_t owner, Timer& timer)
{
    const uint32_t peer = PeerForOwner(args.config.rank, owner);
    LocalTensor<uint64_t> signal(TPosition::VECCALC, kCommunicationSignalOffset, 4U);
    TraceMeta meta;
    meta.peer = peer;
    timer.Begin(Phase::Barrier);
    const uint64_t start = timer.TraceBegin();
    PublishDone(reinterpret_cast<__gm__ uint8_t*>(args.symmetric), PeerPhaseSlot<S>(args, 0U, args.config.rank), peer,
                args.config.epoch, signal, EVENT_ID0);
    timer.TraceEnd(TraceEvent::PublishStart, start, meta);
    timer.End(Phase::Barrier);
}

template <class S>
__aicore__ inline void RunProfiledCompute(const Arguments& args, uint32_t block, Timer& timer)
{
    // Select once, outside the loop. NoopTimer has no state, clocks, stores,
    // cache operations or fences; both coarse and formal use this instantiation.
    if (args.coarseTrace != 0U || (args.trace == 0U && args.timer == 0U)) {
        const auto phase = g_coreType == AIC ? CoarsePhase::Gmm : CoarsePhase::Dequant;
        timer.CoarseBegin(phase);
        NoopTimer disabled;
        RunCubeAndPrologue<S>(args, block, disabled);
        timer.CoarseEnd(phase);
    } else {
        RunCubeAndPrologue<S>(args, block, timer);
    }
}

template <class S>
__aicore__ inline void ProcessRouted(Arguments& args)
{
    Timer timer;
    timer.Init(args.timer, args.trace, args.traceCapacity, args.coarseTrace != 0U);
    // 1. Reset flags and prepare local routes; incoming summaries arrive later.
    PrepareDeviceRoutes<S>(args, timer);
    const uint32_t block = GetBlockIdx() / GetTaskRation();
    const uint32_t communicationWorkers = CommunicationWorkers<S>();
    const int64_t originalOverflow =
        GetCtrlSpr<UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL, UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL, UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL>(0);

    // 2. Publish readiness and fill the startup Pack rounds.
    // In Zero-Pack mode, skip startup PackOneRound(0) and TraceLocalSync(0) completely:
    // Comm AIV1s immediately enter RunCooperativeAiv1 to fire discrete WQEs, while
    // AIV0 immediately starts RunAiv0RouteSummary and helpers run lightweight self+inverse.
    const bool zeroPack = ZeroPackActive(args);
    if constexpr (g_coreType == AIV) {
        // PublishPeerStart was already issued inside PrepareDeviceRoutes right after SyncAll #1.
        if (!zeroPack) {
            timer.CoarseBegin(CoarsePhase::Pack);
            const uint32_t worker = LocalWorkerIndex(block, GetSubBlockIdx());
            for (uint32_t round = 0U; round < kPackStartupRounds; ++round) {
                PackOneRound<S>(args, round, worker, S::kVectorCores, timer);
            }
            timer.CoarseEnd(CoarsePhase::Pack);
        }
    }
    // No CV loop contains a rank-wide or local full-core synchronization.
    if (!zeroPack) {
        TraceLocalSync(timer, 0U);
    }
    // 3. Each engine advances its role concurrently.
    if constexpr (g_coreType == AIC) {
        WaitRouteSummary(args, timer, S::kExperts <= 1984U);
        RunProfiledCompute<S>(args, block, timer);
        MarkCubeComplete(args);
    } else if (GetSubBlockIdx() == 0U) {
        RunAiv0RouteSummary<S>(args, block, timer);
        WaitRouteSummary(args, timer, S::kExperts <= 1984U);
        RunProfiledCompute<S>(args, block, timer);
    } else {
        SharedIncoming<S> incoming{args, block};
        RunCooperativeAiv1<S>(args, block, timer, incoming);
    }
    if constexpr (g_coreType == AIV) {
        // 4. Reduce returned rows after releasing this engine's scratch.
        // Only this engine releases its phase-private UB/events. Other
        // compute and communication engines may still be producing rows.
        PipeBarrier<PIPE_ALL>();
        const uint32_t worker = ReduceWorkerIndex<S>(block, GetSubBlockIdx());
        if (worker < ReduceWorkers<S>()) {
            timer.Begin(Phase::ReducePhase);
            timer.CoarseBegin(CoarsePhase::Reduce);
            // The legacy pipeline only exists for the H3584/TopK8 geometry; other
            // specializations never instantiate its fixed UB contract.
            if constexpr (S::kHidden == 3584U && S::kTopK == 8U) {
                if (UseLegacyReduce<S>(args.config) && !ZeroReorderActive(args))
                    Reduce<S>(args, worker, timer);
                else
                    ReduceGeneric<S>(args, worker, ReduceWorkers<S>(), timer);
            } else {
                ReduceGeneric<S>(args, worker, ReduceWorkers<S>(), timer);
            }
            timer.CoarseEnd(CoarsePhase::Reduce);
            const uint64_t owned = ReduceOwnedRows<S>(args.config.bs, worker);
            timer.End(Phase::ReducePhase, owned * S::kHidden * sizeof(bfloat16_t));
            PipeBarrier<PIPE_ALL>();
        }
        if (GetSubBlockIdx() == 1U && block < ActiveCommWorkers<S>(args)) {
            DirectUrmaQuiet(args, block % communicationWorkers, block / communicationWorkers);
        }
    }
    // A local MIX join, not a rank barrier: every reducer, peer owner and AIC
    // must finish before returning and reusing this invocation's workspaces.
    TraceLocalSync(timer, 3U);
    if constexpr (g_coreType == AIV) {
        if (block == 0U && GetSubBlockIdx() == 0U) {
            auto* epochPtr = reinterpret_cast<__gm__ uint64_t*>(args.symmetric + args.config.epochOffset);
            AscendC::WriteGmByPassDCache(epochPtr, args.config.epoch);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    SyncAll<false>();
    timer.FinishTrace();
    SetCtrlSpr<UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL, UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL>(originalOverflow);
}

template <class S, class T>
__aicore__ inline void RunSharedComputeSequence(Arguments& a, uint32_t block, T& timer, Timer& routeTimer,
                                                bool decoupledShared = false)
{
    if constexpr (g_coreType == AIC) {
        if (!decoupledShared) WaitRouteSummary(a, routeTimer);
    }
    const bool needSharedHeadFlag =
        a.config.bs < 4096U && (!ZeroPackActive(a) || (a.zeroPackFlags & kZeroPackFlagRelaxSharedHead) == 0U);
    const bool allowDeferSharedFix =
        !needSharedHeadFlag && ((a.zeroPackFlags & kZeroPackFlagDeferSharedFix) != 0U);
    DeferredSharedGmm1Flush deferredShared{};
    const bool sharedResetSeen = RunSharedGmm<S, true>(a, block, timer, false, 0U, decoupledShared,
                                                       allowDeferSharedFix ? &deferredShared : nullptr);
    if constexpr (g_coreType == AIC) {
        if (decoupledShared && !sharedResetSeen && !deferredShared.pending) WaitAivResetDone<S>(a);
        // Only publish kLocalFlagSharedGmm1Done when Dispatch actually gates on it.
        if (needSharedHeadFlag) UrmaAtomicAdd(LocalCompletionFlag(a, kLocalFlagSharedGmm1Done), 1);
        if (decoupledShared) {
            WaitRouteSummary(a, routeTimer, true);
            if (a.config.inputIsBf16 != 0U) {
                a.x = a.quantX;
                a.xScale = a.quantXScale;
            }
        }
    }
    constexpr bool kKeepLayoutToShared2 = S::kSharedFp8Nz && !S::kSharedBf16;
    const bool layoutHot = RunCubeAndPrologue<S>(a, block, timer, NoMidKernelHook{},
                                                 deferredShared.pending ? &deferredShared : nullptr,
                                                 kKeepLayoutToShared2);
    if constexpr (g_coreType == AIC) MarkCubeComplete(a);  // routed self-return is ready before Shared GMM2
    // CompleteComputeContext already ordered AIV0 PIPE_MTE3 L1B release -> AIC PIPE_MTE1 -> PIPE_MTE2
    // in hardware, so SharedGmm2 can enter immediately without a DDR prologue-release roundtrip.
    RunSharedGmm<S, false>(a, block, timer, false, 0U, false, nullptr, kKeepLayoutToShared2 && layoutHot);
}

// Exclude busy communication AIV1s from fused Reduce+SharedAdd only when comm count is small
// (<= kCubeCores/4, e.g. 7 cores on EP8 CLOS=0 -> 57 reducers); never drop >25% of Reduce workers
// (e.g. 28 comm cores on EP8 CLOS=1 keep all 64 reducers).
template <class S>
__aicore__ inline uint32_t SharedReduceSkipComm(const Arguments& a)
{
    const uint32_t activeComm = ActiveCommWorkers<S>(a);
    if (activeComm > S::kCubeCores / 4U) return 0U;
    constexpr uint32_t maxTokens = GenericReduce::ReduceUbContract::maxTokens;
    const uint32_t minWorkers = (a.config.bs + maxTokens - 1U) / maxTokens;
    const uint32_t maxSkip = (S::kVectorCores > minWorkers) ? (S::kVectorCores - minWorkers) : 0U;
    return activeComm <= maxSkip ? activeComm : maxSkip;
}

template <class S>
__aicore__ inline void ProcessShared(Arguments& a)
{
    Timer timer;
    timer.Init(a.timer, a.trace, a.traceCapacity, a.coarseTrace != 0);
    timer.SharedMode();
    const uint32_t block = GetBlockIdx() / GetTaskRation(), comm = CommunicationWorkers<S>();
    const int64_t overflow = GetCtrlSpr<UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL, UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL, UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL>(0);
    // Decouple AIC SharedGmm1 from AIV PrepareDeviceRoutes whenever input dtype already
    // matches the shared-expert GEMM input (BF16+BF16_in or FP8+FP8_in; zero SyncAll stall).
    const bool decoupledShared = S::kSharedBf16 ? (a.config.inputIsBf16 != 0U) : (a.config.inputIsBf16 == 0U);
    if (decoupledShared) {
        if constexpr (g_coreType == AIV) {
            PrepareDeviceRoutesAivOnly<S>(a, timer);
        } else {
            InvalidateRouteSummary(a);
        }
    } else {
        PrepareDeviceRoutes<S>(a, timer);
    }
    if constexpr (g_coreType == AIC) {
        timer.CoarseBegin(CoarsePhase::Gmm);
        if (a.coarseTrace || (!a.trace && !a.timer)) {
            NoopTimer t;
            RunSharedComputeSequence<S>(a, block, t, timer, decoupledShared);
        } else
            RunSharedComputeSequence<S>(a, block, timer, timer, decoupledShared);
        timer.CoarseEnd(CoarsePhase::Gmm);
    } else if (GetSubBlockIdx() == 0) {
        RunAiv0RouteSummary<S>(a, block, timer);
        WaitRouteSummary(a, timer, S::kExperts <= 1984U);
        MarkPackWorkerComplete(a);
        // Enter routed W4 prologue immediately so AIV0 prefetches and dequantizes
        // the first K-tiles into private UB while AIC finishes SharedGmm1.
        // L1 writes (CopyUb2L1 on PIPE_MTE3) remain strictly gated by AIC's
        // Cube::Begin() CrossCoreSetFlag(BEmpty) after SharedGmm1 releases L1.
        timer.CoarseBegin(CoarsePhase::Dequant);
        if (a.coarseTrace || (!a.trace && !a.timer)) {
            NoopTimer t;
            RunCubeAndPrologue<S>(a, block, t);
        } else
            RunCubeAndPrologue<S>(a, block, timer);
        timer.CoarseEnd(CoarsePhase::Dequant);
        // This AIV0 has finished its own dequant contexts. Release its local
        // UB/event use before Reduce; do not wait for other AIC/AIV workers.
        PipeBarrier<PIPE_ALL>();
        WriteGmByPassDCache(LocalCompletionFlag(a, LocalFlagRoutedPrologueReleased(S::kCubeCores) + block), 1);
        const uint32_t skipComm = SharedReduceSkipComm<S>(a);
        const uint32_t reduceWorkers = S::kVectorCores - skipComm;
        const uint32_t lateWorkers =
            (!StreamingDualAivActive<S>(a) && skipComm > 0U && skipComm == ActiveCommWorkers<S>(a)) ? S::kCubeCores
                                                                                                    : 0U;
        NoReduceObserver observer;  // incoming counters remain AIV1-owned
        timer.CoarseBegin(CoarsePhase::Reduce);
        ReduceGeneric<S, true>(a, block, reduceWorkers, timer, observer, lateWorkers);
        timer.CoarseEnd(CoarsePhase::Reduce);
    } else {
        // PublishPeerStart was already issued inside PrepareDeviceRoutes* right after sync1.
        if (block >= comm && !ZeroPackActive(a)) {
            timer.CoarseBegin(CoarsePhase::Pack);
            PackBatch<S> pack(a, timer);
            const uint32_t packWorkers = S::kCubeCores - comm;
            for (uint32_t round = 0; round < kPackStartupRounds; ++round)
                PackOneRound<S>(a, round, block - comm, packWorkers, pack);
            pack.Close();
            timer.CoarseEnd(CoarsePhase::Pack);
        }
        SharedIncoming<S> incoming{a, block};
        const bool deferredCombineFinish = RunCooperativeAiv1<S>(a, block, timer, incoming);
        PipeBarrier<PIPE_ALL>();
        const uint32_t skipComm = SharedReduceSkipComm<S>(a);
        const uint32_t reduceWorkers = S::kVectorCores - skipComm;
        const uint32_t lateWorkers =
            (!StreamingDualAivActive<S>(a) && skipComm > 0U && skipComm == ActiveCommWorkers<S>(a)) ? S::kCubeCores
                                                                                                    : 0U;
        if (block >= skipComm) {
            timer.CoarseBegin(CoarsePhase::Reduce);
            ReduceGeneric<S, true>(a, S::kCubeCores + (block - skipComm), reduceWorkers, timer, incoming, lateWorkers);
            timer.CoarseEnd(CoarsePhase::Reduce);
        }
        if (block < ActiveCommWorkers<S>(a)) {
            const uint32_t peerOrd = block % comm;
            const uint32_t qpIdx = block / comm;
            if (deferredCombineFinish) {
                if (qpIdx > 0U) {
                    DirectUrmaQuiet(a, peerOrd, qpIdx);
                    AscendC::AtomicAdd(LocalCompletionFlag(a, kLocalFlagCombineSecondaryDone + peerOrd), 1);
                } else {
                    const uint32_t qpsPerPeer = DirectQpsPerPeer<S>(a);
                    const uint32_t peer = PeerForOwner(a.config.rank, peerOrd);
                    DirectUrmaLane lane;
                    lane.Init(a.directUrmaChannels, peer, 0U, a.config.world);
                    while (ReadGmByPassDCache(LocalCompletionFlag(a, kLocalFlagCombineSecondaryDone + peerOrd)) !=
                           static_cast<int32_t>(qpsPerPeer - 1U)) {
                        lane.PollOne();
                        const auto t = GetSystemCycle();
                        while (GetSystemCycle() - t < 64U) {
                        }
                    }
                    const uint64_t start = timer.TraceBegin();
                    lane.EnsureSpace(1U, 1U);
                    const uint64_t epochSlot = a.directUrmaEpoch + static_cast<uint64_t>(block) * 8ULL * kFlagBytes;
                    lane.WriteWqe(PeerPhaseSlot<S>(a, 1U, a.config.rank), epochSlot, sizeof(uint64_t), true, true);
                    lane.Commit();
                    TraceMeta m;
                    m.peer = peer;
                    timer.TraceEnd(TraceEvent::CombinePublish, start, m);
                    while (!ObserveIncomingCompletion<S>(a, block, incoming.peer, incoming.self)) {
                        lane.PollOne();
                        const auto t = GetSystemCycle();
                        while (GetSystemCycle() - t < 200U) {
                        }
                    }
                    lane.Drain();
                }
            } else {
                if (block < comm) {
                    while (!ObserveIncomingCompletion<S>(a, block, incoming.peer, incoming.self)) {
                        const auto t = GetSystemCycle();
                        while (GetSystemCycle() - t < 200U) {
                        }
                    }
                }
                DirectUrmaQuiet(a, peerOrd, qpIdx);
            }
        }
    }
    // SharedAdd is now fused into ReduceGeneric<S, true>; one final local join suffices.
    TraceLocalSync(timer, 3U);
    if constexpr (g_coreType == AIV) {
        if (block == 0U && GetSubBlockIdx() == 0U) {
            auto* epochPtr = reinterpret_cast<__gm__ uint64_t*>(a.symmetric + a.config.epochOffset);
            AscendC::WriteGmByPassDCache(epochPtr, a.config.epoch);
            if (decoupledShared) {
                AscendC::WriteGmByPassDCache(
                    reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 1U * kFlagBytes), 0);
                AscendC::WriteGmByPassDCache(
                    reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 2U * kFlagBytes), 0);
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    SyncAll<false>();
    timer.FinishTrace();
    SetCtrlSpr<UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL, UrmaMegaMoeImpl::OVERFLOW_MODE_CTRL>(overflow);
}

}  // namespace MegaMoeUrma
