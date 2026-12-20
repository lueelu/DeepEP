// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

// AIV1 cooperative Dispatch/Combine and compute-result consumption.
#include "kernels/mega_moe_urma/stage/mega_moe_shared_expert.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_reorder.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_completion.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_gmm.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_pack.hpp"

namespace MegaMoeUrma {
// Persistent per-peer send/self-ready counters use high UB only after this
// owner's Pack is finished. Paired tile Reorder uses low 128KiB temporarily.
struct CooperativeUb {
    // Comm AIV1s place WQE/index scratch at [208..224.25 KiB), completely disjoint
    // from Dual-AIV Prologue UB [0..160 KiB), Routed Activation UB [0..128 KiB),
    // and persistent per-peer counters at [240..248 KiB).
    static constexpr uint32_t commWqe = 208U * 1024U;                        // 8 KiB (128 x 64B WQEBBs)
    static constexpr uint32_t commIdxStage = commWqe + 8U * 1024U;           // 8 KiB (64 x 128B aligned slots)
    static constexpr uint32_t commIdxCompact = commIdxStage + 8U * 1024U;    // 256 B (64 x int32 flats)
    static constexpr uint32_t submitted = kAiv1PersistentUbBase;
    static constexpr uint32_t selfCounts = submitted + kMaxPeerChunks * 4U;
};
static_assert(CooperativeUb::commWqe >= 160U * 1024U);
static_assert(CooperativeUb::commWqe % 128U == 0U && CooperativeUb::commIdxStage % 128U == 0U &&
              CooperativeUb::commIdxCompact % 32U == 0U);
static_assert(CooperativeUb::commIdxCompact + 256U <= kAiv1PersistentUbBase);
static_assert(CooperativeUb::selfCounts + kMaxPeerChunks * 4U <= kRequiredUbBytes);

// A contiguous row prefix is safe only after every N tile of each intersecting
// M-group has reached its final layout. Counters are published after MTE3 drain.
template <class S>
__aicore__ inline uint32_t PairedReorderedPrefix(const Arguments& a, const Chunk& c)
{
    RuntimePeerSpans<S> cursor(a, c);
    PeerReorderSpan span{};
    uint32_t bit, rows = 0U;
    const auto required = static_cast<int32_t>(S::kHidden / kComputeTileN);
    while (cursor.Next(span, bit)) {
        if (ReadGmByPassDCache(ComputeFlag(a.gmm2Done, span.fragmentIndex)) < required) break;
        rows += span.rows;
    }
    return rows;
}
template <class S>
struct DirectReorderWork {
    const Arguments& a;
    PackBatch<S>& pack;
    uint32_t core;
    UbRoutedActivation& activation;
    bool hasPending = false;
    uint32_t pendingFragment = 0U;
    uint32_t pendingSlot = 0U;
    uint32_t nextSlot = 0U;
    __aicore__ inline void FlushPending()
    {
        if (!hasPending) return;
        if (pendingSlot == 0U)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        else
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        auto* done =
            reinterpret_cast<__gm__ int32_t*>(a.gmm2Done + static_cast<uint64_t>(pendingFragment) * kFlagBytes);
        AscendC::AtomicAdd(done, 1);
        hasPending = false;
    }
    template <class TimerT>
    __aicore__ inline void Activate(const RoutedCompletionItem& item, TimerT& timer)
    {
        FlushPending();
        activation.Run<S>(a, item.fragment, item.group, item.tile, timer);
    }
    __aicore__ inline void Before()
    {
        pack.Close();
    }
    template <class TimerT>
    __aicore__ inline uint32_t ReorderAsync(const RoutedCompletionItem& item, TimerT& timer)
    {
        const uint32_t slot = nextSlot;
        nextSlot ^= 1U;
        ReorderGmm2TileAsync<S>(a, item.fragment, item.group, item.tile, slot, timer);
        return slot;
    }
    __aicore__ inline void CommitPrevAndTrack(uint32_t group, uint32_t slot)
    {
        FlushPending();
        pendingFragment = group;
        pendingSlot = slot;
        hasPending = true;
    }
};
struct CooperativeNoWait {
    __aicore__ inline void Before() {}
};

__aicore__ inline TraceMeta CooperativeChunkMeta(const Chunk& c, uint32_t offset, uint32_t rows)
{
    TraceMeta m;
    m.peer = c.peer;
    m.cv = c.cv;
    m.row = c.localRow + offset;
    m.rows = rows;
    return m;
}

// Ep4DirectQpsPerPeer / UseMultiQp / ActiveCommWorkers live in mega_moe_transport.hpp.

// One QP owner advances at most one Dispatch CV or one remote/self reorder CV
// per turn. No blocking PeerStart/PackReady wait and no per-CV quiet.
template <class S>
class CooperativePeer {
public:
    __aicore__ CooperativePeer(Arguments& a, uint32_t core, Timer& timer, DispatchReceiveObserver& observer)
        : a_(a),
          core_(core),
          timer_(timer),
          dispatchObserver_(observer),
          multiQp_(UseMultiQp<S>(a)),
          qpsPerPeer_(multiQp_ ? Ep4DirectQpsPerPeer<S>() : 1U),
          active_(core < qpsPerPeer_ * CommunicationWorkers<S>()),
          qpIdx_(active_ ? (core / CommunicationWorkers<S>()) : 0U),
          secondary_(active_ && qpIdx_ > 0U),
          peerOrd_(active_ ? (core % CommunicationWorkers<S>()) : 0U),
          peer_(active_ ? PeerForOwner(a.config.rank, peerOrd_) : 0U),
          submitted_(TPosition::VECCALC, CooperativeUb::submitted, kMaxPeerChunks),
          selfCounts_(TPosition::VECCALC, CooperativeUb::selfCounts, kMaxPeerChunks)
    {
        dispatchCount_ = active_ ? RuntimeSendCvCount<S>(a, peer_) : 0U;
        useDirectUrma_ = active_ && a.directUrmaChannels != 0U;
        zeroPack_ = active_ && ZeroPackActive(a);
        zeroPackMultiSge_ = active_ && ZeroPackUseMultiSge<S>(a);
        hybrid2to1_ = multiQp_;
        AdvanceDispatchToOwned();
        if (secondary_) selfFinished_ = true;
        if (useDirectUrma_) {
            // 8 contiguous 128B slots per comm worker: [epoch, 0..0, epoch, 0..0, ...] for 1-WQE multi-CV publish.
            epochSlot_ = a.directUrmaEpoch + static_cast<uint64_t>(core_) * 8ULL * kFlagBytes;
            for (uint32_t k = 0U; k < 8U; ++k) {
                AscendC::WriteGmByPassDCache(
                    reinterpret_cast<__gm__ uint64_t*>(epochSlot_ + static_cast<uint64_t>(k) * kFlagBytes),
                    a.config.epoch);
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            lane_.Init(a.directUrmaChannels, peer_, qpIdx_, a.config.world);
        }
    }
    __aicore__ inline bool Active() const
    {
        return active_;
    }
    __aicore__ inline bool DispatchDone() const
    {
        return nextDispatch_ == dispatchCount_;
    }
    __aicore__ inline bool Done() const
    {
        return !active_ || (initialized_ && finished_ && selfFinished_);
    }

    __aicore__ inline bool TryDispatch(PackBatch<S>& pack, bool packDone)
    {
        if (zeroPack_) return TryDispatchZeroPack(packDone);
        if (!active_ || !TryStart() || DispatchDone()) return false;
        auto* symmetric = reinterpret_cast<__gm__ uint8_t*>(a_.symmetric);
        if (a_.sharedExperts && a_.config.bs < 4096U && !sharedHeadReady_) {
            sharedHeadReady_ = ReadGmByPassDCache(LocalCompletionFlag(a_, kLocalFlagSharedGmm1Done)) ==
                               static_cast<int32_t>(S::kCubeCores);
            const uint32_t startup = RouteMax(1U, a_.config.bs / 1024U);
            if (!sharedHeadReady_ && dispatchSteps_ >= startup) return false;
        }
        const Chunk c = RuntimeSendChunk<S>(a_, peer_, nextDispatch_);
        pack.FlushReady();
        if (ReadGmByPassDCache(PackReadyFlag(a_, peer_, c.cv)) < static_cast<int32_t>(c.rows)) return false;
        // Retain S1's 1/1/2/4/8 ramp and merged-batch startup limit. Bound a
        // cooperative turn to eight CVs so FIX consumption gets a fair chance.
        const bool unrestricted = packDone && (sharedHeadReady_ || a_.config.bs >= 4096U);
        const uint32_t target =
            a_.sharedExperts
                ? RouteMin(8U, DispatchBatchLimit(dispatchSteps_, dispatchCount_ - nextDispatch_, unrestricted))
                : 1U;
        uint32_t count = 1U, rows = c.rows;
        while (count < target && (nextDispatch_ + count) < dispatchCount_ && OwnsDispatchIdx(nextDispatch_ + count)) {
            const auto next = RuntimeSendChunk<S>(a_, peer_, nextDispatch_ + count);
            if (!AdjacentChunks(c, rows, count, next) || uint64_t(rows + next.rows) * S::kHidden > kMaxPutBytes ||
                ReadGmByPassDCache(PackReadyFlag(a_, peer_, next.cv)) < static_cast<int32_t>(next.rows))
                break;
            rows += next.rows;
            ++count;
        }
        timer_.CoarseBegin(CoarsePhase::Dispatch);
        timer_.Begin(Phase::Dispatch);
        auto m = CooperativeChunkMeta(c, 0U, rows);
        m.bytes = uint64_t(rows) * S::kHidden;
        const uint32_t scales = S::kDispatchScaleStride;
        if (useDirectUrma_) {
            // 3 WQEs total: Put X + Put Scale + 1 contiguous multi-CV fenced+CQE Publish WQE.
            lane_.EnsureSpace(3U, 1U);
            auto start = timer_.TraceBegin();
            lane_.WriteWqe(a_.config.receiveXOffset + c.remoteRow * S::kHidden, a_.expandedX + c.localRow * S::kHidden,
                           static_cast<uint32_t>(m.bytes), false, false);
            timer_.TraceEnd(TraceEvent::DispatchPutX, start, m);
            m.bytes = uint64_t(rows) * scales;
            start = timer_.TraceBegin();
            lane_.WriteWqe(a_.config.receiveScaleOffset + c.remoteRow * scales, a_.expandedScale + c.localRow * scales,
                           static_cast<uint32_t>(m.bytes), false, false);
            timer_.TraceEnd(TraceEvent::DispatchPutScale, start, m);
            m.bytes = 0;
            start = timer_.TraceBegin();
            const uint32_t flagBytes = static_cast<uint32_t>((count - 1U) * kFlagBytes + sizeof(uint64_t));
            lane_.WriteWqe(a_.config.dispatchReadyOffset +
                               (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes,
                           epochSlot_, flagBytes, true, true);
            lane_.Commit();
            timer_.TraceEnd(TraceEvent::DispatchPublish, start, m);
        } else {
            auto start = timer_.TraceBegin();
            Put(symmetric, a_.config.receiveXOffset + c.remoteRow * S::kHidden,
                reinterpret_cast<__gm__ uint8_t*>(a_.expandedX + c.localRow * S::kHidden),
                static_cast<uint32_t>(m.bytes), peer_);
            timer_.TraceEnd(TraceEvent::DispatchPutX, start, m);
            m.bytes = uint64_t(rows) * scales;
            start = timer_.TraceBegin();
            Put(symmetric, a_.config.receiveScaleOffset + c.remoteRow * scales,
                reinterpret_cast<__gm__ uint8_t*>(a_.expandedScale + c.localRow * scales),
                static_cast<uint32_t>(m.bytes), peer_);
            timer_.TraceEnd(TraceEvent::DispatchPutScale, start, m);
            m.bytes = 0;
            start = timer_.TraceBegin();
            for (uint32_t cv = c.cv; cv < c.cv + count; ++cv)
                PublishOrdered(symmetric,
                               a_.config.dispatchReadyOffset +
                                   (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + cv) * kFlagBytes,
                               peer_, a_.config.epoch);
            timer_.TraceEnd(TraceEvent::DispatchPublish, start, m);
        }
        timer_.End(Phase::Dispatch, uint64_t(rows) * (S::kHidden + scales), true);
        nextDispatch_ += count;
        AdvanceDispatchToOwned();
        ++dispatchSteps_;
        if (DispatchDone()) timer_.CoarseEnd(CoarsePhase::Dispatch);
        return true;
    }

    // Zero-Pack Dispatch: builds discrete 64B WRITE WQEs directly from local args.x
    // using 32-thread SIMT VF + merged SQ doorbell (batch size B_db <= 32 rows).
    // xScale is sent either via 13-SGE Multi-SGE WQEs (WeightsType==0) or 1 contiguous
    // WQE from the lightweight scale-only mini-pack at CV completion.
    __aicore__ inline bool TryDispatchZeroPack(bool packDone)
    {
        (void)packDone;
        if (!active_ || !TryStart() || DispatchDone()) return false;
        if (a_.sharedExperts && a_.config.bs < 4096U && !sharedHeadReady_ &&
            (a_.zeroPackFlags & kZeroPackFlagRelaxSharedHead) == 0U) {
            sharedHeadReady_ = ReadGmByPassDCache(LocalCompletionFlag(a_, kLocalFlagSharedGmm1Done)) ==
                               static_cast<int32_t>(S::kCubeCores);
            const uint32_t startup = RouteMax(1U, a_.config.bs / 1024U);
            if (!sharedHeadReady_ && dispatchSteps_ >= startup) return false;
        }
        const Chunk c = RuntimeSendChunk<S>(a_, peer_, nextDispatch_);
        const uint32_t wireScales = S::kDispatchScaleStride;
        LocalTensor<uint8_t> wqeBytes(TPosition::VECCALC, CooperativeUb::commWqe, 8U * 1024U);
        auto* wqeUb = reinterpret_cast<__ubuf__ uint64_t*>(wqeBytes.GetPhyAddr());

        // Tail path (Scale Mini-Pack mode): all discrete X rows of this CV were already
        // submitted in an earlier turn; wait non-blockingly for the tiny scale mini-pack
        // and submit Scale WQE + SO Publish WQE in one merged doorbell.
        if (dispInCvSent_ == c.rows) {
            if (ReadGmByPassDCache(PackReadyFlag(a_, peer_, c.cv)) < static_cast<int32_t>(c.rows)) return false;
            timer_.CoarseBegin(CoarsePhase::Dispatch);
            timer_.Begin(Phase::Dispatch);
            auto m = CooperativeChunkMeta(c, 0U, c.rows);
            const uint32_t baseHead = lane_.head;
            m.bytes = uint64_t(c.rows) * wireScales;
            auto start = timer_.TraceBegin();
            lane_.StageSingleWqeUb(wqeUb, baseHead, a_.config.receiveScaleOffset + c.remoteRow * wireScales,
                                   a_.expandedScale + c.localRow * wireScales, static_cast<uint32_t>(m.bytes), false,
                                   false);
            timer_.TraceEnd(TraceEvent::DispatchPutScale, start, m);
            m.bytes = 0U;
            start = timer_.TraceBegin();
            lane_.StageSingleWqeUb(wqeUb + 8U, baseHead + 1U,
                                   a_.config.dispatchReadyOffset +
                                       (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes,
                                   epochSlot_, sizeof(uint64_t), true, true);
            lane_.SubmitUbWqes(CooperativeUb::commWqe, 2U, 1U);
            timer_.TraceEnd(TraceEvent::DispatchPublish, start, m);
            timer_.End(Phase::Dispatch, uint64_t(c.rows) * wireScales, true);
            nextDispatch_ += 1U;
            AdvanceDispatchToOwned();
            dispInCvSent_ = 0U;
            ++dispatchSteps_;
            if (DispatchDone()) timer_.CoarseEnd(CoarsePhase::Dispatch);
            return true;
        }

        // Adaptive merged doorbell batch from per-peer row volume: 32 rows when a peer sends
        // <= 384 rows (low first-CV latency), 64 rows above that (halves doorbell/MTE overhead).
        constexpr uint32_t kZeroPackBatchRows = 64U;
        const uint32_t rowsPerPeer = (a_.config.bs * S::kTopK + S::kEp - 1U) / S::kEp;
        const uint32_t bsCap = (rowsPerPeer <= 384U) ? 32U : kZeroPackBatchRows;
        const uint32_t sqCap = (lane_.sqDepth >= 512U) ? kZeroPackBatchRows : ((lane_.sqDepth >= 256U) ? 32U : 16U);
        const uint32_t maxRows = bsCap < sqCap ? bsCap : sqCap;
        const uint32_t remInCv = c.rows - dispInCvSent_;
        const uint32_t n = remInCv < maxRows ? remInCv : maxRows;

        const auto* info = reinterpret_cast<const __gm__ DeviceRouteInfo*>(a_.routeInfo);
        const uint32_t le = S::kLocalExperts;
        const uint64_t batchLocalBegin = c.localRow + dispInCvSent_;
        if (dispInCvSent_ == 0U) {
            uint32_t lo = peer_ * le;
            uint32_t hi = (peer_ + 1U) * le;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) / 2U;
                if (info->outgoing[mid + 1U] <= batchLocalBegin)
                    lo = mid + 1U;
                else
                    hi = mid;
            }
            dispExpert_ = lo;
        }

        // Load n flat route indices from expertRoutes into 128B-aligned UB staging slots
        // behind a single MTE2_S fence (zero unaligned DataCopyPad and zero stale D-cache).
        AscendC::GlobalTensor<int32_t> routes;
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a_.expertRoutes));
        AscendC::LocalTensor<int32_t> stageUb(TPosition::VECCALC, CooperativeUb::commIdxStage, 64U * 32U);
        AscendC::LocalTensor<int32_t> compactUb(TPosition::VECCALC, CooperativeUb::commIdxCompact, 64U);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        uint32_t segLens[kZeroPackBatchRows];
        uint32_t segOffs[kZeroPackBatchRows];
        uint32_t segCount = 0U;
        uint32_t stagePos = 0U;
        uint32_t loaded = 0U;
        uint64_t curLocalRow = batchLocalBegin;
        while (loaded < n) {
            while (info->outgoing[dispExpert_ + 1U] <= curLocalRow) ++dispExpert_;
            const uint32_t avail = static_cast<uint32_t>(info->outgoing[dispExpert_ + 1U] - curLocalRow);
            const uint32_t segRows = (n - loaded < avail) ? (n - loaded) : avail;
            const uint64_t bucketRow =
                static_cast<uint64_t>(dispExpert_) * S::kSourceRowCapacity + (curLocalRow - info->outgoing[dispExpert_]);
            AscendC::DataCopyPad(stageUb[stagePos], routes[bucketRow],
                                 {1U, static_cast<uint32_t>(segRows * sizeof(int32_t)), 0U, 0U, 0U},
                                 {false, 0U, 0U, 0U});
            segOffs[segCount] = stagePos;
            segLens[segCount++] = segRows;
            stagePos += (segRows + 31U) & ~31U;
            curLocalRow += segRows;
            loaded += segRows;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        const __ubuf__ int32_t* flatUbPtr = nullptr;
        if (segCount == 1U) {
            flatUbPtr = reinterpret_cast<const __ubuf__ int32_t*>(stageUb.GetPhyAddr());
        } else {
            uint32_t dstPos = 0U;
            for (uint32_t s = 0U; s < segCount; ++s) {
                const uint32_t segBase = segOffs[s];
                const uint32_t len = segLens[s];
                for (uint32_t k = 0U; k < len; ++k) {
                    compactUb.SetValue(dstPos++, stageUb.GetValue(segBase + k));
                }
            }
            flatUbPtr = reinterpret_cast<const __ubuf__ int32_t*>(compactUb.GetPhyAddr());
        }

        const bool lastOfCv = (dispInCvSent_ + n == c.rows);
        const bool miniScaleReady =
            lastOfCv && !zeroPackMultiSge_ &&
            (ReadGmByPassDCache(PackReadyFlag(a_, peer_, c.cv)) >= static_cast<int32_t>(c.rows));
        const bool appendPublish = lastOfCv && (zeroPackMultiSge_ || miniScaleReady);
        const uint32_t scaleBbs =
            zeroPackMultiSge_ ? DirectUrmaLane::MultiSgeTotalBbs(n) : (miniScaleReady ? 1U : 0U);
        const uint32_t totalBbs = n + scaleBbs + (appendPublish ? 1U : 0U);
        const bool needMidCqe = !appendPublish && (lane_.sinceCqe + totalBbs >= lane_.CqeInterval());
        const uint32_t cqeCount = (appendPublish || needMidCqe) ? 1U : 0U;
        const uint32_t baseHead = lane_.head;

        timer_.CoarseBegin(CoarsePhase::Dispatch);
        timer_.Begin(Phase::Dispatch);
        auto m = CooperativeChunkMeta(c, dispInCvSent_, n);
        m.bytes = uint64_t(n) * S::kHidden;
        auto start = timer_.TraceBegin();

        const uint32_t xCqeIdx = (needMidCqe && !zeroPackMultiSge_) ? (n - 1U) : UINT32_MAX;
        BuildZeroPackXWqe(
            wqeUb, flatUbPtr, n, baseHead, lane_.sqDepth, lane_.tpToken, lane_.eid0, lane_.eid1,
            lane_.tokenValue, lane_.remoteBase + a_.config.receiveXOffset + (c.remoteRow + dispInCvSent_) * S::kHidden,
            a_.x, S::kHidden, S::kTopK, xCqeIdx);
        timer_.TraceEnd(TraceEvent::DispatchPutX, start, m);

        if (zeroPackMultiSge_) {
            m.bytes = uint64_t(n) * (S::kHidden / 32U);
            start = timer_.TraceBegin();
            BuildZeroPackScaleMultiSge(
                wqeUb + static_cast<uint64_t>(n) * 8U, flatUbPtr, n, baseHead + n, lane_.sqDepth,
                lane_.tpToken & ~(0xFFULL << 24), lane_.eid0, lane_.eid1, lane_.tokenValue,
                lane_.remoteBase + a_.config.receiveScaleOffset + (c.remoteRow + dispInCvSent_) * wireScales, a_.xScale,
                S::kHidden / 32U, S::kTopK, needMidCqe);
            timer_.TraceEnd(TraceEvent::DispatchPutScale, start, m);
        }

        if (miniScaleReady) {
            auto sm = CooperativeChunkMeta(c, 0U, c.rows);
            sm.bytes = uint64_t(c.rows) * wireScales;
            start = timer_.TraceBegin();
            lane_.StageSingleWqeUb(wqeUb + static_cast<uint64_t>(n) * 8U, baseHead + n,
                                   a_.config.receiveScaleOffset + c.remoteRow * wireScales,
                                   a_.expandedScale + c.localRow * wireScales, static_cast<uint32_t>(sm.bytes), false,
                                   false);
            timer_.TraceEnd(TraceEvent::DispatchPutScale, start, sm);
        }
        if (appendPublish) {
            auto pm = CooperativeChunkMeta(c, 0U, c.rows);
            pm.bytes = 0U;
            start = timer_.TraceBegin();
            lane_.StageSingleWqeUb(wqeUb + static_cast<uint64_t>(n + scaleBbs) * 8U, baseHead + n + scaleBbs,
                                   a_.config.dispatchReadyOffset +
                                       (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes,
                                   epochSlot_, sizeof(uint64_t), true, true);
            lane_.SubmitUbWqes(CooperativeUb::commWqe, totalBbs, cqeCount);
            timer_.TraceEnd(TraceEvent::DispatchPublish, start, pm);
        } else {
            lane_.SubmitUbWqes(CooperativeUb::commWqe, totalBbs, cqeCount);
        }

        const uint64_t sentScaleBytes =
            zeroPackMultiSge_ ? (uint64_t(n) * wireScales) : (miniScaleReady ? (uint64_t(c.rows) * wireScales) : 0ULL);
        timer_.End(Phase::Dispatch, uint64_t(n) * S::kHidden + sentScaleBytes, true);
        dispInCvSent_ += n;
        if (appendPublish) {
            nextDispatch_ += 1U;
            AdvanceDispatchToOwned();
            dispInCvSent_ = 0U;
            ++dispatchSteps_;
            if (DispatchDone()) timer_.CoarseEnd(CoarsePhase::Dispatch);
        }
        return true;
    }

    __aicore__ inline void PollSlotCompletions()
    {
        if (!useDirectUrma_ || a_.gmm2RingCvs == 0U || slotPendingMask_ == 0U) return;
        while (lane_.PollOne()) {
        }
        uint32_t mask = slotPendingMask_;
        while (mask != 0U) {
            uint32_t slot = 0U;
            while (((mask >> slot) & 1U) == 0U) ++slot;
            mask &= ~(1U << slot);
            if (static_cast<int32_t>(lane_.startHead - slotTargetHead_[slot]) >= 0) {
                AscendC::WriteGmByPassDCache(ComputeFlag(a_.gmm2SlotFree, peerOrd_ * a_.gmm2RingCvs + slot),
                                             static_cast<int32_t>(slotTargetCv_[slot] + 1U));
                slotPendingMask_ &= ~(1U << slot);
            }
        }
    }

    __aicore__ inline bool TryCombine(bool packDone)
    {
        // Even an empty outgoing Dispatch edge must observe the receiver's
        // reset/start before sending Combine or the empty finished marker.
        if (!active_) return false;
        PollSlotCompletions();
        if (!packDone || !DispatchDone() || !TryStart()) return false;
        if (!initialized_) InitReceive();
        bool progress = zeroReorder_ ? TryRemoteZeroReorder() : TryRemote();
        if (!zeroReorder_) progress = TrySelf() || progress;
        if (remaining_ == 0U && !finished_) {
            if (secondary_) {
                while (lane_.PollOne()) {
                }
                PollSlotCompletions();
                if (lane_.completed == lane_.completions) {
                    while (slotPendingMask_ != 0U) {
                        uint32_t slot = 0U;
                        while (((slotPendingMask_ >> slot) & 1U) == 0U) ++slot;
                        AscendC::WriteGmByPassDCache(ComputeFlag(a_.gmm2SlotFree, peerOrd_ * a_.gmm2RingCvs + slot),
                                                     static_cast<int32_t>(slotTargetCv_[slot] + 1U));
                        slotPendingMask_ &= ~(1U << slot);
                    }
                    AscendC::AtomicAdd(LocalCompletionFlag(a_, kLocalFlagCombineSecondaryDone + peerOrd_), 1);
                    finished_ = true;
                    progress = true;
                    if (a_.sharedExperts) timer_.CoarseEnd(CoarsePhase::Combine);
                }
            } else if (!multiQp_ ||
                       ReadGmByPassDCache(LocalCompletionFlag(a_, kLocalFlagCombineSecondaryDone + peerOrd_)) ==
                           static_cast<int32_t>(qpsPerPeer_ - 1U)) {
                const uint64_t start = timer_.TraceBegin();
                if (useDirectUrma_) {
                    lane_.EnsureSpace(1U, 1U);
                    lane_.WriteWqe(PeerPhaseSlot<S>(a_, 1U, a_.config.rank), epochSlot_, sizeof(uint64_t), true, true);
                    lane_.Commit();
                } else {
                    PublishOrdered(reinterpret_cast<__gm__ uint8_t*>(a_.symmetric),
                                   PeerPhaseSlot<S>(a_, 1U, a_.config.rank), peer_, a_.config.epoch);
                }
                TraceMeta m;
                m.peer = peer_;
                timer_.TraceEnd(TraceEvent::CombinePublish, start, m);
                finished_ = true;
                progress = true;
                if (a_.sharedExperts) timer_.CoarseEnd(CoarsePhase::Combine);
            }
        }
        if (selfRemaining_ == 0U && !selfFinished_) {
            MarkReorderComplete(a_);
            selfFinished_ = true;
            progress = true;
        }
        return progress;
    }

    __aicore__ inline void FinishRouted(SharedIncoming<S>& incoming)
    {
        if (!active_ || secondary_) return;
        const uint64_t start = timer_.TraceBegin();
        incoming.dispatch.Poll();  // Final nonblocking receive observation; quiet is deferred to kernel epilogue.
        TraceMeta m;
        m.peer = peer_;
        timer_.TraceEnd(TraceEvent::CombineSendComplete, start, m);
        timer_.CoarseEnd(CoarsePhase::Combine);
        if (receives_) timer_.MarkSendComplete(Phase::Combine);
        FinishCombinePeer<S>(a_, core_, incoming.peer, incoming.self);
    }

private:
    __aicore__ inline bool OwnsDispatchIdx(uint32_t idx) const
    {
        if (!multiQp_) return true;
        if (hybrid2to1_) {
            if (zeroPack_ && (a_.zeroPackFlags & kZeroPackFlagSmallBsDualQp) != 0U && dispatchCount_ >= 2U &&
                dispatchCount_ <= 8U) {
                if (dispatchCount_ == 2U) return secondary_ ? (idx == 1U) : (idx == 0U);
                return secondary_ ? ((idx % 3U) == 2U) : ((idx % 3U) != 2U);
            }
            const uint32_t slot12 = idx % 12U;
            return secondary_ ? (slot12 >= 8U) : (slot12 < 8U);
        }
        return secondary_ ? ((idx & 1U) != 0U) : ((idx & 1U) == 0U);
    }
    __aicore__ inline void AdvanceDispatchToOwned()
    {
        while (nextDispatch_ < dispatchCount_ && !OwnsDispatchIdx(nextDispatch_)) {
            ++nextDispatch_;
        }
    }
    __aicore__ inline bool TryStart()
    {
        if (started_) return true;
        auto* flag = reinterpret_cast<__gm__ uint64_t*>(a_.symmetric + PeerPhaseSlot<S>(a_, 0U, peer_));
        started_ = ReadGmByPassDCache(flag) >= a_.config.epoch;
        return started_;
    }
    __aicore__ inline void InitReceive()
    {
        const auto* r = RouteInfo(a_);
        zeroReorder_ = ZeroReorderActive(a_);
        begin_ = r->recvCvBase[peer_];
        receives_ = r->recvCvBase[peer_ + 1U] - begin_;
        remaining_ = 0U;
        for (uint32_t i = 0; i < receives_; ++i) {
            const Chunk c = RuntimeReceiveChunkByIndex<S>(a_, begin_ + i);
            bool owned = true;
            if (multiQp_) {
                if (hybrid2to1_) {
                    owned = secondary_ ? ((c.cv % 3U) == 2U) : ((c.cv % 3U) != 2U);
                } else {
                    owned = secondary_ ? ((c.cv & 1U) != 0U) : ((c.cv & 1U) == 0U);
                }
            }
            if (owned) {
                if (zeroReorder_) {
                    // Pack persistent Zero-Reorder cursor into submitted_ [240..244 KiB):
                    // bits [16..31] = curLocalExpert (<= 128), bits [0..15] = sentInCv (<= 256).
                    // Avoids [128..240 KiB) scratch which SharedActivationState reuses.
                    const uint32_t startRow = c.cv * a_.config.cvRows;
                    const uint32_t exp0 = RuntimePeerRowExpert<S>(a_, peer_, startRow);
                    submitted_.SetValue(i, exp0 << 16U);
                } else {
                    submitted_.SetValue(i, 0U);
                }
                ++remaining_;
            } else {
                submitted_.SetValue(i, kReorderCvSubmitted);
            }
        }
        if (!secondary_) {
            dispatchObserver_.template Arm<S>(a_, peer_, r->incoming[peer_][S::kLocalExperts]);
            if (zeroReorder_) {
                // Zero-Reorder self rows are read directly by Reduce from gmm2Output
                // (gated by gmm2Done[selfGroup] and kLocalFlagAicDone). Keep selfFinished_=false
                // so TryCombine publishes MarkReorderComplete(a_) once cleanly.
                selfBegin_ = 0U;
                selfCount_ = 0U;
                selfRemaining_ = 0U;
            } else {
                selfBegin_ = r->recvCvBase[a_.config.rank];
                selfCount_ = r->recvCvBase[a_.config.rank + 1U] - selfBegin_;
                selfRemaining_ = 0U;
                nextSelf_ = core_;
                for (uint32_t i = 0; i < selfCount_; ++i) selfCounts_.SetValue(i, 0U);
                for (uint32_t i = core_; i < selfCount_; i += CommunicationWorkers<S>()) ++selfRemaining_;
            }
        } else {
            selfBegin_ = 0U;
            selfCount_ = 0U;
            selfRemaining_ = 0U;
            selfFinished_ = true;
        }
        initialized_ = true;
    }

    // Zero-Reorder Combine: O(1) stateful per-CV cursor polls only the next unfinished
    // M-group's gmm2Done flag, stages ready (localExpert, peer) contiguous spans from
    // expert-major gmm2Output directly to peer.returnY, and fires 1 merged SQ doorbell.
    __aicore__ inline bool TryRemoteZeroReorder()
    {
        if (!remaining_) return false;
        constexpr uint32_t kCombineMaxBatchSpans = 16U;
        constexpr uint64_t kCombineMaxBatchBytes = 512ULL * 1024ULL;
        const auto* info = reinterpret_cast<const __gm__ DeviceRouteInfo*>(a_.routeInfo);
        const int32_t required = static_cast<int32_t>(S::kHidden / kComputeTileN);
        const uint64_t rowBytes = static_cast<uint64_t>(S::kHidden) * sizeof(bfloat16_t);
        LocalTensor<uint8_t> wqeBytes(TPosition::VECCALC, CooperativeUb::commWqe, 8U * 1024U);
        auto* wqeUb = reinterpret_cast<__ubuf__ uint64_t*>(wqeBytes.GetPhyAddr());

        for (uint32_t skipped = 0U; skipped < receives_; ++skipped) {
            const uint32_t j = nextRemote_;
            nextRemote_ = (nextRemote_ + 1U) % receives_;
            const uint32_t state = submitted_.GetValue(j);
            if (state == kReorderCvSubmitted) continue;

            const Chunk c = RuntimeReceiveChunkByIndex<S>(a_, begin_ + j);
            const uint32_t startRow = c.cv * a_.config.cvRows;
            const uint32_t end = startRow + c.rows;
            const uint32_t sentInCv = state & 0xFFFFU;
            uint32_t row = startRow + sentInCv;
            uint32_t expert = state >> 16U;
            const uint32_t baseHead = lane_.head;
            const uint32_t firstOffsetInCv = sentInCv;
            uint32_t batchCount = 0U;
            uint32_t batchRows = 0U;
            uint64_t batchBytes = 0ULL;

            while (row < end && batchCount < kCombineMaxBatchSpans && batchBytes < kCombineMaxBatchBytes) {
                while (info->incoming[peer_][expert + 1U] <= row) ++expert;
                const uint32_t expertRow = info->sources[expert][peer_] + row - info->incoming[peer_][expert];
                const uint32_t group = info->groupBase[expert] + expertRow / kComputeTileM;
                if (ReadGmByPassDCache(ComputeFlag(a_.gmm2Done, group)) < required) break;
                uint32_t n = RouteMin(end - row, info->incoming[peer_][expert + 1U] - row);
                n = RouteMin(n, kComputeTileM - expertRow % kComputeTileM);
                const uint64_t srcRow = static_cast<uint64_t>(info->compactBase[expert]) + expertRow;
                const uint64_t dstRow = info->returnBase[peer_] + row;
                const uint32_t spanBytes = static_cast<uint32_t>(static_cast<uint64_t>(n) * rowBytes);
                lane_.StageSingleWqeUb(wqeUb + static_cast<uint64_t>(batchCount) * 8U, baseHead + batchCount,
                                       a_.config.returnYOffset + dstRow * rowBytes, a_.gmm2Output + srcRow * rowBytes,
                                       spanBytes, false, false);
                row += n;
                batchRows += n;
                batchBytes += spanBytes;
                ++batchCount;
            }
            if (batchCount == 0U) continue;

            const bool lastOfCv = (row == end);
            if (!lastOfCv) {
                submitted_.SetValue(j, (expert << 16U) | (row - startRow));
            }
            const bool needMidCqe = !lastOfCv && (lane_.sinceCqe + batchCount >= lane_.CqeInterval());
            uint32_t totalBbs = batchCount;
            uint32_t cqeCount = 0U;

            timer_.CoarseBegin(CoarsePhase::Combine);
            timer_.Begin(Phase::Combine);
            auto m = CooperativeChunkMeta(c, firstOffsetInCv, batchRows);
            m.bytes = batchBytes;
            auto start = timer_.TraceBegin();
            if (lastOfCv) {
                timer_.TraceEnd(TraceEvent::CombinePut, start, m);
                start = timer_.TraceBegin();
                m.bytes = 0U;
                lane_.StageSingleWqeUb(wqeUb + static_cast<uint64_t>(batchCount) * 8U, baseHead + batchCount,
                                       a_.config.combineReadyOffset +
                                           (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes,
                                       epochSlot_, sizeof(uint64_t), true, true);
                ++totalBbs;
                cqeCount = 1U;
                lane_.SubmitUbWqes(CooperativeUb::commWqe, totalBbs, cqeCount);
                timer_.TraceEnd(TraceEvent::CombinePublish, start, m);
                submitted_.SetValue(j, kReorderCvSubmitted);
                --remaining_;
            } else {
                if (needMidCqe) {
                    wqeUb[static_cast<uint64_t>(batchCount - 1U) * 8U] |= DirectUrmaLane::kFlagCqe;
                    cqeCount = 1U;
                }
                lane_.SubmitUbWqes(CooperativeUb::commWqe, totalBbs, cqeCount);
                timer_.TraceEnd(TraceEvent::CombinePut, start, m);
            }
            timer_.End(Phase::Combine, batchBytes, true);
            return true;
        }
        return false;
    }
    __aicore__ inline bool TryRemote()
    {
        if (!remaining_) return false;
        for (uint32_t skipped = 0; skipped < receives_; ++skipped) {
            const uint32_t j = nextRemote_;
            nextRemote_ = (nextRemote_ + 1U) % receives_;
            uint32_t sent = submitted_.GetValue(j);
            if (sent == kReorderCvSubmitted) continue;
            const Chunk c = RuntimeReceiveChunkByIndex<S>(a_, begin_ + j);
            const uint32_t ready = PairedReorderedPrefix<S>(a_, c);
            const uint32_t n = RouteMin(kCombinePutRows, c.rows - sent);
            if (sent + n > ready) return false;
            timer_.CoarseBegin(CoarsePhase::Combine);
            timer_.Begin(Phase::Combine);
            auto m = CooperativeChunkMeta(c, sent, n);
            m.bytes = uint64_t(n) * S::kHidden * 2U;
            auto start = timer_.TraceBegin();
            const uint64_t srcRowBase =
                (a_.gmm2RingCvs != 0U)
                    ? ((static_cast<uint64_t>(peerOrd_) * a_.gmm2RingCvs + (c.cv & (a_.gmm2RingCvs - 1U))) *
                       a_.config.cvRows)
                    : c.localRow;
            if (useDirectUrma_) {
                const bool lastOfCv = (sent + n == c.rows);
                const bool needDataCqe = !lastOfCv && (lane_.sinceCqe >= 32U);
                lane_.EnsureSpace(lastOfCv ? 2U : 1U, (lastOfCv || needDataCqe) ? 1U : 0U);
                lane_.WriteWqe(a_.config.returnYOffset + (c.remoteRow + sent) * S::kHidden * 2U,
                               a_.gmm2Output + (srcRowBase + sent) * S::kHidden * 2U, static_cast<uint32_t>(m.bytes),
                               false, needDataCqe);
                timer_.TraceEnd(TraceEvent::CombinePut, start, m);
                timer_.End(Phase::Combine, m.bytes, true);
                sent += n;
                submitted_.SetValue(j, sent);
                if (lastOfCv) {
                    start = timer_.TraceBegin();
                    m.bytes = 0U;
                    lane_.WriteWqe(a_.config.combineReadyOffset +
                                       (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes,
                                   epochSlot_, sizeof(uint64_t), true, true);
                    timer_.TraceEnd(TraceEvent::CombinePublish, start, m);
                    submitted_.SetValue(j, kReorderCvSubmitted);
                    --remaining_;
                    if (a_.gmm2RingCvs != 0U) {
                        const uint32_t rSlot = c.cv & (a_.gmm2RingCvs - 1U);
                        slotTargetCv_[rSlot] = c.cv;
                        slotTargetHead_[rSlot] = lane_.head - 1U;
                        slotPendingMask_ |= (1U << rSlot);
                    }
                }
                lane_.Commit();
                PollSlotCompletions();
            } else {
                Put(reinterpret_cast<__gm__ uint8_t*>(a_.symmetric),
                    a_.config.returnYOffset + (c.remoteRow + sent) * S::kHidden * 2U,
                    reinterpret_cast<__gm__ uint8_t*>(a_.gmm2Output + (c.localRow + sent) * S::kHidden * 2U),
                    static_cast<uint32_t>(m.bytes), peer_);
                timer_.TraceEnd(TraceEvent::CombinePut, start, m);
                timer_.End(Phase::Combine, m.bytes, true);
                sent += n;
                submitted_.SetValue(j, sent);
                if (sent == c.rows) {
                    start = timer_.TraceBegin();
                    m.bytes = 0U;
                    PublishOrdered(reinterpret_cast<__gm__ uint8_t*>(a_.symmetric),
                                   a_.config.combineReadyOffset +
                                       (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes,
                                   peer_, a_.config.epoch);
                    timer_.TraceEnd(TraceEvent::CombinePublish, start, m);
                    submitted_.SetValue(j, kReorderCvSubmitted);
                    --remaining_;
                }
            }
            return true;
        }
        return false;
    }
    __aicore__ inline bool TrySelf()
    {
        if (!selfRemaining_) return false;
        const uint32_t workers = CommunicationWorkers<S>();
        const uint32_t owned = (selfCount_ - 1U - core_) / workers + 1U;
        for (uint32_t skipped = 0; skipped < owned; ++skipped) {
            const uint32_t j = nextSelf_;
            nextSelf_ += workers;
            if (nextSelf_ >= selfCount_) nextSelf_ = core_;
            const uint32_t before = selfCounts_.GetValue(j);
            if (before == kReorderCvSubmitted) continue;
            const Chunk c = RuntimeReceiveChunkByIndex<S>(a_, selfBegin_ + j);
            if (PairedReorderedPrefix<S>(a_, c) != c.rows) return false;
            WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(
                                    a_.symmetric + a_.config.combineReadyOffset +
                                    (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes),
                                a_.config.epoch);
            selfCounts_.SetValue(j, kReorderCvSubmitted);
            --selfRemaining_;
            return true;
        }
        return false;
    }
    Arguments& a_;
    uint32_t core_;
    Timer& timer_;
    DispatchReceiveObserver& dispatchObserver_;
    bool multiQp_;
    bool hybrid2to1_ = false;
    uint32_t qpsPerPeer_;
    bool active_;
    uint32_t qpIdx_;
    bool secondary_;
    uint32_t peerOrd_;
    uint32_t peer_;
    bool started_ = false, initialized_ = false, finished_ = false, selfFinished_ = false, sharedHeadReady_ = false;
    uint32_t dispatchCount_ = 0U, nextDispatch_ = 0U, dispatchSteps_ = 0U, begin_ = 0U, receives_ = 0U, selfBegin_ = 0U,
             selfCount_ = 0U;
    uint32_t remaining_ = 0U, selfRemaining_ = 0U, nextRemote_ = 0U, nextSelf_ = 0U;
    LocalTensor<uint32_t> submitted_, selfCounts_;
    bool useDirectUrma_ = false;
    bool zeroPack_ = false;
    bool zeroPackMultiSge_ = false;
    bool zeroReorder_ = false;
    uint32_t dispInCvSent_ = 0U;
    uint32_t dispExpert_ = 0U;
    uint64_t epochSlot_ = 0U;
    DirectUrmaLane lane_{};
    uint32_t slotPendingMask_ = 0U;
    uint32_t slotTargetCv_[16]{};
    uint32_t slotTargetHead_[16]{};
};

template <class S>
__aicore__ inline void RunCooperativeAiv1(Arguments& a, uint32_t core, Timer& timer, SharedIncoming<S>& incoming)
{
    incoming.dispatch.Init(timer);
    RoutedCompletionConsumer<S> completion(a, core);
    PackBatch<S> pack(a, timer);
    CooperativePeer<S> peer(a, core, timer, incoming.dispatch);
    SharedActivationState<S> shared(a, core, timer);
    if (!peer.Active()) timer.CoarseBegin(CoarsePhase::Activation);
    UbRoutedActivation activation;
    const uint32_t comm = CommunicationWorkers<S>();
    const uint32_t activeComm = ActiveCommWorkers<S>(a);
    const uint32_t helpers = S::kCubeCores - activeComm;
    const bool zeroPack = ZeroPackActive(a) && (helpers > 0U);
    const bool offloadCommPack = zeroPack || ((a.sharedExperts != 0U) && (helpers >= comm));
    uint32_t nextPack = (offloadCommPack && peer.Active()) ? UINT32_MAX : (zeroPack ? 0U : kPackStartupRounds);
    uint32_t nextGather = peer.Active() ? UINT32_MAX : core - activeComm;
    uint32_t gatherStride = helpers;
    bool ready = false, packDone = false;
    DirectReorderWork<S> directReorder{a, pack, core, activation};
    while (true) {
        bool progress = false;
        if (!ready && RouteSummaryReady(a)) {
            AcquireRouteSummary(a, S::kExperts <= 1984U);
            const bool streamingDual = StreamingDualAivActive<S>(a) && (helpers > 0U);
            if (streamingDual && !peer.Active()) {
                // Streaming Helper Dual-AIV: finish lightweight Zero-Pack mini-scale/self/inverse,
                // then join paired AIC+AIV0 in lockstep Dual-AIV Prologue (UB [128..224 KiB)) +
                // pipelined UbRoutedActivation (UB [0..128 KiB)).
                const bool packRemoteScale = !ZeroPackUseMultiSge<S>(a);
                while (!packDone && nextPack < a.config.packRoundCount) {
                    PackOneRoundZeroPack<S>(a, nextPack++, core - activeComm, helpers, pack, packRemoteScale);
                    pack.FlushReady();
                }
                if (!packDone) {
                    pack.Close();
                    MarkPackWorkerComplete(a);
                    packDone = true;
                }
                PipeBarrier<PIPE_ALL>();
                RoutedFixChannel::InitConsumer();
                if (a.coarseTrace || (!a.trace && !a.timer)) {
                    NoopTimer t;
                    RunCubeAndPrologue<S>(a, core, t);
                } else {
                    RunCubeAndPrologue<S>(a, core, timer);
                }
                PipeBarrier<PIPE_ALL>();
                timer.CoarseEnd(CoarsePhase::Activation);
                return;
            }
            completion.Init();  // even zero-task AICs need the single credit
            activation.template Init<S>(a);
            completion.SetSkipGmm2(ZeroReorderActive(a));
            if (streamingDual || ContiguousWaveActive<S>(a)) {
                completion.SetOwnerPlan(MakeTileOwnerPlan<S>(a, core, activeComm));
            }
            if (streamingDual) {
                // Comm AIV1 stays dedicated to Dispatch, Combine, GatherInputScale, SharedActivation,
                // and UbRoutedActivation for its reduced Single-AIV tile share.
                nextGather = core;
                gatherStride = activeComm;
                shared.ResetWorkers(core, activeComm);
            }
            ready = true;
            progress = true;
        }
        // Prioritize fast non-blocking Dispatch WQE submission before each Pack quantum.
        if (peer.Active()) progress = peer.TryDispatch(pack, packDone) || progress;
        // A bounded Pack quantum each turn, never a Pack-until-empty loop.
        if (!packDone && nextPack < a.config.packRoundCount) {
            if (zeroPack) {
                const bool packRemoteScale = !ZeroPackUseMultiSge<S>(a);
                if (offloadCommPack)
                    PackOneRoundZeroPack<S>(a, nextPack++, core - activeComm, helpers, pack, packRemoteScale);
                else
                    PackOneRoundZeroPack<S>(a, nextPack++, core, S::kCubeCores, pack, packRemoteScale);
                pack.FlushReady();
            } else if (offloadCommPack) {
                PackOneRound<S>(a, nextPack++, core - activeComm, helpers, pack);
            } else {
                PackOneRound<S>(a, nextPack++, core, S::kCubeCores, pack);
            }
            progress = true;
        }
        // Wait for AcquireRouteSummary() (ready == true) before closing out Pack so a
        // transient pre-summary packRoundCount=0 can never permanently skip Pack rounds.
        if (ready && !packDone && nextPack >= a.config.packRoundCount) {
            pack.Close();
            MarkPackWorkerComplete(a);
            packDone = true;
            progress = true;
        }
        if (ready && nextGather < a.config.fragmentCount) {
            const auto f = LoadFragment<S>(a, nextGather);
            if (AreGroupInputsReady<S>(a, f) && IsGatherRingSlotFree<S>(a, nextGather)) {
                pack.Close();
                GatherInputScale<S>(a, f, nextGather, timer);
                nextGather += gatherStride;
                progress = true;
            }
        }
        // The single RX mailbox must be consumed in exact producer order.
        // Never wait for a later GMM1 while an earlier GMM2 owns the mailbox.
        if (ready) progress = (ConsumeIssuedReorders(completion, directReorder, timer) != 0U) || progress;
        if (ready && packDone) progress = peer.TryCombine(true) || progress;
        incoming.Poll();
        if (!progress && directReorder.hasPending) {
            directReorder.FlushPending();
            progress = true;
        }
        if (ready && !progress && !shared.Done()) {
            pack.Close();
            CooperativeNoWait before;
            progress = shared.TryOne(before);
        }
        if (ready && packDone && peer.Done() && completion.Done() && !directReorder.hasPending &&
            nextGather >= a.config.fragmentCount && shared.Done())
            break;
        if (!progress) {
            const uint64_t tick = GetSystemCycle();
            while (GetSystemCycle() - tick < 64U) {
            }
        }
    }
    directReorder.FlushPending();
    pack.Close();
    if (!a.sharedExperts) peer.FinishRouted(incoming);
    if (!peer.Active()) timer.CoarseEnd(CoarsePhase::Activation);
    // S1 preserves the outer Reduce -> final quiet/finished-observe ordering.
}
}  // namespace MegaMoeUrma
