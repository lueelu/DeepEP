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
    // Comm AIV1s place transient MTE3 ping-pong buffers [128..192 KiB), scale-gather
    // / combine-span scratch [176..207 KiB), MTE3 8B publish signal [207..207.5 KiB),
    // compact flat indices [207.5..208 KiB), and 136-WQEBB staging [208..216.5 KiB),
    // completely disjoint from Routed Activation [0..128 KiB), persistent per-peer
    // counters [240..248 KiB), and strictly below the 220 KiB SIMT cap.
    static constexpr uint32_t commMteSlotBytes = 32U * 1024U;               // 32 KiB per ping-pong slot
    static constexpr uint32_t commMteBuf0 = 128U * 1024U;                   // [128..160 KiB)
    static constexpr uint32_t commMteBuf1 = commMteBuf0 + commMteSlotBytes; // [160..192 KiB)
    static constexpr uint32_t commScaleGather = 176U * 1024U;               // 31 KiB (up to 128 x 224B = 28.7 KiB)
    static constexpr uint32_t commScaleGatherBytes = 31U * 1024U;
    static constexpr uint32_t commCombineSpans = commScaleGather;           // 64 x 32B = 2 KiB (Combine-only)
    static constexpr uint32_t commMteSignal = 207U * 1024U;                 // 32 B MTE3 8B ready-flag staging
    static constexpr uint32_t commIdxCompact = 207U * 1024U + 512U;         // 512 B (128 x int32 flats)
    static constexpr uint32_t commWqe = 208U * 1024U;                       // 8.5 KiB (136 x 64B WQEBBs)
    static constexpr uint32_t commWqeMaxBbs = 136U;
    static constexpr uint32_t submitted = kAiv1PersistentUbBase;
    static constexpr uint32_t selfCounts = submitted + kMaxPeerChunks * 4U;
};
static_assert(CooperativeUb::commMteBuf0 >= 128U * 1024U);
static_assert(CooperativeUb::commMteBuf1 + CooperativeUb::commMteSlotBytes <= CooperativeUb::commMteSignal);
static_assert(CooperativeUb::commScaleGather >= 128U * 1024U);
static_assert(CooperativeUb::commScaleGather + CooperativeUb::commScaleGatherBytes <= CooperativeUb::commMteSignal);
static_assert(CooperativeUb::commMteSignal + 32U <= CooperativeUb::commIdxCompact);
static_assert(CooperativeUb::commIdxCompact + 512U <= CooperativeUb::commWqe);
static_assert(CooperativeUb::commWqe >= 160U * 1024U);
static_assert(CooperativeUb::commWqe % 128U == 0U && CooperativeUb::commIdxCompact % 32U == 0U);
static_assert(CooperativeUb::commWqe + CooperativeUb::commWqeMaxBbs * 64U <= 220U * 1024U);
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
          qpsPerPeer_(DirectQpsPerPeer<S>(a)),
          multiQp_(qpsPerPeer_ > 1U),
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
        multiSgeToken_ = active_ && MultiSgeTokenActive(a);
        mteScale_ = active_ && MteScaleActive(a);
        mteMeshQp_ = active_ && multiQp_ && MteMeshQpActive(a) && ((qpIdx_ & 1U) != 0U);
        mteMaxSliceBytes_ = active_ ? MteSmallPayloadMaxBytes(a) : 0ULL;
        remoteSymBase_ = active_ ? reinterpret_cast<__gm__ uint8_t*>(
                                       aclshmem_ptr(reinterpret_cast<__gm__ uint8_t*>(a.symmetric), peer_))
                                 : nullptr;
        if (active_ && remoteSymBase_ != nullptr && zeroPack_) {
            const auto* r = RouteInfo(a);
            const uint32_t peerBase = peer_ * S::kLocalExperts;
            const uint32_t outRows = r->outgoing[peerBase + S::kLocalExperts] - r->outgoing[peerBase];
            const uint64_t qpDispBytes = (static_cast<uint64_t>(outRows) + qpsPerPeer_ - 1U) / qpsPerPeer_ * S::kHidden;
            useMteDispatch_ = mteMeshQp_ || (mteMaxSliceBytes_ != 0ULL && qpDispBytes <= mteMaxSliceBytes_);
        }
        AdvanceDispatchToOwned();
        if (secondary_) selfFinished_ = true;
        if (useDirectUrma_) {
            // 8 contiguous 128B slots per comm worker: each slot holds qpsPerPeer_
            // copies of `epoch` at offsets [0..qpsPerPeer_*8) so both per-QP 8B
            // intra-CV publishes and mainline all-QP multi-CV publishes use 1 WQE.
            epochSlot_ = a.directUrmaEpoch + static_cast<uint64_t>(core_) * 8ULL * kFlagBytes;
            for (uint32_t k = 0U; k < 8U; ++k) {
                auto* slot = reinterpret_cast<__gm__ uint64_t*>(epochSlot_ + static_cast<uint64_t>(k) * kFlagBytes);
                for (uint32_t q = 0U; q < qpsPerPeer_; ++q) {
                    AscendC::WriteGmByPassDCache(slot + q, a.config.epoch);
                }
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
    __aicore__ inline bool DeferredCombineFinish() const
    {
        return deferredCombineFinish_;
    }

    __aicore__ inline bool TryDispatch(PackBatch<S>& pack, bool packDone)
    {
        if (zeroPack_) return TryDispatchZeroPack(pack, packDone);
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
            const uint32_t flagBytes =
                static_cast<uint32_t>((count - 1U) * kFlagBytes + qpsPerPeer_ * sizeof(uint64_t));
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

    // Zero-Pack Dispatch: splits every CV evenly across all qpsPerPeer_ QPs (2 CLOS + 2 Mesh
    // when CLOS=1; 1 FullMesh QP when CLOS=0), builds coalesced Multi-SGE WRITE WQEs (up to 13
    // SGEs / 4 WQEBBs per WQE, strictly zero len==0 SGEs) directly from discrete args.x, and
    // either locally gathers tiny xScale(+routeWeight) in UB overlapped with WQE staging (1 WQE)
    // or sends xScale via coalesced Multi-SGE (mode=2), firing 1 merged SQ doorbell per slice.
    __aicore__ inline bool TryDispatchZeroPack(PackBatch<S>& pack, bool packDone)
    {
        (void)packDone;
        if (!active_ || !TryStart() || DispatchDone()) return false;
        if (a_.sharedExperts && a_.config.bs < 4096U && !sharedHeadReady_ &&
            (a_.zeroPackFlags & kZeroPackFlagRelaxSharedHead) == 0U) {
            sharedHeadReady_ = ReadGmByPassDCache(LocalCompletionFlag(a_, kLocalFlagSharedGmm1Done)) ==
                               static_cast<int32_t>(S::kCubeCores);
            const uint32_t startup = RouteMax(1U, a_.config.bs / 1024U);
            if (!sharedHeadReady_ && dispatchSteps_ >= startup) {
                if (pendingDispatchDb_) {
                    lane_.Commit();
                    pendingDispatchDb_ = false;
                }
                return false;
            }
        }
        // Close any open local self-Pack pipeline before reusing high UB [128..217 KiB) and events.
        pack.Close();
        const Chunk c = RuntimeSendChunk<S>(a_, peer_, nextDispatch_);
        const uint32_t wireScales = S::kDispatchScaleStride;
        const uint32_t sliceBeg = (c.rows * qpIdx_) / qpsPerPeer_;
        const uint32_t sliceEnd = (c.rows * (qpIdx_ + 1U)) / qpsPerPeer_;
        const uint32_t sliceRows = sliceEnd - sliceBeg;
        LocalTensor<uint8_t> wqeBytes(TPosition::VECCALC, CooperativeUb::commWqe,
                                      CooperativeUb::commWqeMaxBbs * 64U);
        auto* wqeUb = reinterpret_cast<__ubuf__ uint64_t*>(wqeBytes.GetPhyAddr());
        const uint64_t readyOffset = a_.config.dispatchReadyOffset +
                                     (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes +
                                     static_cast<uint64_t>(qpIdx_) * sizeof(uint64_t);

        if (sliceRows == 0U) {
            timer_.CoarseBegin(CoarsePhase::Dispatch);
            timer_.Begin(Phase::Dispatch);
            auto pm = CooperativeChunkMeta(c, 0U, 0U);
            pm.bytes = 0U;
            auto start = timer_.TraceBegin();
            if (useMteDispatch_) {
                MtePublishReadySlot(readyOffset);
            } else {
                lane_.StageSingleWqeUb(wqeUb, lane_.head, readyOffset, epochSlot_, sizeof(uint64_t), true, true);
                lane_.SubmitUbWqes(CooperativeUb::commWqe, 1U, 1U, true);
                pendingDispatchDb_ = false;
            }
            timer_.TraceEnd(TraceEvent::DispatchPublish, start, pm);
            timer_.End(Phase::Dispatch, 0ULL, true);
            nextDispatch_ += 1U;
            AdvanceDispatchToOwned();
            dispInCvSent_ = 0U;
            ++dispatchSteps_;
            if (DispatchDone()) timer_.CoarseEnd(CoarsePhase::Dispatch);
            return true;
        }

        // Adaptive Dispatch Doorbell granularity:
        // - Startup Wave 0 (dispatchSteps_ == 0): small granularity (32 rows first, then 64)
        //   to start NIC DMA immediately and satisfy the first GMM1 wave ASAP.
        // - Steady waves (dispatchSteps_ >= 1): large granularity (full 128-row CV per SIMT
        //   batch, capped by UB scale scratch & SQ depth), optionally coalescing 2 CVs into
        //   one merged SQ Doorbell when kZeroPackFlagDispatch2CvDb is active.
        const uint32_t ubStride = ((wireScales + 31U) / 32U) * 32U;
        const uint32_t maxScaleRows = CooperativeUb::commScaleGatherBytes / ubStride;
        uint32_t maxRows = 64U;
        if (useMteDispatch_) {
            maxRows = 64U;
        } else if (multiSgeToken_) {
            maxRows = (lane_.sqDepth >= 512U) ? 64U : ((lane_.sqDepth >= 256U) ? 32U : 16U);
        } else {
            const uint32_t sqCap = (lane_.sqDepth >= 512U) ? 128U : ((lane_.sqDepth >= 256U) ? 64U : 16U);
            const uint32_t ubCap = RouteMin(zeroPackMultiSge_ ? 64U : 128U, maxScaleRows);
            const uint32_t fullCap = RouteMin(sqCap, ubCap);
            if (dispatchSteps_ == 0U) {
                const uint32_t firstTarget = (dispInCvSent_ == 0U) ? 32U : 64U;
                maxRows = RouteMin(firstTarget, fullCap);
            } else {
                maxRows = fullCap;
            }
        }
        const uint32_t remInSlice = sliceRows - dispInCvSent_;
        const uint32_t n = remInSlice < maxRows ? remInSlice : maxRows;

        const uint64_t batchLocalBegin = c.localRow + sliceBeg + dispInCvSent_;
        const uint64_t batchRemoteBegin = c.remoteRow + sliceBeg + dispInCvSent_;
        AscendC::GlobalTensor<int32_t> orderGm;
        orderGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a_.order));
        AscendC::LocalTensor<int32_t> compactUb(TPosition::VECCALC, CooperativeUb::commIdxCompact, 128U);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::DataCopyPad(compactUb, orderGm[batchLocalBegin],
                             {1U, static_cast<uint32_t>(n * sizeof(int32_t)), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const __ubuf__ int32_t* flatUbPtr = reinterpret_cast<const __ubuf__ int32_t*>(compactUb.GetPhyAddr());
        const bool lastOfSlice = (dispInCvSent_ + n == sliceRows);

        // Small-payload Direct MTE3 path: stream X via 2-slot 32KiB UB ping-pong directly
        // to peer.receiveX (aclshmem_ptr), stream xScale directly to peer.receiveScale,
        // and publish 8B ready flag via MTE3 — zero URMA WQE, doorbell, or CQE overhead.
        if (useMteDispatch_) {
            timer_.CoarseBegin(CoarsePhase::Dispatch);
            timer_.Begin(Phase::Dispatch);
            auto m = CooperativeChunkMeta(c, sliceBeg + dispInCvSent_, n);
            m.bytes = uint64_t(n) * S::kHidden;
            auto start = timer_.TraceBegin();

            constexpr uint32_t kCapRows = CooperativeUb::commMteSlotBytes / S::kHidden;
            static_assert(kCapRows >= 1U);
            AscendC::GlobalTensor<uint8_t> xGm, remoteXGm;
            xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a_.x));
            remoteXGm.SetGlobalBuffer(remoteSymBase_ + a_.config.receiveXOffset + batchRemoteBegin * S::kHidden);
            remoteXGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
            uint32_t slot = 0U;
            for (uint32_t rowOff = 0U; rowOff < n; rowOff += kCapRows) {
                const uint32_t chunk = (n - rowOff < kCapRows) ? (n - rowOff) : kCapRows;
                const auto ev = (slot == 0U) ? EVENT_ID4 : EVENT_ID5;
                const uint32_t ubOff = (slot == 0U) ? CooperativeUb::commMteBuf0 : CooperativeUb::commMteBuf1;
                AscendC::LocalTensor<uint8_t> buf(TPosition::VECCALC, ubOff, CooperativeUb::commMteSlotBytes);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
                for (uint32_t i = 0U; i < chunk;) {
                    const uint32_t tok0 = static_cast<uint32_t>(flatUbPtr[rowOff + i]) / S::kTopK;
                    uint32_t run = 1U;
                    while (i + run < chunk &&
                           (static_cast<uint32_t>(flatUbPtr[rowOff + i + run]) / S::kTopK) == tok0 + run) {
                        ++run;
                    }
                    AscendC::DataCopyPad(buf[i * S::kHidden], xGm[static_cast<uint64_t>(tok0) * S::kHidden],
                                         {1U, run * S::kHidden, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
                    i += run;
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
                AscendC::DataCopyPad(remoteXGm[static_cast<uint64_t>(rowOff) * S::kHidden], buf,
                                     {1U, chunk * S::kHidden, 0U, 0U, 0U});
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
                slot ^= 1U;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
            timer_.TraceEnd(TraceEvent::DispatchPutX, start, m);

            auto sm = CooperativeChunkMeta(c, sliceBeg + dispInCvSent_, n);
            sm.bytes = uint64_t(n) * wireScales;
            start = timer_.TraceBegin();
            LaunchGatherScaleMte(flatUbPtr, n, batchLocalBegin, batchRemoteBegin, true);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            timer_.TraceEnd(TraceEvent::DispatchPutScale, start, sm);

            if (lastOfSlice) {
                auto pm = CooperativeChunkMeta(c, sliceBeg, sliceRows);
                pm.bytes = 0U;
                start = timer_.TraceBegin();
                MtePublishReadySlot(readyOffset);
                timer_.TraceEnd(TraceEvent::DispatchPublish, start, pm);
            }
            timer_.End(Phase::Dispatch, uint64_t(n) * (S::kHidden + wireScales), true);
            dispInCvSent_ += n;
            if (lastOfSlice) {
                nextDispatch_ += 1U;
                AdvanceDispatchToOwned();
                dispInCvSent_ = 0U;
                ++dispatchSteps_;
                if (DispatchDone()) timer_.CoarseEnd(CoarsePhase::Dispatch);
            }
            return true;
        }

        // URMA Multi-SGE X path + overlapped xScale gather (direct remote MTE3 when mteScale_
        // is enabled, avoiding local expandedScale GM roundtrip and saving 1 URMA WQE!).
        const bool directMteScale = !zeroPackMultiSge_ && mteScale_ && (remoteSymBase_ != nullptr);
        if (!zeroPackMultiSge_) {
            LaunchGatherScaleMte(flatUbPtr, n, batchLocalBegin, batchRemoteBegin, directMteScale);
        }

        const bool appendPublish = lastOfSlice;
        const uint32_t baseHead = lane_.head;
        const uint64_t tpTokenNoSge = lane_.tpToken & ~(0xFFULL << 24);

        timer_.CoarseBegin(CoarsePhase::Dispatch);
        timer_.Begin(Phase::Dispatch);
        auto m = CooperativeChunkMeta(c, sliceBeg + dispInCvSent_, n);
        m.bytes = uint64_t(n) * S::kHidden;
        auto start = timer_.TraceBegin();

        uint32_t xBbs = 0U;
        uint32_t lastXUbOff = 0U;
        if (multiSgeToken_) {
            xBbs = BuildCoalescedMultiSgeFromFlats(
                wqeUb, flatUbPtr, n, baseHead, lane_.sqDepth, tpTokenNoSge, lane_.eid0, lane_.eid1, lane_.tokenValue,
                lane_.remoteBase + a_.config.receiveXOffset + batchRemoteBegin * S::kHidden, a_.x, S::kHidden, S::kTopK,
                false);
            lastXUbOff = (xBbs > 0U) ? ((xBbs - 1U) * 8U) : 0U;
        } else {
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            asc_vf_call<BuildZeroPackXWqeSimt>(
                dim3(64U), wqeUb, flatUbPtr, n, baseHead, lane_.sqDepth, lane_.tpToken, lane_.eid0, lane_.eid1,
                lane_.tokenValue, lane_.remoteBase + a_.config.receiveXOffset + batchRemoteBegin * S::kHidden, a_.x,
                S::kHidden, S::kTopK, UINT32_MAX);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if (directMteScale) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            }
            xBbs = n;
            lastXUbOff = (n - 1U) * 8U;
        }
        timer_.TraceEnd(TraceEvent::DispatchPutX, start, m);

        uint32_t scaleBbs = 0U;
        bool needMidCqe = false;
        auto sm = CooperativeChunkMeta(c, sliceBeg + dispInCvSent_, n);
        sm.bytes = uint64_t(n) * wireScales;
        start = timer_.TraceBegin();
        if (zeroPackMultiSge_) {
            needMidCqe = !appendPublish &&
                         (lane_.sinceCqe + xBbs + DirectUrmaLane::MultiSgeTotalBbs(n) >= lane_.CqeInterval());
            scaleBbs = BuildCoalescedMultiSgeFromFlats(
                wqeUb + static_cast<uint64_t>(xBbs) * 8U, flatUbPtr, n, baseHead + xBbs, lane_.sqDepth, tpTokenNoSge,
                lane_.eid0, lane_.eid1, lane_.tokenValue,
                lane_.remoteBase + a_.config.receiveScaleOffset + batchRemoteBegin * wireScales, a_.xScale,
                S::kHidden / 32U, S::kTopK, needMidCqe);
        } else if (directMteScale) {
            // Drain overlapped remote MTE3 xScale store BEFORE publishing URMA SO ready flag!
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            scaleBbs = 0U;
            needMidCqe = !appendPublish && (lane_.sinceCqe + xBbs >= lane_.CqeInterval());
            if (needMidCqe) {
                if (multiSgeToken_) {
                    // Re-stamp CQE cleanly on the last Multi-SGE X WQE by scanning headers? No — pass cqeOnLast below
                    // or simply emit a 1-WQE CQE only on non-MultiSGE; for Multi-SGE xBbs <= 20, stamp at rebuild:
                    BuildCoalescedMultiSgeFromFlats(
                        wqeUb, flatUbPtr, n, baseHead, lane_.sqDepth, tpTokenNoSge, lane_.eid0, lane_.eid1,
                        lane_.tokenValue,
                        lane_.remoteBase + a_.config.receiveXOffset + batchRemoteBegin * S::kHidden, a_.x, S::kHidden,
                        S::kTopK, true);
                } else {
                    wqeUb[lastXUbOff] |= DirectUrmaLane::kFlagCqe;
                }
            }
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            scaleBbs = 1U;
            needMidCqe = !appendPublish && (lane_.sinceCqe + xBbs + 1U >= lane_.CqeInterval());
            lane_.StageSingleWqeUb(wqeUb + static_cast<uint64_t>(xBbs) * 8U, baseHead + xBbs,
                                   a_.config.receiveScaleOffset + batchRemoteBegin * wireScales,
                                   a_.expandedScale + batchLocalBegin * wireScales, static_cast<uint32_t>(sm.bytes),
                                   false, needMidCqe);
        }
        timer_.TraceEnd(TraceEvent::DispatchPutScale, start, sm);

        const uint32_t totalBbs = xBbs + scaleBbs + (appendPublish ? 1U : 0U);
        const uint32_t cqeCount = (appendPublish || needMidCqe) ? 1U : 0U;
        // Coalesce up to 2 steady-state CVs (after Wave 0 CV 0) into 1 merged Doorbell when
        // kZeroPackFlagDispatch2CvDb is enabled and SQ/CQ headroom is strictly guaranteed.
        const bool deferDb =
            appendPublish && ((a_.zeroPackFlags & kZeroPackFlagDispatch2CvDb) != 0U) && !multiSgeToken_ &&
            !zeroPackMultiSge_ && (dispatchSteps_ >= 1U) && !pendingDispatchDb_ &&
            (nextDispatch_ + 1U < dispatchCount_) && OwnsDispatchIdx(nextDispatch_ + 1U) &&
            ((lane_.head - lane_.startHead) + totalBbs + 160U < lane_.sqDepth) &&
            ((lane_.completions - lane_.completed) + cqeCount + 2U < lane_.cqDepth);
        const bool ringDb = !deferDb;
        if (appendPublish) {
            auto pm = CooperativeChunkMeta(c, sliceBeg, sliceRows);
            pm.bytes = 0U;
            start = timer_.TraceBegin();
            lane_.StageSingleWqeUb(wqeUb + static_cast<uint64_t>(xBbs + scaleBbs) * 8U, baseHead + xBbs + scaleBbs,
                                   readyOffset, epochSlot_, sizeof(uint64_t), true, true);
            lane_.SubmitUbWqes(CooperativeUb::commWqe, totalBbs, cqeCount, ringDb);
            pendingDispatchDb_ = !ringDb;
            timer_.TraceEnd(TraceEvent::DispatchPublish, start, pm);
        } else {
            lane_.SubmitUbWqes(CooperativeUb::commWqe, totalBbs, cqeCount, true);
            pendingDispatchDb_ = false;
        }

        timer_.End(Phase::Dispatch, uint64_t(n) * (S::kHidden + wireScales), true);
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
            const bool canDefer = multiQp_ && zeroReorder_ && (a_.sharedExperts != 0U) && useDirectUrma_ &&
                                  !MteMeshQpActive(a_) && !useMteCombine_;
            if (canDefer) {
                // Defer multi-QP Combine CQE drain + secondary sync + PeerPhaseSlot(1) publish
                // until after Reduce so all activeComm workers join Reduce immediately instead
                // of stalling 20-35us waiting for RDMA CQEs before Reduce starts.
                deferredCombineFinish_ = true;
                finished_ = true;
                progress = true;
                if (a_.sharedExperts) timer_.CoarseEnd(CoarsePhase::Combine);
            } else if (secondary_) {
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
                if (useDirectUrma_ && !useMteCombine_) {
                    lane_.EnsureSpace(1U, 1U);
                    lane_.WriteWqe(PeerPhaseSlot<S>(a_, 1U, a_.config.rank), epochSlot_, sizeof(uint64_t), true, true);
                    lane_.Commit();
                } else if (useMteCombine_ && remoteSymBase_ != nullptr) {
                    LocalTensor<uint64_t> sigUb(TPosition::VECCALC, CooperativeUb::commMteSignal, 4U);
                    PublishDone(reinterpret_cast<__gm__ uint8_t*>(a_.symmetric),
                                PeerPhaseSlot<S>(a_, 1U, a_.config.rank), peer_, a_.config.epoch, sigUb, EVENT_ID1);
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
        if (!multiQp_ || zeroPack_) return true;
        return (idx % qpsPerPeer_) == qpIdx_;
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
        if (zeroReorder_ && remoteSymBase_ != nullptr) {
            const uint32_t inRows = r->incoming[peer_][S::kLocalExperts];
            const uint64_t qpCombBytes =
                (static_cast<uint64_t>(inRows) + qpsPerPeer_ - 1U) / qpsPerPeer_ * S::kHidden * sizeof(bfloat16_t);
            useMteCombine_ = mteMeshQp_ || (mteMaxSliceBytes_ != 0ULL && qpCombBytes <= mteMaxSliceBytes_);
        }
        begin_ = r->recvCvBase[peer_];
        receives_ = r->recvCvBase[peer_ + 1U] - begin_;
        remaining_ = 0U;
        for (uint32_t i = 0; i < receives_; ++i) {
            const Chunk c = RuntimeReceiveChunkByIndex<S>(a_, begin_ + i);
            const bool owned = zeroReorder_ || !multiQp_ || ((c.cv % qpsPerPeer_) == qpIdx_);
            if (owned) {
                if (zeroReorder_) {
                    // Every QP participates in every CV via intra-CV slice [sliceBeg, sliceEnd).
                    // Pack persistent Zero-Reorder cursor into submitted_ [240..244 KiB):
                    // bits [16..31] = curLocalExpert (<= 128), bits [0..15] = sentInSlice (<= 256).
                    const uint32_t sliceBeg = (c.rows * qpIdx_) / qpsPerPeer_;
                    const uint32_t sliceEnd = (c.rows * (qpIdx_ + 1U)) / qpsPerPeer_;
                    if (sliceBeg == sliceEnd) {
                        submitted_.SetValue(i, 0U);
                    } else {
                        const uint32_t startRow = c.cv * a_.config.cvRows + sliceBeg;
                        const uint32_t exp0 = RuntimePeerRowExpert<S>(a_, peer_, startRow);
                        submitted_.SetValue(i, exp0 << 16U);
                    }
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

    // Zero-Reorder Combine: splits each CV evenly across all qpsPerPeer_ QPs (2 CLOS + 2 Mesh
    // when CLOS=1; 1 FullMesh QP when CLOS=0), polls only the next unfinished M-group's gmm2Done
    // flag, packs up to 13 ready expert spans into coalesced Multi-SGE WRITE WQEs (strictly zero
    // len==0 SGEs) directly from expert-major gmm2Output to contiguous peer.returnY, and fires 1
    // merged SQ doorbell with per-QP SO publish to combineReadySlot + qpIdx_*8.
    __aicore__ inline bool TryRemoteZeroReorder()
    {
        if (!remaining_) return false;
        constexpr uint32_t kCombineMaxBbs = 24U;
        constexpr uint64_t kCombineMaxBatchBytes = 512ULL * 1024ULL;
        const auto* info = reinterpret_cast<const __gm__ DeviceRouteInfo*>(a_.routeInfo);
        const int32_t required = static_cast<int32_t>(RoutedGmm2TilesPerGroup<S>(a_));
        const uint64_t rowBytes = static_cast<uint64_t>(S::kHidden) * sizeof(bfloat16_t);
        LocalTensor<uint8_t> wqeBytes(TPosition::VECCALC, CooperativeUb::commWqe,
                                      CooperativeUb::commWqeMaxBbs * 64U);
        auto* wqeUb = reinterpret_cast<__ubuf__ uint64_t*>(wqeBytes.GetPhyAddr());
        LocalTensor<uint64_t> spanBytesUb(TPosition::VECCALC, CooperativeUb::commCombineSpans, 64U * 4U);
        auto* spansUb = reinterpret_cast<__ubuf__ uint64_t*>(spanBytesUb.GetPhyAddr());
        const uint32_t kCombineFixedRows = ((a_.zeroPackFlags & kZeroPackFlagCombine128) != 0U) ? 128U : 64U;
        constexpr uint32_t kCombineMaxSpans = 64U;

        for (uint32_t skipped = 0U; skipped < receives_; ++skipped) {
            const uint32_t j = nextRemote_;
            nextRemote_ = (nextRemote_ + 1U) % receives_;
            const uint32_t state = submitted_.GetValue(j);
            if (state == kReorderCvSubmitted) continue;

            const Chunk c = RuntimeReceiveChunkByIndex<S>(a_, begin_ + j);
            const uint32_t sliceBeg = (c.rows * qpIdx_) / qpsPerPeer_;
            const uint32_t sliceEnd = (c.rows * (qpIdx_ + 1U)) / qpsPerPeer_;
            const uint32_t sliceRows = sliceEnd - sliceBeg;
            const uint64_t readyOffset = a_.config.combineReadyOffset +
                                         (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes +
                                         static_cast<uint64_t>(qpIdx_) * sizeof(uint64_t);

            if (sliceRows == 0U) {
                timer_.CoarseBegin(CoarsePhase::Combine);
                timer_.Begin(Phase::Combine);
                auto m = CooperativeChunkMeta(c, 0U, 0U);
                m.bytes = 0U;
                auto start = timer_.TraceBegin();
                if (useMteCombine_) {
                    MtePublishReadySlot(readyOffset);
                } else {
                    lane_.StageSingleWqeUb(wqeUb, lane_.head, readyOffset, epochSlot_, sizeof(uint64_t), true, true);
                    lane_.SubmitUbWqes(CooperativeUb::commWqe, 1U, 1U);
                }
                timer_.TraceEnd(TraceEvent::CombinePublish, start, m);
                timer_.End(Phase::Combine, 0ULL, true);
                submitted_.SetValue(j, kReorderCvSubmitted);
                --remaining_;
                return true;
            }

            const uint32_t startRow = c.cv * a_.config.cvRows + sliceBeg;
            const uint32_t endRow = c.cv * a_.config.cvRows + sliceEnd;
            const uint32_t sentInSlice = state & 0xFFFFU;
            uint32_t row = startRow + sentInSlice;
            uint32_t expert = state >> 16U;
            const uint32_t firstOffsetInCv = sliceBeg + sentInSlice;

            // Small-payload Direct MTE3 Combine path: stream ready expert spans via 2-slot
            // 32KiB UB ping-pong directly from gmm2Output -> peer.returnY (aclshmem_ptr),
            // and publish 8B ready flag via MTE3 — zero URMA WQE, doorbell, or CQE overhead.
            if (useMteCombine_) {
                uint32_t batchRows = 0U;
                uint64_t batchBytes = 0ULL;
                constexpr uint32_t kCapRows = CooperativeUb::commMteSlotBytes / (S::kHidden * sizeof(bfloat16_t));
                static_assert(kCapRows >= 1U);
                // Peek first span before arming ping-pong events.
                while (info->incoming[peer_][expert + 1U] <= row) ++expert;
                const uint32_t peekExpertRow = info->sources[expert][peer_] + row - info->incoming[peer_][expert];
                const uint32_t peekGroup = info->groupBase[expert] + peekExpertRow / kComputeTileM;
                if (ReadGmByPassDCache(ComputeFlag(a_.gmm2Done, peekGroup)) < required) continue;

                timer_.CoarseBegin(CoarsePhase::Combine);
                timer_.Begin(Phase::Combine);
                auto start = timer_.TraceBegin();
                AscendC::GlobalTensor<uint8_t> gmm2Gm, remoteYGm;
                gmm2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a_.gmm2Output));
                gmm2Gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                remoteYGm.SetGlobalBuffer(remoteSymBase_ + a_.config.returnYOffset);
                remoteYGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
                uint32_t slot = 0U;
                while (row < endRow && batchBytes < kCombineMaxBatchBytes) {
                    while (info->incoming[peer_][expert + 1U] <= row) ++expert;
                    const uint32_t expertRow = info->sources[expert][peer_] + row - info->incoming[peer_][expert];
                    const uint32_t group = info->groupBase[expert] + expertRow / kComputeTileM;
                    if (ReadGmByPassDCache(ComputeFlag(a_.gmm2Done, group)) < required) break;
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    uint32_t n = RouteMin(endRow - row, info->incoming[peer_][expert + 1U] - row);
                    n = RouteMin(n, kComputeTileM - expertRow % kComputeTileM);
                    const uint64_t srcRowBase = static_cast<uint64_t>(info->compactBase[expert]) + expertRow;
                    const uint64_t dstRowBase = info->returnBase[peer_] + row;
                    for (uint32_t off = 0U; off < n; off += kCapRows) {
                        const uint32_t chunk = (n - off < kCapRows) ? (n - off) : kCapRows;
                        const uint32_t chunkBytes = static_cast<uint32_t>(static_cast<uint64_t>(chunk) * rowBytes);
                        const auto ev = (slot == 0U) ? EVENT_ID4 : EVENT_ID5;
                        const uint32_t ubOff = (slot == 0U) ? CooperativeUb::commMteBuf0 : CooperativeUb::commMteBuf1;
                        AscendC::LocalTensor<uint8_t> buf(TPosition::VECCALC, ubOff, CooperativeUb::commMteSlotBytes);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
                        AscendC::DataCopyPad(buf, gmm2Gm[(srcRowBase + off) * rowBytes],
                                             {1U, chunkBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
                        AscendC::DataCopyPad(remoteYGm[(dstRowBase + off) * rowBytes], buf,
                                             {1U, chunkBytes, 0U, 0U, 0U});
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
                        slot ^= 1U;
                    }
                    row += n;
                    batchRows += n;
                    batchBytes += static_cast<uint64_t>(n) * rowBytes;
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

                const bool lastOfSlice = (row == endRow);
                auto m = CooperativeChunkMeta(c, firstOffsetInCv, batchRows);
                m.bytes = batchBytes;
                if (lastOfSlice) {
                    timer_.TraceEnd(TraceEvent::CombinePut, start, m);
                    start = timer_.TraceBegin();
                    m.bytes = 0U;
                    MtePublishReadySlot(readyOffset);
                    timer_.TraceEnd(TraceEvent::CombinePublish, start, m);
                    submitted_.SetValue(j, kReorderCvSubmitted);
                    --remaining_;
                } else {
                    submitted_.SetValue(j, (expert << 16U) | (row - startRow));
                    timer_.TraceEnd(TraceEvent::CombinePut, start, m);
                }
                timer_.End(Phase::Combine, batchBytes, true);
                return true;
            }

            const uint32_t baseHead = lane_.head;
            uint32_t totalBbs = 0U;
            uint32_t lastDataWqeUbOff = 0U;
            uint32_t batchRows = 0U;
            uint64_t batchBytes = 0ULL;

            if (multiSgeToken_) {
                while (row < endRow && totalBbs < kCombineMaxBbs && batchBytes < kCombineMaxBatchBytes) {
                    while (info->incoming[peer_][expert + 1U] <= row) ++expert;
                    const uint32_t firstExpertRow = info->sources[expert][peer_] + row - info->incoming[peer_][expert];
                    const uint32_t firstGroup = info->groupBase[expert] + firstExpertRow / kComputeTileM;
                    if (ReadGmByPassDCache(ComputeFlag(a_.gmm2Done, firstGroup)) < required) break;

                    const uint32_t wqeHead = baseHead + totalBbs;
                    const uint64_t wqeDstRow = info->returnBase[peer_] + row;
                    auto* wqe = wqeUb + static_cast<uint64_t>(totalBbs) * 8U;
                    uint32_t sgeNum = 0U;
                    uint64_t prevSrcEnd = 0ULL;
                    uint32_t prevSgeLen = 0U;
                    while (row < endRow && sgeNum < DirectUrmaLane::kMaxSgePerWrite &&
                           batchBytes < kCombineMaxBatchBytes) {
                        while (info->incoming[peer_][expert + 1U] <= row) ++expert;
                        const uint32_t expertRow = info->sources[expert][peer_] + row - info->incoming[peer_][expert];
                        const uint32_t group = info->groupBase[expert] + expertRow / kComputeTileM;
                        if (ReadGmByPassDCache(ComputeFlag(a_.gmm2Done, group)) < required) break;
                        uint32_t n = RouteMin(endRow - row, info->incoming[peer_][expert + 1U] - row);
                        n = RouteMin(n, kComputeTileM - expertRow % kComputeTileM);
                        const uint64_t srcAddr =
                            a_.gmm2Output + (static_cast<uint64_t>(info->compactBase[expert]) + expertRow) * rowBytes;
                        const uint32_t spanBytes = static_cast<uint32_t>(static_cast<uint64_t>(n) * rowBytes);
                        if (sgeNum > 0U && srcAddr == prevSrcEnd && prevSgeLen + spanBytes <= kMaxPutBytes) {
                            prevSgeLen += spanBytes;
                            wqe[6U + 2U * (sgeNum - 1U)] = static_cast<uint64_t>(prevSgeLen);
                            prevSrcEnd += spanBytes;
                        } else {
                            wqe[6U + 2U * sgeNum] = static_cast<uint64_t>(spanBytes);
                            wqe[7U + 2U * sgeNum] = srcAddr;
                            prevSgeLen = spanBytes;
                            prevSrcEnd = srcAddr + spanBytes;
                            ++sgeNum;
                        }
                        row += n;
                        batchRows += n;
                        batchBytes += spanBytes;
                    }
                    const uint32_t bbs = DirectUrmaLane::WriteBbCountForSges(sgeNum);
                    wqe[0] = lane_.MakeHeader0(wqeHead, false, false);
                    wqe[1] = lane_.MakeHeader1(sgeNum);
                    wqe[2] = lane_.eid0;
                    wqe[3] = lane_.eid1;
                    wqe[4] = lane_.tokenValue;
                    wqe[5] = lane_.remoteBase + a_.config.returnYOffset + wqeDstRow * rowBytes;
                    const uint32_t maxSlots = bbs * 4U - 3U;
                    for (uint32_t k = sgeNum; k < maxSlots; ++k) {
                        wqe[6U + 2U * k] = 0ULL;
                        wqe[7U + 2U * k] = 0ULL;
                    }
                    lastDataWqeUbOff = totalBbs * 8U;
                    totalBbs += bbs;
                }
            } else {
                // Fixed-granularity Combine batching + 64-thread SIMT WQE construction:
                // collect ready expert spans into UB descriptors until reaching the fixed
                // row granularity (64 or 128 rows) or finishing this CV slice, then emit all
                // 64B WQEs in parallel via SIMT + 1 merged Doorbell (and coalesce final
                // PeerPhaseSlot(1) onto the last CV's Doorbell on single-QP).
                uint32_t spanCount = 0U;
                while (row < endRow && spanCount < kCombineMaxSpans && batchRows < kCombineFixedRows) {
                    while (info->incoming[peer_][expert + 1U] <= row) ++expert;
                    const uint32_t expertRow = info->sources[expert][peer_] + row - info->incoming[peer_][expert];
                    const uint32_t group = info->groupBase[expert] + expertRow / kComputeTileM;
                    if (ReadGmByPassDCache(ComputeFlag(a_.gmm2Done, group)) < required) break;
                    uint32_t n = RouteMin(endRow - row, info->incoming[peer_][expert + 1U] - row);
                    n = RouteMin(n, kComputeTileM - expertRow % kComputeTileM);
                    const uint64_t srcRow = static_cast<uint64_t>(info->compactBase[expert]) + expertRow;
                    const uint64_t dstRow = info->returnBase[peer_] + row;
                    const uint32_t spanBytes = static_cast<uint32_t>(static_cast<uint64_t>(n) * rowBytes);
                    auto* sp = spansUb + static_cast<uint64_t>(spanCount) * 4U;
                    sp[0] = a_.config.returnYOffset + dstRow * rowBytes;
                    sp[1] = a_.gmm2Output + srcRow * rowBytes;
                    sp[2] = static_cast<uint64_t>(spanBytes);
                    sp[3] = 0ULL;
                    row += n;
                    batchRows += n;
                    batchBytes += spanBytes;
                    ++spanCount;
                }
                if (spanCount == 0U) continue;
                const bool sliceReadyEnd = (row == endRow);
                // Enforce fixed Combine doorbell granularity unless this completes the CV slice
                // or fills the 64-span UB staging buffer.
                if (!sliceReadyEnd && batchRows < kCombineFixedRows && spanCount < kCombineMaxSpans) continue;
                const bool needMidCqeSimt =
                    !sliceReadyEnd && (lane_.sinceCqe + spanCount >= lane_.CqeInterval());
                const uint32_t cqeIdx = needMidCqeSimt ? (spanCount - 1U) : UINT32_MAX;
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                asc_vf_call<BuildZeroReorderCombineWqeSimt>(
                    dim3(64U), wqeUb, spansUb, spanCount, baseHead, lane_.sqDepth, lane_.tpToken, lane_.eid0,
                    lane_.eid1, lane_.tokenValue, lane_.remoteBase, cqeIdx);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                lastDataWqeUbOff = (spanCount - 1U) * 8U;
                totalBbs = spanCount;
            }
            if (totalBbs == 0U) continue;

            const bool lastOfSlice = (row == endRow);
            if (!lastOfSlice) {
                submitted_.SetValue(j, (expert << 16U) | (row - startRow));
            }
            const bool needMidCqe = !lastOfSlice && (lane_.sinceCqe + totalBbs >= lane_.CqeInterval());
            uint32_t cqeCount = 0U;

            timer_.CoarseBegin(CoarsePhase::Combine);
            timer_.Begin(Phase::Combine);
            auto m = CooperativeChunkMeta(c, firstOffsetInCv, batchRows);
            m.bytes = batchBytes;
            auto start = timer_.TraceBegin();
            if (lastOfSlice) {
                timer_.TraceEnd(TraceEvent::CombinePut, start, m);
                start = timer_.TraceBegin();
                m.bytes = 0U;
                const bool coalescePeerDone = (remaining_ == 1U) && !multiQp_ && !useMteCombine_;
                lane_.StageSingleWqeUb(wqeUb + static_cast<uint64_t>(totalBbs) * 8U, baseHead + totalBbs, readyOffset,
                                       epochSlot_, sizeof(uint64_t), true, !coalescePeerDone);
                ++totalBbs;
                if (coalescePeerDone) {
                    lane_.StageSingleWqeUb(wqeUb + static_cast<uint64_t>(totalBbs) * 8U, baseHead + totalBbs,
                                           PeerPhaseSlot<S>(a_, 1U, a_.config.rank), epochSlot_, sizeof(uint64_t), true,
                                           true);
                    ++totalBbs;
                }
                cqeCount = 1U;
                lane_.SubmitUbWqes(CooperativeUb::commWqe, totalBbs, cqeCount);
                timer_.TraceEnd(TraceEvent::CombinePublish, start, m);
                submitted_.SetValue(j, kReorderCvSubmitted);
                --remaining_;
                if (coalescePeerDone) {
                    finished_ = true;
                    if (a_.sharedExperts) timer_.CoarseEnd(CoarsePhase::Combine);
                }
            } else {
                if (needMidCqe) {
                    if (multiSgeToken_) {
                        wqeUb[lastDataWqeUbOff] |= DirectUrmaLane::kFlagCqe;
                    }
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
                                   epochSlot_, qpsPerPeer_ * sizeof(uint64_t), true, true);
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
            auto* slot = reinterpret_cast<__gm__ uint64_t*>(
                a_.symmetric + a_.config.combineReadyOffset +
                (uint64_t(a_.config.rank) * a_.config.maxPeerChunks + c.cv) * kFlagBytes);
            for (uint32_t q = 0U; q < qpsPerPeer_; ++q) {
                WriteGmByPassDCache(slot + q, a_.config.epoch);
            }
            selfCounts_.SetValue(j, kReorderCvSubmitted);
            --selfRemaining_;
            return true;
        }
        return false;
    }
    __aicore__ inline void MtePublishReadySlot(uint64_t readyOffset)
    {
        AscendC::LocalTensor<uint64_t> sigUb(TPosition::VECCALC, CooperativeUb::commMteSignal, 4U);
        sigUb.SetValue(0, a_.config.epoch);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::GlobalTensor<uint8_t> dst;
        dst.SetGlobalBuffer(remoteSymBase_ + readyOffset);
        dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::LocalTensor<uint8_t> src(TPosition::VECCALC, CooperativeUb::commMteSignal, 32U);
        AscendC::DataCopyPad(dst, src, {1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    }

    __aicore__ inline void LaunchGatherScaleMte(const __ubuf__ int32_t* flatUbPtr, uint32_t n,
                                                uint64_t batchLocalBegin, uint64_t batchRemoteBegin,
                                                bool directToRemote)
    {
        const uint32_t scales = S::kHidden / 32U;
        const uint32_t wireScales = S::kDispatchScaleStride;
        const uint32_t weightOff = ((scales + 31U) / 32U) * 32U;
        const uint32_t ubStride = ((wireScales + 31U) / 32U) * 32U;
        AscendC::GlobalTensor<uint8_t> xScaleGm, dstScaleGm, routeWeightsGm;
        xScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a_.xScale));
        if (directToRemote) {
            dstScaleGm.SetGlobalBuffer(remoteSymBase_ + a_.config.receiveScaleOffset + batchRemoteBegin * wireScales);
            dstScaleGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        } else {
            dstScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a_.expandedScale) +
                                       batchLocalBegin * wireScales);
        }
        if (S::kWeightsType) {
            routeWeightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a_.weights));
        }
        AscendC::LocalTensor<uint8_t> scaleUb(TPosition::VECCALC, CooperativeUb::commScaleGather, n * ubStride);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        if (!S::kWeightsType && ubStride == wireScales) {
            for (uint32_t i = 0U; i < n;) {
                const uint32_t tok0 = static_cast<uint32_t>(flatUbPtr[i]) / S::kTopK;
                uint32_t run = 1U;
                while (i + run < n && (static_cast<uint32_t>(flatUbPtr[i + run]) / S::kTopK) == tok0 + run) {
                    ++run;
                }
                AscendC::DataCopyPad(scaleUb[i * ubStride], xScaleGm[static_cast<uint64_t>(tok0) * scales],
                                     {1U, run * scales, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
                i += run;
            }
        } else {
            for (uint32_t i = 0U; i < n; ++i) {
                const uint32_t flat = static_cast<uint32_t>(flatUbPtr[i]);
                const uint32_t tok = flat / S::kTopK;
                AscendC::DataCopyPad(scaleUb[i * ubStride], xScaleGm[static_cast<uint64_t>(tok) * scales],
                                     {1U, scales, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
                if (S::kWeightsType) {
                    AscendC::DataCopyPad(scaleUb[i * ubStride + weightOff],
                                         routeWeightsGm[static_cast<uint64_t>(flat) * sizeof(float)],
                                         {1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                                         {false, 0U, 0U, 0U});
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
        if (ubStride == wireScales) {
            AscendC::DataCopyPad(dstScaleGm, scaleUb, {1U, n * wireScales, 0U, 0U, 0U});
        } else {
            AscendC::DataCopyPad(dstScaleGm, scaleUb, {static_cast<uint16_t>(n), wireScales, 0U, 0U, 0U});
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    }

    Arguments& a_;
    uint32_t core_;
    Timer& timer_;
    DispatchReceiveObserver& dispatchObserver_;
    uint32_t qpsPerPeer_;
    bool multiQp_;
    bool active_;
    uint32_t qpIdx_;
    bool secondary_;
    uint32_t peerOrd_;
    uint32_t peer_;
    bool started_ = false, initialized_ = false, finished_ = false, selfFinished_ = false, sharedHeadReady_ = false;
    bool deferredCombineFinish_ = false;
    bool pendingDispatchDb_ = false;
    uint32_t dispatchCount_ = 0U, nextDispatch_ = 0U, dispatchSteps_ = 0U, begin_ = 0U, receives_ = 0U, selfBegin_ = 0U,
             selfCount_ = 0U;
    uint32_t remaining_ = 0U, selfRemaining_ = 0U, nextRemote_ = 0U, nextSelf_ = 0U;
    LocalTensor<uint32_t> submitted_, selfCounts_;
    bool useDirectUrma_ = false;
    bool zeroPack_ = false;
    bool zeroPackMultiSge_ = false;
    bool multiSgeToken_ = false;
    bool mteScale_ = false;
    bool mteMeshQp_ = false;
    bool useMteDispatch_ = false;
    bool useMteCombine_ = false;
    uint64_t mteMaxSliceBytes_ = 0ULL;
    __gm__ uint8_t* remoteSymBase_ = nullptr;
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
__aicore__ inline bool RunCooperativeAiv1(Arguments& a, uint32_t core, Timer& timer, SharedIncoming<S>& incoming)
{
    incoming.dispatch.Init(timer);
    RoutedCompletionConsumer<S> completion(a, core);
    PackBatch<S> pack(a, timer);
    CooperativePeer<S> peer(a, core, timer, incoming.dispatch);
    const uint32_t comm = CommunicationWorkers<S>();
    const uint32_t activeComm = ActiveCommWorkers<S>(a);
    const uint32_t helpers = S::kCubeCores - activeComm;
    // Offload SharedActivation from busy comm AIV1s to helper AIV1s whenever >=16 helpers exist
    // (e.g. 25 helpers on EP8 CLOS=0), so SharedActivation finishes ~130us earlier for mid-kernel SharedGmm2.
    const bool offloadSharedAct = (helpers >= 16U);
    SharedActivationState<S> shared(a, offloadSharedAct ? (peer.Active() ? helpers : core - activeComm) : core, timer,
                                    offloadSharedAct ? helpers : S::kCubeCores);
    if (!peer.Active()) timer.CoarseBegin(CoarsePhase::Activation);
    UbRoutedActivation activation;
    const bool zeroPack = ZeroPackActive(a);
    // Only offload local self-Pack off comm AIV1s when >=16 non-comm helpers exist (e.g. 7 comm
    // cores -> 25 helpers). With high comm concurrency (e.g. 28 comm cores -> 4 helpers), share
    // self-Pack, InputScaleGather, SharedActivation, and Activation uniformly across all 32 AIV1s.
    const bool offloadCommPack = (helpers >= 16U) && (zeroPack || (a.sharedExperts != 0U));
    uint32_t nextPack = (offloadCommPack && peer.Active()) ? UINT32_MAX : (zeroPack ? 0U : kPackStartupRounds);
    const bool shareGatherAll = (helpers < 16U);
    uint32_t nextGather = shareGatherAll ? core : (peer.Active() ? UINT32_MAX : core - activeComm);
    uint32_t gatherStride = shareGatherAll ? S::kCubeCores : helpers;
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
                    RunCubeAndPrologue<S, NoopTimer, NoMidKernelHook, true>(a, core, t);
                } else {
                    RunCubeAndPrologue<S, Timer, NoMidKernelHook, true>(a, core, timer);
                }
                PipeBarrier<PIPE_ALL>();
                timer.CoarseEnd(CoarsePhase::Activation);
                return false;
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
        // Drain paired AIC's single-slot FIX mailbox before Dispatch bursts once routes are ready
        // so Comm-paired AIC cores (blocks 0..activeComm-1) never stall on RoutedFixChannel::Acquire.
        if (ready) progress = (ConsumeIssuedReorders(completion, directReorder, timer) != 0U) || progress;
        // Prioritize fast non-blocking Dispatch WQE submission before each Pack quantum.
        if (peer.Active()) progress = peer.TryDispatch(pack, packDone) || progress;
        // A bounded Pack quantum each turn, never a Pack-until-empty loop.
        if (!packDone && nextPack < a.config.packRoundCount) {
            if (zeroPack) {
                // Comm AIV1 handles remote xScale directly (either local UB gather or Multi-SGE);
                // helpers only copy local self rows (1/EP) into selfX/selfScale.
                if (offloadCommPack)
                    PackOneRoundZeroPack<S>(a, nextPack++, core - activeComm, helpers, pack, false);
                else
                    PackOneRoundZeroPack<S>(a, nextPack++, core, S::kCubeCores, pack, false);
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
    return peer.DeferredCombineFinish();
}
}  // namespace MegaMoeUrma
