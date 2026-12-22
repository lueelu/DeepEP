// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cfloat>
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_compute_contract.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_route_views.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_route_prepare.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/mega_moe_continuous_matmul.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_completion.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_pack.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_timer.hpp"
#include "kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp"

// Routed GMM1/GMM2, scale gather and paired-UB activation.

namespace MegaMoeUrma {

using namespace AscendC;
using UrmaMegaMoeImpl::Get;

// A fragment is a compute M256 group of one expert. Row segments preserve its
// input/output correspondence with the original source-major communication CVs.
template <class S>
__aicore__ inline Fragment LoadFragment(const Arguments& args, uint32_t index)
{
    return RuntimeFragment<S>(args, index);
}

__aicore__ inline __gm__ int32_t* ComputeFlag(uint64_t base, uint64_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(base + index * kFlagBytes);
}

__aicore__ inline void WaitComputeFlag(uint64_t base, uint64_t index, uint32_t expected)
{
    auto* flag = ComputeFlag(base, index);
    while (ReadGmByPassDCache(flag) < static_cast<int32_t>(expected)) {
    }
}

template <class S>
__aicore__ inline uint32_t FragmentGmm1Tiles(const Arguments& args, const Fragment& fragment)
{
    return Gmm1ComputeTileCount<S>(fragment.rows);
}

template <class S>
__aicore__ inline uint32_t FragmentGmm2Tiles(const Arguments& args, const Fragment& fragment)
{
    return ComputeTileCount(fragment.rows, S::kHidden);
}

__aicore__ inline GM_ADDR ResolveExpertAddress(uint64_t baseOrTable, bool isTable, uint64_t expert, uint64_t byteOffset)
{
    if (isTable) {
        auto* entry = reinterpret_cast<__gm__ uint64_t*>(baseOrTable) + expert;
        GlobalTensor<uint8_t> line;
        line.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(entry));
        DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(line);
        return reinterpret_cast<GM_ADDR>(*entry);
    }
    return reinterpret_cast<GM_ADDR>(baseOrTable + byteOffset);
}

__aicore__ inline uint64_t ActivationRingRow(const Arguments& args, const Fragment& fragment, uint32_t group)
{
    return args.activationRingGroups != 0U ? static_cast<uint64_t>(group % args.activationRingGroups) * kComputeTileM
                                           : fragment.rowBegin;
}

template <class S>
__aicore__ inline bool IsGatherRingSlotFree(const Arguments& args, uint32_t group)
{
    if (args.activationRingGroups == 0U || group < args.activationRingGroups) return true;
    const uint32_t prev = group - args.activationRingGroups;
    const auto prevFrag = LoadFragment<S>(args, prev);
    return ReadGmByPassDCache(ComputeFlag(args.activationDone, prev)) >=
           static_cast<int32_t>(FragmentGmm1Tiles<S>(args, prevFrag));
}

template <class S>
__aicore__ inline void WaitGmm2RingSlots(const Arguments& args, const Fragment& fragment)
{
    const uint32_t R = args.gmm2RingCvs;
    if (R == 0U) return;
    auto cursor = RuntimeSegments<S>(args, fragment).MakeCursor();
    RowSegment segment{};
    while (cursor.Next(segment)) {
        if (segment.sourceRank == args.config.rank || segment.cv < R) continue;
        const uint32_t peerOrd = segment.sourceRank - (segment.sourceRank > args.config.rank ? 1U : 0U);
        const uint32_t slot = segment.cv & (R - 1U);
        const uint32_t needed = segment.cv - R + 1U;
        const uint32_t flagIdx = peerOrd * R + slot;
        if (ReadGmByPassDCache(ComputeFlag(args.gmm2SlotFree, flagIdx)) < static_cast<int32_t>(needed)) {
            WaitComputeFlag(args.gmm2SlotFree, flagIdx, needed);
        }
    }
}

// Routed callers pass S::kIntermediate; the optional shared expert keeps its
// separately planned projection width and passes it explicitly.
template <class S>
__aicore__ inline UrmaMegaMoeImpl::GMMAddrInfo Gmm1Addresses(const Arguments& args, const Fragment& fragment,
                                                             uint32_t intermediate)
{
    const uint64_t h = S::kHidden;
    const uint64_t n = static_cast<uint64_t>(intermediate) * 2U;
    const uint64_t scaleH = h / 32U;
    const uint64_t expert = fragment.expert;
    const bool isTable = args.config.isPerExpertWeightTensor != 0U;
    const uint64_t ringRow = ActivationRingRow(args, fragment, fragment.segmentBegin);
    UrmaMegaMoeImpl::GMMAddrInfo addr{};
    // X is gathered directly from source-major receive rows. MX scale rows
    // have been packed once by AIV1 to preserve the normal aligned L1 loader.
    addr.aGlobal = reinterpret_cast<GM_ADDR>(args.symmetric + args.config.receiveXOffset);
    addr.aScaleGlobal = reinterpret_cast<GM_ADDR>(args.gatheredInputScale + ringRow * scaleH);
    addr.bGlobal = ResolveExpertAddress(args.weight1, isTable, expert, expert * h * n / 2U);
    addr.bScaleGlobal = ResolveExpertAddress(args.weightScale1, isTable, expert, expert * scaleH * n);
    addr.gmm1OutGlobal = reinterpret_cast<GM_ADDR>((args.gmm1Output ? args.gmm1Output : args.activation) +
                                                   ringRow * n * sizeof(bfloat16_t));
    return addr;
}

template <class S>
__aicore__ inline UrmaMegaMoeImpl::GMMAddrInfo Gmm2Addresses(const Arguments& args, const Fragment& fragment,
                                                             uint32_t intermediate)
{
    const uint64_t h = S::kHidden;
    const uint64_t i = intermediate;
    const uint64_t scaleI = i / 32U;
    const uint64_t expert = fragment.expert;
    const bool isTable = args.config.isPerExpertWeightTensor != 0U;
    const uint64_t ringRow = ActivationRingRow(args, fragment, fragment.segmentBegin);
    UrmaMegaMoeImpl::GMMAddrInfo addr{};
    addr.aGlobal = reinterpret_cast<GM_ADDR>(args.activation + ringRow * i);
    addr.aScaleGlobal = reinterpret_cast<GM_ADDR>(args.activationScale + ringRow * scaleI);
    addr.bGlobal = ResolveExpertAddress(args.weight2, isTable, expert, expert * i * h / 2U);
    addr.bScaleGlobal = ResolveExpertAddress(args.weightScale2, isTable, expert, expert * scaleI * h);
    // In Zero-Reorder mode, AIC writes expert-major contiguous rows directly at fragment.rowBegin.
    const bool useRingOffset = (args.gmm2RingCvs != 0U) && !ZeroReorderActive(args);
    addr.gmm2OutGlobal = reinterpret_cast<GM_ADDR>(
        args.gmm2Output + (useRingOffset ? 0ULL : fragment.rowBegin) * h * sizeof(bfloat16_t));
    return addr;
}

using UrmaGmmConfig = UrmaMegaMoeImpl::GmmKernel::Config<true, 0, fp8_e4m3fn_t, fp4x2_e2m1_t, bfloat16_t, fp8_e8m0_t,
                                                         fp8_e8m0_t, false, false, false, false, false, false, false>;
using UrmaProblemConfig = UrmaGmmConfig::ProblemConfig;
using UrmaRoutedGmmConfig =
    UrmaMegaMoeImpl::GmmKernel::Config<true, 0, fp8_e4m3fn_t, fp4x2_e2m1_t, bfloat16_t, fp8_e8m0_t, fp8_e8m0_t, false,
                                       false, false, false, false, false, true>;
using UrmaInputRows = UrmaMegaMoeImpl::GmmKernel::SegmentedRowIO<RowSegment, true, false, RuntimeGroupSegments>;
using UrmaOutputRows = UrmaMegaMoeImpl::GmmKernel::SegmentedRowIO<RowSegment, false, true, RuntimeGroupSegments>;
// Only URMA uses a separate FP32 sigmoid, matching the NPU cascade's operation order.
using UrmaActivation = UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, kActivationTileM,
                                                                       kComputeTileN, false, false, true>;

// Tie the host-testable memory contract to the shared arithmetic's real UB
// layout. Top-k weights are consumed by Reduce, so no prefetch buffer exists.
constexpr auto kActualActivationUb =
    UrmaMegaMoeImpl::Detail::BuildActivationMxQuantUbOffsets<bfloat16_t, kActivationTileM, kComputeTileN, false>();
static_assert(kActualActivationUb.firstInputOffsetBytes == ActivationUbContract::gateOffset &&
                  kActualActivationUb.secondInputOffsetBytes == ActivationUbContract::upOffset &&
                  kActualActivationUb.activationOutputOffsetBytes == ActivationUbContract::activationOffset &&
                  kActualActivationUb.quantOutputOffsetBytes == ActivationUbContract::quantOffset &&
                  kActualActivationUb.quantScaleOffsetBytes == ActivationUbContract::scaleOffset &&
                  kActualActivationUb.maxExpOffsetBytes == ActivationUbContract::maxExpOffset &&
                  kActualActivationUb.reciprocalScaleOffsetBytes == ActivationUbContract::reciprocalOffset &&
                  kActualActivationUb.scaleElementCapacity == ActivationUbContract::scaleElements,
              "URMA activation UB contract must match the shared epilogue");

template <class S, typename RowIO>
__aicore__ inline RowIO FragmentRowIO(const Arguments& args, const Fragment& fragment)
{
    return {nullptr,
            fragment.segmentCount,
            args.config.rank,
            reinterpret_cast<GM_ADDR>(args.symmetric + args.config.receiveXOffset),
            reinterpret_cast<GM_ADDR>(args.symmetric + args.config.receiveScaleOffset),
            S::kHidden,
            S::kHidden / 32U,
            reinterpret_cast<GM_ADDR>(args.gmm2Output),
            reinterpret_cast<GM_ADDR>(args.symmetric + args.config.returnYOffset),
            S::kHidden,
            RuntimeSegments<S>(args, fragment)};
}

template <class S>
__aicore__ inline UrmaMegaMoeImpl::ProblemShape FragmentShape(const Arguments& args, const Fragment& fragment,
                                                              uint32_t intermediate)
{
    return {fragment.rows, static_cast<int64_t>(intermediate) * 2, S::kHidden, 0};
}

__aicore__ inline TraceMeta FragmentTraceMeta(const Fragment& fragment, uint32_t index)
{
    TraceMeta meta;
    // A compute group may span several peers/CVs. Its aggregate input-ready
    // wait uses the fragment as the stable compute-group ID.
    meta.fragment = index;
    meta.expert = fragment.expert;
    meta.row = fragment.rowBegin;
    meta.rows = fragment.rows;
    return meta;
}

__aicore__ inline TraceMeta ComputeTileTraceMeta(const TraceMeta& fragmentMeta, uint32_t m, uint32_t n, uint32_t rows,
                                                 uint32_t columns)
{
    TraceMeta meta = fragmentMeta;
    meta.row += m;
    meta.rows = rows;
    // These are actual scheduler element coordinates, not linear tile IDs.
    meta.tileM = m;
    meta.tileN = n;
    meta.columns = columns;
    return meta;
}

// A new context must not republish the initial 8/9 free-slot credits until
// AIV0 (and AIV1 in dual-AIV mode) has consumed the old context's final credits.
// The acknowledgement is ordered on those same MTE pipelines; it needs neither a
// scalar fence nor a full-core barrier.
__aicore__ inline void CompleteComputeContext(bool dualAiv = false)
{
    constexpr uint16_t kContextEndFlag = UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources::ContextEnd;
    constexpr uint16_t kAiv1Offset = UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources::Aiv1FlagOffset;
    if constexpr (g_coreType == AIC) {
        CrossCoreWaitFlag<4, PIPE_MTE1>(kContextEndFlag);
        if (dualAiv) {
            CrossCoreWaitFlag<4, PIPE_MTE1>(kContextEndFlag + kAiv1Offset);
        }
        // Order subsequent AIC PIPE_MTE2 loads (e.g. SharedGmm2 L1SA/L1SB in [256, 512 KiB))
        // strictly after AIV0 PIPE_MTE3 L1B release in hardware without a DDR flag roundtrip.
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
    } else {
        CrossCoreSetFlag<4, PIPE_MTE3>(kContextEndFlag);
    }
}

// FIX writes an ND M256 x [gate128, up128] BF16 matrix to the paired AIV1's
// low128KiB mailbox. The interleaved epilogue compacts its BF16 result in place
// to M256x128, then reuses dead input space for FP8 data and E8M0 scales.
// The caller must have consumed real FIX full and must NOT return UB empty
// until Run() returns (its final activation/scale MTE3 stores are complete).
class UbRoutedActivation {
    using Op = UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, 256U, 256U, false, true, true>;
    using WeightedOp =
        UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, 256U, 256U, true, true, true>;
    static_assert(128U * 1024U + 256U * 32U <= kAiv1PersistentUbBase);
    static constexpr auto offsets =
        UrmaMegaMoeImpl::Detail::BuildActivationMxQuantUbOffsets<bfloat16_t, 256U, 256U, true>();
    static_assert(offsets.firstInputElementCapacity * sizeof(bfloat16_t) == 128U * 1024U);
    static_assert(offsets.reciprocalScaleOffsetBytes + offsets.scaleElementCapacity * sizeof(uint16_t) <= 128U * 1024U);

public:
    static constexpr uint32_t kColumns = 128U;
    template <class S>
    __aicore__ inline void Init(const Arguments& a)
    {
        if (S::kWeightsType) {
            weighted_.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(a.activation),
                            .yScaleGmAddr = reinterpret_cast<GM_ADDR>(a.activationScale),
                            .clampLimit = a.activationClamp,
                            .ubOffsetBytes = 0U,
                            .topkWeightUbOffsetBytes = 128U * 1024U,
                            .topkWeightIndex = 0U});
            weighted_.UpdateNextProblem({0, S::kIntermediate, 0, 0});
            return;
        }
        op_.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(a.activation),
                  .yScaleGmAddr = reinterpret_cast<GM_ADDR>(a.activationScale),
                  .clampLimit = a.activationClamp,
                  .ubOffsetBytes = 0U});
        op_.UpdateNextProblem({0, S::kIntermediate, 0, 0});
    }

    template <class S, class TimerT>
    __aicore__ inline void Run(const Arguments& a, const Fragment& f, uint32_t group, uint32_t tile, TimerT& timer)
    {
        if (S::kWeightsType)
            RunImpl<S, true>(a, f, group, tile, timer, weighted_);
        else
            RunImpl<S, false>(a, f, group, tile, timer, op_);
    }

    template <class S>
    __aicore__ inline void SubmitAsync(const Arguments& a, const Fragment& f, uint32_t group, uint32_t tile)
    {
        const uint32_t n = tile * kColumns;
        if (a.activationRingGroups != 0U && group >= a.activationRingGroups) {
            const uint32_t prev = group - a.activationRingGroups;
            const uint32_t reqGmm2 = RoutedGmm2TilesPerGroup<S>(a);
            if (ReadGmByPassDCache(ComputeFlag(a.gmm2Done, prev)) < static_cast<int32_t>(reqGmm2)) {
                WaitComputeFlag(a.gmm2Done, prev, reqGmm2);
            }
        }
        const uint64_t ringRow = ActivationRingRow(a, f, group);
        op_.UpdateGlobalAddr({static_cast<int64_t>(ringRow * S::kIntermediate),
                              static_cast<int64_t>(ringRow * (S::kIntermediate / 32U)), 0, 0, 0, 0});
        AscendC::SetCtrlSpr<60, 60>(0);
        op_.SubmitAsync({f.rows, kColumns, 0, 0}, {n, n / 32U, 0, 0, 0, 0}, 0U);
    }

    __aicore__ inline void CompleteAsync(const Arguments& a, uint32_t group)
    {
        op_.WaitAsync();
        AscendC::AtomicAdd(ComputeFlag(a.activationDone, group), 1);
    }

private:
    template <class S, bool Early, class TimerT, class ActivationOp>
    __aicore__ inline void RunImpl(const Arguments& a, const Fragment& f, uint32_t group, uint32_t tile, TimerT& timer,
                                   ActivationOp& op)
    {
        const uint32_t n = tile * kColumns;
        if (a.activationRingGroups != 0U && group >= a.activationRingGroups) {
            const uint32_t prev = group - a.activationRingGroups;
            const uint32_t reqGmm2 = RoutedGmm2TilesPerGroup<S>(a);
            if (ReadGmByPassDCache(ComputeFlag(a.gmm2Done, prev)) < static_cast<int32_t>(reqGmm2)) {
                WaitComputeFlag(a.gmm2Done, prev, reqGmm2);
            }
        }
        const uint64_t ringRow = ActivationRingRow(a, f, group);
        // I is256-aligned, so fused N128 task columns have no partial tail.
        // Only the M tail changes; each UB input row remains256 BF16 elements.
        op.UpdateGlobalAddr({static_cast<int64_t>(ringRow * S::kIntermediate),
                             static_cast<int64_t>(ringRow * (S::kIntermediate / 32U)), 0, 0, 0, 0});
        auto meta = ComputeTileTraceMeta(FragmentTraceMeta(f, group), 0U, n, f.rows, kColumns);
        timer.Begin(Phase::Activation);
        const auto start = timer.TraceBegin();
        if constexpr (Early) {
            AscendC::GlobalTensor<float> weights;
            weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.gatheredRouteWeights));
            auto ub = op.GetTopkWeightTensor();
            AscendC::DataCopy(ub, weights[ringRow * 8U], f.rows * 8U);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }
        AscendC::SetCtrlSpr<60, 60>(0);
        op({f.rows, kColumns, 0, 0}, {n, n / 32U, 0, 0, 0, 0}, 0U);
        // operator() retains the existing SeparateSigmoid FP32 sequence,
        // BF16 rounding and MX groups. It drains both output DMA planes.
        AscendC::AtomicAdd(ComputeFlag(a.activationDone, group), 1);
        timer.TraceEnd(TraceEvent::ActivationSlice, start, meta);
        timer.End(Phase::Activation);
    }

private:
    Op op_;
    WeightedOp weighted_;
};

// Streaming Helper Dual-AIV FIX consumer state (instantiated only on AIV; empty on AIC).
// Helper AIV1 runs Prologue in high UB [128..240 KiB) (3 in + 2 out, events 4..6 / 4..5),
// submits previous GMM1 tile's UbRoutedActivation asynchronously on PIPE_V+PIPE_MTE3 at
// kLoopIdx==6 (zero PIPE_MTE2 / PIPE_S stall), and retires MTE3_S(0) + AtomicAdd at kLoopIdx==14.
template <class S, class TimerT>
struct HelperFixConsumer {
    const Arguments* args = nullptr;
    TimerT* timer = nullptr;
    UbRoutedActivation activation;
    bool enabled = false;
    bool hasPending = false;
    bool hasInflight = false;
    uint32_t fixSeq = 0U;
    uint32_t pendingGroup = 0U;
    uint32_t pendingTile = 0U;
    uint32_t inflightGroup = 0U;
    Fragment pendingFrag{};

    __aicore__ inline void Init(const Arguments& a, TimerT& t, bool en)
    {
        args = &a;
        timer = &t;
        enabled = en;
        if (enabled) activation.template Init<S>(a);
    }
    __aicore__ inline void CompleteInflight()
    {
        if (!hasInflight) return;
        activation.CompleteAsync(*args, inflightGroup);
        hasInflight = false;
    }
    __aicore__ inline void SubmitPending()
    {
        if (!hasPending) return;
        if (hasInflight) CompleteInflight();
        RoutedFixChannel::WaitPipeV(fixSeq);
        activation.template SubmitAsync<S>(*args, pendingFrag, pendingGroup, pendingTile);
        RoutedFixChannel::Release(fixSeq);
        ++fixSeq;
        inflightGroup = pendingGroup;
        hasInflight = true;
        hasPending = false;
    }
    __aicore__ inline void Flush()
    {
        if (hasPending) SubmitPending();
        if (hasInflight) CompleteInflight();
    }
    __aicore__ inline void TrackGmm1(const Fragment& f, uint32_t group, uint32_t tile)
    {
        if (!enabled) return;
        hasPending = true;
        pendingFrag = f;
        pendingGroup = group;
        pendingTile = tile;
    }
};

struct EmptyFixConsumer {
    template <class TimerT>
    __aicore__ inline void Init(const Arguments&, TimerT&, bool)
    {
    }
    __aicore__ inline void SubmitPending() {}
    __aicore__ inline void CompleteInflight() {}
    __aicore__ inline void Flush() {}
    __aicore__ inline void TrackGmm1(const Fragment&, uint32_t, uint32_t) {}
};

// Routed FIX completion is owned by paired AIV1 consumers. Shared GMMs keep
// their independent completion backend and do not consume these two channels.
using UrmaContinuousGmm = ContinuousMatmul<UrmaProblemConfig>;

template <class S, class TimerT, class FixConsumer>
__aicore__ inline void RunComputeFragment(const Arguments& args, const __gm__ DeviceRouteInfo* info, uint32_t block,
                                          uint32_t fragmentIndex, const Fragment& fragment, uint32_t expertRowBegin,
                                          uint32_t tileBegin, uint32_t tileEnd, uint32_t tileStep, bool dualAiv,
                                          bool gmm1, UrmaContinuousGmm& pipeline,
                                          RoutedCompletionProducer& completion,
                                          DeferredOutput<RoutedGmm2OutputBackend<TimerT>>& deferredGmm2,
                                          FixConsumer& fixConsumer, bool zeroReorder, TimerT& timer,
                                          DeferredSharedGmm1Flush* deferredSharedGmm1 = nullptr)
{
    const UrmaMegaMoeImpl::BlockJobContext job{block, S::kCubeCores};
    const auto fragmentMeta = FragmentTraceMeta(fragment, fragmentIndex);
    const auto shape = FragmentShape<S>(args, fragment, S::kIntermediate);
    auto config = gmm1 ? UrmaRoutedGmmConfig::BuildGmm1ProblemConfig(shape, job, kComputeTileM)
                       : UrmaRoutedGmmConfig::BuildGmm2ProblemConfig(shape, job, kComputeTileM);
    if constexpr (g_coreType == AIC) {
        const uint64_t flags = gmm1 ? args.inputScaleDone : args.activationDone;
        const uint32_t expected = gmm1 ? 1U : FragmentGmm1Tiles<S>(args, fragment);
        const bool ready = ReadGmByPassDCache(ComputeFlag(flags, fragmentIndex)) >= static_cast<int32_t>(expected);
        // Never retain a pending direct-GM GMM2 completion across a blocking wait.
        if (zeroReorder) deferredGmm2.BeforeDependency(ready);
        // In particular, never retain the last GMM1 flag while blocking on
        // its activation: that would prevent the helper from making progress.
        // Earlier ready publications are progressed independently by paired AIV1.
        if (!ready) WaitComputeFlag(flags, fragmentIndex, expected);
        if (!gmm1 && !zeroReorder && args.gmm2RingCvs != 0U) {
            WaitGmm2RingSlots<S>(args, fragment);
        }
    }
    const Phase phase = gmm1 ? Phase::Gmm1 : Phase::Gmm2;
    timer.Begin(phase);
    const auto addresses =
        gmm1 ? Gmm1Addresses<S>(args, fragment, S::kIntermediate) : Gmm2Addresses<S>(args, fragment, S::kIntermediate);
    pipeline.UpdateProblem(config, addresses, gmm1);
    if constexpr (g_coreType == AIC) {
        auto& rowIO = pipeline.MutableRowIO();
        rowIO.gather = gmm1;
        rowIO.storeToUb = gmm1 || !zeroReorder;
        if (gmm1) {
            rowIO.inputX = reinterpret_cast<GM_ADDR>(args.symmetric + args.config.receiveXOffset);
            rowIO.inputStride = S::kHidden;
            // Precompute merged peer-contiguous receiveX segments once per fragment
            // using contiguous expert-major sources + incomingByExpert (2 cache lines vs 10).
            const uint32_t expert = fragment.expert;
            const uint32_t lastRow = expertRowBegin + fragment.rows;
            uint32_t segCnt = 0U;
            uint32_t sb = info->sources[expert][0U];
            const auto* peerIn = info->incomingByExpert[expert];
            for (uint32_t s = 0U; s < S::kEp; ++s) {
                const uint32_t se = info->sources[expert][s + 1U];
                const uint32_t lo = expertRowBegin > sb ? expertRowBegin : sb;
                const uint32_t hi = lastRow < se ? lastRow : se;
                if (lo < hi) {
                    const uint32_t peerRow = peerIn[s] + (lo - sb);
                    rowIO.gatherSegs[segCnt++] = {static_cast<uint64_t>(s) * S::kSourceRowCapacity + peerRow,
                                                  lo - expertRowBegin, hi - lo};
                }
                sb = se;
            }
            rowIO.gatherSegCount = segCnt;
        } else {
            rowIO.inputX = addresses.aGlobal;
            rowIO.inputStride = S::kIntermediate;
        }
    }
    const bool highUb = (g_coreType == AIV) && (GetSubBlockIdx() == 1U);
    pipeline.Begin(dualAiv, highUb);  // Idempotent; only the invocation's first owned tile opens events.
    static_assert(S::kIntermediate % kGmm1LogicalTileN == 0U && S::kHidden % kComputeTileN == 0U);
    const uint32_t tileCols = gmm1 ? kGmm1LogicalTileN : RoutedGmm2TileN<S>(args);
    const uint32_t count = gmm1 ? (S::kIntermediate / kGmm1LogicalTileN) : RoutedGmm2TilesPerGroup<S>(args);
    const uint32_t limit = tileEnd < count ? tileEnd : count;
    const uint32_t rows = fragment.rows;
    const bool splitWideOutlier = (!gmm1 && tileCols == 512U && rows > 128U);
    int32_t gmm2BatchCount = 0;
    TraceMeta lastGmm2Meta{};
    for (uint32_t tile = tileBegin; tile < limit; tile += tileStep) {
        const uint32_t m = 0U;
        const uint32_t n = tile * tileCols;
        const uint32_t columns = tileCols;
        const auto tileMeta = ComputeTileTraceMeta(fragmentMeta, m, n, rows, columns);
        if constexpr (g_coreType == AIC) {
            const uint64_t start = timer.TraceBegin();
            const uint64_t aCacheTag =
                (((static_cast<uint64_t>(fragmentIndex) << 12U) | (m & 0x7FFU)) << 1U) | (gmm1 ? 1ULL : 0ULL);
            const uint32_t nextTile = tile + tileStep;
            const uint32_t nextN = (!splitWideOutlier && nextTile < limit) ? (nextTile * tileCols) : UINT32_MAX;
            if (gmm1 || !zeroReorder) {
                completion.Acquire();
                pipeline.Compute(m, n, rows, columns, aCacheTag, nextN);
                timer.TraceEnd(gmm1 ? TraceEvent::Gmm1Tile : TraceEvent::Gmm2Tile, start, tileMeta);
                // Enqueue actual FIX completion, then announce issue. Scalar does
                // not wait for the output and cannot publish compute-ready here.
                completion.Commit();
                // Retire overlapped SharedGmm1 FIX_S(1) right after Gmm1Tile #0 enters Cube.
                if (gmm1 && deferredSharedGmm1 != nullptr && deferredSharedGmm1->pending) {
                    deferredSharedGmm1->Flush(args, timer);
                }
                // Retire the prior GMM2 wave's final fragment right after tile 0 of GMM1 enters Cube.
                if (gmm1 && zeroReorder) deferredGmm2.Flush();
            } else {
                // Zero-Reorder GMM2: direct hardware Unit-Flag FIXPIPE to expert-major GM.
                // Retire previous fragment's FIX_S right after tile 0 enters Cube, and batch
                // all tiles of this fragment into a single AtomicAdd(gmm2Done[fragmentIndex], cnt).
                if (splitWideOutlier) {
                    pipeline.Compute(m, n, rows, 256U, aCacheTag, n + 256U);
                    pipeline.Compute(m, n + 256U, rows, 256U, aCacheTag);
                } else {
                    pipeline.Compute(m, n, rows, columns, aCacheTag, nextN);
                }
                timer.TraceEnd(TraceEvent::Gmm2Tile, start, tileMeta);
                if (gmm2BatchCount == 0) deferredGmm2.Flush();
                ++gmm2BatchCount;
                lastGmm2Meta = tileMeta;
            }
        } else {
            const uint64_t start = timer.TraceBegin();
            if (highUb) {
                auto midKSubmit = [&]() __aicore__ { fixConsumer.SubmitPending(); };
                auto midKComplete = [&]() __aicore__ { fixConsumer.CompleteInflight(); };
                pipeline.Dequantize(n, rows, columns, midKSubmit, midKComplete);
                if (gmm1) fixConsumer.TrackGmm1(fragment, fragmentIndex, tile);
            } else if (splitWideOutlier) {
                pipeline.Dequantize(n, rows, 256U);
                pipeline.Dequantize(n + 256U, rows, 256U);
            } else {
                pipeline.Dequantize(n, rows, columns);
            }
            timer.TraceEnd(gmm1 ? TraceEvent::Gmm1Dequant : TraceEvent::Gmm2Dequant, start, tileMeta);
        }
    }
    if constexpr (g_coreType == AIC) {
        if (gmm2BatchCount > 0) {
            deferredGmm2.ArmBatch(false, fragmentIndex, gmm2BatchCount, lastGmm2Meta);
        }
    }
    timer.End(phase);
}

__aicore__ inline ComputeBatchRange LoadComputeBatch(const Arguments& args, uint32_t index)
{
    const auto* gm = reinterpret_cast<__gm__ ComputeBatch*>(args.computeBatches) + index;
    const ComputeBatch batch{gm->fragmentBegin, gm->fragmentCount};
    return ComputeBatchFragments(batch);
}

__aicore__ inline ComputeBatchTask LoadComputeTask(const Arguments& args, uint32_t index)
{
    const auto* gm = reinterpret_cast<__gm__ ComputeBatchTask*>(args.computeTasks) + index;
    return {gm->stage, gm->batchIndex};
}

struct NoMidKernelHook {
    __aicore__ inline bool Active() const { return false; }
    __aicore__ inline void operator()() const {}
};

// AIC, paired AIV0, and (in Streaming Helper Dual-AIV mode) helper AIV1 enter this
// routine using identical host-planned expert schedule and global tile ownership.
template <class S, class TimerT, class MidHook = NoMidKernelHook, bool EnableHelperFix = false>
__aicore__ inline bool RunCubeAndPrologue(const Arguments& args, uint32_t block, TimerT& timer,
                                          MidHook&& midHook = NoMidKernelHook{},
                                          DeferredSharedGmm1Flush* deferredSharedGmm1 = nullptr,
                                          bool keepLayoutTransform = false)
{
    const bool zeroReorder = ZeroReorderActive(args);
    const uint32_t activeComm = ActiveCommWorkers<S>(args);
    const bool streamingDual = StreamingDualAivActive<S>(args);
    const bool dualAiv = streamingDual && (block >= activeComm);
    const bool hasRoutedWork = (args.config.fragmentCount > 0U && args.config.computeTaskCount > 0U);
    // Emit AIC->AIV0 BEmpty credits BEFORE constructing UrmaContinuousGmm and snapshotting route
    // tables so AIV0 immediately fills L1B[0..3] concurrently with AIC scalar setup.
    bool bEmptyAlreadySent = false;
    if constexpr (g_coreType == AIC) {
        if (hasRoutedWork) {
            for (uint16_t i = 0; i < UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources::BStages; ++i) {
                AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources::BEmpty + i);
                if (dualAiv) {
                    AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(
                        UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources::BEmpty +
                        UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources::Aiv1FlagOffset + i);
                }
            }
            bEmptyAlreadySent = true;
        }
    }
    UrmaContinuousGmm pipeline;
    RoutedCompletionProducer completion(args, block);
    RoutedGmm2OutputBackend<TimerT> gmm2Backend{args, timer};
    DeferredOutput<RoutedGmm2OutputBackend<TimerT>> deferredGmm2(gmm2Backend);
    const TileOwnerPlan ownerPlan = MakeTileOwnerPlan<S>(args, block, activeComm);
    const bool contiguousWave = ownerPlan.IsContiguousWave();
    using FixConsumerT =
        std::conditional_t<(g_coreType == AIV) && EnableHelperFix, HelperFixConsumer<S, TimerT>, EmptyFixConsumer>;
    FixConsumerT fixConsumer;
    if constexpr (g_coreType == AIV && EnableHelperFix) {
        fixConsumer.Init(args, timer, dualAiv && GetSubBlockIdx() == 1U);
    }
    const bool highUb = (g_coreType == AIV) && (GetSubBlockIdx() == 1U);
    const bool layoutAlreadySet =
        (g_coreType == AIC) && (deferredSharedGmm1 != nullptr) && deferredSharedGmm1->pending;
    bool hasWork = false;
    if (hasRoutedWork) {
        pipeline.Begin(dualAiv, highUb, layoutAlreadySet, bEmptyAlreadySent);
        hasWork = true;
    }
    // Snapshot immutable per-expert prefixes once via cached non-volatile GM reads
    // (incoming..end is 64B-aligned, pre-invalidated at entry, and L2-cached by RouteSummary).
    // expertRows[e] == compactBase[e+1] - compactBase[e] and gmm1Base[e] == groupBase[e] * kGmm1TilesPerGroup,
    // avoiding L_e strided cold cache-line misses on info->sources[e][S::kEp].
    const auto* info = reinterpret_cast<const __gm__ DeviceRouteInfo*>(args.routeInfo);
    uint32_t groupBase[S::kLocalExperts + 1U];
    uint32_t compactBase[S::kLocalExperts + 1U];
    for (uint32_t e = 0U; e <= S::kLocalExperts; ++e) {
        groupBase[e] = info->groupBase[e];
        compactBase[e] = info->compactBase[e];
    }
    constexpr uint32_t kGmm1TilesPerGroup = Gmm1ComputeTileCount<S>(kComputeTileM);
    const uint32_t kGmm2TilesPerGroup = RoutedGmm2TilesPerGroup<S>(args);
    uint64_t cumGmm1 = 0U;
    uint64_t cumGmm2 = 0U;
    bool ranMidHook = false;
    for (uint32_t step = 0U; step < args.config.computeTaskCount; ++step) {
        const auto task = LoadComputeTask(args, step);
        if constexpr (g_coreType == AIC) {
            // Execute low-L1 [0, 256 KiB) SharedGmm2 right after all Gmm1 waves complete (before the final
            // two Gmm2 waves) so SharedGmm2 runs with zero 57-AIV Reduce HBM contention and single-pass Reduce.
            if (!ranMidHook && midHook.Active() && args.config.computeTaskCount >= 4U &&
                step + 2U == args.config.computeTaskCount && task.stage == ComputeBatchStage::Gmm2 &&
                LoadComputeTask(args, step + 1U).stage == ComputeBatchStage::Gmm2) {
                deferredGmm2.Flush();
                pipeline.PauseForLowL1();
                midHook();
                pipeline.ResumeFromLowL1();
                ranMidHook = true;
            }
        }
        const auto range = LoadComputeBatch(args, task.batchIndex);
        if (range.begin == range.end) continue;
        const bool isGmm1 = task.stage == ComputeBatchStage::Gmm1;
        if constexpr (g_coreType == AIC) {
            if (!isGmm1 && deferredSharedGmm1 != nullptr && deferredSharedGmm1->pending) {
                deferredSharedGmm1->Flush(args, timer);
            }
        }
        if constexpr (g_coreType == AIV) {
            // Never hold an unconsumed GMM1 UB tile across a GMM2 stage boundary.
            if (!isGmm1) fixConsumer.Flush();
        }
        const uint32_t tilesPerGroup = isGmm1 ? kGmm1TilesPerGroup : kGmm2TilesPerGroup;
        uint32_t gFirst = range.begin;
        uint32_t gLastExcl = range.end;
        uint32_t myBegin = 0U, myEnd = 0U;
        if (contiguousWave) {
            const uint32_t waveTiles = (range.end - range.begin) * tilesPerGroup;
            uint64_t& cumTiles = isGmm1 ? cumGmm1 : cumGmm2;
            ownerPlan.SliceWave(waveTiles, task.batchIndex, cumTiles, myBegin, myEnd);
            if (myBegin >= myEnd) {
                if constexpr (g_coreType == AIC) {
                    if (isGmm1 && zeroReorder) deferredGmm2.Flush();
                }
                continue;
            }
            gFirst = range.begin + myBegin / tilesPerGroup;
            gLastExcl = range.begin + (myEnd - 1U) / tilesPerGroup + 1U;
        }
        // Locate starting expert in stack-cached groupBase (zero GM latency).
        uint32_t lo = 0U, hi = S::kLocalExperts;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1U;
            if (groupBase[mid + 1U] <= gFirst)
                lo = mid + 1U;
            else
                hi = mid;
        }
        uint32_t expert = lo;
        for (uint32_t group = gFirst; group < gLastExcl; ++group) {
            while (groupBase[expert + 1U] <= group) ++expert;
            const uint32_t groupInExpert = group - groupBase[expert];
            const uint64_t expertGmm1Base = static_cast<uint64_t>(groupBase[expert]) * kGmm1TilesPerGroup;
            const uint64_t groupTileBegin =
                isGmm1 ? (expertGmm1Base + static_cast<uint64_t>(groupInExpert) * kGmm1TilesPerGroup)
                       : (static_cast<uint64_t>(group) * kGmm2TilesPerGroup);
            uint32_t tileBegin = 0U;
            uint32_t tileEnd = tilesPerGroup;
            uint32_t tileStep = 1U;
            if (contiguousWave) {
                tileBegin = (group == gFirst) ? (myBegin % tilesPerGroup) : 0U;
                tileEnd = (group + 1U == gLastExcl) ? ((myEnd - 1U) % tilesPerGroup + 1U) : tilesPerGroup;
                tileStep = 1U;
            } else {
                tileBegin = FirstOwnedGroupTile(groupTileBegin, group, isGmm1, block, S::kCubeCores,
                                                CommunicationWorkers<S>(), tilesPerGroup);
                tileEnd = tilesPerGroup;
                tileStep = S::kCubeCores;
            }
            if (tileBegin >= tileEnd) continue;
            const uint32_t expertRowBegin = groupInExpert * kComputeTileM;
            const uint32_t rows = RouteMin(kComputeTileM, (compactBase[expert + 1U] - compactBase[expert]) - expertRowBegin);
            const Fragment fragment{expert,
                                    group,
                                    static_cast<uint64_t>(compactBase[expert]) + expertRowBegin,
                                    rows,
                                    0U,
                                    expertGmm1Base + static_cast<uint64_t>(groupInExpert) * kGmm1TilesPerGroup,
                                    static_cast<uint64_t>(group) * kGmm2TilesPerGroup};
            pipeline.SetBypassWeightL2((groupBase[expert + 1U] - groupBase[expert]) == 1U);
            RunComputeFragment<S>(args, info, block, group, fragment, expertRowBegin, tileBegin, tileEnd, tileStep,
                                  dualAiv, isGmm1, pipeline, completion, deferredGmm2, fixConsumer, zeroReorder, timer,
                                  deferredSharedGmm1);
            hasWork = true;
        }
    }
    if constexpr (g_coreType == AIV) {
        fixConsumer.Flush();
    }
    if constexpr (g_coreType == AIC) {
        if (deferredSharedGmm1 != nullptr && deferredSharedGmm1->pending) {
            deferredSharedGmm1->Flush(args, timer);
            if (!hasWork && !keepLayoutTransform) AscendC::SetMMLayoutTransform(false);
        }
        deferredGmm2.Flush();
        completion.Finish(timer);
    }
    if (hasWork) {
        pipeline.End(g_coreType == AIC, keepLayoutTransform);
        CompleteComputeContext(dualAiv);
    }
    return hasWork || layoutAlreadySet;
}

template <class S>
__aicore__ inline bool AreGroupInputsReady(const Arguments& args, const Fragment& fragment)
{
    auto cursor = RuntimeSegments<S>(args, fragment).MakeCursor();
    RowSegment segment{};
    while (cursor.Next(segment)) {
        if (segment.sourceRank == args.config.rank) {
            const uint64_t begin = static_cast<uint64_t>(segment.cv) * args.config.cvRows;
            if (begin >= args.config.selfRows) return false;
            const uint64_t remaining = args.config.selfRows - begin;
            const uint32_t rows = remaining < args.config.cvRows ? remaining : args.config.cvRows;
            if (ReadGmByPassDCache(PackReadyFlag(args, args.config.rank, segment.cv)) < static_cast<int32_t>(rows))
                return false;
            continue;
        }
        const uint64_t readySlot =
            args.symmetric + args.config.dispatchReadyOffset + segment.inputReadyIndex * kFlagBytes;
        if (!IsCvReady(readySlot, args.config.epoch, DirectQpsPerPeer<S>(args))) return false;
    }
    return true;
}

// A single worker owns a whole group's scales. Arbitrary segment row offsets
// cannot be represented safely by the MX zZ L1 copy, so gather just this small
// plane in aligned UB rows, then store compact GM rows for the original loader.
template <class S, uint32_t FixedBytes>
__aicore__ inline void GatherInputScaleImpl(const Arguments& args, const Fragment& fragment, uint32_t index,
                                            Timer& timer, uint32_t ubOffset = 128U * 1024U)
{
    const uint32_t scaleBytes = FixedBytes ? FixedBytes : S::kHidden / 32U;
    const uint32_t scaleStride = (scaleBytes + 31U) / 32U * 32U;
    GlobalTensor<uint8_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.symmetric + args.config.receiveScaleOffset));
    source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.gatheredInputScale));
    LocalTensor<uint8_t> scratch(TPosition::VECCALC, ubOffset, kComputeTileM * scaleStride);
    // H<=8192 is the public dimension contract; even with ubOffset=160KiB (Dual-AIV
    // Stage 1), the largest gathered plane ends at 224KiB, below persistent counters at 240KiB.
    static_assert(160U * 1024U + kComputeTileM * (8192U / 32U) <= kAiv1PersistentUbBase);
    const uint64_t start = timer.TraceBegin();
    SetFlag<HardEvent::S_MTE2>(EVENT_ID7);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID7);
    auto cursor = RuntimeSegments<S>(args, fragment).MakeCursor();
    RowSegment segment{};
    while (cursor.Next(segment)) {
        DataCopyPad(scratch[segment.tileRow * scaleStride], source[segment.receiveRow * S::kDispatchScaleStride],
                    {static_cast<uint16_t>(segment.rows), scaleBytes, S::kDispatchScaleStride - scaleBytes, 0U, 0U},
                    {false, 0U, 0U, 0U});
    }
    GlobalTensor<uint8_t> weights;
    LocalTensor<uint8_t> weightScratch(TPosition::VECCALC, 192U * 1024U, kComputeTileM * 32U);
    if (S::kWeightsType) {
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.gatheredRouteWeights));
        auto weightCursor = RuntimeSegments<S>(args, fragment).MakeCursor();
        RowSegment part{};
        while (weightCursor.Next(part)) {
            DataCopyPad(
                weightScratch[part.tileRow * 32U], source[part.receiveRow * S::kDispatchScaleStride + scaleStride],
                {static_cast<uint16_t>(part.rows), 4U, S::kDispatchScaleStride - 4U, 0U, 0U}, {false, 0U, 0U, 0U});
        }
    }
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID7);
    const uint64_t ringRow = ActivationRingRow(args, fragment, index);
    DataCopyPad(destination[ringRow * scaleBytes], scratch,
                {static_cast<uint16_t>(fragment.rows), scaleBytes, 0U, 0U, 0U});
    if (S::kWeightsType) {
        DataCopyPad(weights[ringRow * 32U], weightScratch, {1U, fragment.rows * 32U, 0U, 0U, 0U});
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID7);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
    WriteGmByPassDCache(ComputeFlag(args.inputScaleDone, index), 1);
    auto meta = FragmentTraceMeta(fragment, index);
    meta.bytes = static_cast<uint64_t>(fragment.rows) * (scaleBytes + (S::kWeightsType ? 4U : 0U));
    timer.TraceEnd(TraceEvent::InputScaleGather, start, meta);
}

template <class S>
__aicore__ inline void GatherInputScale(const Arguments& a, const Fragment& f, uint32_t i, Timer& t,
                                        uint32_t ubOffset = 128U * 1024U)
{
    if constexpr (S::kHidden == 3584U)
        GatherInputScaleImpl<S, 112U>(a, f, i, t, ubOffset);
    else
        GatherInputScaleImpl<S, 0U>(a, f, i, t, ubOffset);
}

template <class S>
__aicore__ inline void RunReadyActivationTile(const Arguments& args, uint32_t worker, const Fragment& fragment,
                                              uint32_t fragmentIndex, uint32_t tile, UrmaActivation& epilogue,
                                              Timer& timer, uint32_t workers = 0U)
{
    const UrmaMegaMoeImpl::BlockJobContext job{worker, workers ? workers : ActivationWorkers<S>()};
    const auto fragmentMeta = FragmentTraceMeta(fragment, fragmentIndex);
    auto addr = Gmm1Addresses<S>(args, fragment, S::kIntermediate);
    addr.activationToGmm2Flag = nullptr;
    if (args.activationRingGroups != 0U && fragmentIndex >= args.activationRingGroups) {
        const uint32_t prev = fragmentIndex - args.activationRingGroups;
        const uint32_t reqGmm2 = RoutedGmm2TilesPerGroup<S>(args);
        if (ReadGmByPassDCache(ComputeFlag(args.gmm2Done, prev)) < static_cast<int32_t>(reqGmm2)) {
            WaitComputeFlag(args.gmm2Done, prev, reqGmm2);
        }
    }
    const uint64_t ringRow = ActivationRingRow(args, fragment, fragmentIndex);
    epilogue.UpdateGlobalAddr({static_cast<int64_t>(ringRow * S::kIntermediate),
                               static_cast<int64_t>(ringRow * (S::kIntermediate / 32U)), 0, 0, 0, 0});
    auto config = UrmaRoutedGmmConfig::BuildGmm1ProblemConfig(FragmentShape<S>(args, fragment, S::kIntermediate), job,
                                                              kComputeTileM);
    const auto layouts = UrmaRoutedGmmConfig::BuildLayouts(config);
    auto gmC = Te::MakeTensor(
        Te::MakeMemPtr<Te::Location::GM>(reinterpret_cast<__gm__ bfloat16_t*>(addr.gmm1OutGlobal)), layouts.c);
    UrmaMegaMoeImpl::GmmKernel::BlockScheduler scheduler(
        {config.m, config.outputN, config.k},
        UrmaMegaMoeImpl::GmmKernel::BlockScheduler::Params{
            Te::MakeCoord(static_cast<int64_t>(kComputeTileM), static_cast<int64_t>(kGmm1LogicalTileN))});
    epilogue.UpdateNextProblem({config.m, config.outputN, config.k, 0});
    const auto coord = scheduler.GetBlockCoord(tile);
    const auto tileShape = scheduler.GetBlockShape(coord);
    const uint32_t m = Get<UrmaMegaMoeImpl::M_VALUE>(coord);
    const uint32_t n = Get<UrmaMegaMoeImpl::N_VALUE>(coord);
    const uint32_t rows = Get<UrmaMegaMoeImpl::M_VALUE>(tileShape);
    const uint32_t columns = Get<UrmaMegaMoeImpl::N_VALUE>(tileShape);
    // Only the staging copy changes to M128; ready counters stay M256.
    config.tileM = kActivationTileM;
    timer.Begin(Phase::Activation);
    for (uint32_t offset = 0U; offset < rows; offset += kActivationTileM) {
        const auto slice = ActivationSlice(m, rows, offset);
        const UrmaMegaMoeImpl::GmmKernel::BlockScheduler::BlockShape sliceShape{slice.rows, columns, config.k};
        const auto sliceMeta = ComputeTileTraceMeta(fragmentMeta, slice.rowBegin, n, slice.rows, columns);
        const uint64_t sliceStart = timer.TraceBegin();
        UrmaMegaMoeImpl::GmmKernel::Gmm1Aiv1EpilogueTileA8W4<bfloat16_t, UrmaRoutedGmmConfig::MakeLayoutC, true>(
            epilogue, gmC, addr, config, sliceShape, slice.rowBegin, n);
        timer.TraceEnd(TraceEvent::ActivationSlice, sliceStart, sliceMeta);
    }
    // The epilogue has drained all output DMA before the gather task can reuse UB.
    AtomicAdd(ComputeFlag(args.activationDone, fragmentIndex), 1);
    timer.End(Phase::Activation);
}

// Noncommunication AIV1 workers own scale gather, activation and static Pack,
// strictly in that order. The gather moves only a small aligned scale plane,
// but it publishes inputScaleDone, which gates the AIC's GMM1 for the whole
// group; leaving it behind an activation tile stalls GMM1 longer than the
// gather itself costs. Activation keeps tile granularity (one tile per turn),
// and Pack only fills the bubbles the two stages above leave unused.
// Reorder is exclusively performed by peer communication owners.
template <class S>
__aicore__ inline void RunActivation(Arguments& args, uint32_t worker, Timer& timer)
{
    const uint32_t activationWorkers = ActivationWorkers<S>();
    const uint32_t communicationWorkers = CommunicationWorkers<S>();
    uint32_t nextPackRound = kPackStartupRounds;
    PackBatch<S> earlyPack(args, timer);
    PrepareActivationRoutes<S>(args, worker, nextPackRound, earlyPack, timer);
    earlyPack.Close();  // keep the existing blocking steady Pack/scale/activation path
    timer.CoarseBegin(CoarsePhase::Activation);
    UrmaActivation epilogue;
    // Match main MegaMoE's unclamped SwiGLU. The epilogue default is zero,
    // which clamps every up value to zero and makes the entire FFN zero.
    epilogue.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(args.activation),
                   .yScaleGmAddr = reinterpret_cast<GM_ADDR>(args.activationScale),
                   .clampLimit = args.activationClamp});
    uint32_t nextGather = worker;
    uint32_t nextActivation = 0U;
    uint32_t activationTile = 0U;

    bool packFinished = false;
    bool activationPrepared = false;
    bool idle = false;
    uint64_t idleStart = 0U;
    TraceEvent idleEvent = TraceEvent::WaitGmm1;
    TraceMeta idleMeta;
    while (nextGather < args.config.fragmentCount || nextActivation < args.config.fragmentCount ||
           nextPackRound < args.config.packRoundCount) {
        bool progress = false;
        // Scale gather first: it is short, but inputScaleDone is what the AIC
        // waits on once per group before issuing GMM1. Finishing activation
        // tiles ahead of it parks GMM1 behind the activation queue.
        if (nextGather < args.config.fragmentCount) {
            const auto fragment = LoadFragment<S>(args, nextGather);
            if (AreGroupInputsReady<S>(args, fragment) && IsGatherRingSlotFree<S>(args, nextGather)) {
                if (idle) {
                    (void)idleStart;
                    idle = false;
                }
                GatherInputScale<S>(args, fragment, nextGather, timer);
                nextGather += activationWorkers;
                progress = true;
            }
        }
        // Activation second: it keeps tile granularity, one tile per turn, so a
        // freshly published GMM1 tile waits at most one gather or pack unit.
        // Skip groups without this worker's activation tile, but never skip a
        // scale gather merely because its owner has no activation in that group.
        if (!progress) {
            while (nextActivation < args.config.fragmentCount) {
                const auto fragment = LoadFragment<S>(args, nextActivation);
                const uint32_t tileCount = FragmentGmm1Tiles<S>(args, fragment);
                if (!activationPrepared) {
                    activationTile = FirstOwnedComputeTile(fragment.gmm1TileBegin, worker, activationWorkers);
                    activationPrepared = true;
                }
                if (activationTile >= tileCount) {
                    ++nextActivation;
                    activationPrepared = false;
                    continue;
                }
                if (ReadGmByPassDCache(ComputeFlag(args.gmm1Done, fragment.gmm1TileBegin + activationTile)) != 0) {
                    if (idle) {
                        (void)idleStart;
                        idle = false;
                    }
                    RunReadyActivationTile<S>(args, worker, fragment, nextActivation, activationTile, epilogue, timer);
                    activationTile += activationWorkers;
                    progress = true;
                }
                break;
            }
        }
        // Pack is the last resort: it runs only when neither of the two stages
        // above made progress in this turn.
        if (!progress && nextPackRound < args.config.packRoundCount) {
            if (idle) {
                (void)idleStart;
                idle = false;
            }
            PackOneRound<S>(args, nextPackRound, worker + communicationWorkers, S::kCubeCores, timer);
            ++nextPackRound;
            progress = true;
        }
        if (!packFinished && nextPackRound >= args.config.packRoundCount) {
            MarkPackWorkerComplete(args);
            packFinished = true;
        }
        if (!progress && (nextGather < args.config.fragmentCount || nextActivation < args.config.fragmentCount)) {
            if (!idle) {
                idleStart = 0U;
                idle = true;
                const bool waitingGather = nextGather < args.config.fragmentCount;
                const uint32_t index = waitingGather ? nextGather : nextActivation;
                idleEvent = waitingGather ? TraceEvent::WaitDispatch : TraceEvent::WaitGmm1;
                idleMeta = FragmentTraceMeta(LoadFragment<S>(args, index), index);
            }
            const uint64_t backoff = GetSystemCycle();
            while (GetSystemCycle() - backoff < 64U) {
            }
        }
    }
    if (idle) (void)idleStart;
    // Empty compute workloads and <=2 Pack rounds can skip the loop entirely.
    if (!packFinished) MarkPackWorkerComplete(args);
    timer.CoarseEnd(CoarsePhase::Activation);
}

}  // namespace MegaMoeUrma
