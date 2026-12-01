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

// The projection width follows the activation mode: SwiGLU packs gate/up into
// one N tile pair, GELU keeps a single projection.
__aicore__ inline UrmaMegaMoeImpl::GMMAddrInfo Gmm1AddressesFor(const Arguments& args, const Fragment& fragment,
                                                                uint64_t h, uint32_t intermediate, bool fp8Weights)
{
    const uint64_t factor = UrmaMegaMoeImpl::ActivationFactor(static_cast<uint8_t>(args.config.activationMode));
    const uint64_t n = static_cast<uint64_t>(intermediate) * factor;
    const uint64_t scaleH = h / 32U;
    const uint64_t expert = fragment.expert;
    UrmaMegaMoeImpl::GMMAddrInfo addr{};
    // AIV1 packs MX scale rows for both modes. It also packs FP8 input rows
    // for CATLASS's contiguous MX loader; the W4 pipeline gathers X in L1.
    const uint64_t input =
        fp8Weights ? args.gatheredInputX + fragment.rowBegin * h : args.symmetric + args.config.receiveXOffset;
    addr.aGlobal = reinterpret_cast<GM_ADDR>(input);
    addr.aScaleGlobal = reinterpret_cast<GM_ADDR>(args.gatheredInputScale + fragment.rowBegin * scaleH);
    addr.bGlobal = reinterpret_cast<GM_ADDR>(args.weight1 + expert * h * n / (fp8Weights ? 1U : 2U));
    addr.bScaleGlobal = reinterpret_cast<GM_ADDR>(args.weightScale1 + expert * scaleH * n);
    addr.gmm1OutGlobal = reinterpret_cast<GM_ADDR>((args.gmm1Output ? args.gmm1Output : args.activation) +
                                                   fragment.rowBegin * n * sizeof(bfloat16_t));
    return addr;
}

// Routed callers pass S::kIntermediate; the optional shared expert keeps its
// separately planned projection width and passes it explicitly.
template <class S>
__aicore__ inline UrmaMegaMoeImpl::GMMAddrInfo Gmm1Addresses(const Arguments& args, const Fragment& fragment,
                                                             uint32_t intermediate)
{
    return Gmm1AddressesFor(args, fragment, S::kHidden, intermediate, false);
}

// Routed MX callers read the runtime geometry and the ND FP8 weight layout.
template <bool Fp8Weights = false>
__aicore__ inline UrmaMegaMoeImpl::GMMAddrInfo Gmm1Addresses(const Arguments& args, const Fragment& fragment)
{
    return Gmm1AddressesFor(args, fragment, args.config.hidden, args.config.intermediate, Fp8Weights);
}

__aicore__ inline UrmaMegaMoeImpl::GMMAddrInfo Gmm2AddressesFor(const Arguments& args, const Fragment& fragment,
                                                                uint64_t h, uint32_t i, bool fp8Weights)
{
    const uint64_t scaleI = i / 32U;
    const uint64_t expert = fragment.expert;
    UrmaMegaMoeImpl::GMMAddrInfo addr{};
    addr.aGlobal = reinterpret_cast<GM_ADDR>(args.activation + fragment.rowBegin * i);
    addr.aScaleGlobal = reinterpret_cast<GM_ADDR>(args.activationScale + fragment.rowBegin * scaleI);
    addr.bGlobal = reinterpret_cast<GM_ADDR>(args.weight2 + expert * i * h / (fp8Weights ? 1U : 2U));
    addr.bScaleGlobal = reinterpret_cast<GM_ADDR>(args.weightScale2 + expert * scaleI * h);
    // The peer's communication AIV1 copies full rows after all group N tiles finish.
    addr.gmm2OutGlobal = reinterpret_cast<GM_ADDR>(args.gmm2Output + fragment.rowBegin * h * sizeof(bfloat16_t));
    return addr;
}

template <class S>
__aicore__ inline UrmaMegaMoeImpl::GMMAddrInfo Gmm2Addresses(const Arguments& args, const Fragment& fragment,
                                                             uint32_t intermediate)
{
    return Gmm2AddressesFor(args, fragment, S::kHidden, intermediate, false);
}

template <bool Fp8Weights = false>
__aicore__ inline UrmaMegaMoeImpl::GMMAddrInfo Gmm2Addresses(const Arguments& args, const Fragment& fragment)
{
    return Gmm2AddressesFor(args, fragment, args.config.hidden, args.config.intermediate, Fp8Weights);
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
    const int64_t factor = UrmaMegaMoeImpl::ActivationFactor(static_cast<uint8_t>(args.config.activationMode));
    return {fragment.rows, static_cast<int64_t>(intermediate) * factor, S::kHidden, factor};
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
// AIV0 has consumed the old context's final credits. The acknowledgement is
// ordered on those same MTE pipelines; it needs neither a scalar fence nor a
// full-core barrier. Only this AIC and its paired AIV0 use the context-end flag beyond the four B slots.
__aicore__ inline void CompleteComputeContext()
{
    constexpr uint16_t kContextEndFlag = UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources::ContextEnd;
    if constexpr (g_coreType == AIC) {
        CrossCoreWaitFlag<4, PIPE_MTE1>(kContextEndFlag);
    } else {
        CrossCoreSetFlag<4, PIPE_MTE3>(kContextEndFlag);
    }
}

// Routed FIX completion is owned by paired AIV1 consumers. Shared GMMs keep
// their independent completion backend and do not consume these two channels.
using UrmaContinuousGmm = ContinuousMatmul<UrmaProblemConfig>;

template <class S, class TimerT>
__aicore__ inline void RunComputeFragment(const Arguments& args, uint32_t block, uint32_t fragmentIndex,
                                          uint32_t firstTile, bool gmm1, UrmaContinuousGmm& pipeline,
                                          RoutedCompletionProducer& completion, TimerT& timer)
{
    const UrmaMegaMoeImpl::BlockJobContext job{block, S::kCubeCores};
    const Fragment fragment = LoadFragment<S>(args, fragmentIndex);
    const auto fragmentMeta = FragmentTraceMeta(fragment, fragmentIndex);
    const auto shape = FragmentShape<S>(args, fragment, S::kIntermediate);
    auto config = gmm1 ? UrmaRoutedGmmConfig::BuildGmm1ProblemConfig(shape, job, kComputeTileM)
                       : UrmaRoutedGmmConfig::BuildGmm2ProblemConfig(shape, job, kComputeTileM);
    UrmaMegaMoeImpl::GmmKernel::BlockScheduler schedule(
        {config.m, config.schedulerN, config.k},
        UrmaMegaMoeImpl::GmmKernel::BlockScheduler::Params{
            Te::MakeCoord(static_cast<int64_t>(config.tileM), static_cast<int64_t>(config.tileN))});
    if constexpr (g_coreType == AIC) {
        const uint64_t flags = gmm1 ? args.inputScaleDone : args.activationDone;
        const uint32_t expected = gmm1 ? 1U : FragmentGmm1Tiles<S>(args, fragment);
        const bool ready = ReadGmByPassDCache(ComputeFlag(flags, fragmentIndex)) >= static_cast<int32_t>(expected);
        // In particular, never retain the last GMM1 flag while blocking on
        // its activation: that would prevent the helper from making progress.
        // Earlier ready publications are progressed independently by paired AIV1.
        const uint64_t wait = 0U;
        if (!ready) WaitComputeFlag(flags, fragmentIndex, expected);
    }
    const Phase phase = gmm1 ? Phase::Gmm1 : Phase::Gmm2;
    timer.Begin(phase);
    const auto addresses = gmm1 ? Gmm1Addresses<S>(args, fragment, S::kIntermediate)
                                : Gmm2Addresses<S>(args, fragment, S::kIntermediate);
    pipeline.UpdateProblem(config, addresses, gmm1);
    ContinuousComputeRows rowIO;
    static_cast<UrmaInputRows&>(rowIO) = FragmentRowIO<S, UrmaInputRows>(args, fragment);
    rowIO.gather = gmm1;
    rowIO.storeToUb = true;
    if (!gmm1) {
        rowIO.inputX = addresses.aGlobal;
        rowIO.inputStride = S::kIntermediate;
    }
    pipeline.SetRowIO(rowIO);
    pipeline.Begin();  // Idempotent; only the invocation's first owned tile opens events.
    const uint32_t count = schedule.GetTileNum();
    for (uint32_t tile = firstTile; tile < count; tile += S::kCubeCores) {
        const auto coord = schedule.GetBlockCoord(tile);
        const auto tileShape = schedule.GetBlockShape(coord);
        const uint32_t m = Get<UrmaMegaMoeImpl::M_VALUE>(coord);
        const uint32_t n = Get<UrmaMegaMoeImpl::N_VALUE>(coord);
        const uint32_t rows = Get<UrmaMegaMoeImpl::M_VALUE>(tileShape);
        const uint32_t columns = Get<UrmaMegaMoeImpl::N_VALUE>(tileShape);
        const auto tileMeta = ComputeTileTraceMeta(fragmentMeta, m, n, rows, columns);
        if constexpr (g_coreType == AIC) {
            completion.Acquire();
            const uint64_t start = timer.TraceBegin();
            pipeline.Compute(m, n, rows, columns);
            const uint64_t end = timer.TraceBegin();
            // Enqueue actual FIX completion, then announce issue. Scalar does
            // not wait for the output. Trace writeback must not delay issue.
            completion.Commit();
            if (end != 0U) {
                timer.WriteTrace(gmm1 ? TraceEvent::Gmm1Tile : TraceEvent::Gmm2Tile, start, end, tileMeta);
            }
        } else {
            const uint64_t start = timer.TraceBegin();
            pipeline.Dequantize(n, rows, columns);
            timer.TraceEnd(gmm1 ? TraceEvent::Gmm1Dequant : TraceEvent::Gmm2Dequant, start, tileMeta);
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

template <class TimerT>
__aicore__ inline void RunRoutedMxCompute(const Arguments& args, uint32_t block, TimerT& timer)
{
    RoutedMxMatmul pipeline;
    RoutedCompletionProducer completion(args, block);
    OwnedRouteTileCursor tiles(args, block);
    RoutedCompletionItem item;
    while (tiles.Next(item)) {
        const auto& fragment = item.fragment;
        if (item.gmm1)
            WaitComputeFlag(args.inputScaleDone, item.group, 1U);
        else
            WaitComputeFlag(args.activationDone, item.group, Gmm1ComputeTileCount(fragment.rows, args.config));
        const uint32_t k = item.gmm1 ? args.config.hidden : args.config.intermediate;
        const auto columns = GetMxRoutedTileColumns(args.config, item.gmm1, item.tile);
        const auto addresses = item.gmm1 ? Gmm1Addresses<true>(args, fragment) : Gmm2Addresses<true>(args, fragment);
        const auto meta = ComputeTileTraceMeta(FragmentTraceMeta(fragment, item.group), 0U, columns.logicalColumn,
                                               fragment.rows, columns.logicalColumns);
        const auto phase = item.gmm1 ? Phase::Gmm1 : Phase::Gmm2;
        timer.Begin(phase);
        completion.Acquire();
        const auto start = timer.TraceBegin();
        pipeline.Compute(addresses, fragment.rows, columns.weightWidth, k, columns.weightColumn, columns.weightColumns);
        const auto end = timer.TraceBegin();
        completion.Commit();
        if (end != 0U) {
            timer.WriteTrace(item.gmm1 ? TraceEvent::Gmm1Tile : TraceEvent::Gmm2Tile, start, end, meta);
        }
        timer.End(phase);
    }
    completion.Finish(timer);
}

// Only an AIC and its paired AIV0 enter this routine. They use the identical
// host-planned expert schedule and global tile ownership. SwiGLU remains
// independent; the GMM1 M-group window covers earlier activation latency.
template <class S, class TimerT>
__aicore__ inline void RunCubeAndPrologue(const Arguments& args, uint32_t block, TimerT& timer)
{
    if (args.config.fp8Weights) {
        // The AIC loads native FP8 weights directly. AIV0 can proceed to Reduce.
        if constexpr (g_coreType == AIC) RunRoutedMxCompute(args, block, timer);
        return;
    }
    UrmaContinuousGmm pipeline;
    RoutedCompletionProducer completion(args, block);
    bool hasWork = false;
    for (uint32_t step = 0U; step < args.config.computeTaskCount; ++step) {
        const auto task = LoadComputeTask(args, step);
        const auto range = LoadComputeBatch(args, task.batchIndex);
        if (range.begin == range.end) continue;
        const auto first = LoadFragment<S>(args, range.begin);
        const bool isGmm1 = task.stage == ComputeBatchStage::Gmm1;
        const uint64_t tileBegin = isGmm1 ? first.gmm1TileBegin : first.gmm2TileBegin;
        const uint32_t tilesPerGroup = isGmm1 ? FragmentGmm1Tiles<S>(args, first) : FragmentGmm2Tiles<S>(args, first);
        const uint64_t tileLimit = static_cast<uint64_t>(range.end - range.begin) * tilesPerGroup;
        // Jump directly between this core's groups before loading their GM
        // descriptors or building matmul configs. AIC/AIV0 keep identical
        // tile order and close the context on their last owned group.
        for (uint64_t tile = FirstOwnedComputeTile(tileBegin, RoutedOwnerResidue(isGmm1, block), S::kCubeCores);
             tile < tileLimit;) {
            const auto owned = OwnedComputeGroupAt(tile, tilesPerGroup, S::kCubeCores);
            const uint64_t nextTile = tile + static_cast<uint64_t>(owned.tileCount) * S::kCubeCores;
            const uint32_t fragmentIndex = range.begin + owned.group;
            RunComputeFragment<S>(args, block, fragmentIndex, owned.firstTile, isGmm1, pipeline, completion, timer);
            hasWork = true;
            tile = nextTile;
        }
    }
    if constexpr (g_coreType == AIC) completion.Finish(timer);
    if (hasWork) {
        pipeline.End(g_coreType == AIC);
        CompleteComputeContext();
    }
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
        auto* ready = reinterpret_cast<__gm__ uint64_t*>(args.symmetric + args.config.dispatchReadyOffset +
                                                         segment.inputReadyIndex * kFlagBytes);
        if (ReadGmByPassDCache(ready) != args.config.epoch) return false;
    }
    return true;
}

template <class S>
__aicore__ inline void GatherMxInput(const Arguments& args, const Fragment& fragment)
{
    // FIX may own low 128KiB while this worker gathers. Temporarily use the
    // scale-gather range and finish each copy before reusing it or gathering scales.
    constexpr uint32_t scratchBytes = 64U * 1024U;
    constexpr uint32_t scratchOffset = ActivationUbContract::inputEnd;
    static_assert(scratchOffset + scratchBytes <= WindowGeluUb::tableOffset);
    LocalTensor<uint8_t> scratch(TPosition::VECCALC, scratchOffset, scratchBytes);
    GlobalTensor<uint8_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.symmetric + args.config.receiveXOffset));
    source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.gatheredInputX));
    const uint32_t width = args.config.hidden;
    const uint32_t rowsPerCopy = scratchBytes / width;
    auto cursor = RuntimeSegments<S>(args, fragment).MakeCursor();
    RowSegment segment{};
    while (cursor.Next(segment)) {
        for (uint32_t first = 0; first < segment.rows; first += rowsPerCopy) {
            const uint32_t remaining = segment.rows - first;
            const uint32_t rows = remaining < rowsPerCopy ? remaining : rowsPerCopy;
            const uint32_t bytes = rows * width;
            DataCopy(scratch, source[(segment.receiveRow + first) * width], bytes);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(destination[(fragment.rowBegin + segment.tileRow + first) * width], scratch, bytes);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

// A single worker owns a whole group's scales. Arbitrary segment row offsets
// cannot be represented safely by the MX zZ L1 copy, so gather just this small
// plane in aligned UB rows, then store compact GM rows for the original loader.
template <class S, uint32_t FixedBytes>
__aicore__ inline void GatherInputScaleImpl(const Arguments& args, const Fragment& fragment, uint32_t index,
                                            Timer& timer)
{
    const uint32_t scaleBytes = FixedBytes ? FixedBytes : S::kHidden / 32U;
    const uint32_t scaleStride = (scaleBytes + 31U) / 32U * 32U;
    GlobalTensor<uint8_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.symmetric + args.config.receiveScaleOffset));
    source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.gatheredInputScale));
    LocalTensor<uint8_t> scratch(TPosition::VECCALC, 128U * 1024U, kComputeTileM * scaleStride);
    // H<=8192 is the public dimension contract; the largest gathered plane
    // ends at192KiB, below the persistent counters at240KiB.
    static_assert(128U * 1024U + kComputeTileM * (8192U / 32U) <= kAiv1PersistentUbBase);
    const uint64_t start = timer.TraceBegin();
    if (args.config.fp8Weights) GatherMxInput<S>(args, fragment);
    auto cursor = RuntimeSegments<S>(args, fragment).MakeCursor();
    RowSegment segment{};
    while (cursor.Next(segment)) {
        DataCopyPad(scratch[segment.tileRow * scaleStride], source[segment.receiveRow * S::kDispatchScaleStride],
                    {static_cast<uint16_t>(segment.rows), scaleBytes, S::kDispatchScaleStride - scaleBytes, 0U, 0U},
                    {false, 0U, 0U, 0U});
    }
    GlobalTensor<uint8_t> weights;
    // The H4096 window lookup owns [192,224) KiB throughout the cooperative loop.
    const uint32_t weightsOffset = args.geluLookupWords ? WindowGeluUb::gatherWeightOffset : 192U * 1024U;
    LocalTensor<uint8_t> weightScratch(TPosition::VECCALC, weightsOffset, kComputeTileM * 32U);
    if (S::kWeightsType) {
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.gatheredRouteWeights));
        auto weightCursor = RuntimeSegments<S>(args, fragment).MakeCursor();
        RowSegment part{};
        while (weightCursor.Next(part)) {
            DataCopyPad(weightScratch[part.tileRow * 32U],
                        source[part.receiveRow * S::kDispatchScaleStride + scaleStride],
                        {static_cast<uint16_t>(part.rows), 4U, S::kDispatchScaleStride - 4U, 0U, 0U},
                        {false, 0U, 0U, 0U});
        }
    }
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopyPad(destination[fragment.rowBegin * scaleBytes], scratch,
                {static_cast<uint16_t>(fragment.rows), scaleBytes, 0U, 0U, 0U});
    if (S::kWeightsType) {
        DataCopyPad(weights[fragment.rowBegin * 32U], weightScratch,
                    {1U, fragment.rows * 32U, 0U, 0U, 0U});
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WriteGmByPassDCache(ComputeFlag(args.inputScaleDone, index), 1);
    auto meta = FragmentTraceMeta(fragment, index);
    meta.bytes = static_cast<uint64_t>(fragment.rows) * (scaleBytes + (S::kWeightsType ? 4U : 0U) +
                                                         (args.config.fp8Weights ? args.config.hidden : 0U));
    timer.TraceEnd(TraceEvent::InputScaleGather, start, meta);
}

template <class S>
__aicore__ inline void GatherInputScale(const Arguments& a, const Fragment& f, uint32_t i, Timer& t)
{
    if constexpr (S::kHidden == 3584U)
        GatherInputScaleImpl<S, 112U>(a, f, i, t);
    else
        GatherInputScaleImpl<S, 0U>(a, f, i, t);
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
    epilogue.UpdateGlobalAddr({static_cast<int64_t>(fragment.rowBegin * S::kIntermediate),
                               static_cast<int64_t>(fragment.rowBegin * (S::kIntermediate / 32U)), 0, 0, 0, 0});
    auto config = UrmaRoutedGmmConfig::BuildGmm1ProblemConfig(FragmentShape<S>(args, fragment, S::kIntermediate), job,
                                                              kComputeTileM);
    const auto layouts = UrmaRoutedGmmConfig::BuildLayouts(config);
    auto gmC = Te::MakeTensor(
        Te::MakeMemPtr<Te::Location::GM>(reinterpret_cast<__gm__ bfloat16_t*>(addr.gmm1OutGlobal)), layouts.c);
    UrmaMegaMoeImpl::GmmKernel::BlockScheduler scheduler(
        {config.m, config.outputN, config.k},
        UrmaMegaMoeImpl::GmmKernel::BlockScheduler::Params{
            Te::MakeCoord(static_cast<int64_t>(kComputeTileM), static_cast<int64_t>(Gmm1LogicalTileN(args.config)))});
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
                   .clampLimit = args.activationClamp,
                   .actMode = static_cast<uint8_t>(args.config.activationMode)});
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
            if (AreGroupInputsReady<S>(args, fragment)) {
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

namespace MegaMoeUrma {

// FIX writes an ND M256 x [gate128, up128] BF16 matrix to the paired AIV1's
// low128KiB mailbox. SwiGLU uses the interleaved half-width layout; single-projection
// GELU uses the full-width layout, whose quant/scratch area extends above the mailbox.
// The caller must have consumed real FIX full and must NOT return UB empty
// until Run() returns (its final activation/scale MTE3 stores are complete).
class UbRoutedActivation {
    using Op = UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, 256U, 256U, false, true, true>;
    using WeightedOp = UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, 256U, 256U, true, true, true>;
    using GeluOp = UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, 256U, 256U, false, false, true>;
    using WeightedGeluOp = UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, 256U, 256U, true, false, true>;
    using LookupGeluOp = UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t,
        WindowGeluUb::rows, kComputeTileN, true, false, true>;
    static_assert(kPackUbBase + kPackUbBytes <= WindowGeluUb::tableOffset);
    static_assert(WindowGeluUb::tableOffset + WindowGeluUb::tableBytes <= kMteScratchOffset);
    static_assert(WindowGeluUb::tableOffset + WindowGeluUb::tableBytes <= kRoceScratchOffset);
    static constexpr uint32_t kGeluWeightUbOffset = 208U * 1024U;
    static_assert(128U * 1024U + 256U * 32U <= kAiv1PersistentUbBase);
    static_assert(kGeluWeightUbOffset + 256U * 32U <= kAiv1PersistentUbBase);
    static constexpr auto offsets =
        UrmaMegaMoeImpl::Detail::BuildActivationMxQuantUbOffsets<bfloat16_t, 256U, 256U, true>();
    static constexpr auto geluOffsets =
        UrmaMegaMoeImpl::Detail::BuildActivationMxQuantUbOffsets<bfloat16_t, 256U, 256U, false>();
    static_assert(offsets.firstInputElementCapacity * sizeof(bfloat16_t) == 128U * 1024U);
    static_assert(offsets.reciprocalScaleOffsetBytes + offsets.scaleElementCapacity * sizeof(uint16_t) <= 128U * 1024U);
    static_assert(geluOffsets.firstInputElementCapacity * sizeof(bfloat16_t) == 128U * 1024U);
    static_assert(geluOffsets.reciprocalScaleOffsetBytes + geluOffsets.scaleElementCapacity * sizeof(uint16_t) <=
                  kGeluWeightUbOffset);

public:
    __aicore__ static inline uint32_t Columns(const Arguments& a)
    {
        return UrmaMegaMoeImpl::ActivationFactor(static_cast<uint8_t>(a.config.activationMode)) == 1U ? 256U : 128U;
    }
    template <class S>
    __aicore__ inline void Init(const Arguments& a)
    {
        const bool singleProjection =
            UrmaMegaMoeImpl::ActivationFactor(static_cast<uint8_t>(a.config.activationMode)) == 1U;
        if (singleProjection) {
            if (a.geluLookupWords) {
                lookupGelu_.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(a.activation),
                                  .yScaleGmAddr = reinterpret_cast<GM_ADDR>(a.activationScale),
                                  .actMode = static_cast<uint8_t>(a.config.activationMode),
                                  .ubOffsetBytes = WindowGeluUb::epilogueBase,
                                  .topkWeightUbOffsetBytes = WindowGeluUb::weightOffset - WindowGeluUb::epilogueBase,
                                  .topkWeightIndex = 0U});
                lookupGelu_.LoadWindowGeluTable(a.geluLookup, a.geluLookupWords);
                lookupGelu_.UpdateNextProblem({0, a.config.intermediate, 0, 0});
                return;
            }
            if (a.config.topkWeightsType) {
                weightedGelu_.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(a.activation),
                                    .yScaleGmAddr = reinterpret_cast<GM_ADDR>(a.activationScale),
                                    .clampLimit = a.activationClamp,
                                    .actMode = static_cast<uint8_t>(a.config.activationMode),
                                    .ubOffsetBytes = 0U,
                                    .topkWeightUbOffsetBytes = kGeluWeightUbOffset,
                                    .topkWeightIndex = 0U});
                weightedGelu_.UpdateNextProblem({0, a.config.intermediate, 0, 0});
            } else {
                gelu_.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(a.activation),
                            .yScaleGmAddr = reinterpret_cast<GM_ADDR>(a.activationScale),
                            .clampLimit = a.activationClamp,
                            .actMode = static_cast<uint8_t>(a.config.activationMode),
                            .ubOffsetBytes = 0U});
                gelu_.UpdateNextProblem({0, a.config.intermediate, 0, 0});
            }
            return;
        }
        if (a.config.topkWeightsType) {
            weighted_.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(a.activation),
                            .yScaleGmAddr = reinterpret_cast<GM_ADDR>(a.activationScale),
                            .clampLimit = a.activationClamp,
                            .actMode = static_cast<uint8_t>(a.config.activationMode),
                            .ubOffsetBytes = 0U,
                            .topkWeightUbOffsetBytes = 128U * 1024U,
                            .topkWeightIndex = 0U});
            weighted_.UpdateNextProblem({0, a.config.intermediate, 0, 0});
            return;
        }
        op_.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(a.activation),
                  .yScaleGmAddr = reinterpret_cast<GM_ADDR>(a.activationScale),
                  .clampLimit = a.activationClamp,
                  .actMode = static_cast<uint8_t>(a.config.activationMode),
                  .ubOffsetBytes = 0U});
        op_.UpdateNextProblem({0, S::kIntermediate, 0, 0});
    }

    template <class S, class TimerT>
    __aicore__ inline void Run(const Arguments& a, const Fragment& f, uint32_t group, uint32_t tile, TimerT& timer)
    {
        const bool singleProjection =
            UrmaMegaMoeImpl::ActivationFactor(static_cast<uint8_t>(a.config.activationMode)) == 1U;
        if (singleProjection) {
            if (a.geluLookupWords) RunImpl<true, true>(a, f, group, tile, timer, lookupGelu_);
            else if (a.config.topkWeightsType) RunImpl<true>(a, f, group, tile, timer, weightedGelu_);
            else RunImpl<false>(a, f, group, tile, timer, gelu_);
            return;
        }
        if (a.config.topkWeightsType) RunImpl<true>(a, f, group, tile, timer, weighted_);
        else RunImpl<false>(a, f, group, tile, timer, op_);
    }

private:
    template <bool Early, bool Lookup = false, class TimerT, class ActivationOp>
    __aicore__ inline void RunImpl(const Arguments& a, const Fragment& f, uint32_t group,
                                    uint32_t tile, TimerT& timer, ActivationOp& op)
    {
        const uint32_t columns = Columns(a);
        const uint32_t n = tile * columns;
        // I is256-aligned, so fused N128 or single-projection N256 tasks have no partial tail.
        // Only the M tail changes; each UB input row remains256 BF16 elements.
        op.UpdateGlobalAddr({static_cast<int64_t>(f.rowBegin * a.config.intermediate),
                              static_cast<int64_t>(f.rowBegin * (a.config.intermediate / 32U)), 0, 0, 0, 0});
        auto meta = ComputeTileTraceMeta(FragmentTraceMeta(f, group), 0U, n, f.rows, columns);
        timer.Begin(Phase::Activation);
        const auto start = timer.TraceBegin();
        constexpr uint32_t batch = Lookup ? WindowGeluUb::rows : kComputeTileM;
        for (uint32_t first = 0; first < f.rows; first += batch) {
            const uint32_t rows = f.rows - first < batch ? f.rows - first : batch;
            if constexpr (Lookup) op.SelectGeluMailboxRows(first);
            if constexpr (Early) {
                AscendC::GlobalTensor<float> weights;
                weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.gatheredRouteWeights));
                auto ub = op.GetTopkWeightTensor();
                AscendC::DataCopy(ub, weights[(f.rowBegin + first) * 8U], rows * 8U);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
            AscendC::SetCtrlSpr<60, 60>(0);
            const auto outputOffset = static_cast<int64_t>(first) * a.config.intermediate + n;
            op({rows, columns, 0, 0}, {outputOffset, outputOffset / 32U, 0, 0, 0, 0}, 0U);
            if constexpr (!Lookup) break;
        }
        // operator() retains the existing SeparateSigmoid FP32 sequence,
        // BF16 rounding and MX groups. It drains both output DMA planes.
        AscendC::AtomicAdd(ComputeFlag(a.activationDone, group), 1);
        timer.TraceEnd(TraceEvent::ActivationSlice, start, meta);
        timer.End(Phase::Activation);
    }

private:
    Op op_;
    WeightedOp weighted_;
    GeluOp gelu_;
    WeightedGeluOp weightedGelu_;
    LookupGeluOp lookupGelu_;
};
}  // namespace MegaMoeUrma
