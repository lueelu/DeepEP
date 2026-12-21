// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_route_views.hpp"
#include "kernel_operator.h"
#include "kernels/mega_moe_urma/common/mega_moe_compute_contract.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#include <type_traits>

// Return-row dependencies, Reduce pipeline and token scanning.

namespace MegaMoeUrma {

// All 28 steady Pack owners publish this existing counter only after Close().
// S1 also counts 28 startup-only AIV0 owners (no startup join). No producer
// waits for Reduce, so consumers may wait here without delaying a producer.
template <class S>
__aicore__ inline void WaitPackInverseReady(const Arguments& args)
{
    using namespace AscendC;
    auto* done = reinterpret_cast<__gm__ int32_t*>(args.localFlags + kLocalFlagPackDone * kFlagBytes);
    while (ReadGmByPassDCache(done) != static_cast<int32_t>(args.sharedExperts ? S::kVectorCores : S::kCubeCores)) {
        const uint64_t start = GetSystemCycle();
        while (GetSystemCycle() - start < 200U) {
        }
    }
    // Acquire the Pack completion publication before loading inverse entries.
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
}

constexpr uint64_t kReduceMaskedDependency = ~uint64_t{0};

// Single-pass Reduce metadata initialization in low UB before the data pipeline
// submits any token. Mask normalization (setting inverse[i] = -1 for topk_idx == -1,
// i.e. unsigned expert >= S::kExperts) is unconditional so stale reduceIndex values
// from prior epochs are never read; building per-route dependencies is optional
// (skipped when allInputsReady is already true). Each route slot stays distinct,
// including repeated expert choices for one token.
template <class S>
__aicore__ inline void PrepareReduceMetadata(const Arguments& args, uint64_t firstRoute, uint32_t routes,
                                             AscendC::LocalTensor<int64_t>& inverse,
                                             AscendC::LocalTensor<uint64_t>& dependencies,
                                             bool buildDependencies = true)
{
    using namespace AscendC;
    GlobalTensor<uint8_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.topkIds));
    LocalTensor<uint8_t> raw(TPosition::VECCALC, 0U, routes * args.topkIdBytes);
    DataCopyPad(raw, ids[firstRoute * args.topkIdBytes], {1U, routes * args.topkIdBytes, 0U, 0U, 0U},
                {false, 0U, 0U, 0U});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    auto words = raw.ReinterpretCast<uint32_t>();
    const auto* info = reinterpret_cast<const __gm__ DeviceRouteInfo*>(args.routeInfo);
    const uint32_t wordStride = args.topkIdBytes / sizeof(uint32_t);
    for (uint32_t i = 0U; i < routes; ++i) {
        const uint32_t expert = words.GetValue(i * wordStride);
        if (expert >= S::kExperts) {
            inverse.SetValue(i, int64_t{-1});
            if (buildDependencies) dependencies.SetValue(i, kReduceMaskedDependency);
            continue;
        }
        if (buildDependencies) {
            const uint32_t peer = expert / S::kLocalExperts;
            const uint64_t row = static_cast<uint64_t>(inverse.GetValue(i));
            // Unitflag self is protected by the final Reorder CV, not AIC GMM2.
            const uint64_t peerRow = row - info->outgoing[peer * S::kLocalExperts];
            const uint64_t dependency = uint64_t(peer) * args.config.maxPeerChunks + peerRow / args.config.cvRows;
            dependencies.SetValue(i, dependency);
        }
    }
}

}  // namespace MegaMoeUrma

namespace MegaMoeUrma {

// H3584/K8, at most BS8192 over at least 41 reducers. Every worker keeps all of its
// metadata resident so a late token cannot block another metadata batch.
struct ReduceUbContract {
    static constexpr uint32_t hidden = 3584U;
    static constexpr uint32_t topk = 8U;
    static constexpr uint32_t inputs = 6U;
    static constexpr uint32_t outputs = 2U;
    static constexpr uint32_t readyGateEvent = 6U;
    static constexpr uint32_t sharedEvent = 7U;
    static constexpr uint32_t maxTokens = (8192U + kReduceWorkers - 1U) / kReduceWorkers;
    static constexpr uint32_t maxRoutes = maxTokens * topk;
    static constexpr uint32_t maxRemoteDependencies = kWorld * 512U;
    // Conservative bound across EP4/8/16: at most 16*8192*8 received rows
    // and kMaxLocalExperts experts, each contributing one partial M256 group.
    static constexpr uint32_t maxSelfDependencies = kWorld * 8192U * topk / kComputeTileM + kMaxLocalExperts;
    static constexpr uint32_t bf16RowBytes = hidden * sizeof(uint16_t);
    static constexpr uint32_t fp32RowBytes = hidden * sizeof(float);
    static constexpr uint32_t inputBf16Offset = 0U;
    static constexpr uint32_t inputFp32Offset = inputs * bf16RowBytes;
    static constexpr uint32_t accumulatorOffset = inputFp32Offset + inputs * fp32RowBytes;
    static constexpr uint32_t outputOffset = accumulatorOffset + fp32RowBytes;
    static constexpr uint32_t inverseOffset = outputOffset + outputs * bf16RowBytes;
    static constexpr uint32_t weightsOffset = inverseOffset + maxRoutes * sizeof(int64_t);
    static constexpr uint32_t dependenciesOffset = weightsOffset + maxRoutes * sizeof(float);
    static constexpr uint32_t remoteCacheOffset = dependenciesOffset + maxRoutes * sizeof(uint64_t);
    static constexpr uint32_t remoteCacheBytes = (maxRemoteDependencies + 255U) / 256U * 32U;
    static constexpr uint32_t selfCacheOffset = remoteCacheOffset + remoteCacheBytes;
    static constexpr uint32_t selfCacheBytes = (maxSelfDependencies + 255U) / 256U * 32U;
    static constexpr uint32_t issuedOffset = selfCacheOffset + selfCacheBytes;
    static constexpr uint32_t issuedBytes = (maxTokens + 255U) / 256U * 32U;
    static constexpr uint32_t routeRingOffset = issuedOffset + issuedBytes;
    static constexpr uint32_t routeRingBytes = (inputs * sizeof(uint32_t) + 31U) / 32U * 32U;
    static constexpr uint32_t end = routeRingOffset + routeRingBytes;
};
static_assert(ReduceUbContract::maxTokens == 200U && ReduceUbContract::end == 191328U);
static_assert(ReduceUbContract::end <= kRequiredUbBytes);
static_assert(ReduceUbContract::inputFp32Offset % 32U == 0U && ReduceUbContract::accumulatorOffset % 32U == 0U &&
              ReduceUbContract::outputOffset % 32U == 0U && ReduceUbContract::inverseOffset % 32U == 0U &&
              ReduceUbContract::weightsOffset % 32U == 0U && ReduceUbContract::dependenciesOffset % 32U == 0U &&
              ReduceUbContract::remoteCacheOffset % 32U == 0U && ReduceUbContract::selfCacheOffset % 32U == 0U &&
              ReduceUbContract::issuedOffset % 32U == 0U && ReduceUbContract::routeRingOffset % 32U == 0U);

template <class S>
__aicore__ inline bool AllReduceInputsReady(const Arguments& args)
{
    auto* flag =
        reinterpret_cast<__gm__ int32_t*>(args.localFlags + static_cast<uint64_t>(kLocalFlagIncomingDone) * kFlagBytes);
    return AscendC::ReadGmByPassDCache(flag) == static_cast<int32_t>(S::kEp);
}

__aicore__ inline bool ReduceBitSet(AscendC::LocalTensor<uint32_t>& bits, uint32_t index)
{
    return (bits.GetValue(index / 32U) & (uint32_t{1} << (index % 32U))) != 0U;
}

__aicore__ inline void SetReduceBit(AscendC::LocalTensor<uint32_t>& bits, uint32_t index)
{
    const uint32_t word = index / 32U;
    bits.SetValue(word, bits.GetValue(word) | (uint32_t{1} << (index % 32U)));
}

// Never wait inside a token probe. A false dependency immediately returns to
// the scanner. Only positive observations are cached, for this invocation.
template <class S>
__aicore__ inline bool TryReduceToken(const Arguments& args, AscendC::LocalTensor<uint64_t>& dependencies,
                                      AscendC::LocalTensor<uint32_t>& remoteCache,
                                      AscendC::LocalTensor<uint32_t>& selfCache, uint32_t firstRoute)
{
    using namespace AscendC;
    constexpr uint32_t expectedSelfTiles = (ReduceUbContract::hidden + kComputeTileN - 1U) / kComputeTileN;
    for (uint32_t slot = 0U; slot < ReduceUbContract::topk; ++slot) {
        const uint64_t dependency = dependencies.GetValue(firstRoute + slot);
        if (dependency == kReduceMaskedDependency) continue;
        const bool self = (dependency & kReduceSelfDependency) != 0U;
        const uint32_t index = static_cast<uint32_t>(dependency & ~kReduceSelfDependency);
        auto& cache = self ? selfCache : remoteCache;
        if (ReduceBitSet(cache, index)) continue;
        bool ready;
        if (self) {
            auto* flag = reinterpret_cast<__gm__ int32_t*>(args.gmm2Done + static_cast<uint64_t>(index) * kFlagBytes);
            ready = ReadGmByPassDCache(flag) >= static_cast<int32_t>(expectedSelfTiles);
        } else {
            const uint64_t flagSlot =
                args.symmetric + args.config.combineReadyOffset + static_cast<uint64_t>(index) * kFlagBytes;
            ready = IsCvReady(flagSlot, args.config.epoch, DirectQpsPerPeer<S>(args));
        }
        if (!ready) return false;
        SetReduceBit(cache, index);
    }
    return true;
}

__aicore__ inline void GateReduceInputs()
{
    using namespace AscendC;
    // Acquire newly observed readiness before any payload read. The credit
    // returns before the reads, protecting gate reuse without draining DMA.
    const auto gate = static_cast<TEventID>(ReduceUbContract::readyGateEvent);
    WaitFlag<HardEvent::MTE2_S>(gate);
    SetFlag<HardEvent::S_MTE2>(gate);
    WaitFlag<HardEvent::S_MTE2>(gate);
    SetFlag<HardEvent::MTE2_S>(gate);
}

// One local stream of routes in actual admission order. The six-item ring is
// slot metadata, not a queue waiting for a batch of ready tokens to accumulate.
// Consumer commands are submitted before reusing a full slot; no token switch
// resets events or drains any hardware engine.
template <typename Element, class S>
class ReduceRoutePipeline {
public:
    __aicore__ inline void Init(const Arguments& args, uint64_t firstToken)
    {
        using namespace AscendC;
        firstToken_ = firstToken;
        applyRouteWeight_ = S::kWeightsType == 0U;
        returned_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(args.symmetric + args.config.returnYOffset));
        returned_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(args.output));
        inputs_ = LocalTensor<Element>(TPosition::VECCALC, Ub::inputBf16Offset, Ub::inputs * Ub::hidden);
        terms_ = LocalTensor<float>(TPosition::VECCALC, Ub::inputFp32Offset, Ub::inputs * Ub::hidden);
        accumulator_ = LocalTensor<float>(TPosition::VECCALC, Ub::accumulatorOffset, Ub::hidden);
        outputs_ = LocalTensor<Element>(TPosition::VECCALC, Ub::outputOffset, Ub::outputs * Ub::hidden);
        inverse_ = LocalTensor<int64_t>(TPosition::VECCALC, Ub::inverseOffset, Ub::maxRoutes);
        weights_ = LocalTensor<float>(TPosition::VECCALC, Ub::weightsOffset, Ub::maxRoutes);
        routes_ = LocalTensor<uint32_t>(TPosition::VECCALC, Ub::routeRingOffset, Ub::inputs);
        for (uint32_t slot = 0U; slot < Ub::inputs; ++slot) {
            SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
        }
        for (uint32_t slot = 0U; slot < Ub::outputs; ++slot) {
            SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
        }
        SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(Ub::readyGateEvent));
    }

    __aicore__ inline bool HasPending() const
    {
        return consumed_ != submitted_;
    }

    // Called immediately when a token passes the readiness probe.
    __aicore__ inline void SubmitToken(uint32_t token)
    {
        using namespace AscendC;
        for (uint32_t topk = 0U; topk < Ub::topk; ++topk) {
            if (submitted_ - consumed_ == Ub::inputs) ConsumeOne();
            const uint32_t route = token * Ub::topk + topk;
            const uint32_t slot = submitted_ % Ub::inputs;
            const auto event = static_cast<TEventID>(slot);
            const int64_t rawRow = inverse_.GetValue(route);
            WaitFlag<HardEvent::V_MTE2>(event);
            if (rawRow >= 0) {
                routes_.SetValue(slot, route);
                DataCopy(inputs_[slot * Ub::hidden], returned_[static_cast<uint64_t>(rawRow) * Ub::hidden], Ub::hidden);
            } else {
                routes_.SetValue(slot, route | (uint32_t{1} << 31U));
            }
            SetFlag<HardEvent::MTE2_V>(event);
            ++submitted_;
        }
    }

    __aicore__ inline void ConsumeOne()
    {
        using namespace AscendC;
        const uint32_t slot = consumed_ % Ub::inputs;
        const auto event = static_cast<TEventID>(slot);
        const uint32_t rawRoute = routes_.GetValue(slot);
        const bool masked = (rawRoute & (uint32_t{1} << 31U)) != 0U;
        const uint32_t route = rawRoute & ~(uint32_t{1} << 31U);
        const uint32_t topk = route % Ub::topk;
        const float weight = applyRouteWeight_ ? weights_.GetValue(route) : 1.0F;
        LocalTensor<Element> input = inputs_[slot * Ub::hidden];
        LocalTensor<float> term = terms_[slot * Ub::hidden];
        WaitFlag<HardEvent::MTE2_V>(event);
        if (masked) {
            if (topk == 0U) {
                Duplicate<float>(accumulator_, 0.0F, Ub::hidden);
            }
        } else {
            Cast(term, input, RoundMode::CAST_NONE, Ub::hidden);
            PipeBarrier<PIPE_V>();
            if (topk == 0U) {
                Muls(accumulator_, term, weight, Ub::hidden);
            } else {
                Muls(term, term, weight, Ub::hidden);
                PipeBarrier<PIPE_V>();
                Add(accumulator_, accumulator_, term, Ub::hidden);
            }
        }
        SetFlag<HardEvent::V_MTE2>(event);
        if (topk == Ub::topk - 1U) {
            const uint32_t outputSlot = (consumed_ / Ub::topk) % Ub::outputs;
            const auto outputEvent = static_cast<TEventID>(outputSlot);
            LocalTensor<Element> result = outputs_[outputSlot * Ub::hidden];
            WaitFlag<HardEvent::MTE3_V>(outputEvent);
            PipeBarrier<PIPE_V>();
            Cast(result, accumulator_, RoundMode::CAST_RINT, Ub::hidden);
            SetFlag<HardEvent::V_MTE3>(outputEvent);
            WaitFlag<HardEvent::V_MTE3>(outputEvent);
            DataCopy(output_[(firstToken_ + route / Ub::topk) * Ub::hidden], result, Ub::hidden);
            SetFlag<HardEvent::MTE3_V>(outputEvent);
        }
        ++consumed_;
    }

    __aicore__ inline void SubmitPendingCompute()
    {
        while (HasPending()) ConsumeOne();
    }

    __aicore__ inline void Finish()
    {
        using namespace AscendC;
        SubmitPendingCompute();
        WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(Ub::readyGateEvent));
        for (uint32_t slot = 0U; slot < Ub::inputs; ++slot) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
        }
        for (uint32_t slot = 0U; slot < Ub::outputs; ++slot) {
            WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    using Ub = ReduceUbContract;
    uint64_t firstToken_ = 0U;
    bool applyRouteWeight_ = true;
    uint32_t submitted_ = 0U;
    uint32_t consumed_ = 0U;
    AscendC::GlobalTensor<Element> returned_, output_;
    AscendC::LocalTensor<Element> inputs_, outputs_;
    AscendC::LocalTensor<float> terms_, accumulator_, weights_;
    AscendC::LocalTensor<int64_t> inverse_;
    AscendC::LocalTensor<uint32_t> routes_;
};

template <class S, typename TraceSink>
__aicore__ inline void Reduce(const Arguments& args, uint32_t worker, TraceSink& timer)
{
    using namespace AscendC;
    using Ub = ReduceUbContract;
    static_assert(S::kHidden == Ub::hidden && S::kTopK == Ub::topk, "legacy Reduce is H3584/TopK8 only");
    const uint32_t owned = static_cast<uint32_t>(ReduceOwnedRows<S>(args.config.bs, worker));
    if (owned == 0U) return;
    const uint64_t reduceStart = timer.TraceBegin();
    const uint64_t firstToken = ReduceRowBegin<S>(args.config.bs, worker);
    const uint64_t firstRoute = firstToken * Ub::topk;
    GlobalTensor<int64_t> inverse;
    GlobalTensor<float> weights;
    inverse.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(args.reduceIndex));
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args.weights));
    LocalTensor<int64_t> inverseUb(TPosition::VECCALC, Ub::inverseOffset, Ub::maxRoutes);
    LocalTensor<float> weightsUb(TPosition::VECCALC, Ub::weightsOffset, Ub::maxRoutes);
    LocalTensor<uint64_t> dependenciesUb(TPosition::VECCALC, Ub::dependenciesOffset, Ub::maxRoutes);
    LocalTensor<uint32_t> remoteCache(TPosition::VECCALC, Ub::remoteCacheOffset, Ub::remoteCacheBytes / 4U);
    LocalTensor<uint32_t> selfCache(TPosition::VECCALC, Ub::selfCacheOffset, Ub::selfCacheBytes / 4U);
    LocalTensor<uint32_t> issued(TPosition::VECCALC, Ub::issuedOffset, Ub::issuedBytes / 4U);
    ReduceRoutePipeline<bfloat16_t, S> pipeline;
    pipeline.Init(args, firstToken);
    bool allInputsReady = AllReduceInputsReady<S>(args);
    if (allInputsReady) GateReduceInputs();
    WaitPackInverseReady<S>(args);
    DataCopy(inverseUb, inverse[firstRoute], owned * Ub::topk);
    DataCopy(weightsUb, weights[firstRoute], owned * Ub::topk);

    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    PrepareReduceMetadata<S>(args, firstRoute, owned * Ub::topk, inverseUb, dependenciesUb, !allInputsReady);
    for (uint32_t word = 0U; word < Ub::issuedBytes / 4U; ++word) issued.SetValue(word, 0U);
    if (!allInputsReady) {
        for (uint32_t word = 0U; word < Ub::remoteCacheBytes / 4U; ++word) remoteCache.SetValue(word, 0U);
        for (uint32_t word = 0U; word < Ub::selfCacheBytes / 4U; ++word) selfCache.SetValue(word, 0U);
    }

    uint32_t admitted = 0U;
    uint32_t probes = 0U;
    while (admitted != owned) {
        bool progress = false;
        for (uint32_t token = 0U; token < owned; ++token) {
            if (ReduceBitSet(issued, token)) continue;
            if (!allInputsReady) {
                if (probes != 0U && (probes & 7U) == 0U) {
                    allInputsReady = AllReduceInputsReady<S>(args);
                    if (allInputsReady) GateReduceInputs();
                }
                ++probes;
            }
            if (!allInputsReady && !TryReduceToken<S>(args, dependenciesUb, remoteCache, selfCache, token * Ub::topk)) {
                // Keep prior ready tokens moving while inspecting other work.
                if (pipeline.HasPending()) pipeline.ConsumeOne();
                continue;
            }
            if (!allInputsReady) GateReduceInputs();
            SetReduceBit(issued, token);
            pipeline.SubmitToken(token);
            ++admitted;
            progress = true;
        }
        // Submit the remaining V/output commands even without another ready
        // token. This is not an engine drain and does not reset any slot.
        pipeline.SubmitPendingCompute();
        if (!progress && admitted != owned) {
            const uint64_t start = GetSystemCycle();
            while (GetSystemCycle() - start < 200U) {
            }
        }
    }
    pipeline.Finish();
    TraceMeta meta;
    meta.row = firstToken;
    meta.rows = owned;
    meta.bytes = static_cast<uint64_t>(owned) * Ub::bf16RowBytes;
    timer.TraceEnd(TraceEvent::Reduce, reduceStart, meta);
}

}  // namespace MegaMoeUrma

namespace MegaMoeUrma::GenericReduce {

__simd_callee__ inline void UnpackBf16ToFp32(vector_float& v0, vector_float& v1, vector_bfloat16_t zero_bf16,
                                             vector_bfloat16_t val)
{
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, val);
}

template <typename MaskT>
__simd_callee__ inline void AccumulateSharedBf16(vector_float& sum0, vector_float& sum1,
                                                 __ubuf__ bfloat16_t* shared_ptr, vector_bfloat16_t zero_bf16,
                                                 MaskT mask_b32)
{
    vector_bfloat16_t val;
    vector_float v0, v1;
    asc_loadalign(val, shared_ptr);
    UnpackBf16ToFp32(v0, v1, zero_bf16, val);
    asc_add(sum0, sum0, v0, mask_b32);
    asc_add(sum1, sum1, v1, mask_b32);
}

template <typename MaskT>
__simd_callee__ inline void StoreFp32PairAsBf16(__ubuf__ bfloat16_t*& out_ptr, vector_float sum0, vector_float sum1,
                                                MaskT mask_b32)
{
    constexpr uint32_t kHalfVec = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t) / 2U;
    vector_bfloat16_t out0, out1;
    asc_float2bfloat16_rn(out0, sum0, mask_b32, ASC_POSITION_EVEN);
    asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_ptr), reinterpret_cast<vector_float&>(out0), mask_b32);
    out_ptr += kHalfVec;
    asc_float2bfloat16_rn(out1, sum1, mask_b32, ASC_POSITION_EVEN);
    asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_ptr), reinterpret_cast<vector_float&>(out1), mask_b32);
    out_ptr += kHalfVec;
}

// Register-fused BF16->FP32->BF16 reduction VF: zero intermediate FP32 UB buffer,
// in-place BF16 overwrite into row 0 of buf, allowing full H=4096 2-stage ping-pong.
template <uint32_t TopK, bool FuseShared, bool ApplyWeight>
__simd_vf__ inline void ReduceTokenVF(__ubuf__ bfloat16_t* buf, __ubuf__ const float* weights, uint32_t cols,
                                      uint32_t stride)
{
    constexpr uint32_t kVec = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, static_cast<bfloat16_t>(0.0f));
    float w[TopK];
    if constexpr (ApplyWeight) {
#pragma unroll
        for (uint32_t r = 0U; r < TopK; ++r) w[r] = weights[r];
    }
    auto* out_ptr = buf;
    for (uint32_t c = 0U; c < cols; c += kVec) {
        vector_float sum0, sum1;
        auto* in_ptr = buf + c;
#pragma unroll
        for (uint32_t r = 0U; r < TopK; ++r) {
            vector_bfloat16_t val;
            vector_float v0, v1;
            asc_loadalign_postupdate(val, in_ptr, stride);
            UnpackBf16ToFp32(v0, v1, zero_bf16, val);
            if constexpr (ApplyWeight) {
                if (r == 0U) {
                    asc_mul_scalar(sum0, v0, w[0], mask_b32);
                    asc_mul_scalar(sum1, v1, w[0], mask_b32);
                } else {
                    asc_mul_scalar(v0, v0, w[r], mask_b32);
                    asc_mul_scalar(v1, v1, w[r], mask_b32);
                    asc_add(sum0, sum0, v0, mask_b32);
                    asc_add(sum1, sum1, v1, mask_b32);
                }
            } else {
                if (r == 0U) {
                    sum0 = v0;
                    sum1 = v1;
                } else {
                    asc_add(sum0, sum0, v0, mask_b32);
                    asc_add(sum1, sum1, v1, mask_b32);
                }
            }
        }
        if constexpr (FuseShared) {
            AccumulateSharedBf16(sum0, sum1, in_ptr, zero_bf16, mask_b32);
        }
        StoreFp32PairAsBf16(out_ptr, sum0, sum1, mask_b32);
    }
}

// Masked variant of ReduceTokenVF for tokens with one or more topk_idx == -1 slots.
template <uint32_t TopK, bool FuseShared, bool ApplyWeight>
__simd_vf__ inline void ReduceTokenMaskedVF(__ubuf__ bfloat16_t* buf, __ubuf__ const float* weights,
                                            uint32_t activeMask, uint32_t cols, uint32_t stride)
{
    constexpr uint32_t kVec = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, static_cast<bfloat16_t>(0.0f));
    float w[TopK];
    if constexpr (ApplyWeight) {
#pragma unroll
        for (uint32_t r = 0U; r < TopK; ++r) w[r] = weights[r];
    }
    auto* out_ptr = buf;
    for (uint32_t c = 0U; c < cols; c += kVec) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
#pragma unroll
        for (uint32_t r = 0U; r < TopK; ++r) {
            if ((activeMask & (1U << r)) == 0U) continue;
            vector_bfloat16_t val;
            vector_float v0, v1;
            asc_loadalign(val, buf + r * stride + c);
            UnpackBf16ToFp32(v0, v1, zero_bf16, val);
            if constexpr (ApplyWeight) {
                asc_mul_scalar(v0, v0, w[r], mask_b32);
                asc_mul_scalar(v1, v1, w[r], mask_b32);
            }
            asc_add(sum0, sum0, v0, mask_b32);
            asc_add(sum1, sum1, v1, mask_b32);
        }
        if constexpr (FuseShared) {
            AccumulateSharedBf16(sum0, sum1, buf + TopK * stride + c, zero_bf16, mask_b32);
        }
        StoreFp32PairAsBf16(out_ptr, sum0, sum1, mask_b32);
    }
}

// Fast 2-row BF16 + BF16 -> FP32 -> BF16 add for tokens whose Routed-8 sum was
// already pre-reduced into output[globalToken] while waiting for SharedGmm2.
__simd_vf__ inline void AddSharedOnlyVF(__ubuf__ bfloat16_t* buf, uint32_t cols, uint32_t stride)
{
    constexpr uint32_t kVec = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, static_cast<bfloat16_t>(0.0f));
    auto* out_ptr = buf;
    for (uint32_t c = 0U; c < cols; c += kVec) {
        vector_bfloat16_t val;
        vector_float sum0, sum1;
        asc_loadalign(val, buf + c);
        UnpackBf16ToFp32(sum0, sum1, zero_bf16, val);
        AccumulateSharedBf16(sum0, sum1, buf + stride + c, zero_bf16, mask_b32);
        StoreFp32PairAsBf16(out_ptr, sum0, sum1, mask_b32);
    }
}

// Metadata placed at the tail of UB so [0, payloadEnd) is contiguous for 2-stage
// ping-pong BF16 staging (and temporary topkId scratch during PrepareReduceMetadata).
struct ReduceUbContract {
    static constexpr uint32_t topk = 8U;
    static constexpr uint32_t readyGateEvent = 6U;
    static constexpr uint32_t maxTokens = (kMaxTokensPerRank + kReduceWorkers - 1U) / kReduceWorkers;
    static constexpr uint32_t maxRoutes = maxTokens * topk;
    static constexpr uint32_t maxRemoteDependencies = kWorld * kMaxPeerChunks;
    static constexpr uint32_t maxSelfDependencies =
        kWorld * kMaxTokensPerRank * topk / kComputeTileM + kMaxLocalExperts;
    static constexpr uint32_t inverseBytes = maxRoutes * sizeof(int64_t);
    static constexpr uint32_t weightsBytes = maxRoutes * sizeof(float);
    static constexpr uint32_t dependenciesBytes = maxRoutes * sizeof(uint64_t);
    static constexpr uint32_t remoteCacheBytes = (maxRemoteDependencies + 255U) / 256U * 32U;
    static constexpr uint32_t selfCacheBytes = (maxSelfDependencies + 255U) / 256U * 32U;
    static constexpr uint32_t issuedBytes = (maxTokens + 255U) / 256U * 32U;
    static constexpr uint32_t preReducedBytes = (maxTokens + 255U) / 256U * 32U;
    static constexpr uint32_t metaTotalBytes = inverseBytes + weightsBytes + dependenciesBytes + remoteCacheBytes +
                                               selfCacheBytes + issuedBytes + preReducedBytes;
    static constexpr uint32_t metaBase = ((kRequiredUbBytes - metaTotalBytes) / 256U) * 256U;
    static constexpr uint32_t inverseOffset = metaBase;
    static constexpr uint32_t weightsOffset = inverseOffset + inverseBytes;
    static constexpr uint32_t dependenciesOffset = weightsOffset + weightsBytes;
    static constexpr uint32_t remoteCacheOffset = dependenciesOffset + dependenciesBytes;
    static constexpr uint32_t selfCacheOffset = remoteCacheOffset + remoteCacheBytes;
    static constexpr uint32_t issuedOffset = selfCacheOffset + selfCacheBytes;
    static constexpr uint32_t preReducedOffset = issuedOffset + issuedBytes;
    static constexpr uint32_t payloadCapacityBytes = metaBase;
};
static_assert(ReduceUbContract::maxTokens == 400U);
static_assert(ReduceUbContract::preReducedOffset + ReduceUbContract::preReducedBytes <= kRequiredUbBytes);
static_assert(ReduceUbContract::payloadCapacityBytes >= 147456U);  // >= 2 * 9 * 4096 * 2B

template <class S>
__aicore__ inline bool GenericAllReduceInputsReady(const Arguments& args)
{
    auto* flag =
        reinterpret_cast<__gm__ int32_t*>(args.localFlags + static_cast<uint64_t>(kLocalFlagIncomingDone) * kFlagBytes);
    return AscendC::ReadGmByPassDCache(flag) == static_cast<int32_t>(S::kEp);
}

__aicore__ inline bool GenericReduceBitSet(AscendC::LocalTensor<uint32_t>& bits, uint32_t index)
{
    return (bits.GetValue(index / 32U) & (uint32_t{1} << (index % 32U))) != 0U;
}

__aicore__ inline void GenericSetReduceBit(AscendC::LocalTensor<uint32_t>& bits, uint32_t index)
{
    const uint32_t word = index / 32U;
    bits.SetValue(word, bits.GetValue(word) | (uint32_t{1} << (index % 32U)));
}

template <class S, uint32_t TopK>
__aicore__ inline bool GenericTryReduceToken(const Arguments& args, AscendC::LocalTensor<uint64_t>& dependencies,
                                             AscendC::LocalTensor<uint32_t>& remoteCache,
                                             AscendC::LocalTensor<uint32_t>& selfCache, uint32_t firstRoute,
                                             bool& newlyObserved)
{
    using namespace AscendC;
    const uint32_t expectedSelfTiles = RoutedGmm2TilesPerGroup<S>(args);
    for (uint32_t slot = 0U; slot < TopK; ++slot) {
        const uint64_t dependency = dependencies.GetValue(firstRoute + slot);
        if (dependency == kReduceMaskedDependency) continue;
        const bool self = (dependency & kReduceSelfDependency) != 0U;
        const uint32_t index = static_cast<uint32_t>(dependency & ~kReduceSelfDependency);
        auto& cache = self ? selfCache : remoteCache;
        if (GenericReduceBitSet(cache, index)) continue;
        bool ready;
        if (self) {
            auto* flag = reinterpret_cast<__gm__ int32_t*>(args.gmm2Done + static_cast<uint64_t>(index) * kFlagBytes);
            ready = ReadGmByPassDCache(flag) >= static_cast<int32_t>(expectedSelfTiles);
        } else {
            const uint64_t flagSlot =
                args.symmetric + args.config.combineReadyOffset + static_cast<uint64_t>(index) * kFlagBytes;
            ready = IsCvReady(flagSlot, args.config.epoch, DirectQpsPerPeer<S>(args));
        }
        if (!ready) return false;
        newlyObserved = true;
        GenericSetReduceBit(cache, index);
    }
    return true;
}

__aicore__ inline void GenericGateReduceInputs()
{
    using namespace AscendC;
    const auto gate = static_cast<TEventID>(ReduceUbContract::readyGateEvent);
    WaitFlag<HardEvent::MTE2_S>(gate);
    SetFlag<HardEvent::S_MTE2>(gate);
    WaitFlag<HardEvent::S_MTE2>(gate);
    SetFlag<HardEvent::MTE2_S>(gate);
}

__aicore__ inline uint64_t GenericGlobalTokenOf(uint32_t localTok, uint32_t fullGroupTokens, uint32_t groupSpan,
                                                uint32_t worker, uint64_t tailFirst)
{
    if (localTok < fullGroupTokens) {
        const uint32_t g = localTok >> 2U;
        const uint32_t rem = localTok & 3U;
        return static_cast<uint64_t>(g) * groupSpan + static_cast<uint64_t>(worker) * 4U + rem;
    }
    return tailFirst + (localTok - fullGroupTokens);
}

template <typename Element, class S, bool FuseShared = false, uint32_t TopK = S::kTopK>
class ReduceRoutePipeline {
public:
    using Ub = ReduceUbContract;
    static constexpr uint32_t kNumRows = TopK + (FuseShared ? 1U : 0U);
    static constexpr uint32_t kMaxChunkCols =
        ((Ub::payloadCapacityBytes / (2U * kNumRows * sizeof(Element))) / 128U) * 128U;
    static constexpr uint32_t kChunkCols = S::kHidden <= kMaxChunkCols ? S::kHidden : kMaxChunkCols;
    static constexpr uint32_t kStageElems = kNumRows * kChunkCols;
    static constexpr uint32_t kStageBytes = kStageElems * sizeof(Element);
    static_assert(kChunkCols >= 128U && (kChunkCols % 128U) == 0U);
    static_assert(2U * kStageBytes <= Ub::payloadCapacityBytes);

    __aicore__ inline void Init(const Arguments& args, uint64_t firstToken, uint32_t, uint32_t)
    {
        using namespace AscendC;
        firstToken_ = firstToken;
        stride_ = S::kHidden;
        returned_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(args.symmetric + args.config.returnYOffset));
        returned_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        gmm2Out_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(args.gmm2Output));
        gmm2Out_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(args.output));
        if constexpr (FuseShared) {
            sharedOut_.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(args.sharedOutput));
        }
        stage0_ = LocalTensor<Element>(TPosition::VECCALC, 0U, kStageElems);
        stage1_ = LocalTensor<Element>(TPosition::VECCALC, kStageBytes, kStageElems);
        inverse_ = LocalTensor<int64_t>(TPosition::VECCALC, Ub::inverseOffset, Ub::maxRoutes);
        weights_ = LocalTensor<float>(TPosition::VECCALC, Ub::weightsOffset, Ub::maxRoutes);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(Ub::readyGateEvent));
    }

    static constexpr uint32_t kModeFull = 0U;
    static constexpr uint32_t kModeRoutedOnly = 1U;
    static constexpr uint32_t kModeAddShared = 2U;
    // Bit 62 tags self rows read directly from expert-major args.gmm2Output (Zero-Reorder).
    // Bit 63 remains 0 so rawRow >= 0 still distinguishes valid routes from -1 masked routes.
    static constexpr int64_t kSelfGmm2TagBit = int64_t{1} << 62U;
    static constexpr int64_t kSelfGmm2RowMask = kSelfGmm2TagBit - 1;

    __aicore__ inline bool HasPending() const
    {
        return pending_;
    }

    __aicore__ inline void SubmitToken(uint32_t token, uint64_t globalToken, uint32_t mode = kModeFull)
    {
        using namespace AscendC;
        if constexpr (FuseShared) {
            if (mode == kModeAddShared && hasUnfencedPreReduceWrite_) {
                if (pending_) ConsumeOne();
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                hasUnfencedPreReduceWrite_ = false;
            }
        }
        for (uint32_t col = 0U; col < S::kHidden; col += kChunkCols) {
            const uint32_t cols = S::kHidden - col < kChunkCols ? S::kHidden - col : kChunkCols;
            const uint32_t stage = nextStage_;
            nextStage_ ^= 1U;
            const auto ev = static_cast<TEventID>(stage);
            LocalTensor<Element>& buf = stage == 0U ? stage0_ : stage1_;
            WaitFlag<HardEvent::MTE3_MTE2>(ev);
            uint32_t activeMask = 0U;
            if constexpr (FuseShared) {
                if (mode == kModeAddShared) {
                    DataCopy(buf[0], output_[globalToken * stride_ + col], cols);
                    DataCopy(buf[kChunkCols], sharedOut_[globalToken * stride_ + col], cols);
                    SetFlag<HardEvent::MTE2_V>(ev);
                    if (pending_) ConsumeOne();
                    pending_ = true;
                    pendingStage_ = stage;
                    pendingToken_ = token;
                    pendingGlobalToken_ = globalToken;
                    pendingCol_ = col;
                    pendingCols_ = cols;
                    pendingMask_ = 0U;
                    pendingMode_ = mode;
                    continue;
                }
            }
            for (uint32_t topk = 0U; topk < TopK; ++topk) {
                const uint32_t route = token * TopK + topk;
                const int64_t rawRow = inverse_.GetValue(route);
                if (rawRow >= 0) {
                    activeMask |= (uint32_t{1} << topk);
                    if ((rawRow & kSelfGmm2TagBit) != 0) {
                        const uint64_t gmm2Row = static_cast<uint64_t>(rawRow & kSelfGmm2RowMask);
                        DataCopy(buf[topk * kChunkCols], gmm2Out_[gmm2Row * stride_ + col], cols);
                    } else {
                        DataCopy(buf[topk * kChunkCols], returned_[static_cast<uint64_t>(rawRow) * stride_ + col],
                                 cols);
                    }
                }
            }
            if constexpr (FuseShared) {
                if (mode == kModeFull) {
                    DataCopy(buf[TopK * kChunkCols], sharedOut_[globalToken * stride_ + col], cols);
                }
            }
            SetFlag<HardEvent::MTE2_V>(ev);
            if (pending_) ConsumeOne();
            pending_ = true;
            pendingStage_ = stage;
            pendingToken_ = token;
            pendingGlobalToken_ = globalToken;
            pendingCol_ = col;
            pendingCols_ = cols;
            pendingMask_ = activeMask;
            pendingMode_ = mode;
        }
    }

    __aicore__ inline void ConsumeOne()
    {
        using namespace AscendC;
        if (!pending_) return;
        const auto ev = static_cast<TEventID>(pendingStage_);
        LocalTensor<Element>& buf = pendingStage_ == 0U ? stage0_ : stage1_;
        WaitFlag<HardEvent::MTE2_V>(ev);
        auto* bufPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(buf.GetPhyAddr());
        auto* wPtr = reinterpret_cast<__ubuf__ const float*>(weights_.GetPhyAddr()) + pendingToken_ * TopK;
        constexpr uint32_t kFullMask = (uint32_t{1} << TopK) - 1U;
        if constexpr (FuseShared) {
            if (pendingMode_ == kModeAddShared) {
                asc_vf_call<AddSharedOnlyVF>(bufPtr, pendingCols_, kChunkCols);
            } else if (pendingMode_ == kModeRoutedOnly) {
                if (pendingMask_ == kFullMask) {
                    asc_vf_call<ReduceTokenVF<TopK, false, S::kWeightsType == 0U>>(bufPtr, wPtr, pendingCols_,
                                                                                   kChunkCols);
                } else {
                    asc_vf_call<ReduceTokenMaskedVF<TopK, false, S::kWeightsType == 0U>>(bufPtr, wPtr, pendingMask_,
                                                                                         pendingCols_, kChunkCols);
                }
                hasUnfencedPreReduceWrite_ = true;
            } else {
                if (pendingMask_ == kFullMask) {
                    asc_vf_call<ReduceTokenVF<TopK, true, S::kWeightsType == 0U>>(bufPtr, wPtr, pendingCols_,
                                                                                  kChunkCols);
                } else {
                    asc_vf_call<ReduceTokenMaskedVF<TopK, true, S::kWeightsType == 0U>>(bufPtr, wPtr, pendingMask_,
                                                                                        pendingCols_, kChunkCols);
                }
            }
        } else {
            if (pendingMask_ == kFullMask) {
                asc_vf_call<ReduceTokenVF<TopK, false, S::kWeightsType == 0U>>(bufPtr, wPtr, pendingCols_, kChunkCols);
            } else {
                asc_vf_call<ReduceTokenMaskedVF<TopK, false, S::kWeightsType == 0U>>(bufPtr, wPtr, pendingMask_,
                                                                                     pendingCols_, kChunkCols);
            }
        }
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopy(output_[pendingGlobalToken_ * stride_ + pendingCol_], buf[0], pendingCols_);
        SetFlag<HardEvent::MTE3_MTE2>(ev);
        pending_ = false;
    }

    __aicore__ inline void SubmitPendingCompute()
    {
        if (pending_) ConsumeOne();
    }

    __aicore__ inline void Finish(bool finalBarrier = true)
    {
        using namespace AscendC;
        SubmitPendingCompute();
        WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(Ub::readyGateEvent));
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        if (finalBarrier) PipeBarrier<PIPE_ALL>();
    }

private:
    uint64_t firstToken_ = 0U;
    uint32_t stride_ = 0U;
    uint32_t nextStage_ = 0U;
    bool pending_ = false;
    uint32_t pendingStage_ = 0U;
    uint32_t pendingToken_ = 0U;
    uint64_t pendingGlobalToken_ = 0U;
    uint32_t pendingCol_ = 0U;
    uint32_t pendingCols_ = 0U;
    uint32_t pendingMask_ = 0U;
    uint32_t pendingMode_ = 0U;
    bool hasUnfencedPreReduceWrite_ = false;
    AscendC::GlobalTensor<Element> returned_;
    AscendC::GlobalTensor<Element> gmm2Out_;
    AscendC::GlobalTensor<Element> output_;
    AscendC::GlobalTensor<Element> sharedOut_;
    AscendC::LocalTensor<Element> stage0_, stage1_;
    AscendC::LocalTensor<int64_t> inverse_;
    AscendC::LocalTensor<float> weights_;
};

template <class S, bool FuseShared, typename TraceSink, class Observer>
__aicore__ inline void ReduceColumns(const Arguments& args, uint32_t worker, uint32_t workers, uint32_t column,
                                     TraceSink& timer, Observer& observer, uint64_t& sharedReadyMask,
                                     uint32_t lateWorkers = 0U)
{
    constexpr uint32_t TopK = S::kTopK;
    using namespace AscendC;
    using Ub = ReduceUbContract;
    // Partition each M256 SharedGmm2 group cleanly across all reducers (exact spread <= 1 per
    // group AND globally) so no worker gets skewed into the last SharedGmm2 group. When AIV1
    // helpers finish Activation one full GMM2 wave ahead of late AIV0 dequant workers
    // (lateWorkers > 0), assign 2:1 weight to early AIV1 vs late AIV0 so AIV0's post-GMM2
    // critical tail shrinks by ~33%.
    constexpr uint32_t kMaxGroups = (kMaxTokensPerRank + 255U) / 256U;
    static_assert(kMaxGroups <= 64U);
    uint16_t groupGlobalStart[kMaxGroups];
    uint16_t groupLocalStart[kMaxGroups];
    uint16_t groupLocalCount[kMaxGroups];
    uint32_t numSlices = 0U;
    uint32_t owned = 0U;
    if constexpr (FuseShared) {
        const uint32_t numGroups = (args.config.bs + 255U) / 256U;
        const uint32_t earlyWorkers = (lateWorkers > 0U && lateWorkers < workers) ? (workers - lateWorkers) : 0U;
        const uint32_t totalW = lateWorkers + 2U * earlyWorkers;
        const bool useWeighted =
            (earlyWorkers > 0U) &&
            (static_cast<uint64_t>(args.config.bs) * 2ULL + static_cast<uint64_t>(numGroups) * totalW <=
             static_cast<uint64_t>(Ub::maxTokens) * totalW);
        for (uint32_t g = 0U; g < numGroups; ++g) {
            const uint32_t gBase = g * 256U;
            const uint32_t gRows = (args.config.bs - gBase < 256U) ? (args.config.bs - gBase) : 256U;
            uint32_t lo = 0U, cnt = 0U;
            // Weight early AIV1 2:1 on early groups (g < numGroups - 1) where AIV1 has a ~55us
            // pre-reduction head start, but split the FINAL SharedGmm2 group 1:1 uniformly across
            // all reducers since both AIV0 and AIV1 wait together for the final group's SharedGmm2.
            const bool groupWeighted = useWeighted && (g + 1U < numGroups);
            if (groupWeighted) {
                const uint32_t lateRows = (gRows * lateWorkers) / totalW;
                const uint32_t earlyRows = gRows - lateRows;
                if (worker < lateWorkers) {
                    const uint32_t q = lateRows / lateWorkers;
                    const uint32_t r = lateRows % lateWorkers;
                    const uint32_t rot = (worker + g * r) % lateWorkers;
                    lo = rot * q + (rot < r ? rot : r);
                    cnt = q + (rot < r ? 1U : 0U);
                } else {
                    const uint32_t ew = worker - lateWorkers;
                    const uint32_t q = earlyRows / earlyWorkers;
                    const uint32_t r = earlyRows % earlyWorkers;
                    const uint32_t rot = (ew + g * r) % earlyWorkers;
                    lo = lateRows + rot * q + (rot < r ? rot : r);
                    cnt = q + (rot < r ? 1U : 0U);
                }
            } else {
                const uint32_t q = gRows / workers;
                const uint32_t r = gRows % workers;
                const uint32_t rot = (worker + g * r) % workers;
                lo = rot * q + (rot < r ? rot : r);
                cnt = q + (rot < r ? 1U : 0U);
            }
            if (cnt > 0U) {
                groupGlobalStart[numSlices] = static_cast<uint16_t>(gBase + lo);
                groupLocalStart[numSlices] = static_cast<uint16_t>(owned);
                groupLocalCount[numSlices] = static_cast<uint16_t>(cnt);
                owned += cnt;
                ++numSlices;
            }
        }
    } else {
        const uint32_t q = args.config.bs / workers;
        const uint32_t r = args.config.bs % workers;
        const uint32_t cnt = q + (worker < r ? 1U : 0U);
        if (cnt > 0U) {
            groupGlobalStart[0] = static_cast<uint16_t>(worker * q + (worker < r ? worker : r));
            groupLocalStart[0] = 0U;
            groupLocalCount[0] = static_cast<uint16_t>(cnt);
            owned = cnt;
            numSlices = 1U;
        }
    }
    if (owned == 0U) return;
    const uint64_t reduceStart = timer.TraceBegin();
    const uint64_t firstToken = groupGlobalStart[0];
    GlobalTensor<int64_t> inverse;
    GlobalTensor<float> weights;
    inverse.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(args.reduceIndex));
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args.weights));
    LocalTensor<int64_t> inverseUb(TPosition::VECCALC, Ub::inverseOffset, Ub::maxRoutes);
    LocalTensor<float> weightsUb(TPosition::VECCALC, Ub::weightsOffset, Ub::maxRoutes);
    LocalTensor<uint64_t> dependenciesUb(TPosition::VECCALC, Ub::dependenciesOffset, Ub::maxRoutes);
    LocalTensor<uint32_t> remoteCache(TPosition::VECCALC, Ub::remoteCacheOffset, Ub::remoteCacheBytes / 4U);
    LocalTensor<uint32_t> selfCache(TPosition::VECCALC, Ub::selfCacheOffset, Ub::selfCacheBytes / 4U);
    LocalTensor<uint32_t> issued(TPosition::VECCALC, Ub::issuedOffset, Ub::issuedBytes / 4U);
    LocalTensor<uint32_t> preReduced(TPosition::VECCALC, Ub::preReducedOffset, Ub::preReducedBytes / 4U);
    using PipelineT = ReduceRoutePipeline<bfloat16_t, S, FuseShared, TopK>;
    PipelineT pipeline;
    pipeline.Init(args, firstToken, column, S::kHidden);
    bool allInputsReady = GenericAllReduceInputsReady<S>(args);
    if (allInputsReady) GenericGateReduceInputs();
    static_assert(TopK >= 1U && TopK <= ReduceUbContract::topk);
    if (column == 0U) {
        WaitPackInverseReady<S>(args);
        GlobalTensor<uint8_t> ids;
        ids.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(args.topkIds));
        // Stage all per-group metadata slices into 32B-aligned transient scratch in [0, payloadCapacityBytes)
        // with one single MTE2_S fence (handles any odd slice count or odd TopK cleanly).
        uint32_t invOff[kMaxGroups];
        uint32_t wOff[kMaxGroups];
        uint32_t idOff[kMaxGroups];
        uint32_t scratchCursor = 0U;
        for (uint32_t s = 0U; s < numSlices; ++s) {
            const uint32_t routes = static_cast<uint32_t>(groupLocalCount[s]) * TopK;
            const uint64_t gRoute = static_cast<uint64_t>(groupGlobalStart[s]) * TopK;
            const uint32_t invBytes = routes * 8U;
            const uint32_t wBytes = routes * 4U;
            const uint32_t idBytes = routes * args.topkIdBytes;
            invOff[s] = scratchCursor;
            scratchCursor += ((invBytes + 31U) & ~31U);
            wOff[s] = scratchCursor;
            scratchCursor += ((wBytes + 31U) & ~31U);
            idOff[s] = scratchCursor;
            scratchCursor += ((idBytes + 31U) & ~31U);
            LocalTensor<int64_t> tmpInv(TPosition::VECCALC, invOff[s], routes);
            LocalTensor<float> tmpW(TPosition::VECCALC, wOff[s], routes);
            LocalTensor<uint8_t> tmpIds(TPosition::VECCALC, idOff[s], idBytes);
            DataCopyPad(tmpInv, inverse[gRoute], {1U, invBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
            DataCopyPad(tmpW, weights[gRoute], {1U, wBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0.0F});
            DataCopyPad(tmpIds, ids[gRoute * args.topkIdBytes], {1U, idBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const auto* info = reinterpret_cast<const __gm__ DeviceRouteInfo*>(args.routeInfo);
        const uint32_t wordStride = args.topkIdBytes / sizeof(uint32_t);
        const uint32_t cvRows = args.config.cvRows;
        const bool cvPow2 = (cvRows != 0U) && ((cvRows & (cvRows - 1U)) == 0U);
        uint32_t cvShift = 0U;
        if (cvPow2) {
            uint32_t tmp = cvRows;
            while (tmp > 1U) {
                tmp >>= 1U;
                ++cvShift;
            }
        }
        const bool zeroReorder = ZeroReorderActive(args);
        uint32_t peerOutgoingBase[S::kEp];
        if (!allInputsReady) {
            for (uint32_t p = 0U; p < S::kEp; ++p) {
                peerOutgoingBase[p] = info->outgoing[p * S::kLocalExperts];
            }
        } else if (zeroReorder) {
            peerOutgoingBase[args.config.rank] = info->outgoing[args.config.rank * S::kLocalExperts];
        }
        uint32_t localRoute = 0U;
        for (uint32_t s = 0U; s < numSlices; ++s) {
            const uint32_t routes = static_cast<uint32_t>(groupLocalCount[s]) * TopK;
            LocalTensor<int64_t> tmpInv(TPosition::VECCALC, invOff[s], routes);
            LocalTensor<float> tmpW(TPosition::VECCALC, wOff[s], routes);
            LocalTensor<uint32_t> words(TPosition::VECCALC, idOff[s], routes * wordStride);
            for (uint32_t j = 0U; j < routes; ++j, ++localRoute) {
                const int64_t invVal = tmpInv.GetValue(j);
                weightsUb.SetValue(localRoute, tmpW.GetValue(j));
                const uint32_t expert = words.GetValue(j * wordStride);
                if (expert >= S::kExperts) {
                    inverseUb.SetValue(localRoute, int64_t{-1});
                    if (!allInputsReady) dependenciesUb.SetValue(localRoute, kReduceMaskedDependency);
                    continue;
                }
                const uint32_t peer = expert / S::kLocalExperts;
                if (zeroReorder && peer == args.config.rank) {
                    const uint32_t le = expert - peer * S::kLocalExperts;
                    const uint32_t row = static_cast<uint32_t>(invVal);
                    const uint32_t selfPeerRow = row - peerOutgoingBase[peer];
                    const uint32_t expertRow = info->sources[le][peer] + (selfPeerRow - info->incoming[peer][le]);
                    const uint64_t gmm2Row = static_cast<uint64_t>(info->compactBase[le]) + expertRow;
                    inverseUb.SetValue(localRoute, static_cast<int64_t>(gmm2Row) | PipelineT::kSelfGmm2TagBit);
                    if (!allInputsReady) {
                        const uint32_t selfGroup = info->groupBase[le] + expertRow / kComputeTileM;
                        dependenciesUb.SetValue(localRoute, kReduceSelfDependency | static_cast<uint64_t>(selfGroup));
                    }
                } else {
                    inverseUb.SetValue(localRoute, invVal);
                    if (!allInputsReady) {
                        const uint32_t row = static_cast<uint32_t>(invVal);
                        const uint32_t peerRow = row - peerOutgoingBase[peer];
                        const uint32_t cvIdx = cvPow2 ? (peerRow >> cvShift) : (peerRow / cvRows);
                        const uint64_t dependency = uint64_t(peer) * args.config.maxPeerChunks + cvIdx;
                        dependenciesUb.SetValue(localRoute, dependency);
                    }
                }
            }
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    }
    for (uint32_t word = 0U; word < Ub::issuedBytes / 4U; ++word) issued.SetValue(word, 0U);
    if constexpr (FuseShared) {
        for (uint32_t word = 0U; word < Ub::preReducedBytes / 4U; ++word) preReduced.SetValue(word, 0U);
    }
    if (!allInputsReady) {
        for (uint32_t word = 0U; word < Ub::remoteCacheBytes / 4U; ++word) remoteCache.SetValue(word, 0U);
        for (uint32_t word = 0U; word < Ub::selfCacheBytes / 4U; ++word) selfCache.SetValue(word, 0U);
    }

    uint32_t admitted = 0U;
    while (admitted != owned) {
        observer.Poll();
        if (!allInputsReady) {
            allInputsReady = GenericAllReduceInputsReady<S>(args);
            if (allInputsReady) GenericGateReduceInputs();
        }
        bool progress = false;
        for (uint32_t s = 0U; s < numSlices; ++s) {
            const uint32_t tokBegin = groupLocalStart[s];
            const uint32_t tokEnd = tokBegin + groupLocalCount[s];
            const uint64_t sliceGlobalBase = groupGlobalStart[s];
            if constexpr (FuseShared) {
                const uint32_t sharedGroup = static_cast<uint32_t>(sliceGlobalBase / 256U);
                if ((sharedReadyMask & (uint64_t{1} << sharedGroup)) == 0U) {
                    auto* sharedFlag = reinterpret_cast<__gm__ int32_t*>(
                        args.sharedRoutedOutput + static_cast<uint64_t>(sharedGroup) * kFlagBytes);
                    const int32_t expectedSharedGmm2 =
                        SharedGmm2ExpectedFlags<S>(args.config.bs, args.sharedIntermediate, sharedGroup);
                    if (ReadGmByPassDCache(sharedFlag) < expectedSharedGmm2) {
                        if (pipeline.HasPending()) pipeline.ConsumeOne();
                        continue;
                    }
                    sharedReadyMask |= (uint64_t{1} << sharedGroup);
                    GenericGateReduceInputs();
                }
            }
            for (uint32_t token = tokBegin; token < tokEnd; ++token) {
                if (GenericReduceBitSet(issued, token)) continue;
                const uint64_t globalToken = sliceGlobalBase + (token - tokBegin);
                if constexpr (FuseShared) {
                    if (GenericReduceBitSet(preReduced, token)) {
                        GenericSetReduceBit(issued, token);
                        pipeline.SubmitToken(token, globalToken, PipelineT::kModeAddShared);
                        ++admitted;
                        progress = true;
                        continue;
                    }
                }
                bool newlyObserved = false;
                if (!allInputsReady && !GenericTryReduceToken<S, TopK>(args, dependenciesUb, remoteCache, selfCache,
                                                                       token * TopK, newlyObserved)) {
                    if (pipeline.HasPending()) pipeline.ConsumeOne();
                    continue;
                }
                if (newlyObserved) GenericGateReduceInputs();
                GenericSetReduceBit(issued, token);
                pipeline.SubmitToken(token, globalToken, PipelineT::kModeFull);
                ++admitted;
                progress = true;
            }
        }
        if constexpr (FuseShared) {
            const bool allowPreReduce =
                !((args.zeroPackFlags & kZeroPackFlagNoLatePreReduce) != 0U && lateWorkers > 0U &&
                  worker < lateWorkers);
            if (allowPreReduce && !progress && admitted != owned) {
                uint32_t preCount = 0U;
                for (uint32_t s = 0U; s < numSlices && preCount < 2U; ++s) {
                    const uint32_t tokBegin = groupLocalStart[s];
                    const uint32_t tokEnd = tokBegin + groupLocalCount[s];
                    const uint64_t sliceGlobalBase = groupGlobalStart[s];
                    for (uint32_t token = tokBegin; token < tokEnd; ++token) {
                        if (GenericReduceBitSet(issued, token) || GenericReduceBitSet(preReduced, token)) continue;
                        bool newlyObserved = false;
                        if (!allInputsReady && !GenericTryReduceToken<S, TopK>(args, dependenciesUb, remoteCache,
                                                                               selfCache, token * TopK, newlyObserved)) {
                            if (pipeline.HasPending()) pipeline.ConsumeOne();
                            continue;
                        }
                        if (newlyObserved) GenericGateReduceInputs();
                        const uint64_t globalToken = sliceGlobalBase + (token - tokBegin);
                        GenericSetReduceBit(preReduced, token);
                        pipeline.SubmitToken(token, globalToken, PipelineT::kModeRoutedOnly);
                        progress = true;
                        if (++preCount == 2U) break;
                    }
                }
            }
        }
        pipeline.SubmitPendingCompute();
        if (!progress && admitted != owned) {
            const uint64_t start = GetSystemCycle();
            while (GetSystemCycle() - start < 200U) {
            }
        }
    }
    pipeline.Finish(true);
    TraceMeta meta;
    meta.row = firstToken;
    meta.rows = owned;
    meta.bytes = static_cast<uint64_t>(owned) * S::kHidden * 2U;
    timer.TraceEnd(TraceEvent::Reduce, reduceStart, meta);
}

}  // namespace MegaMoeUrma::GenericReduce

namespace MegaMoeUrma {
struct NoReduceObserver {
    __aicore__ inline void Poll() {}
};
template <class S, bool FuseShared, class T, class O>
__aicore__ inline void ReduceGeneric(const Arguments& a, uint32_t worker, uint32_t workers, T& timer, O& observer,
                                     uint32_t lateWorkers = 0U)
{
    uint64_t sharedReadyMask = 0U;
    // Token-outer, column-inner: each ready token completes all H slices immediately.
    GenericReduce::ReduceColumns<S, FuseShared>(a, worker, workers, 0U, timer, observer, sharedReadyMask, lateWorkers);
}
template <class S, class T>
__aicore__ inline void ReduceGeneric(const Arguments& a, uint32_t worker, uint32_t workers, T& timer)
{
    NoReduceObserver observer;
    ReduceGeneric<S, false>(a, worker, workers, timer, observer);
}
}  // namespace MegaMoeUrma
