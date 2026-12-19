// Copyright (c) 2026, Lu Lu
#ifndef MEGA_MOE_HIERARCHICAL_REDUCE_H
#define MEGA_MOE_HIERARCHICAL_REDUCE_H

#include "mega_moe_hierarchical_combine.hpp"
#include "mega_moe_combine_packet.hpp"
#include "mega_moe_combine_vf.hpp"

namespace MegaMoeImpl {

// Acquire EVERY selected packet: MTE has no cross-packet SO guarantee. One
// strided DMA per contiguous selected-row run gathers 32B packet tails. Queue
// every run before a single MTE2_V / VF / V_S round trip for this token.
// Main UB is free after the owner's foreground work; reduction may overwrite
// it only after this function returns the ready mask in a scalar register.
__aicore__ inline uint32_t GatewayCombinePacketReadyMask(const Params& params, uint32_t token, uint32_t mask)
{
    if (mask == 0U) return 0U;
    constexpr uint32_t blockBytes = 32U;
    const uint32_t rowBytes = CalcGatewayCombinePacketRowBytes(params.tilingData->h);
    uint32_t packets = rowBytes / RAIL_PACKET_BYTES;
    uint32_t topK = params.tilingData->topK;
    const uint32_t snapshotBytes = topK * packets * blockBytes;
    GlobalTensor<uint32_t> tails;
    tails.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.peermemInfo.gatewayCombinePtr +
                                                             static_cast<uint64_t>(token) * topK * rowBytes +
                                                             RAIL_PACKET_BYTES - blockBytes));
    LocalTensor<uint32_t> snapshot(TPosition::VECCALC, 0U, snapshotBytes / sizeof(uint32_t));
    LocalTensor<uint32_t> result(TPosition::VECCALC, snapshotBytes, blockBytes / sizeof(uint32_t));
    SyncFuncStatic<HardEvent::V_MTE2, MEGAMOE_ROCE_EVENT_ID>();
#ifdef DEEPEP_EP32_DIRECT96
    const uint32_t selected = mask;
#endif
#ifdef DEEPEP_EP32_BS96
    const uint32_t start = __builtin_ctz(mask);
    const uint32_t run = mask >> start;
    if (packets == 22U && !(run & (run + 1U))) {
        const uint32_t count = __builtin_ctz(~run) * 22U;
#ifdef DEEPEP_EP32_DIRECT96
        // The caller only tests all-ready. One reduction covers all 22..132 contiguous tails.
        packets = count;
        topK = mask = 1U;
        DataCopy(snapshot, tails[start * 22U * RAIL_PACKET_WORDS],
#else
        DataCopy(snapshot[start * 22U * 8U], tails[start * 22U * RAIL_PACKET_WORDS],
#endif
                 DataCopyParams{static_cast<uint16_t>(count), 1U, 15U, 0U});
    } else
#endif
    for (uint32_t topk = 0U; topk < topK;) {
        if ((mask & (uint32_t{1} << topk)) == 0U) {
            ++topk;
            continue;
        }
        const uint32_t first = topk++;
        while (topk < topK && (mask & (uint32_t{1} << topk)) != 0U) ++topk;
        const uint32_t count = (topk - first) * packets;
        // h <= 8192 and topK <= 32 bound count to 1056, within uint16_t.
        DataCopy(snapshot[first * packets * (blockBytes / sizeof(uint32_t))],
                 tails[first * packets * RAIL_PACKET_WORDS],
                 DataCopyParams{static_cast<uint16_t>(count), 1U,
                                static_cast<uint16_t>(RAIL_PACKET_BYTES / blockBytes - 1U), 0U});
    }
    SyncFuncStatic<HardEvent::MTE2_V, MEGAMOE_ROCE_EVENT_ID>();
    asc_vf_call<CheckGatewayCombinePacketsVF>(reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ uint32_t*>(result.GetPhyAddr()), packets, topK,
                                              mask, params.tilingData->hierarchicalSequence);
    SyncFuncStatic<HardEvent::V_S, MEGAMOE_ROCE_EVENT_ID>();
    const uint32_t ready = result.GetValue(0U);
    // Reduction's MTE2 may reuse the status bytes as input immediately.
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
#ifdef DEEPEP_EP32_DIRECT96
    if (topK == 1U) return ready ? selected : 0U;
#endif
    return ready;
}

__aicore__ inline uint32_t CombineMaskCount(uint32_t mask)
{
    return __builtin_popcount(mask);
}

__aicore__ inline void InitializeHierarchicalReducedCombine(const MoeStageCommonConfig& common, const Params& params,
                                                            HierarchicalCombineProgress& progress, uint32_t lane)
{
    if (progress.initialized) {
        return;
    }
    const uint32_t owners = HierarchicalCombineOwnerCount(params.tilingData);
#ifndef DEEPEP_EP32_NATIVE
    if (!params.peermemInfo.compactPtr) {
        const uint32_t first = common.tokenNum * lane / owners, end = common.tokenNum * (lane + 1U) / owners;
        InitializeHierarchicalCombineProgressRange(common, params, progress, first, end);
        progress.nextRow = 0U;
        for (uint32_t t = first; t < end; ++t) progress.tokens[progress.owned++] = t;
        return;
    }
#endif
#ifdef DEEPEP_EP32_DIRECT96
    // Payload and return posts on each paired QP share one AIV1 in program order.
    auto* ready = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.closurePtr + RETURN_PLAN_SLOT * HIERARCHICAL_FLAG_BYTES);
    if (static_cast<uint32_t>(ReadGmByPassDCache(ready)) != params.tilingData->hierarchicalSequence) return;
    DataSyncBarrier<MemDsbT::DDR>();
    // This plan follows the peer's next full rail. Its prior kernel acquired every posted
    // partial before exit. Empty rows have no WQE, and input tickets use a disjoint ring.
    progress.sourcesReady = true;
#endif
#ifdef DEEPEP_EP32_NATIVE
    // Take one coherent snapshot after the count (or independent return-plan) acquire.
    // The low UB is free until the next packet probe. Never keep UB pointers across probes.
    const uint32_t words = ReturnPlanWords(common.tokenNum);
    LocalTensor<uint32_t> snapshot(TPosition::VECCALC, 0, words);
    GlobalTensor<uint32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.peermemInfo.compactPtr));
    SyncFuncStatic<HardEvent::V_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    DataCopy(snapshot, source, words);
    SyncFuncStatic<HardEvent::MTE2_S, MEGAMOE_ROCE_EVENT_ID>();
    auto load = [&](uint32_t offset) __aicore__ { return snapshot.GetValue(offset); };
#else
    auto* plan = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.compactPtr);
    auto load = [&](uint32_t offset) __aicore__ { return static_cast<uint32_t>(ReadGmByPassDCache(plan + offset)); };
#endif
    const uint32_t count = load(0);
    if (count > common.tokenNum) trap();
    const bool contiguous = UseAiv0CombineOwners(params.tilingData);
    const uint32_t begin = contiguous ? count * lane / owners : lane;
    const uint32_t end = contiguous ? count * (lane + 1U) / owners : count;
    auto insert = [&](uint32_t j, uint32_t token, uint32_t mask, uint32_t i) __aicore__ {
        while (j && (progress.tokens[j - 1] >> 16U) > (token >> 16U)) {
            progress.tokens[j] = progress.tokens[j - 1];
#ifdef DEEPEP_EP32_NATIVE
            progress.pendingTopkMasks[j] = progress.pendingTopkMasks[j - 1];
#ifdef DEEPEP_EP32_DIRECT96
            progress.sourceSlots[j] = progress.sourceSlots[j - 1];
#endif
#endif
            --j;
        }
        progress.tokens[j] = token;
#ifdef DEEPEP_EP32_NATIVE
        progress.pendingTopkMasks[j] = mask;
#ifdef DEEPEP_EP32_DIRECT96
        // The original compact ordinal is slot * owners + lane, independent of sorting.
        progress.sourceSlots[j] = i;
#endif
#else
        progress.pendingTopkMasks[token & 65535U] = mask;
#endif
    };
    for (uint32_t i = begin; i < end; i += contiguous ? 1U : owners) {
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t id = load(1U + 2U * i), bits = load(2U + 2U * i);
        const bool narrow = common.topK <= 8U;
        const uint32_t token = (id & 255U) | (((narrow ? bits : id) >> 8U) << 16U);
        const uint32_t mask = narrow ? bits & 255U : bits;
        if (!mask || (common.topK < 32U && (mask >> common.topK))) trap();
#else
        const uint32_t token = load(1U + common.tokenNum + i);
#endif
        if ((token & 65535U) >= common.tokenNum || progress.owned >= progress.capacity) trap();
#ifndef DEEPEP_EP32_NATIVE
        const uint32_t mask = load(1U + (token & 65535U));
#endif
        const uint32_t j = progress.owned++;
#ifdef DEEPEP_EP32_DIRECT96
        progress.tokens[j] = token;
        progress.pendingTopkMasks[j] = mask;
        progress.sourceSlots[j] = i;
#else
        insert(j, token, mask, i);
#endif
        progress.expectedRows += CombineMaskCount(mask);
    }
#ifdef DEEPEP_EP32_DIRECT96
    // Release the snapshot before sorting. Keep each original stripe slot with its mask.
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    for (uint32_t j = 1; j < progress.owned; ++j)
        insert(j, progress.tokens[j], progress.pendingTopkMasks[j], progress.sourceSlots[j]);
#endif
    for (uint32_t i = 0; i < progress.owned; ++i) progress.tokens[i] &= 65535U;
#if defined(DEEPEP_EP32_NATIVE) && !defined(DEEPEP_EP32_DIRECT96)
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
#endif
    progress.initialized = true;
}

// One complete token is a nonpreemptible task. AIV0 owners finish all routed
// and shared prologues before entering at a drained UB/event boundary.
// Preserve the original BF16 expert outputs and FP32 multiply/add ordering within
// this host's top-k subset. Only the final source-rank output is cast to BF16.
__aicore__ inline void ReduceAndPostHierarchicalToken(const MoeStageCommonConfig& common, const Params& params,
                                                      uint32_t token, uint32_t mask, uint32_t lane,
                                                      __ubuf__ uint8_t* roceScratch, uint32_t sourceSlot)
{
    const uint32_t hidden = common.tokenHiddenDim;
    const uint32_t inputStride = CalcGatewayCombineInputUbRowBytes(params.tilingData) / sizeof(bfloat16_t);
    const uint32_t sumBytes = CalcGatewayCombineSumUbBytes(params.tilingData);
    if (!mask) return;
    const uint32_t limit = params.tilingData->roceScratchUbOffset < 98304U ?
        params.tilingData->roceScratchUbOffset : 98304U;
    const uint32_t fixed = sumBytes + Ops::Base::CeilAlign(common.topK, 8U) * 4U;
    const uint32_t fit = limit > fixed ? (limit - fixed) / (inputStride * 2U) : 0U;
    // Host checks the two-slot fallback. Sparse tasks only ping-pong two rows.
    const uint32_t desired = (mask & (mask >> 1U)) ? CombineMaskCount(mask) : 2U;
    const uint32_t inputBuffers = fit < 2U ? 2U : fit < desired ? fit : desired;
    const uint32_t inputBytes = inputStride * inputBuffers * sizeof(bfloat16_t);
    LocalTensor<bfloat16_t> input(TPosition::VECCALC, 0U, inputStride * inputBuffers);
    LocalTensor<float> sum(TPosition::VECCALC, inputBytes, sumBytes / sizeof(float));
    LocalTensor<float> weights(TPosition::VECCALC, inputBytes + sumBytes, Ops::Base::CeilAlign(common.topK, 8U));
    GlobalTensor<float> weightGm, partialGm;
    const uint32_t sourceHost = HierarchicalHost(HierarchicalGateway(common.rankId));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.peermemInfo.railTopkIdsRecvPtr +
                                                             sourceHost * CalcRailTopkIdsSlotBytes(params.tilingData) -
                                                             HierarchicalMetadataPrefixBytes(params.tilingData)));
    partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.peermemInfo.combinePartialSendPtr));
    GlobalTensor<bfloat16_t> rows;
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.gatewayCombinePtr));
    {
        DataCopyPad(weights, weightGm[static_cast<uint64_t>(token) * common.topK], {1U, common.topK * 4U, 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
#ifdef DEEPEP_EP32_NATIVE
        uint32_t start = 0;
        const uint32_t run = ConsecutiveSlots(mask, start);
        if (run > 1U && run <= inputBuffers) {
            LoadGatewayCombineRow(input, rows, static_cast<uint64_t>(token) * common.topK + start, hidden, run);
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            constexpr uint32_t stride = (NATIVE_H * 2U + 479U) / 480U * 240U;
            auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
            auto* coeff = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + start;
            auto* out = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
#ifdef DEEPEP_EP32_DIRECT96
            switch (run) {
                case 2: asc_vf_call<DedicatedGatewaySumVF<2, stride>>(data, coeff, out); break;
                case 3: asc_vf_call<DedicatedGatewaySumVF<3, stride>>(data, coeff, out); break;
                case 4: asc_vf_call<DedicatedGatewaySumVF<4, stride>>(data, coeff, out); break;
                case 5: asc_vf_call<DedicatedGatewaySumVF<5, stride>>(data, coeff, out); break;
                case 6: asc_vf_call<DedicatedGatewaySumVF<6, stride>>(data, coeff, out); break;
                default: asc_vf_call<SumConsecutiveVF>(data, coeff, out, run, stride); break;
            }
#else
            asc_vf_call<SumConsecutiveVF>(data, coeff, out, run, stride);
#endif
            SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
        } else
#endif
        if ((mask & (mask >> 1U)) && !(hidden & 63U)) {
            uint32_t remaining = mask;
            bool first = true;
            const uint32_t packed = (inputStride / 256U) * (GATEWAY_DATA_BYTES / 2U);
            const uint32_t stride = packed % 16U ? inputStride : packed;
            while (remaining) {
                const uint32_t k = __builtin_ctz(remaining);
                const uint32_t bits = remaining >> k;
                const uint32_t length = ~bits ? __builtin_ctz(~bits) : 32U;
                const uint32_t take = length < inputBuffers ? length : inputBuffers;
                const uint64_t row = static_cast<uint64_t>(token) * common.topK + k;
                if (stride == packed) LoadGatewayCombineRow(input, rows, row, hidden, take);
                else for (uint32_t j = 0; j < take; ++j)
                    LoadGatewayCombineRow(input[j * stride], rows, row + j, hidden);
                SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
                for (uint32_t j = 0; j < take; j += 6U) {
                    if (!first) PipeBarrier<PIPE_V>();
                    asc_vf_call<GatewaySegmentVF>(
                        reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()) + j * stride,
                        reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + k + j,
                        reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),
                        take - j < 6U ? take - j : 6U, stride, hidden, first);
                    first = false;
                }
                SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
                remaining &= ~((0xffffffffU >> (32U - take)) << k);
            }
        } else {
            // The first row's MTE2_V also acquires these weights. No Scalar weight
            // read or per-row S_V handoff is needed by the fused row VF.
            bool first = true;
            uint32_t consumed = 0U;

            // The caller supplies a nonempty ready mask. Seed one load, then
            // prefetch only the next selected expert in the original top-k order.
            uint32_t topk = __builtin_ctz(mask);
            LoadGatewayCombineRow(input, rows, static_cast<uint64_t>(token) * common.topK + topk, hidden);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t bits = mask; bits;) {
                bits &= bits - 1U;
                const uint32_t slot = consumed & 1U;
                const uint32_t next = bits ? __builtin_ctz(bits) : common.topK;
                if (next < common.topK) {
                    const uint32_t nextSlot = slot ^ 1U;
                    if (consumed != 0U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(nextSlot));
                    }
                    LoadGatewayCombineRow(input[nextSlot * inputStride], rows,
                                          static_cast<uint64_t>(token) * common.topK + next, hidden);
                    SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(nextSlot));
                }
                WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));

                auto* rowUb = reinterpret_cast<__ubuf__ bfloat16_t*>(input[slot * inputStride].GetPhyAddr());
                auto* sumUb = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
                auto* weightUb = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + topk;
                if (first) {
                    asc_vf_call<AccumulateGatewayCombineRowVF<true>>(rowUb, sumUb, weightUb, hidden);
                    first = false;
                } else {
                    asc_vf_call<AccumulateGatewayCombineRowVF<false>>(rowUb, sumUb, weightUb, hidden);
                }
                // Order sum stores before the next VF's sum loads. Within the VF,
                // conversion/product stay in registers instead of a temporary UB row.
                PipeBarrier<PIPE_V>();

                SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
                topk = next;
                ++consumed;
            }

            // Consume the last release event of each used slot before returning
            // to a caller that may reuse UB for ready scans or local Combine.
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (consumed > 1U) WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(1U));
        }

        SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
        DataCopy(partialGm[static_cast<uint64_t>(sourceSlot) * PartialStride(hidden)], sum, hidden);
        SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID0>();
    }
    // The same AIV produced this GM row and owns this QP. No cross-core ready
    // flag or separate sender is needed. Each row stays immutable until local completion.
    const uint64_t offset = static_cast<uint64_t>(sourceSlot) * PartialStride(hidden) * sizeof(float);
    const uint64_t target = static_cast<uint64_t>(token) * PartialStride(hidden) * sizeof(float);
    uint32_t bytes = hidden * sizeof(float);
#ifdef DEEPEP_EP32_NATIVE
    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combinePartialSendPtr + offset + bytes),
                        static_cast<int32_t>(params.tilingData->hierarchicalSequence));
    DataSyncBarrier<MemDsbT::DDR>();
    bytes += sizeof(uint32_t);
#endif
    RocePutBytes(params.peermemInfo.combinePartialRecvPtr + target, params.peermemInfo.combinePartialSendPtr + offset,
                 bytes, HierarchicalGateway(common.rankId), roceScratch, lane + 1U);
}

enum ReturnProgress : uint8_t { ReturnIdle, ReturnPosted, ReturnYielded };

__aicore__ inline ReturnProgress TryProgressHierarchicalReducedCombine(const MoeStageCommonConfig& common, const Params& params,
                                                             HierarchicalCombineProgress& progress, uint32_t lane,
                                                             __ubuf__ uint8_t* roceScratch, uint32_t maxPosts = 1U,
                                                             uint32_t checks = 1U,
                                                             __gm__ int32_t* activation = nullptr, int32_t sequence = 0)
{
    if constexpr (g_coreType == AIC) {
        return ReturnIdle;
    }
    if (!UseHierarchicalCombineReduction(params.tilingData) || lane >= HierarchicalCombineOwnerCount(params.tilingData) || !maxPosts || !checks) {
        return ReturnIdle;
    }
    InitializeHierarchicalReducedCombine(common, params, progress, lane);
    if (!progress.initialized || progress.sentRows == progress.expectedRows) {
        return ReturnIdle;
    }
    uint32_t cursor = progress.nextRow;
    uint32_t posts = 0U;
    const bool bounded = maxPosts <= 2U;
#ifdef DEEPEP_EP32_DIRECT96
    // The budget counts positions visited, including retired slots. Drain still takes a full turn.
    const uint32_t limit = bounded && checks < progress.owned ? checks : progress.owned;
#else
    const uint32_t limit = progress.owned;
    const bool skipDone = params.tilingData->bf16Decode && bounded;
#endif
    for (uint32_t checked = 0U; checked < limit && posts < maxPosts; ++checked) {
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t candidate = cursor;
#endif
        const uint32_t token = progress.tokens[cursor];
        if (++cursor == progress.owned) cursor = 0U;
#ifdef DEEPEP_EP32_NATIVE
        auto& pending = progress.pendingTopkMasks[candidate];
#else
        auto& pending = progress.pendingTopkMasks[token];
#endif
        const uint32_t mask = pending;
#ifdef DEEPEP_EP32_DIRECT96
        if (!mask) continue;
#else
        if (skipDone && !mask) continue;
#endif
        const uint32_t observed = GatewayCombinePacketReadyMask(params, token, mask);

        if (mask && observed == mask) {
#ifdef DEEPEP_EP32_NATIVE
            if (activation && ReadGmByPassDCache(activation) > sequence) {
                progress.nextRow = candidate;
#ifdef DEEPEP_EP32_DIRECT96
                // Hold the ready candidate, but count a turn without a post toward the next CQ poll.
                if (posts) return ReturnPosted;
                if (progress.missed < progress.owned) ++progress.missed;
#endif
                return ReturnYielded;
            }
#endif
#ifdef DEEPEP_EP32_DIRECT96
            const uint32_t sourceSlot = progress.sourceSlots[candidate];
#else
            const uint32_t sourceSlot = token;
#endif
            ReduceAndPostHierarchicalToken(common, params, token, mask, lane, roceScratch, sourceSlot);

#ifdef DEEPEP_EP32_NATIVE
            progress.missed = 0U;
#endif
            pending = 0U;
            progress.sentRows += CombineMaskCount(mask);
            ++posts;
        }
#ifndef DEEPEP_EP32_DIRECT96
        if (bounded && --checks == 0U) break;
#endif
    }
#ifdef DEEPEP_EP32_NATIVE
    if (!posts && progress.missed < progress.owned) ++progress.missed;
#endif
    progress.nextRow = cursor;
    return posts ? ReturnPosted : ReturnIdle;
}

// Each AIV0 owner may drain after ALL its prologues: AIV1 producers make
// progress independently and publish each row without waiting for this AIV0.
// Commits still require the host barrier, including lanes with no remote rows.
__aicore__ inline void DrainHierarchicalReducedCombine(const MoeStageCommonConfig& common, const Params& params,
                                                       HierarchicalCombineProgress& progress, uint32_t lane,
                                                       __ubuf__ uint8_t* roceScratch)
{
    InitializeHierarchicalReducedCombine(common, params, progress, lane);
    RoceWaitState wait{};
    while (!progress.initialized || progress.sentRows < progress.expectedRows) {
        if (!TryProgressHierarchicalReducedCombine(common, params, progress, lane, roceScratch, 8U)) {
            RoceCheckWait(wait, HierarchicalGateway(common.rankId), roceScratch, RoceWaitKind::CombineRows,
                          progress.expectedRows, progress.sentRows, nullptr, lane + 1U);
        } else {
            wait = {};
        }
    }
}

}  // namespace MegaMoeImpl
#endif
