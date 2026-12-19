/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_UNPERMUTE_H
#define MEGA_MOE_UNPERMUTE_H
#include "../common/mega_moe_mxfp8_utils.hpp"
#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"
#ifdef DEEPEP_MEGAMOE_ROCE
#include "kernels/mega_moe_ep32/common/mega_moe_roce.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_route_host_masks.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_combine_vf.hpp"
#endif

namespace MegaMoeImpl {

using namespace AscendC;

struct TokenUnpermuteConfig {
    AivJobContext job;
    uint32_t quantTokenSizeBytes;
    uint32_t fullTokenChunkJobCount;
    MegaMoeUnpermuteBufferConfig fullTokenChunkConfig;
    MegaMoeUnpermuteBufferConfig tailTokenChunkConfig;
};

struct TokenUnpermuteScratch {
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
    static constexpr uint32_t maxRows = (HIERARCHICAL_MAX_TOKENS + 55U) / 56U;
#else
    static constexpr uint32_t outputJobs = 2U * BF16_DECODE_AICS - HIERARCHICAL_COMBINE_QPS;
    static constexpr uint32_t maxRows = (BF16_DECODE_MAX_TOKENS + outputJobs - 1U) / outputJobs;
#endif
#ifdef DEEPEP_EP32_NATIVE
    bool remote[maxRows]{};
#else
    uint32_t acquiredQps = 0;
    int32_t incomingQp[maxRows]{};
#endif
    uint32_t localMasks[maxRows]{};
    uint32_t firstOutput = 0;
#ifdef DEEPEP_EP32_NATIVE
    uint32_t producers[maxRows]{};
    uint32_t acquiredRanks = 0;
    uint32_t sharedGroup = ~0U;
#endif
#endif
    LocalTensor<bfloat16_t> dataResTensor;
    LocalTensor<float> dataResFp32Tensor;
    LocalTensor<float> topKWeightsTensor;
    LocalTensor<float> fp32ScaleTensor;
    LocalTensor<bfloat16_t> bf16ScaleTensor;
    LocalTensor<bfloat16_t> topKWeightsBf16Tensor;
};

// 加载并转换一批 top-k 权重。
template <typename TopkWeightsType>
__aicore__ inline void LoadTokenUnpermuteWeights(const MoeStageCommonConfig& common, const Params& params,
                                                 TokenUnpermuteScratch& scratch, int32_t jobOffset,
                                                 int32_t batchTokenOffset, int32_t batchTokenCount)
{
    if constexpr (Std::IsSame<TopkWeightsType, float>::value) {
        GlobalTensor<float> topKWeightsGm;
        topKWeightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.probsGmAddr));
        DataCopyPad(scratch.topKWeightsTensor,
                    topKWeightsGm[static_cast<uint64_t>(jobOffset + batchTokenOffset) * common.topK],
                    {1U, static_cast<uint32_t>(batchTokenCount * common.topK * sizeof(float)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    if constexpr (Std::IsSame<TopkWeightsType, bfloat16_t>::value) {
        GlobalTensor<bfloat16_t> topKWeightsGm;
        topKWeightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.probsGmAddr));
        DataCopyPad(scratch.topKWeightsBf16Tensor,
                    topKWeightsGm[static_cast<uint64_t>(jobOffset + batchTokenOffset) * common.topK],
                    {1U, static_cast<uint32_t>(batchTokenCount * common.topK * sizeof(bfloat16_t)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
        Cast(scratch.topKWeightsTensor, scratch.topKWeightsBf16Tensor, RoundMode::CAST_NONE,
             batchTokenCount * common.topK);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
}

// 将一个 MoE 专家的输入搬入 UB，并按 Combine 模式完成 Cast 或 MXFP8 反量化。
template <uint8_t CombineMode>
__aicore__ inline void LoadMoeExpertInput(const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common,
                                          TokenUnpermuteScratch& scratch, const GlobalTensor<bfloat16_t>& expandedX,
                                          uint64_t expertInputIndex, TEventID event,
                                          LocalTensor<bfloat16_t>& dataInBf16, LocalTensor<float>& dataInFp32)
{
    WaitFlag<HardEvent::V_MTE2>(event);
    if constexpr (CombineMode == COMBINE_NO_QUANT) {
        DataCopy(dataInBf16, expandedX[expertInputIndex * common.tokenHiddenDim], common.tokenHiddenDim);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        Cast(dataInFp32, dataInBf16, RoundMode::CAST_NONE, common.tokenHiddenDim);
    } else {
        uint32_t quantTokenElementCount = context.quantTokenSizeBytes / sizeof(bfloat16_t);
        DataCopy(dataInBf16, expandedX[expertInputIndex * quantTokenElementCount], quantTokenElementCount);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        uint32_t nScale = Ops::Base::CeilDiv(common.tokenHiddenDim, static_cast<uint32_t>(MXFP_SCALE_GROUP_NUM));
        using Fp8Type = typename std::conditional<CombineMode == MXFP8_E4M3_COMM_QUANT, fp8_e4m3fn_t, fp8_e5m2_t>::type;
        Mxfp8::DeQuantMxFp8<Fp8Type, bfloat16_t>(dataInBf16, dataInFp32, scratch.bf16ScaleTensor,
                                                 scratch.fp32ScaleTensor, nScale, common.tokenHiddenDim);
    }
}

// 累加一个 token 对应的全部 MoE 专家输入。
template <uint8_t CombineMode, bool TopkWeightsPrefetch>
__aicore__ inline void AccumulateMoeExpertsForToken(const TokenUnpermuteConfig& context,
                                                    const MoeStageCommonConfig& common, TokenUnpermuteScratch& scratch,
                                                    int32_t tokenIdx, int32_t localIdx,
                                                    const GlobalTensor<bfloat16_t>& expandedX,
                                                    const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    for (int32_t expertIdx = 0; expertIdx < static_cast<int32_t>(common.topK); ++expertIdx) {
        int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) + expertIdx;
        int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
        TEventID event = static_cast<TEventID>(inputBufferIdx);
        LocalTensor<bfloat16_t> dataInBf16 =
            scratch.dataResTensor[(inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount];
        LocalTensor<float> dataInFp32 =
            scratch.dataResFp32Tensor[(inputBufferIdx + 1) * bufferConfig.fp32SlotElementCount];
        uint64_t expertInputIndex = static_cast<uint64_t>(tokenIdx) * common.topK + expertIdx;
        LoadMoeExpertInput<CombineMode>(context, common, scratch, expandedX, expertInputIndex, event, dataInBf16,
                                        dataInFp32);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        PipeBarrier<PIPE_V>();
        if (expertIdx == 0) {
            if constexpr (TopkWeightsPrefetch) {
                DataCopy(scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim);
            } else {
                float expertScale = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
                Muls(scratch.dataResFp32Tensor, dataInFp32, expertScale, common.tokenHiddenDim);
            }
        } else {
            if constexpr (!TopkWeightsPrefetch) {
                float expertScale = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
                Muls(dataInFp32, dataInFp32, expertScale, common.tokenHiddenDim);
                PipeBarrier<PIPE_V>();
            }
            Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE2>(event);
    }
}

#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
__aicore__ inline void AcquireLocalRows(const Params& params, TokenUnpermuteScratch& scratch, uint32_t index)
{
    uint32_t pending = scratch.producers[index] & ~scratch.acquiredRanks;
    if (pending && static_cast<uint32_t>(ReadGmByPassDCache(ClosureSlot(params, 97U))) ==
                       params.tilingData->hierarchicalSequence) {
        DataSyncBarrier<MemDsbT::DDR>();
        scratch.acquiredRanks = 0xffffU;
        pending = 0;
    }
    while (pending) {
        const uint32_t rank = __builtin_ctz(pending);
        WaitUntilGmFlagEquals(ClosureSlot(params, 80U + rank), params.tilingData->hierarchicalSequence);
        scratch.acquiredRanks |= 1U << rank;
        pending &= pending - 1U;
    }
}
#endif
// Weighted gateway mode receives one FP32 sum for the remote host. Raw remote
// top-k slots remain untouched and must never be read or weighted a second time.
__aicore__ inline void AccumulateHierarchicalReducedToken(const TokenUnpermuteConfig& context,
                                                          const MoeStageCommonConfig& common, const Params& params,
                                                          TokenUnpermuteScratch& scratch, int32_t tokenIdx,
                                                          int32_t localIdx, const GlobalTensor<bfloat16_t>& expandedX,
                                                          const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    // Borrow an input slot, not the BF16 output slot: the previous token's MTE3
    // may still be reading that output. Return the slot event before normal use.
    uint32_t localMask = 0U;
    bool hasRemote = false;
    if (UseInputEarlyClosure(params.tilingData, params.inputScaleGmAddr != nullptr) && params.tilingData->aicNum == BF16_DECODE_AICS) {
        localMask = scratch.localMasks[tokenIdx - scratch.firstOutput];
#ifdef DEEPEP_EP32_NATIVE
        hasRemote = scratch.remote[tokenIdx - scratch.firstOutput];
        AcquireLocalRows(params, scratch, tokenIdx - scratch.firstOutput);
#else
        hasRemote = scratch.incomingQp[tokenIdx - scratch.firstOutput] >= 0;
#endif
    } else {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        auto ids = scratch.dataResFp32Tensor[bufferConfig.fp32SlotElementCount].template ReinterpretCast<int32_t>();
#ifdef DEEPEP_EP32_INT64_IDS
        LoadWideRouteIds(ids, ids[32], params.expertIdxGmAddr, tokenIdx * common.topK, common.topK);
#else
        GlobalTensor<int32_t> idsGm;
        idsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
        DataCopyPad(ids, idsGm[static_cast<uint64_t>(tokenIdx) * common.topK], {1U, common.topK * 4U, 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        const uint32_t expertsPerHost = HIERARCHICAL_RANKS_PER_HOST * common.moeExpertPerRank;
        for (uint32_t k = 0U; k < common.topK; ++k) {
            const uint32_t host = static_cast<uint32_t>(ids.GetValue(k)) / expertsPerHost;
            hasRemote |= host == (1U - HierarchicalHost(common.rankId));
            if (host == HierarchicalHost(common.rankId)) {
                localMask |= uint32_t{1} << k;
            }
        }
        SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
#ifdef DEEPEP_EP32_DIRECT96
    // Submit every local run before waiting on shared or remote progress.
    SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
    for (uint32_t k = 0; k < 6U;) {
        if (!(localMask & (1U << k))) { ++k; continue; }
        const uint32_t start = k++;
        while (k < 6U && (localMask & (1U << k))) ++k;
        DataCopy(scratch.dataResTensor[(start + 1U) * 5120U], expandedX[(tokenIdx * 6U + start) * 5120U],
                 (k - start) * 5120U);
    }
#else
    bool first = true;
#ifdef DEEPEP_EP32_NATIVE
    uint32_t start = 0;
    const uint32_t run = ConsecutiveSlots(localMask, start);
    if (run && run <= bufferConfig.inputBufferCount) {
        for (uint32_t i = 0; i < run; ++i) WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(i));
        auto input = scratch.dataResTensor[bufferConfig.bf16SlotElementCount];
        DataCopy(input, expandedX[(tokenIdx * common.topK + start) * common.tokenHiddenDim],
                 run * common.tokenHiddenDim);
        SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        asc_vf_call<SumConsecutiveVF>(reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(scratch.topKWeightsTensor.GetPhyAddr()) + localIdx * common.topK + start,
            reinterpret_cast<__ubuf__ float*>(scratch.dataResFp32Tensor.GetPhyAddr()), run, common.tokenHiddenDim);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < run; ++i) SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(i));
        localMask = 0;
        first = false;
    }
#else
    const uint32_t allMask = 0xffffffffU >> (32U - common.topK);
    if (localMask == allMask) {
        AccumulateMoeExpertsForToken<COMBINE_NO_QUANT, false>(context, common, scratch, tokenIdx, localIdx, expandedX,
                                                              bufferConfig);
        return;
    }
#endif
    for (uint32_t k = 0U; k < common.topK; ++k) {
        if ((localMask & (uint32_t{1} << k)) == 0U) {
            continue;
        }
        const uint32_t index = (localIdx * (common.topK + common.sharedExpertNum) + k) % bufferConfig.inputBufferCount;
        const TEventID event = static_cast<TEventID>(index);
        auto inputBf16 = scratch.dataResTensor[(index + 1U) * bufferConfig.bf16SlotElementCount];
        auto inputFp32 = scratch.dataResFp32Tensor[(index + 1U) * bufferConfig.fp32SlotElementCount];
        LoadMoeExpertInput<COMBINE_NO_QUANT>(context, common, scratch, expandedX,
                                             static_cast<uint64_t>(tokenIdx) * common.topK + k, event, inputBf16,
                                             inputFp32);
        const float weight = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + k);
        SyncFuncStatic<HardEvent::S_V, EVENT_ID0>();
        PipeBarrier<PIPE_V>();
        if (first) {
            Muls(scratch.dataResFp32Tensor, inputFp32, weight, common.tokenHiddenDim);
            first = false;
        } else {
            Muls(inputFp32, inputFp32, weight, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
            Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, inputFp32, common.tokenHiddenDim);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(event);
    }
    if (!hasRemote) {
        if (first) Duplicate(scratch.dataResFp32Tensor, 0.0F, common.tokenHiddenDim);
        PipeBarrier<PIPE_V>();
        return;
    }
    // Acquire the remote partial while the vector pipe finishes using the local input slot.
    if (UseInputEarlyClosure(params.tilingData, params.inputScaleGmAddr != nullptr) && params.tilingData->aicNum == BF16_DECODE_AICS) {
#ifdef DEEPEP_EP32_NATIVE
        auto* row = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combinePartialRecvPtr) +
                    static_cast<uint64_t>(tokenIdx) * PartialStride(common.tokenHiddenDim);
        RoceWaitCommit(row + common.tokenHiddenDim, params.tilingData->hierarchicalSequence,
                       HierarchicalGateway(common.rankId), nullptr, ~0U, tokenIdx);
#else
        const uint32_t qp = scratch.incomingQp[tokenIdx - scratch.firstOutput];
        if ((scratch.acquiredQps & (1U << qp)) == 0) {
            auto* commit = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combineReduceCommitPtr +
                                                             qp * HIERARCHICAL_FLAG_BYTES);
            RoceWaitCommit(commit, params.tilingData->hierarchicalSequence,
                           HierarchicalGateway(common.rankId), nullptr, qp + 1U);
            scratch.acquiredQps |= 1U << qp;
        }
#endif
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    auto partial = scratch.dataResFp32Tensor[bufferConfig.fp32SlotElementCount];
    GlobalTensor<float> partialGm;
    partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.peermemInfo.combinePartialRecvPtr));
    DataCopy(partial, partialGm[static_cast<uint64_t>(tokenIdx) * PartialStride(common.tokenHiddenDim)],
             common.tokenHiddenDim);
    SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
    if (first) {
        DataCopy(scratch.dataResFp32Tensor, partial, common.tokenHiddenDim);
    } else {
        Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, partial, common.tokenHiddenDim);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
#endif
}

#endif
// 等待该共享专家的 GMM2 结果就绪后累加进当前 token（等待与累加是一体动作，调用方无需分两步）。
template <uint32_t Gmm1TileM>
__aicore__ inline void AccumulateSharedExpertForToken(const MoeStageCommonConfig& common, const Params& params,
                                                      TokenUnpermuteScratch& scratch, int32_t tokenIdx,
                                                      int32_t localIdx, uint32_t sharedExpertIdx,
                                                      const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    uint32_t tokenGroupIndex = static_cast<uint32_t>(tokenIdx) / Gmm1TileM;
    uint32_t tokenGroupCount = Ops::Base::CeilDiv(common.tokenNum, Gmm1TileM);
    uint64_t sharedExpertStride = static_cast<uint64_t>(tokenGroupCount) * INT_CACHELINE;
    __gm__ int32_t* counterAddr = GetCombineSyncCounterAddress(
        reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.sharedExpertGmm2TileCounterPtr) +
            static_cast<uint64_t>(sharedExpertIdx) * sharedExpertStride,
        tokenGroupIndex);
#ifdef DEEPEP_MEGAMOE_ROCE
    const auto sharedPolicy = SelectSharedExpertPolicy(params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4,
                                                       common.sharedExpertNum, common.tokenNum, params.tilingData->sharedFp8);
#else
    const auto sharedPolicy = SelectSharedExpertPolicy(params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4,
                                                       common.sharedExpertNum, common.tokenNum);
#endif
    uint32_t gmm2NTilesPerGroup = Ops::Base::CeilDiv(common.tokenHiddenDim, sharedPolicy.gmm2TileN);
#ifdef DEEPEP_EP32_BS96
    if (scratch.sharedGroup != tokenGroupIndex) {
        WaitUntilGmFlagEquals(counterAddr, static_cast<int32_t>(gmm2NTilesPerGroup));
        scratch.sharedGroup = tokenGroupIndex;
    }
#else
    WaitUntilGmFlagEquals(counterAddr, static_cast<int32_t>(gmm2NTilesPerGroup));
#endif

    GlobalTensor<bfloat16_t> sharedResult;
    sharedResult.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
#ifdef DEEPEP_EP32_DIRECT96
    SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
    DataCopy(scratch.dataResTensor[7U * 5120U], sharedResult[tokenIdx * 5120U], 5120U);
    if (scratch.remote[tokenIdx - scratch.firstOutput]) {
        auto* row = reinterpret_cast<__gm__ float*>(params.peermemInfo.combinePartialRecvPtr) +
                    static_cast<uint64_t>(tokenIdx) * PartialStride(5120U);
        RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(row + 5120U), params.tilingData->hierarchicalSequence,
                       HierarchicalGateway(common.rankId), nullptr, ~0U, tokenIdx);
        GlobalTensor<float> partial;
        partial.SetGlobalBuffer(row);
        DataCopy(scratch.dataResFp32Tensor, partial, 5120U);
    }
    SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#else
    int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) +
                                  static_cast<int32_t>(common.topK + sharedExpertIdx);
    int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
    TEventID event = static_cast<TEventID>(inputBufferIdx);
    LocalTensor<bfloat16_t> dataInBf16 =
        scratch.dataResTensor[(inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount];
    LocalTensor<float> dataInFp32 = scratch.dataResFp32Tensor[(inputBufferIdx + 1) * bufferConfig.fp32SlotElementCount];
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopy(
        dataInBf16,
        sharedResult[(static_cast<uint64_t>(sharedExpertIdx) * common.tokenNum + tokenIdx) * common.tokenHiddenDim],
        common.tokenHiddenDim);
    SetFlag<HardEvent::MTE2_V>(event);
    WaitFlag<HardEvent::MTE2_V>(event);
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
    Cast(dataInFp32, dataInBf16, RoundMode::CAST_NONE, common.tokenHiddenDim);
    PipeBarrier<PIPE_V>();
    Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(event);
#endif
}

template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM>
__aicore__ inline void ProcessTokenUnpermuteBatch(
    const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common, const Params& params,
    TokenUnpermuteScratch& scratch, const MegaMoeUnpermuteBufferConfig& bufferConfig,
    const GlobalTensor<bfloat16_t>& expandedX, GlobalTensor<bfloat16_t>& output, int32_t jobOffset,
    int32_t batchTokenOffset, int32_t batchTokenCount, TEventID outputBufferEvent)
{
    if constexpr (!TopkWeightsPrefetch) {
        LoadTokenUnpermuteWeights<TopkWeightsType>(common, params, scratch, jobOffset, batchTokenOffset,
                                                   batchTokenCount);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(bufferIdx));
    }
#ifdef DEEPEP_EP32_NATIVE
    const bool localFirst = NativeSplitFirstWave(params.tilingData);
    for (uint32_t pass = 0; pass < 2U; ++pass)
#endif
    for (int32_t localIdx = 0; localIdx < batchTokenCount; ++localIdx) {
        int32_t tokenIdx = jobOffset + batchTokenOffset + localIdx;
#ifdef DEEPEP_EP32_NATIVE
        if ((scratch.localMasks[tokenIdx - scratch.firstOutput] != 0U) != (pass == 0U ? localFirst : !localFirst)) continue;
#endif
#ifdef DEEPEP_EP32_DIRECT96
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
#endif
#ifdef DEEPEP_MEGAMOE_ROCE
        if (UseHierarchicalCombineReduction(params.tilingData)) {
            AccumulateHierarchicalReducedToken(context, common, params, scratch, tokenIdx, localIdx, expandedX,
                                               bufferConfig);
        } else {
            AccumulateMoeExpertsForToken<CombineMode, TopkWeightsPrefetch>(context, common, scratch, tokenIdx, localIdx,
                                                                           expandedX, bufferConfig);
        }
#else
        AccumulateMoeExpertsForToken<CombineMode, TopkWeightsPrefetch>(context, common, scratch, tokenIdx, localIdx,
                                                                       expandedX, bufferConfig);
#endif
        for (uint32_t sharedExpertIdx = 0; sharedExpertIdx < common.sharedExpertNum; ++sharedExpertIdx) {
            AccumulateSharedExpertForToken<Gmm1TileM>(common, params, scratch, tokenIdx, localIdx, sharedExpertIdx,
                                                      bufferConfig);
        }
        WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
#ifdef DEEPEP_EP32_DIRECT96
        const uint32_t index = tokenIdx - scratch.firstOutput;
        auto* rows = reinterpret_cast<__ubuf__ bfloat16_t*>(scratch.dataResTensor.GetPhyAddr());
        auto* weights = reinterpret_cast<__ubuf__ float*>(scratch.topKWeightsTensor.GetPhyAddr()) + localIdx * 6U;
        auto* remote = reinterpret_cast<__ubuf__ float*>(scratch.dataResFp32Tensor.GetPhyAddr());
        if (scratch.remote[index]) FinishOutput<true>(rows, weights, remote, scratch.localMasks[index]);
        else FinishOutput<false>(rows, weights, remote, scratch.localMasks[index]);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
#else
        Cast(scratch.dataResTensor, scratch.dataResFp32Tensor, RoundMode::CAST_RINT, common.tokenHiddenDim);
#endif
        SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID3>();
        DataCopy(output[static_cast<uint64_t>(tokenIdx) * common.tokenHiddenDim], scratch.dataResTensor,
                 common.tokenHiddenDim);
        SetFlag<HardEvent::MTE3_V>(outputBufferEvent);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(bufferIdx));
    }
}

/*
 * 构造 Unpermute 使用的 UB 视图，并返回当前 AIV 对应的 buffer 配置（普通/wave/a8w4 编排共用）。
 * UB 从地址 0 起按下列顺序连续排布（N = inputBufferCount，每段起点=上一段末尾）：
 *   [dataRes    ] (N+1) 个 bf16 槽 × bf16SlotElementCount —— 累加结果 bf16 输出
 *   [dataResFp32] (N+1) 个 fp32 槽 × fp32SlotElementCount —— fp32 累加中间态
 *   [topKWeights] topKWeightsBufferBytes —— 本批 token 的 topk 权重（fp32）
 *   [权重转换区 ] 仅 TopkWeightsType==bf16 时存在（topKWeightsConversionBufferBytes）
 *   [bf16Scale  ] 仅量化 combine 时存在，Align32(ceil(H/32)·2B·扩展系数)
 *   [fp32Scale  ] 仅量化 combine 时存在，Align32(ceil(H/32)·4B·扩展系数)
 */
template <typename TopkWeightsType, int32_t CombineQuantMode>
__aicore__ inline MegaMoeUnpermuteBufferConfig CreateTokenUnpermuteBuffers(const TokenUnpermuteConfig& context,
                                                                           uint32_t tokenHiddenDim,
                                                                           TokenUnpermuteScratch& scratch)
{
    MegaMoeUnpermuteBufferConfig bufferConfig = context.job.jobIndex < context.fullTokenChunkJobCount
                                                    ? context.fullTokenChunkConfig
                                                    : context.tailTokenChunkConfig;

    uint32_t bf16ScaleBufAlign = 0U;
    uint32_t fp32ScaleBufAlign = 0U;
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        uint32_t scaleNum = Ops::Base::CeilDiv(tokenHiddenDim, static_cast<uint32_t>(ALIGN_32));
        bf16ScaleBufAlign = Ops::Base::CeilAlign(
            scaleNum * static_cast<uint32_t>(sizeof(bfloat16_t)) * static_cast<uint32_t>(DEQUANT_BF16_SCALE_EXPANSION),
            static_cast<uint32_t>(ALIGN_32));
        fp32ScaleBufAlign = Ops::Base::CeilAlign(
            scaleNum * static_cast<uint32_t>(sizeof(float)) * static_cast<uint32_t>(DEQUANT_FP32_SCALE_EXPANSION),
            static_cast<uint32_t>(ALIGN_32));
    }

    uint32_t bf16SlotBytes = bufferConfig.bf16SlotElementCount * sizeof(bfloat16_t);
    uint32_t fp32SlotBytes = bufferConfig.fp32SlotElementCount * sizeof(float);
    uint32_t dataResBufBytes = (bufferConfig.inputBufferCount + 1) * bf16SlotBytes;
    uint32_t dataResFp32BufBytes = (bufferConfig.inputBufferCount + 1) * fp32SlotBytes;
#ifdef DEEPEP_EP32_DIRECT96
    // One VF consumes all inputs. A second FP32 slot remains available for the initial route snapshot.
    dataResBufBytes = 8U * 5120U * sizeof(bfloat16_t);
    dataResFp32BufBytes = 2U * 5120U * sizeof(float);
    bufferConfig.inputBufferCount = 1;
    bufferConfig.tokensPerBatch = 2;
    bufferConfig.topKWeightsBufferBytes = 64U;
#endif
    uint32_t dataResAddr = 0U;
    scratch.dataResTensor =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, dataResAddr, dataResBufBytes / sizeof(bfloat16_t));
    uint32_t dataResFp32Addr = dataResAddr + dataResBufBytes;
    scratch.dataResFp32Tensor =
        LocalTensor<float>(TPosition::VECCALC, dataResFp32Addr, dataResFp32BufBytes / sizeof(float));
    uint32_t tempAddr = dataResFp32Addr + dataResFp32BufBytes;

    scratch.topKWeightsTensor =
        LocalTensor<float>(TPosition::VECCALC, tempAddr, bufferConfig.topKWeightsBufferBytes / sizeof(float));
    tempAddr += bufferConfig.topKWeightsBufferBytes;
    if constexpr (Std::IsSame<TopkWeightsType, bfloat16_t>::value) {
        scratch.topKWeightsBf16Tensor = LocalTensor<bfloat16_t>(
            TPosition::VECCALC, tempAddr, bufferConfig.topKWeightsConversionBufferBytes / sizeof(bfloat16_t));
        tempAddr += bufferConfig.topKWeightsConversionBufferBytes;
    }
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        scratch.bf16ScaleTensor =
            LocalTensor<bfloat16_t>(TPosition::VECCALC, tempAddr, bf16ScaleBufAlign / sizeof(bfloat16_t));
        tempAddr += bf16ScaleBufAlign;
        scratch.fp32ScaleTensor = LocalTensor<float>(TPosition::VECCALC, tempAddr, fp32ScaleBufAlign / sizeof(float));
    }
    return bufferConfig;
}

#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
// Stable queues of original row indices, one per half word. Each worker has <= 5 rows.
__aicore__ inline uint32_t OutputRowOrder(const uint32_t* masks, uint32_t count, bool localFirst)
{
    if (count == 1U) return 1U;
    if (count == 2U)
        return (masks[0] != 0U) != localFirst && (masks[1] != 0U) == localFirst ? 0x10002U : 3U;
    uint32_t order = 0U;
    for (uint32_t i = 0; i < count; ++i)
        order |= 1U << (i + ((masks[i] != 0U) == localFirst ? 0U : 16U));
    return order;
}
#endif
// Ordinary rows have reciprocal QP commits. Native rows acquire one partial epoch before
// their first remote DMA. The next launch cannot reuse a source before the last stripe.
template <uint32_t TileM>
__aicore__ inline void OutputStripes(const MoeStageCommonConfig& c, const Params& p, WorkRange range,
                                     uint32_t width, const GlobalTensor<bfloat16_t>& local,
                                     GlobalTensor<bfloat16_t>& output, TokenUnpermuteScratch& scratch)
{
    const uint32_t h = c.tokenHiddenDim, top = c.topK, shared = c.sharedExpertNum;
    const uint32_t elements = (top + shared + 1U) * width;
    LocalTensor<bfloat16_t> rows(TPosition::VECCALC, 0, elements);
    LocalTensor<float> remote(TPosition::VECCALC, elements * 2U, width);
    LocalTensor<float> weights(TPosition::VECCALC, elements * 2U + width * 4U, range.count * top);
    GlobalTensor<float> coeff, partial;
    GlobalTensor<bfloat16_t> extra;
    coeff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.probsGmAddr));
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.peermemInfo.combinePartialRecvPtr));
    if (shared) extra.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.workspaceInfo.sharedExpertResultPtr));
    DataCopyPad(weights, coeff[range.start * top], {1U, range.count * top * 4U, 0U, 0U, 0U},
                {false, 0U, 0U, 0U});
    const auto policy = SelectSharedExpertPolicy(true, shared, c.tokenNum, p.tilingData->sharedFp8);
    const uint32_t groups = Ops::Base::CeilDiv(c.tokenNum, TileM);
    uint32_t readyGroup = ~0U;
#ifdef DEEPEP_EP32_NATIVE
    bool writing = false;
    uint32_t order = OutputRowOrder(scratch.localMasks, range.count, NativeSplitFirstWave(p.tilingData));
#endif
    for (uint32_t row = 0; row < range.count; ++row) {
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t i = __builtin_ctz(order) & 15U;
        order &= order - 1U;
#else
        const uint32_t i = row;
#endif
        const uint32_t t = range.start + i;
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t mask = scratch.localMasks[i];
        const bool incoming = scratch.remote[i];
        // ID reads handed off before OutputStripes. Cached producers have already
        // been acquired on this MTE2, and V_MTE2 protects input reuse between rows.
        const uint32_t acquired = scratch.acquiredRanks;
        AcquireLocalRows(p, scratch, i);
        if (acquired != scratch.acquiredRanks) SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
#else
        auto ids = rows.template ReinterpretCast<int32_t>();
#ifdef DEEPEP_EP32_INT64_IDS
        LoadWideRouteIds(ids, ids[32], p.expertIdxGmAddr, t * top, top);
#else
        GlobalTensor<int32_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.expertIdxGmAddr));
        DataCopyPad(ids, source[t * top], {1U, top * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        uint32_t mask = 0;
        bool incoming = false;
        for (uint32_t k = 0; k < top; ++k) {
            const uint32_t id = ids.GetValue(k);
            if (id >= 32U * c.moeExpertPerRank) continue;
            if (id / (16U * c.moeExpertPerRank) == HierarchicalHost(c.rankId)) mask |= 1U << k;
            else incoming = true;
        }
        SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
#endif
        for (uint32_t x = 0; x < h; x += width) {
            const uint32_t n = h - x < width ? h - x : width;
            for (uint32_t bits = mask; bits;) {
                const uint32_t k = __builtin_ctz(bits), run = bits >> k;
                const uint32_t count = ~run ? __builtin_ctz(~run) : 32U;
                const uint32_t slot = (1U + k) * width;
                const uint64_t src = (t * top + k) * h + x;
#ifdef DEEPEP_EP32_DIRECT96
                if (width == h) DataCopy(rows[slot], local[src], count * h);
                else
#endif
                    DataCopy(rows[slot], local[src],
                             DataCopyParams{static_cast<uint16_t>(count), static_cast<uint16_t>(n / 16U),
                                            static_cast<uint16_t>((h - n) / 16U), static_cast<uint16_t>((width - n) / 16U)});
                bits &= ~((0xffffffffU >> (32U - count)) << k);
            }
            if (shared && readyGroup != t / TileM) {
                auto* flags = reinterpret_cast<__gm__ int32_t*>(p.workspaceInfo.sharedExpertGmm2TileCounterPtr);
                readyGroup = t / TileM;
                for (uint32_t e = 0; e < shared; ++e)
                    WaitUntilGmFlagEquals(GetCombineSyncCounterAddress(flags + e * groups * INT_CACHELINE, readyGroup),
                                          static_cast<int32_t>(Ops::Base::CeilDiv(h, policy.gmm2TileN)));
                SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
            }
            for (uint32_t e = 0; e < shared; ++e)
                DataCopy(rows[(1U + top + e) * width], extra[(e * c.tokenNum + t) * h + x], n);
            if (incoming) {
#ifdef DEEPEP_EP32_NATIVE
                if (!x) {
                    auto* epoch = reinterpret_cast<__gm__ int32_t*>(p.peermemInfo.combinePartialRecvPtr) +
                                  t * PartialStride(h) + h;
                    RoceWaitCommit(epoch, p.tilingData->hierarchicalSequence, HierarchicalGateway(c.rankId),
                                   nullptr, ~0U, t);
                    // RoceWaitCommit already acquires this row for MTE2 on every successful exit.
                }
#endif
                DataCopy(remote, partial[t * PartialStride(h) + x], n);
            }
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#ifdef DEEPEP_EP32_NATIVE
            // Input rows start at slot 1. Only the vector writer needs the previous output credit.
            if (writing) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
#endif
            auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(rows.GetPhyAddr());
            auto* w = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + i * top;
            auto* sum = reinterpret_cast<__ubuf__ float*>(remote.GetPhyAddr());
#ifdef DEEPEP_EP32_DIRECT96
            if (width == h) {
                if (incoming) FinishOutput<true>(dst, w, sum, mask);
                else FinishOutput<false>(dst, w, sum, mask);
            } else
#endif
                asc_vf_call<OutputStripeVF>(dst, w, sum, mask, incoming, top, shared, width, n);
            SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
            DataCopy(output[t * h + x], rows, n);
#ifdef DEEPEP_EP32_NATIVE
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            writing = true;
            if (x + n < h || row + 1U < range.count) SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
#else
            SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
#endif
        }
    }
#ifdef DEEPEP_EP32_NATIVE
    if (writing) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
    }
#endif
}
#endif

// 原型：MegaMoe::Unpermute。执行当前 token 分区的完整 Unpermute 流水。
template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM>
__aicore__ inline void UnpermuteTokens(const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common,
                                       const Params& params, TokenUnpermuteScratch& scratch,
                                       const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
#ifdef DEEPEP_EP32_NATIVE
    const uint32_t id = context.job.jobIndex;
    const bool split = SeparateOutputOwner(params.tilingData) && context.job.totalJobs == 56U;
    if (split && id == 54U) return;  // G27/AIV0 has already closed the producer set.
    const uint32_t worker = split ? ((id & 1U) ? 54U - id / 2U : id / 2U) : id;
    const uint32_t jobs = context.job.totalJobs - static_cast<uint32_t>(split);
    const uint32_t per = common.tokenNum / jobs, extra = common.tokenNum % jobs;
    WorkRange tokenRange{worker * per + (worker < extra ? worker : extra), per + (worker < extra)};
#else
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
#endif
    if (tokenRange.count == 0U) {
        return;
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    if (UseInputEarlyClosure(params.tilingData, params.inputScaleGmAddr != nullptr) && params.tilingData->aicNum == BF16_DECODE_AICS) {
        auto ids = scratch.dataResFp32Tensor[bufferConfig.fp32SlotElementCount].template ReinterpretCast<uint32_t>();
#ifdef DEEPEP_EP32_NATIVE
        // Partial visibility is indexed by original token. Only the sender needs the compact QP ordinal.
        const uint32_t begin = tokenRange.start * common.topK, words = tokenRange.count * common.topK;
#ifdef DEEPEP_EP32_INT64_IDS
        auto narrow = ids.template ReinterpretCast<int32_t>();
        LoadWideRouteIds(narrow, narrow[(words + 7U) / 8U * 8U], params.expertIdxGmAddr, begin, words);
#else
        GlobalTensor<uint32_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.expertIdxGmAddr));
        DataCopyPad(ids, source[begin], {1U, words * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        scratch.firstOutput = tokenRange.start;
        for (uint32_t i = 0; i < tokenRange.count; ++i) {
            for (uint32_t k = 0; k < common.topK; ++k) {
                const uint32_t id = ids.GetValue(i * common.topK + k);
                if (id >= 32U * common.moeExpertPerRank) continue;
                const uint32_t rank = id / common.moeExpertPerRank;
                if (rank / 16U == common.rankId / 16U) {
                    scratch.localMasks[i] |= 1U << k;
                    scratch.producers[i] |= 1U << (rank % 16U);
                } else scratch.remote[i] = true;
            }
        }
        SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
#else
        // Reuse the raw int64 scratch for both masks after narrowing. Carry the QP prefix across chunks.
        const uint32_t batch = bufferConfig.fp32SlotElementCount / (3U * common.topK) / 8U * 8U;
        uint32_t count = 0;
        scratch.firstOutput = tokenRange.start;
        for (uint32_t first = 0; first < common.tokenNum; first += batch) {
            const uint32_t rows = common.tokenNum - first < batch ? common.tokenNum - first : batch;
            const uint32_t words = rows * common.topK;
            auto masks = ids[(words + 7U) / 8U * 8U];
#ifdef DEEPEP_EP32_INT64_IDS
            auto signedIds = ids.template ReinterpretCast<int32_t>();
            LoadWideRouteIds(signedIds, signedIds[(words + 7U) / 8U * 8U], params.expertIdxGmAddr, first * common.topK, words);
#else
            GlobalTensor<uint32_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.expertIdxGmAddr));
            DataCopyPad(ids, source[first * common.topK], {1U, words * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#endif
            const uint32_t width = common.moeExpertPerRank * HIERARCHICAL_RANKS_PER_HOST;
            auto* ptr = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
            auto* out = reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr());
            asc_vf_call<RouteHostMasksVF<false>>(ptr, out, nullptr, nullptr, rows, common.topK,
                                                 (1U - HierarchicalHost(common.rankId)) * width, width, 0U, 0U);
            SyncFuncStatic<HardEvent::V_S, EVENT_ID0>();
            for (uint32_t j = 0; j < rows; ++j) {
                const uint32_t t = first + j;
                const uint32_t remoteMask = masks.GetValue(j);
                const bool remote = remoteMask != 0U;
                if (t >= tokenRange.start && t < tokenRange.start + tokenRange.count) {
                    scratch.incomingQp[t - tokenRange.start] = remote ? static_cast<int32_t>(count) : -1;
                    scratch.localMasks[t - tokenRange.start] = masks.GetValue((rows + 7U) / 8U * 8U + j);
                }
                count += remote;
            }
            SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
        }
        for (uint32_t i = 0; i < tokenRange.count; ++i)
            if (scratch.incomingQp[i] >= 0)
                scratch.incomingQp[i] = CompactOwner(params.tilingData, scratch.incomingQp[i], count);
#endif
    }
#endif
    int32_t jobLen = static_cast<int32_t>(tokenRange.count);
    int32_t jobOffset = static_cast<int32_t>(tokenRange.start);
    GlobalTensor<bfloat16_t> expandedX;
    expandedX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));

#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
    if (UseInputEarlyClosure(params.tilingData, true)) {
#else
    if (UseHierarchicalCombineReduction(params.tilingData) &&
        !UseInputEarlyClosure(params.tilingData, params.inputScaleGmAddr != nullptr)) {
#endif
        const uint32_t limit = params.tilingData->roceScratchUbOffset < ROUTED_UB_BASE ?
                               params.tilingData->roceScratchUbOffset : ROUTED_UB_BASE;
        const uint32_t maxRows = Ops::Base::CeilDiv(256U, context.job.totalJobs < 28U ? context.job.totalJobs : 28U);
        const uint32_t reserve = Ops::Base::CeilAlign(maxRows * common.topK * 4U, 32U);
        const uint32_t cost = 2U * (common.topK + common.sharedExpertNum + 1U) + 4U + (common.topK >= 3U ? 4U : 0U);
        const uint32_t fit = limit > reserve ? (limit - reserve) / cost / 64U * 64U : 0U;
        const uint32_t width = fit < common.tokenHiddenDim ? fit : common.tokenHiddenDim;
        if (width && tokenRange.count <= maxRows &&
#ifndef DEEPEP_EP32_NATIVE
            width < common.tokenHiddenDim &&
#endif
            (common.topK + common.sharedExpertNum + 1U) * width * 2U >= 384U) {
            OutputStripes<Gmm1TileM>(common, params, tokenRange, width, expandedX, output, scratch);
            return;
        }
    }
#endif
    constexpr TEventID outputBufferEvent = EVENT_ID0;
    SetFlag<HardEvent::MTE3_V>(outputBufferEvent);
#ifdef DEEPEP_EP32_NATIVE
    // When weights span batches, use the same ordering across the whole worker range.
    const bool separate = jobLen > bufferConfig.tokensPerBatch;
    uint32_t order = separate ? OutputRowOrder(scratch.localMasks, jobLen, NativeSplitFirstWave(params.tilingData)) : 0U;
    const int32_t step = separate ? 1 : jobLen;
#else
    const int32_t step = bufferConfig.tokensPerBatch;
#endif
    for (int32_t start = 0; start < jobLen; start += step) {
        const int32_t batchTokenCount = start + step > jobLen ? jobLen - start : step;
        int32_t offset = start;
#ifdef DEEPEP_EP32_NATIVE
        if (order) {
            offset = __builtin_ctz(order) & 15U;
            order &= order - 1U;
        }
#endif
        ProcessTokenUnpermuteBatch<CombineMode, TopkWeightsType, TopkWeightsPrefetch, Gmm1TileM>(
            context, common, params, scratch, bufferConfig, expandedX, output, jobOffset, offset,
            batchTokenCount, outputBufferEvent);
    }
    WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_UNPERMUTE_H
