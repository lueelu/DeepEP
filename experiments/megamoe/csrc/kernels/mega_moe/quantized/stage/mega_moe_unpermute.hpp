// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_H

#include "../../common/mega_moe_mxfp8_utils.hpp"
#include "../common/mega_moe_hybrid_schedule.hpp"
#include "../common/mega_moe_utils.hpp"
#include "mega_moe_unpermute_fused.hpp"
#include "mega_moe_sentinel.hpp"
#include "mega_moe_combine_rms.hpp"

namespace MegaMoeOptimizedImpl {

using namespace AscendC;

struct TokenUnpermuteConfig {
    AivJobContext job;
    uint32_t quantTokenSizeBytes;
    uint32_t fullTokenChunkJobCount;
    MegaMoeUnpermuteBufferConfig fullTokenChunkConfig;
    MegaMoeUnpermuteBufferConfig tailTokenChunkConfig;
};

struct TokenUnpermuteScratch {
    LocalTensor<bfloat16_t> dataResTensor;
    LocalTensor<float> dataResFp32Tensor;
    LocalTensor<float> topKWeightsTensor;
    LocalTensor<float> fp32ScaleTensor;
    LocalTensor<bfloat16_t> bf16ScaleTensor;
    LocalTensor<bfloat16_t> topKWeightsBf16Tensor;
};

// A zero mask denotes a contiguous prefix. Otherwise bits are relative to
// the original AIV range, including when the first token is still missing.
struct EarlyReduction {
    uint32_t count = 0U;
    uint32_t mask = 0U;
};

constexpr uint32_t HYBRID_WINDOW_ROWS = 16U;

__aicore__ inline bool ReducedToken(uint32_t mask, uint32_t local)
{
    return mask != 0U && ((mask >> local) & 1U) != 0U;
}

// 加载并转换一批 top-k 权重。
template <typename TopkWeightsType>
__aicore__ inline void LoadTokenUnpermuteWeights(const MoeStageCommonConfig& common, const Params& params,
                                                 TokenUnpermuteScratch& scratch, int32_t jobOffset,
                                                 int32_t batchTokenOffset, int32_t batchTokenCount)
{
    if (params.tilingData->topkWeightsPrefetch != 0U) {
        // pre-quant路径已在SwiGLU中应用过，所有Combine实现都必须避免重复加权。
        Duplicate(scratch.topKWeightsTensor, 1.0F, batchTokenCount * common.topK);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return;
    }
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
    {
        DataCopy(dataInBf16, expandedX[expertInputIndex * common.tokenHiddenDim], common.tokenHiddenDim);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        Cast(dataInFp32, dataInBf16, RoundMode::CAST_NONE, common.tokenHiddenDim);
    }
}

// 累加一个 token 对应的全部 MoE 专家输入。
template <uint8_t CombineMode, bool TopkWeightsPrefetch>
__aicore__ inline void AccumulateMoeExpertsForToken(const TokenUnpermuteConfig& context,
                                                    const MoeStageCommonConfig& common, const Params& params,
                                                    TokenUnpermuteScratch& scratch, int32_t tokenIdx, int32_t localIdx,
                                                    const GlobalTensor<bfloat16_t>& expandedX,
                                                    const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    GlobalTensor<int32_t> routeIds;
    routeIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
    bool hasRoutedValue = false;
    for (int32_t expertIdx = 0; expertIdx < static_cast<int32_t>(common.topK); ++expertIdx) {
        // -1不产生远端Combine写回，必须跳过；读取未初始化槽再乘零仍可能传播NaN。
        if (params.tilingData->variableTokenCounts != 0U &&
            routeIds.GetValue(static_cast<uint64_t>(tokenIdx) * common.topK + expertIdx) < 0)
            continue;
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
        if (!hasRoutedValue) {
            {
                float expertScale = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
                Muls(scratch.dataResFp32Tensor, dataInFp32, expertScale, common.tokenHiddenDim);
            }
        } else {
            {
                float expertScale = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
                Muls(dataInFp32, dataInFp32, expertScale, common.tokenHiddenDim);
                PipeBarrier<PIPE_V>();
            }
            Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
        }
        hasRoutedValue = true;
        SetFlag<HardEvent::V_MTE2>(event);
    }
    if (!hasRoutedValue) {
        Duplicate(scratch.dataResFp32Tensor, 0.0F, common.tokenHiddenDim);
        PipeBarrier<PIPE_V>();
    }
}

// 共享结果在本卡 GM，逐 M 组等到所有 N 块写回完成后才能读取。
template <uint32_t Gmm1TileM>
__aicore__ inline void WaitForSharedExpertResult(const MoeStageCommonConfig& common, const Params& params,
                                                 uint32_t tokenGroupIndex, uint32_t sharedExpertIdx)
{
    uint32_t tokenGroupCount = Ops::Base::CeilDiv(common.tokenNum, Gmm1TileM);
    uint64_t sharedExpertStride = static_cast<uint64_t>(tokenGroupCount) * INT_CACHELINE;
    __gm__ int32_t* counterAddr = GetCombineSyncCounterAddress(
        reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.sharedExpertGmm2TileCounterPtr) +
            static_cast<uint64_t>(sharedExpertIdx) * sharedExpertStride,
        tokenGroupIndex);
    const auto sharedPolicy = SelectSharedExpertPolicy(params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4,
                                                       common.sharedExpertNum, common.tokenNum);
    uint32_t gmm2NTilesPerGroup = Ops::Base::CeilDiv(common.tokenHiddenDim, sharedPolicy.gmm2TileN);
    WaitUntilGmFlagEquals(counterAddr, static_cast<int32_t>(gmm2NTilesPerGroup));
}

template <uint32_t Gmm1TileM>
__aicore__ inline void AccumulateSharedExpertForToken(const MoeStageCommonConfig& common, const Params& params,
                                                      TokenUnpermuteScratch& scratch, int32_t tokenIdx,
                                                      int32_t localIdx, uint32_t sharedExpertIdx,
                                                      const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    WaitForSharedExpertResult<Gmm1TileM>(common, params, static_cast<uint32_t>(tokenIdx) / Gmm1TileM, sharedExpertIdx);
    GlobalTensor<bfloat16_t> sharedResult;
    sharedResult.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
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
}

template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM>
__aicore__ inline void ProcessTokenUnpermuteBatch(
    const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common, const Params& params,
    TokenUnpermuteScratch& scratch, const MegaMoeUnpermuteBufferConfig& bufferConfig,
    const GlobalTensor<bfloat16_t>& expandedX, GlobalTensor<bfloat16_t>& output, int32_t jobOffset,
    int32_t batchTokenOffset, int32_t batchTokenCount, TEventID outputBufferEvent, uint32_t completedMask)
{
    {
        LoadTokenUnpermuteWeights<TopkWeightsType>(common, params, scratch, jobOffset, batchTokenOffset,
                                                   batchTokenCount);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(bufferIdx));
    }
    for (int32_t localIdx = 0; localIdx < batchTokenCount; ++localIdx) {
        if (ReducedToken(completedMask, batchTokenOffset + localIdx)) continue;
        int32_t tokenIdx = jobOffset + batchTokenOffset + localIdx;
        AccumulateMoeExpertsForToken<CombineMode, TopkWeightsPrefetch>(context, common, params, scratch, tokenIdx,
                                                                       localIdx, expandedX, bufferConfig);
        for (uint32_t sharedExpertIdx = 0; sharedExpertIdx < common.sharedExpertNum; ++sharedExpertIdx) {
            AccumulateSharedExpertForToken<Gmm1TileM>(common, params, scratch, tokenIdx, localIdx, sharedExpertIdx,
                                                      bufferConfig);
        }
        WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
        Cast(scratch.dataResTensor, scratch.dataResFp32Tensor, RoundMode::CAST_RINT, common.tokenHiddenDim);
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

    uint32_t bf16SlotBytes = bufferConfig.bf16SlotElementCount * sizeof(bfloat16_t);
    uint32_t fp32SlotBytes = bufferConfig.fp32SlotElementCount * sizeof(float);
    uint32_t dataResBufBytes = (bufferConfig.inputBufferCount + 1) * bf16SlotBytes;
    uint32_t dataResFp32BufBytes = (bufferConfig.inputBufferCount + 1) * fp32SlotBytes;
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

    return bufferConfig;
}

#if defined(__DAV_C310__)
// Keep event 2 available for the weight batch. MTE3 releases each slot
// only after writing its output, including the drain of a partial ring.
__aicore__ inline TEventID TripleSlotEvent(uint32_t slot)
{
    return slot == 2U ? EVENT_ID3 : static_cast<TEventID>(slot);
}

template <uint32_t Gmm1TileM>
__aicore__ inline void TripleTokenUnpermute(const MoeStageCommonConfig& common, const Params& params,
                                            TokenUnpermuteScratch& scratch, const WorkRange& range,
                                            const GlobalTensor<bfloat16_t>& input, GlobalTensor<bfloat16_t>& output,
                                            uint32_t completedMask)
{
    constexpr uint32_t H = 5120U, K = 6U, slotElements = (K + 1U) * H;
    LocalTensor<bfloat16_t> packed(TPosition::VECCALC, 0U, 3U * slotElements);
    GlobalTensor<bfloat16_t> shared;
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
    const bool preweighted = HybridPreweighted(*params.tilingData);
    if (!preweighted) LoadTokenUnpermuteWeights<float>(common, params, scratch, range.start, 0U, range.count);
    WaitForSharedExpertResult<Gmm1TileM>(common, params, range.start / Gmm1TileM, 0U);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    uint32_t next = 0U, issued = 0U, consumed = 0U;
    for (uint32_t local = 0U; local < range.count; ++local) {
        if (ReducedToken(completedMask, local)) continue;
        // Fill ahead before the first VF, then replenish the oldest slot.
        // Skipped tokens consume neither a slot nor a pipeline event.
        while (issued - consumed < 3U && next < range.count) {
            const uint32_t row = next++;
            if (ReducedToken(completedMask, row)) continue;
            const uint32_t token = range.start + row;
            const uint32_t slot = issued++ % 3U;
            const auto event = TripleSlotEvent(slot);
            auto tile = packed[slot * slotElements];
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            DataCopy(tile, input[token * K * H], K * H);
            DataCopy(tile[K * H], shared[token * H], H);
            SetFlag<HardEvent::MTE2_V>(event);
        }
        const uint32_t slot = consumed++ % 3U;
        const auto event = TripleSlotEvent(slot);
        auto tile = packed[slot * slotElements];
        WaitFlag<HardEvent::MTE2_V>(event);
        auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(tile.GetPhyAddr());
        auto* weights = reinterpret_cast<__ubuf__ float*>(scratch.topKWeightsTensor.GetPhyAddr());
        if (preweighted) WeightedUnpermuteVf<true, true>(data, weights, K, H);
        else WeightedUnpermuteVf<true>(data, weights + local * K, K, H);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopy(output[(range.start + local) * H], tile, H);
        SetFlag<HardEvent::MTE3_MTE2>(event);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
}

// 仅复用host已经批准的dataRes/dataResFp32前缀，不侵占其后的top-k权重区。
// 同一token的top-k结果在GM连续，以一次2D搬运收集；两个槽分别由MTE3归还。
template <bool HasSharedOutput, uint32_t Gmm1TileM>
__aicore__ inline bool TryFusedTokenUnpermute(const MoeStageCommonConfig& common, const Params& params,
                                              TokenUnpermuteScratch& scratch,
                                              const MegaMoeUnpermuteBufferConfig& buffers, const WorkRange& range,
                                              const GlobalTensor<bfloat16_t>& input, GlobalTensor<bfloat16_t>& output,
                                              EarlyReduction completed = {})
{
    const uint32_t prefixBytes = (buffers.inputBufferCount + 1U) * (buffers.bf16SlotElementCount * sizeof(bfloat16_t) +
                                                                    buffers.fp32SlotElementCount * sizeof(float));
    constexpr uint32_t sharedRows = HasSharedOutput ? 1U : 0U;
    const uint32_t rowsPerToken = common.topK + sharedRows;
    const uint32_t capacity = common.topK == 0U ? 0U : prefixBytes / (2U * rowsPerToken * sizeof(bfloat16_t));
    uint32_t chunk = (capacity / 128U) * 128U;
    chunk = chunk < common.tokenHiddenDim ? chunk : common.tokenHiddenDim;
    // 非整向量尾部保留原实现；不能越界读GM或使用未初始化的BF16 lane。
    if (params.tilingData->variableTokenCounts != 0U || common.sharedExpertNum != sharedRows ||
        common.tokenHiddenDim % 128U != 0U || chunk == 0U || common.topK > 65535U) {
        return false;
    }
    const uint32_t slotElements = rowsPerToken * chunk;
    if constexpr (HasSharedOutput) {
        // One approved weight batch and one shared group must cover all
        // three full-width slots. Smaller UB plans keep the two-slot path.
        if (HybridTriple(*params.tilingData) && common.tokenHiddenDim == 5120U && common.topK == 6U &&
            range.count <= HYBRID_WINDOW_ROWS && range.count - completed.count >= 3U &&
            range.count <= static_cast<uint32_t>(buffers.tokensPerBatch) &&
            range.start / Gmm1TileM == (range.start + range.count - 1U) / Gmm1TileM &&
            prefixBytes >= 3U * rowsPerToken * common.tokenHiddenDim * sizeof(bfloat16_t)) {
            TripleTokenUnpermute<Gmm1TileM>(common, params, scratch, range, input, output, completed.mask);
            return true;
        }
    }
    LocalTensor<bfloat16_t> packed(TPosition::VECCALC, 0U, 2U * slotElements);
    GlobalTensor<bfloat16_t> sharedResult;
    uint32_t lastSharedGroup = ~uint32_t{0};
    if constexpr (HasSharedOutput) {
        sharedResult.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
    }
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t sequence = 0U;
    const bool preweighted = HasSharedOutput && HybridPreweighted(*params.tilingData);
    for (uint32_t batch = 0; batch < range.count; batch += buffers.tokensPerBatch) {
        const uint32_t count = Min(static_cast<uint32_t>(buffers.tokensPerBatch), range.count - batch);
        if (!preweighted) LoadTokenUnpermuteWeights<float>(common, params, scratch, range.start, batch, count);
        for (uint32_t local = 0; local < count; ++local) {
            if constexpr (HasSharedOutput) {
                if (ReducedToken(completed.mask, batch + local)) continue;
            }
            const uint64_t token = range.start + batch + local;
            if constexpr (HasSharedOutput) {
                const uint32_t group = token / Gmm1TileM;
                // 本核顺序处理连续 token，已就绪的组在本次 launch 内无需重复轮询。
                if (group != lastSharedGroup) {
                    WaitForSharedExpertResult<Gmm1TileM>(common, params, group, 0U);
                    lastSharedGroup = group;
                }
            }
            for (uint32_t channel = 0; channel < common.tokenHiddenDim; channel += chunk) {
                const uint32_t columns = Min(chunk, common.tokenHiddenDim - channel);
                const uint32_t slot = sequence++ % 2U;
                const auto event = static_cast<TEventID>(slot);
                auto tile = packed[slot * slotElements];
                WaitFlag<HardEvent::MTE3_MTE2>(event);
                DataCopyPad(
                    tile, input[token * common.topK * common.tokenHiddenDim + channel],
                    {static_cast<uint16_t>(common.topK), columns * 2U, (common.tokenHiddenDim - columns) * 2U, 0U, 0U},
                    {false, 0U, 0U, 0U});
                if constexpr (HasSharedOutput) {
                    // 共享行来自本地 workspace，追加到本次实际宽度的 TopK 紧凑行之后。
                    DataCopy(tile[common.topK * columns], sharedResult[token * common.tokenHiddenDim + channel],
                             columns);
                }
                SetFlag<HardEvent::MTE2_V>(event);
                WaitFlag<HardEvent::MTE2_V>(event);
                auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(tile.GetPhyAddr());
                auto* weights = reinterpret_cast<__ubuf__ float*>(scratch.topKWeightsTensor.GetPhyAddr());
                if (preweighted) WeightedUnpermuteVf<true, true>(data, weights, common.topK, columns);
                else WeightedUnpermuteVf<HasSharedOutput>(data, weights + local * common.topK, common.topK, columns);
                SetFlag<HardEvent::V_MTE3>(event);
                WaitFlag<HardEvent::V_MTE3>(event);
                DataCopy(output[token * common.tokenHiddenDim + channel], tile, columns);
                SetFlag<HardEvent::MTE3_MTE2>(event);
            }
        }
        // 下一批会覆写同一权重区，必须保证本批VF已经读完权重；不排空输出MTE3。
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    return true;
}
#endif

// The two banks share a base derived from max_tokens. Every AIV reads its
// own counter before input publication; both handshake modes advance twice.
__aicore__ inline void SelectCombineBank(PeermemInfo& mem, const MegaMoeOptimizedTilingData* t, uint32_t core)
{
    if constexpr (g_coreType == AIV) {
        if (!t->earlyReduce) return;
        auto* epoch = reinterpret_cast<__gm__ int32_t*>(mem.rankSyncInWorldPtr + RANK_SYNC_COUNTER_OFFSET_BYTES +
                                                       static_cast<uint64_t>(core) * RANK_SYNC_COUNTER_SLOT_BYTES);
        const uint32_t bank = (static_cast<uint32_t>(ReadGmByPassDCache(epoch)) >> 1U) & 1U;
        mem.combineSendPtr += static_cast<uint64_t>(bank) * t->numMaxTokensPerRank * t->topK * t->h * 2U;
    }
}

#if defined(__DAV_C310__)
// The Flash plan guarantees H5120/K6, pre-quant weighting and at most one
// shared expert. Both sides of the output handshake use the same RMS order.
template <bool CheckReady, bool Normalize, bool Window = false>
__aicore__ inline EarlyReduction ReduceFlashRows(const WorkRange& range, const MoeStageCommonConfig& common,
                                                const Params& params)
{
    static_assert(!Window || (CheckReady && !Normalize));
    constexpr uint32_t H = 5120U, K = 6U, rows = H * K;
    constexpr uint32_t offset = (K + 1U) * H * sizeof(bfloat16_t);
    constexpr uint32_t weightOffset = offset + 256U;
    constexpr uint32_t squaresOffset = weightOffset + H * sizeof(bfloat16_t);
    static_assert(squaresOffset + 64U * sizeof(float) <= 256U * 1024U);
    LocalTensor<bfloat16_t> tile(TPosition::VECCALC, 0U, rows + H);
    LocalTensor<uint32_t> pending(TPosition::VECCALC, offset, 64U);
    // The pre-weighted sum and the RMS variant have disjoint lifetimes here.
    LocalTensor<float> weights(TPosition::VECCALC, weightOffset, 64U);
    LocalTensor<bfloat16_t> gamma(TPosition::VECCALC, weightOffset, H);
    LocalTensor<float> squares(TPosition::VECCALC, squaresOffset, 64U);
    GlobalTensor<bfloat16_t> input, shared, output, rms;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
    if (common.sharedExpertNum)
        shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
    const bool preweighted = HybridPreweighted(*params.tilingData);
    if constexpr (Normalize) {
        rms.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.rmsWeight));
    } else if (!preweighted) {
        Duplicate(weights, 1.0F, 64U);
    }
    uint32_t lastSharedGroup = ~uint32_t{0};
    EarlyReduction done{};
    uint32_t consecutiveMisses = 0U;
    for (uint32_t scan = 0; scan < (Window ? 2U : 1U) * range.count; ++scan) {
        uint32_t i = scan;
        if constexpr (Window) {
            // Cross one gap per run of misses. A full productive pass may
            // retry up to four holes with the same two-miss cutoff.
            if (scan >= range.count) {
                if (!done.count || range.count == done.count || range.count - done.count > 4U) break;
                if (scan == range.count) consecutiveMisses = 0U;
                i -= range.count;
                if (ReducedToken(done.mask, i)) continue;
            }
        }
        const uint32_t token = range.start + i;
        const uint32_t group = token / L1_TILE_M_256;
        if (common.sharedExpertNum && group != lastSharedGroup) {
            if constexpr (CheckReady) {
                auto* counter = GetCombineSyncCounterAddress(
                    reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.sharedExpertGmm2TileCounterPtr), group);
                const auto policy = SelectSharedExpertPolicy(
                    params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4, 1U, common.tokenNum);
                if (ReadGmByPassDCache(counter) != static_cast<int32_t>(Ops::Base::CeilDiv(H, policy.gmm2TileN))) {
                    if constexpr (Window) return done;
                    return {i, 0U};
                }
            } else {
                WaitForSharedExpertResult<L1_TILE_M_256>(common, params, group, 0U);
            }
            lastSharedGroup = group;
        }
        if constexpr (Normalize) {
            // Load once per active AIV, only after a potential early return.
            if (i == 0U) DataCopy(gamma, rms, H);
        }
        DataCopy(tile, input[token * rows], rows);
        if (common.sharedExpertNum) DataCopy(tile[rows], shared[token * H], H);
        SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID0>();
        auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(tile.GetPhyAddr());
        if constexpr (CheckReady) {
            CheckCombineTile(data, rows, reinterpret_cast<__ubuf__ uint32_t*>(pending.GetPhyAddr()));
            SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID0>();
            if (pending.GetValue(0) != 0U) {
                if constexpr (Window) {
                    if (++consecutiveMisses == 2U) return done;
                    SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID0>();
                    continue;
                }
                return {i, 0U};
            }
        }
        if constexpr (Normalize) {
            auto* sum = reinterpret_cast<__ubuf__ float*>(squares.GetPhyAddr());
            FlashRmsCombineVf<H>(data, K + common.sharedExpertNum, sum);
            FlashRmsNormVf<H>(data, reinterpret_cast<__ubuf__ bfloat16_t*>(gamma.GetPhyAddr()), params.rmsEps, sum);
        } else {
            auto* w = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr());
            if (preweighted) WeightedUnpermuteVf<true, true>(data, w, K, H);
            else if (common.sharedExpertNum) WeightedUnpermuteVf<true>(data, w, K, H);
            else WeightedUnpermuteVf<false>(data, w, K, H);
        }
        SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID0>();
        DataCopy(output[token * H], tile, H);
        SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID0>();
        if constexpr (Window) {
            consecutiveMisses = 0U;
            done.mask |= 1U << i;
            ++done.count;
        }
    }
    if constexpr (Window) return done;
    return {range.count, 0U};
}
#endif

// Early reduction never waits on a remote peer. All remaining tokens,
// including any real 0xffff values, are consumed after the handshake.
__aicore__ inline EarlyReduction ReduceReadyPrefix(const TokenUnpermuteConfig& context,
                                                   const MoeStageCommonConfig& common, const Params& params)
{
#if defined(__DAV_C310__)
    if (params.tilingData->earlyReduce == 0U) return {};
    const auto range = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    if (!range.count) return {};
    if (HybridWindow(*params.tilingData) && params.rmsWeight == nullptr && range.count <= HYBRID_WINDOW_ROWS &&
        range.start / L1_TILE_M_256 == (range.start + range.count - 1U) / L1_TILE_M_256) {
        return ReduceFlashRows<true, false, true>(range, common, params);
    }
    return params.rmsWeight != nullptr ? ReduceFlashRows<true, true>(range, common, params)
                                       : ReduceFlashRows<true, false>(range, common, params);
#else
    return {};
#endif
}

// A launch owns its bank until its readers have drained. The intervening
// launch's output handshake prevents any remote writer from lapping it.
__aicore__ inline void RecycleCombineRows(const TokenUnpermuteConfig& context,
                                          const MoeStageCommonConfig& common, const Params& params)
{
#if defined(__DAV_C310__)
    if (!params.tilingData->earlyReduce) return;
    const auto range = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    if (!range.count) return;
    PipeBarrier<PIPE_ALL>();
    constexpr uint32_t words = 5120U * 6U / 2U;
    LocalTensor<uint32_t> fill(TPosition::VECCALC, 0U, words);
    FillCombineSentinel(reinterpret_cast<__ubuf__ uint32_t*>(fill.GetPhyAddr()), words);
    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID0>();
    GlobalTensor<uint32_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.peermemInfo.combineSendPtr));
    for (uint32_t i = 0; i < range.count; ++i) DataCopy(dst[(range.start + i) * words], fill, words);
    PipeBarrier<PIPE_ALL>();
#endif
}

// 原型：MegaMoe::Unpermute。执行当前 token 分区的完整 Unpermute 流水。
template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM>
__aicore__ inline void UnpermuteTokens(const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common,
                                       const Params& params, TokenUnpermuteScratch& scratch,
                                       const MegaMoeUnpermuteBufferConfig& bufferConfig, EarlyReduction completed = {})
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    if (tokenRange.count == completed.count) return;
    if (completed.mask == 0U) {
        tokenRange.start += completed.count;
        tokenRange.count -= completed.count;
        completed.count = 0U;
    }
#if defined(__DAV_C310__)
    if (params.rmsWeight != nullptr) {
        ReduceFlashRows<false, true>(tokenRange, common, params);
        return;
    }
#endif
    int32_t jobLen = static_cast<int32_t>(tokenRange.count);
    int32_t jobOffset = static_cast<int32_t>(tokenRange.start);
    GlobalTensor<bfloat16_t> expandedX;
    expandedX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));

#if defined(__DAV_C310__)
    if constexpr (CombineMode == COMBINE_NO_QUANT && !TopkWeightsPrefetch &&
                  Std::IsSame<TopkWeightsType, float>::value) {
        // 3510下DISABLE映射硬件mode4=NOTALLOC_KEEP，与DS归并读策略一致。
        // 保留已有L2命中、不为一次性消费分配新行；不改完成边界或数据布局。
        expandedX.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        if (TryFusedTokenUnpermute<false, Gmm1TileM>(common, params, scratch, bufferConfig, tokenRange, expandedX,
                                                     output)) {
            return;
        }
#if defined(DEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE)
        if (common.sharedExpertNum == 1U && TryFusedTokenUnpermute<true, Gmm1TileM>(
                common, params, scratch, bufferConfig, tokenRange, expandedX, output, completed)) {
            return;
        }
#endif
    }
#endif

    constexpr TEventID outputBufferEvent = EVENT_ID0;
    SetFlag<HardEvent::MTE3_V>(outputBufferEvent);
    for (int32_t batchTokenOffset = 0; batchTokenOffset < jobLen; batchTokenOffset += bufferConfig.tokensPerBatch) {
        int32_t batchTokenCount = batchTokenOffset + bufferConfig.tokensPerBatch > jobLen ? jobLen - batchTokenOffset
                                                                                          : bufferConfig.tokensPerBatch;
        ProcessTokenUnpermuteBatch<CombineMode, TopkWeightsType, TopkWeightsPrefetch, Gmm1TileM>(
            context, common, params, scratch, bufferConfig, expandedX, output, jobOffset, batchTokenOffset,
            batchTokenCount, outputBufferEvent, completed.mask);
    }
    WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
}

}  // namespace MegaMoeOptimizedImpl

#endif  // DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_H
