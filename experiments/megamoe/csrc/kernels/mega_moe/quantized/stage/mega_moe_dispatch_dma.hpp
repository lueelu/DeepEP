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

#pragma once

#include "../common/mega_moe_utils.hpp"
#include "../common/mega_moe_peer_rows.hpp"
#include "mega_moe_token_quant.hpp"
#include "../common/aiv1_async_events.hpp"

namespace MegaMoeOptimizedImpl {

using namespace AscendC;

// Token Dispatch 的阶段私有配置。任务分工(BlockJobContext)与 count 槽位(BlockWorkspaceContext)
// 与 GMM 阶段共用编排层的同一份实例，不在此重复持有。
struct TokenDispatchConfig {
    uint64_t maxOutputSize;
    MegaMoeDispatchBufferConfig bufferConfig;
    uint64_t routeIndexAlignSize;
    uint64_t quantWinOffset;
    uint32_t quantTokenAlignBytes;
    uint32_t quantScaleAlignBytes;
    uint32_t quantTokenScaleAlignBytes;
    uint32_t ranksPerNode;
    bool pairEligible;
};

template <typename ActivationType>
struct TokenDispatchScratch {
    PeerRowLimitsCache peerRowLimitsCache{};  // 标量对象状态；与可复用的 UB Tensor 内容分离。
    GlobalTensor<int32_t> expertRevNumsGlobalTensor;
    GlobalTensor<int32_t> cumsumInfoGlobalTensor;
    LocalTensor<int32_t> validTopkIndexTensor;
    LocalTensor<int32_t> cumsumInfoTensor;
    // Contiguous runtime-sized ring. A slot view is built from this UB base on demand.
    uint32_t copyTmpBaseAddr;
    LocalTensor<int32_t> metaInfoTensor;  // Destination row and weight index for each in-flight slot.
    LocalTensor<int32_t> expertTokenNumsOutTensor;
    int64_t revTokenElemCnt;
    int64_t revScaleElemCnt;
};

// 行槽/credit跨专家owner范围存活；真正完成后才能发布ready，三类任务的常驻UB互不覆盖。
struct DispatchCopyProgress {
    uint32_t issuedRows = 0U;
    uint32_t storedRows = 0U;
    uint32_t pairHeads = 0U;  // Each pending 2D copy owns two adjacent slots and one full event.
};

// 由 tiling/peermem/quant 配置装配 Token Dispatch 阶段配置（普通与 wave 编排模板共用）。
__aicore__ inline TokenDispatchConfig CreateTokenDispatchConfig(const Params& params,
                                                                const QuantProcessConfig& quantProcessConfig)
{
    uint64_t quantWinOffset =
        static_cast<uint64_t>(params.peermemInfo.quantTokenScalePtr - params.peermemInfo.rankSyncInWorldPtr);
    const auto* t = params.tilingData;
    const uint32_t payload = t->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4 ? 2560U : 5120U;
    const uint32_t experts = t->epWorldSize * t->moeExpertPerRank;
    const bool pairEligible =
        (t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 || t->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4) &&
        t->h == 5120U && t->hiddenDim == 4608U && t->topK == 6U &&
        (experts == 384U || experts == 448U) && t->sharedExpertNum <= 1U &&
        t->variableTokenCounts == 0U && t->bs > 0U && t->bs <= 1024U &&
        t->dispatchBufferConfig.bufferCount >= 2 &&
        t->dispatchBufferConfig.bufferCount <= static_cast<int32_t>(Aiv1AsyncEvents::DispatchSlots) &&
        quantProcessConfig.quantTokenAlignBytes == payload && quantProcessConfig.quantScaleAlignBytes == 160U &&
        quantProcessConfig.quantTokenScaleAlignBytes == payload + 160U + (t->topkWeightsPrefetch ? 32U : 0U) &&
        t->dispatchBufferConfig.copyBufferBytes == quantProcessConfig.quantTokenScaleAlignBytes;
    return {.maxOutputSize = params.tilingData->maxOutputSize,
            .bufferConfig = params.tilingData->dispatchBufferConfig,
            .routeIndexAlignSize = static_cast<uint64_t>(CalcDispatchRouteIndexAlignSize(params.tilingData)),
            .quantWinOffset = quantWinOffset,
            .quantTokenAlignBytes = quantProcessConfig.quantTokenAlignBytes,
            .quantScaleAlignBytes = quantProcessConfig.quantScaleAlignBytes,
            .quantTokenScaleAlignBytes = quantProcessConfig.quantTokenScaleAlignBytes,
            .ranksPerNode = params.tilingData->dispatchRanksPerNode,
            .pairEligible = pairEligible};
}

template <typename ActivationType>
__aicore__ inline LocalTensor<ActivationType> GetDispatchCopyBuffer(const TokenDispatchConfig& context,
                                                                    const TokenDispatchScratch<ActivationType>& scratch,
                                                                    int32_t bufferIdx, uint32_t rows = 1U)
{
    return LocalTensor<ActivationType>(
        TPosition::VECCALC,
        scratch.copyTmpBaseAddr + static_cast<uint32_t>(bufferIdx) * context.quantTokenScaleAlignBytes,
        rows * context.quantTokenScaleAlignBytes / sizeof(ActivationType));
}

// For Flash the entire incoming token and route fit in one tagged word.
// This leaves six words at the end of the existing eight-word record.
__aicore__ inline bool UsePackedDispatchRoute(const Params& params)
{
    const auto* t = params.tilingData;
    const bool flash = (t->epWorldSize == 64U && (t->moeExpertPerRank == 6U || t->moeExpertPerRank == 7U)) ||
                       (t->epWorldSize == 8U && t->moeExpertPerRank == 48U);
    return flash && t->topkWeightsPrefetch != 0U && t->topK == 6U &&
        t->h == 5120U && t->hiddenDim == 4608U && t->sharedExpertNum == 1U &&
        t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 && t->variableTokenCounts == 0U &&
        t->bs > 0U && t->bs <= 1024U;
}

// A source publishes every route in its segment before this reader runs.
// Keep the arrival check, scalar metadata and all per-slot credits unchanged.
template <uint32_t Rows, typename ActivationType>
__aicore__ inline void FetchDispatchRows(const TokenDispatchConfig& context, const Params& params,
                                         TokenDispatchScratch<ActivationType>& scratch, uint32_t slot,
                                         int32_t first, int32_t second, int32_t peer, int32_t dst,
                                         GlobalTensor<uint8_t>& remote, bool reuse)
{
    static_assert(Rows == 1U || Rows == 2U);
    if (reuse) {
        for (uint32_t i = 0U; i < Rows; ++i) {
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot + i));
        }
    }
    // This is a byte record, including scales and route weights. A typed
    // DataCopyPad would instantiate an unsupported scalar FP4/FP8 pad value.
    auto buffer = GetDispatchCopyBuffer(context, scratch, slot, Rows).template ReinterpretCast<uint8_t>();
    const int32_t topK = static_cast<int32_t>(params.tilingData->topK);
    const uint32_t bytes = context.quantTokenScaleAlignBytes;
    const uint64_t offset = static_cast<uint64_t>(first / topK) * bytes;
    if constexpr (Rows == 2U) {
        // GM strides are gaps in bytes. Each aligned record already contains
        // the activation, E8M0 scales and the complete 32-byte weight block.
        const uint32_t gap = static_cast<uint32_t>(second / topK - first / topK - 1) * bytes;
        DataCopyPad(buffer, remote[offset], {2U, bytes, gap, 0U, 0U}, {false, 0U, 0U, 0U});
    } else {
        DataCopy(buffer, remote[offset], bytes);
    }
    const auto event = static_cast<TEventID>(slot);
    SetFlag<HardEvent::MTE2_MTE3>(event);
    const bool packed = UsePackedDispatchRoute(params);
    if (params.tilingData->topkWeightsPrefetch != 0U && !packed) SetFlag<HardEvent::MTE2_S>(event);
    for (uint32_t i = 0U; i < Rows; ++i) {
        const int32_t index = i == 0U ? first : second;
        const uint32_t row = static_cast<uint32_t>(dst) + i;
        const uint32_t base = (slot + i) * INT32_PER_256B;
        scratch.metaInfoTensor.SetValue(base + TOKEN_ID, static_cast<int32_t>(row));
        if (params.tilingData->topkWeightsPrefetch != 0U) {
            scratch.metaInfoTensor.SetValue(base + TOPK_INDEX, index % topK);
        }
        auto route = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr) +
                     static_cast<uint64_t>(row) * META_INFO_SIZE;
        if (packed) {
            WriteGmByPassDCache(route + RANK_ID, static_cast<int32_t>(
                0x80000000U | (static_cast<uint32_t>(peer) << 16U) | static_cast<uint32_t>(index)));
        } else {
            WriteGmByPassDCache(route + RANK_ID, peer);
            WriteGmByPassDCache(route + TOKEN_ID, index / topK);
            WriteGmByPassDCache(route + TOPK_INDEX, index % topK);
        }
    }
}

template <uint32_t Rows, typename ActivationType, typename QuantScaleType>
__aicore__ inline void StoreDispatchRows(const TokenDispatchConfig& context, const Params& params,
                                         TokenDispatchScratch<ActivationType>& scratch, uint32_t slot, int32_t row)
{
    GlobalTensor<ActivationType> tokens;
    GlobalTensor<QuantScaleType> scales;
    tokens.SetGlobalBuffer(reinterpret_cast<__gm__ ActivationType*>(params.workspaceInfo.dispatchRevDataPtr));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ QuantScaleType*>(params.workspaceInfo.dispatchRevScalePtr));
    const auto event = static_cast<TEventID>(slot);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    auto buffer = GetDispatchCopyBuffer(context, scratch, slot, Rows);
    const uint32_t bytes = context.quantTokenScaleAlignBytes;
    if (params.tilingData->topkWeightsPrefetch != 0U) {
        const bool packed = UsePackedDispatchRoute(params);
        if (!packed) WaitFlag<HardEvent::MTE2_S>(event);
        for (uint32_t i = 0U; i < Rows; ++i) {
            auto metadata = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr) +
                            (static_cast<uint64_t>(row) + i) * META_INFO_SIZE;
            const int32_t k = scratch.metaInfoTensor.GetValue((slot + i) * INT32_PER_256B + TOPK_INDEX);
            auto bits = buffer[i * bytes + context.quantTokenAlignBytes + context.quantScaleAlignBytes]
                            .template ReinterpretCast<int32_t>();
            if (packed) {
                // Preserve the route at word 0. Place the chosen weight at word 7.
                GlobalTensor<int32_t> dst;
                dst.SetGlobalBuffer(metadata + WEIGHT_INDEX - k);
                DataCopyPad(dst, bits, {1U, static_cast<uint32_t>((k + 1) * sizeof(int32_t)), 0U, 0U, 0U});
            } else {
                WriteGmByPassDCache(metadata + WEIGHT_INDEX, bits.GetValue(k));
            }
        }
    }
    const uint32_t tokenBytes = static_cast<uint32_t>(scratch.revTokenElemCnt * sizeof(ActivationType));
    const uint32_t scaleBytes = static_cast<uint32_t>(scratch.revScaleElemCnt * sizeof(QuantScaleType));
    // UB source strides are gaps in 32-byte blocks. Destination rows are contiguous.
    const uint32_t tokenGap = Rows == 2U ? (bytes - tokenBytes) / 32U : 0U;
    const uint32_t scaleGap = Rows == 2U ? (bytes - scaleBytes) / 32U : 0U;
    auto sf = buffer[context.quantTokenAlignBytes].template ReinterpretCast<QuantScaleType>();
    DataCopyPad(tokens[row * scratch.revTokenElemCnt], buffer, {Rows, tokenBytes, tokenGap, 0U, 0U});
    DataCopyPad(scales[row * scratch.revScaleElemCnt], sf, {Rows, scaleBytes, scaleGap, 0U, 0U});
    for (uint32_t i = 0U; i < Rows; ++i) {
        SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot + i));
    }
}

// Consume an entire pair even when freeing just one slot. Its two empty
// credits are then available independently to future one- or two-row reads.
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void FlushDispatchRows(const TokenDispatchConfig& context, const Params& params,
                                         TokenDispatchScratch<ActivationType>& scratch,
                                         DispatchCopyProgress& progress, uint32_t keep)
{
    while (progress.issuedRows - progress.storedRows > keep) {
        const uint32_t slot = progress.storedRows % context.bufferConfig.bufferCount;
        const int32_t row = scratch.metaInfoTensor.GetValue(slot * INT32_PER_256B + TOKEN_ID);
        if ((progress.pairHeads & (1U << slot)) != 0U) {
            StoreDispatchRows<2U, ActivationType, QuantScaleType>(context, params, scratch, slot, row);
            progress.pairHeads &= ~(1U << slot);
            progress.storedRows += 2U;
        } else {
            StoreDispatchRows<1U, ActivationType, QuantScaleType>(context, params, scratch, slot, row);
            ++progress.storedRows;
        }
    }
}

// 环形槽持续跨 peer 使用：用满可用的远端读槽，再写回最早的一行，避免每个小 peer 段都排空 MTE。
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void IssuePeerTokenCopies(const TokenDispatchConfig& context, const Params& params,
                                            GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                            int32_t rowDstOffset, int32_t remoteRankIdx, uint64_t copyStartIdx,
                                            int32_t copyNum, DispatchCopyProgress& progress)
{
    const uint32_t bufferCount = static_cast<uint32_t>(context.bufferConfig.bufferCount);

    GlobalTensor<uint8_t> remoteRankGlobalTensor;
    remoteRankGlobalTensor.SetGlobalBuffer(winRankAddr[remoteRankIdx] + context.quantWinOffset);
    uint32_t encoded = 0U;
    if (copyNum <= 2 && FlashCompactPair(params.tilingData)) {
        const uint32_t slot = static_cast<uint32_t>(copyStartIdx / context.routeIndexAlignSize);
        const uint32_t offset = remoteRankIdx * 8U + (slot >> 6U);
        // The snapshot is resident only when route storage alone covers
        // all 512 words. Otherwise its tail aliases the payload ring.
        const auto gm = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr);
        const uint32_t word = context.bufferConfig.routeItemsPerBatch >= 512 ?
            static_cast<uint32_t>(scratch.validTopkIndexTensor.GetValue(offset)) :
            static_cast<uint32_t>(ReadGmByPassDCache(gm + offset));
        if ((word & 0x800000U) != 0U) {
            const uint32_t ordinal = (copyStartIdx - slot * context.routeIndexAlignSize) / sizeof(int32_t);
            encoded = 0x80000000U | ((word & 0x3fffffU) >> (11U * ordinal));
        }
    }
    const auto route = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.maskRecvPtr + copyStartIdx);
    bool pair = context.pairEligible && copyNum > 1 && sizeof(ActivationType) == 1U && sizeof(QuantScaleType) == 1U &&
                scratch.revTokenElemCnt == context.quantTokenAlignBytes &&
                scratch.revScaleElemCnt == context.quantScaleAlignBytes;
    uint32_t expertBase = 0U;
    if (pair) {
        // One route segment is contiguous in both source ordinals and destination
        // rows. Never look through its end into another source, expert or slice.
        const uint32_t sourceSlot = static_cast<uint32_t>(copyStartIdx / context.routeIndexAlignSize);
        const uint32_t world = params.tilingData->epWorldSize;
        const uint32_t expert = sourceSlot / world;
        pair = expert < params.tilingData->moeExpertPerRank && sourceSlot % world == static_cast<uint32_t>(remoteRankIdx) &&
               copyStartIdx % context.routeIndexAlignSize + static_cast<uint64_t>(copyNum) * sizeof(int32_t) <=
                   context.routeIndexAlignSize;
        if (pair && expert != 0U) {
            expertBase = static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(expert * world - 1U));
        }
    }
    for (int32_t i = 0; i < copyNum;) {
        const uint32_t slot = progress.issuedRows % bufferCount;
        const int32_t first = encoded ? static_cast<int32_t>((encoded >> (11U * i)) & 0x7ffU) :
                                       ReadGmByPassDCache(route + i);
        const int32_t dst = rowDstOffset + i;
        const bool reuse = progress.issuedRows >= bufferCount;
        if (pair && i + 1 < copyNum && slot + 1U < bufferCount && static_cast<uint64_t>(dst) + 1U < context.maxOutputSize &&
            static_cast<uint32_t>(dst) >= expertBase && (static_cast<uint32_t>(dst) - expertBase) % 256U != 255U) {
            const int32_t second = encoded ? static_cast<int32_t>((encoded >> 11U) & 0x7ffU) :
                                            ReadGmByPassDCache(route + i + 1);
            // EP64 balanced routes from the same source are often 64 or 75
            // tokens apart. Bound the positive GM stride to 128 records.
            const int32_t delta = second / 6 - first / 6;
            if (first >= 0 && second >= 0 && static_cast<uint32_t>(second / 6) < params.tilingData->bs &&
                delta > 0 && delta <= 128) {
                FlushDispatchRows<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                    context, params, scratch, progress, bufferCount - 2U);
                // No wrap means both slots have identical first-use status.
                FetchDispatchRows<2U>(context, params, scratch, slot, first, second, remoteRankIdx, dst,
                                      remoteRankGlobalTensor, reuse);
                progress.pairHeads |= 1U << slot;
                progress.issuedRows += 2U;
                i += 2;
                continue;
            }
        }
        const uint32_t keep = params.tilingData->topkWeightsPrefetch != 0U ? bufferCount - 1U :
                              (bufferCount > 1U ? 1U : 0U);
        FlushDispatchRows<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
            context, params, scratch, progress, keep);
        FetchDispatchRows<1U>(context, params, scratch, slot, first, 0, remoteRankIdx, dst, remoteRankGlobalTensor, reuse);
        ++progress.issuedRows;
        ++i;
    }
}

template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void DrainDispatchCopyBuffers(const TokenDispatchConfig& context, const Params& params,
                                                TokenDispatchScratch<ActivationType>& scratch,
                                                DispatchCopyProgress& progress)
{
    uint32_t bufferCount = context.bufferConfig.bufferCount;
    FlushDispatchRows<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch, progress, 0U);
    uint32_t used = progress.issuedRows < bufferCount ? progress.issuedRows : bufferCount;
    for (uint32_t bufferIdx = 0U; bufferIdx < used; ++bufferIdx) {
        TEventID eventId = static_cast<TEventID>(bufferIdx);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    }
}

}  // namespace MegaMoeOptimizedImpl
