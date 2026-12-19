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

#ifndef MEGA_MOE_TOKEN_DISPATCH_H
#define MEGA_MOE_TOKEN_DISPATCH_H

/*
 * 功能：按真实路由搬运 Dispatch 数据并发布 GMM1 ready；输入为专家 slice 和本核行范围。
 * 输出：与原 balance+rotate 一致的 token/scale/metadata 落位。
 * 保留 Prefill 的规则配额快路径；索引批量预取、token 环跨 peer 复用，不增加 UB 或核间同步。
 */

#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"
#include "../common/mega_moe_peer_rows.hpp"
#ifdef DEEPEP_MEGAMOE_ROCE
#include "kernels/mega_moe_ep32/common/mega_moe_roce.hpp"
#endif
#include "mega_moe_token_quant.hpp"
#include "mega_moe_count_arrival.hpp"
#ifdef DEEPEP_MEGAMOE_ROCE
#include "kernels/mega_moe_ep32/stage/mega_moe_gateway_readiness.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_route_histogram.hpp"
#endif

namespace MegaMoeImpl {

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
};

template <typename ActivationType>
struct TokenDispatchScratch {
#ifdef DEEPEP_MEGAMOE_ROCE
    uint32_t gatewayReady = 0;
#ifdef DEEPEP_EP32_DIRECT96
    bool laneHints = false;
#endif
#endif
    PeerRowLimitsCache peerRowLimitsCache{};  // 标量对象状态；与可复用的 UB Tensor 内容分离。
    GlobalTensor<int32_t> expertRevNumsGlobalTensor;
    GlobalTensor<int32_t> cumsumInfoGlobalTensor;
    LocalTensor<int32_t> validTopkIndexTensor;
    LocalTensor<int32_t> cumsumInfoTensor;
    // Contiguous runtime-sized ring. A slot view is built from this UB base on demand.
    uint32_t copyTmpBaseAddr;
    LocalTensor<int32_t> metaInfoTensor;
    LocalTensor<int32_t> expertTokenNumsOutTensor;
    int64_t revTokenElemCnt;
    int64_t revScaleElemCnt;
};

#ifdef DEEPEP_MEGAMOE_ROCE
template <typename ActivationType>
__aicore__ inline void LoadGatheredRouteCounts(const MoeStageCommonConfig& common, const Params& params,
                                               TokenDispatchScratch<ActivationType>& scratch)
{
    const uint32_t items = common.tokenNum * common.topK;
    const uint32_t packets = (items + RAIL_PACKET_DATA_WORDS - 1U) / RAIL_PACKET_DATA_WORDS;
    const uint32_t bytes = packets * RAIL_PACKET_BYTES;
    // cumsum occupies the UB prefix. Before Dispatch there are no live row
    // buffers. Collect one source host at a time in the following aligned space.
    const uint32_t base = (common.worldSize * common.moeExpertPerRank * 4U + 255U) / 256U * 256U;
    LocalTensor<uint32_t> ids(TPosition::VECCALC, base, 16U * bytes / 4U);
    LocalTensor<uint16_t> bins(TPosition::VECCALC, base + 16U * bytes, 16U * 128U);
    GlobalTensor<uint32_t> records;
    records.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.peermemInfo.gatherPtr));
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t first = 16U * (HierarchicalHost(common.rankId) ^ pass);
        auto snapshot = ids.template ReinterpretCast<int32_t>();
        {
            AcquireRoutePackets(params.peermemInfo.gatherPtr + first * bytes, 16U * packets,
                                params.tilingData->hierarchicalSequence, snapshot);
        }
        for (uint32_t i = 0; i < 16; ++i) {
            DataCopyPad<uint32_t, PaddingMode::Compact>(
                ids[i * bytes / 4U], records[RouteGatherSlot(first + i) * bytes / 4U],
                {static_cast<uint16_t>(packets), RAIL_PACKET_DATA_WORDS * 4U, 4U, 0U, 0U}, {false, 0U, 0U, 0U});
        }
        SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
        asc_vf_call<CountRouteSourceVF>(reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                        reinterpret_cast<__ubuf__ uint16_t*>(bins.GetPhyAddr()), items,
                                        common.rankId * common.moeExpertPerRank, 16U, bytes / 4U);
        PipeBarrier<PIPE_V>();
        asc_vf_call<TransposeRouteBinsVF>(reinterpret_cast<__ubuf__ uint32_t*>(bins.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ uint32_t*>(scratch.cumsumInfoTensor.GetPhyAddr()),
                                          first, common.moeExpertPerRank);
        SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID2>();
    }
}

#endif
// 当前物理 AIV1 在单个专家内负责的左闭右开 row 区间。
struct ExpertDispatchCoreRange {
    uint32_t expertGlobalRowBegin;
    uint32_t localExpertRowBegin;
    uint32_t localExpertRowEnd;
};

// 状态仅活到当前专家的 owner 范围结束；发布 ready 前必须排空，不能带入 SwiGLU 的 UB。
#ifdef DEEPEP_MEGAMOE_ROCE
struct DispatchRow {
    uint32_t source;
    int32_t route;
    int32_t destination;
};

#endif
struct DispatchCopyProgress {
#ifdef DEEPEP_EP32_NATIVE
    uint32_t pushRank = 32U;
    DispatchRow rows[2]{};
#ifdef DEEPEP_EP32_DIRECT96
    struct Input {
        GM_ADDR data;
        uint32_t bytes, token;
    } inputs[2];
#endif
    uint32_t occupied = 0, reading = 0, writing = 0;
#endif
    uint32_t issuedRows = 0U;
    int32_t pendingRow = -1;
};

struct DispatchRouteSegment {
    uint32_t sourceRank;
    int32_t dstRow;
    uint32_t indexOffset;
    int32_t rowCount;
};

#ifdef DEEPEP_MEGAMOE_ROCE
struct DispatchProbeRow {
    DispatchRow copy;
    uint8_t* deliveredWindow;
    uint32_t mark;  // Index in resident UB, or bit in deliveredWindow.
};

struct DispatchSourceRange {
    uint32_t source;
    int32_t firstOrdinal;
    int32_t destination;
    int32_t count;
};

#endif
struct DispatchRouteBatch {
#ifdef DEEPEP_MEGAMOE_ROCE
    // Both source traversals visit each peer once per expert/worker range, before splitting the index DMA.
    DispatchSourceRange deferred[HIERARCHICAL_RANKS_PER_HOST];
    uint32_t deferredSources = 0U;
    DispatchRouteSegment segments[HIERARCHICAL_RANKS_PER_HOST];
#else
    DispatchRouteSegment segments[MAX_DISPATCH_BUFFER_COUNT];
#endif
    uint32_t count = 0U;
    uint32_t usedItems = 0U;
};

// 由 tiling/peermem/quant 配置装配 Token Dispatch 阶段配置（普通与 wave 编排模板共用）。
__aicore__ inline TokenDispatchConfig CreateTokenDispatchConfig(const Params& params,
                                                                const QuantProcessConfig& quantProcessConfig)
{
#ifdef DEEPEP_EP32_DIRECT_INPUT
    const auto* input = params.peermemInfo.dispatchPacketPtr;
#else
    const auto* input = params.peermemInfo.quantTokenScalePtr;
#endif
    uint64_t quantWinOffset = input - params.peermemInfo.rankSyncInWorldPtr;
    return {.maxOutputSize = params.tilingData->maxOutputSize,
            .bufferConfig = params.tilingData->dispatchBufferConfig,
            .routeIndexAlignSize = static_cast<uint64_t>(CalcDispatchRouteIndexAlignSize(params.tilingData)),
            .quantWinOffset = quantWinOffset,
            .quantTokenAlignBytes = quantProcessConfig.quantTokenAlignBytes,
            .quantScaleAlignBytes = quantProcessConfig.quantScaleAlignBytes,
            .quantTokenScaleAlignBytes = quantProcessConfig.quantTokenScaleAlignBytes,
            .ranksPerNode = params.tilingData->dispatchRanksPerNode};
}

template <typename ActivationType>
__aicore__ inline LocalTensor<ActivationType> GetDispatchCopyBuffer(const TokenDispatchConfig& context,
                                                                    const TokenDispatchScratch<ActivationType>& scratch,
                                                                    int32_t bufferIdx)
{
#ifdef DEEPEP_MEGAMOE_ROCE
    return LocalTensor<ActivationType>(
        TPosition::VECCALC,
        scratch.copyTmpBaseAddr + static_cast<uint32_t>(bufferIdx) * context.bufferConfig.copyBufferBytes,
        context.bufferConfig.copyBufferBytes / sizeof(ActivationType));
#else
    return LocalTensor<ActivationType>(
        TPosition::VECCALC,
        scratch.copyTmpBaseAddr + static_cast<uint32_t>(bufferIdx) * context.quantTokenScaleAlignBytes,
        context.quantTokenScaleAlignBytes / sizeof(ActivationType));
#endif
}

#ifdef DEEPEP_MEGAMOE_ROCE
template <bool IsBufferReuse, bool TopkWeightsPrefetch, typename ActivationType>
__aicore__ inline void FetchDispatchTokenAndMetaInfo(const TokenDispatchConfig& context, const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     int32_t topkIndex, int32_t remoteRankIdx,
                                                     GlobalTensor<ActivationType>& remoteRankGlobalTensor,
                                                     GM_ADDR packetPayload)
{
#else
template <bool IsBufferReuse, bool TopkWeightsPrefetch, typename ActivationType>
__aicore__ inline void FetchDispatchTokenAndMetaInfo(const TokenDispatchConfig& context, const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     int32_t topkIndex, int32_t remoteRankIdx,
                                                     GlobalTensor<ActivationType>& remoteRankGlobalTensor)
{
#endif
    TEventID eventId = static_cast<TEventID>(bufferIdx);
    LocalTensor<ActivationType> copyTmpTensor = GetDispatchCopyBuffer(context, scratch, bufferIdx);
    int32_t tokenIndex = topkIndex / static_cast<int32_t>(params.tilingData->topK);
    if constexpr (IsBufferReuse) {
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    }
#ifdef DEEPEP_EP32_DIRECT_INPUT
    // Local pulls and remote relay share the raw stride. The UB copy excludes the trailer.
    DataCopy(copyTmpTensor, remoteRankGlobalTensor[tokenIndex * NATIVE_ROW], NATIVE_DATA);
#else
    uint64_t remoteCopyOffset = static_cast<uint64_t>(tokenIndex) * context.quantTokenScaleAlignBytes;
#ifdef DEEPEP_MEGAMOE_ROCE
    if (packetPayload != nullptr) {
        const uint32_t packets = DispatchPacketCount(context.quantTokenScaleAlignBytes);
        const uint32_t rowOffset = tokenIndex * packets * RAIL_PACKET_BYTES;
        DataCopy(copyTmpTensor, remoteRankGlobalTensor[rowOffset],
                 DataCopyParams{static_cast<uint16_t>(packets), 15U, 1U, 0U});
    } else
#endif
    {
        DataCopy(copyTmpTensor, remoteRankGlobalTensor[remoteCopyOffset], context.quantTokenScaleAlignBytes);
    }
#endif
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);

    if constexpr (IsBufferReuse) {
        WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
    }
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].SetValue(RANK_ID, remoteRankIdx);
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].SetValue(TOKEN_ID, tokenIndex);
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].SetValue(
        TOPK_INDEX, topkIndex % static_cast<int32_t>(params.tilingData->topK));
#ifdef DEEPEP_EP32_DIRECT96
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].SetValue(
        Direct96::returnWord, Direct96::PackReturn(remoteRankIdx, topkIndex));
#endif
    if constexpr (TopkWeightsPrefetch) {
        SetFlag<AscendC::HardEvent::MTE2_S>(eventId);
    } else {
        SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
    }
}

// Only the final, contiguous pull fields use the panel store. Pushed rows have their own packet layout.
template <bool Scale, typename T>
__aicore__ inline void StorePulledField(GlobalTensor<T> dst, LocalTensor<T> src, int64_t elements)
{
#ifdef DEEPEP_EP32_VEC3510
    constexpr uint32_t bytes = Scale ? NATIVE_SF : NATIVE_H;
    if constexpr (sizeof(T) == 1 && bytes % 32U == 0U) {
        if (elements == bytes) {
            Direct96::StoreRow(reinterpret_cast<__gm__ int8_t*>(dst.GetPhyAddr(0)),
                               reinterpret_cast<__ubuf__ int8_t*>(src.GetPhyAddr()), bytes,
                               Direct96::localInputCache);
            return;
        }
    }
#endif
    DataCopyPad(dst, src, {1, static_cast<uint16_t>(elements * sizeof(T)), 0U, 0U, 0U});
}

// copyIdx 是 workspace 绝对行号；待写行可能来自上一个 peer，不能再读取已复用的 route-index 缓冲。
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void StoreDispatchTokenAndMetaInfo(const TokenDispatchConfig& context, const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     int32_t copyIdx)
{
    GlobalTensor<ActivationType> tokenRevGlobalTensor;
    GlobalTensor<QuantScaleType> scaleRevGlobalTensor;
    GlobalTensor<int32_t> metaInfoGlobalTensor;
    tokenRevGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ ActivationType*>(params.workspaceInfo.dispatchRevDataPtr));
    scaleRevGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ QuantScaleType*>(params.workspaceInfo.dispatchRevScalePtr));
    metaInfoGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr));
    TEventID eventId = static_cast<TEventID>(bufferIdx);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);
    LocalTensor<ActivationType> tokenScaleBuffer = GetDispatchCopyBuffer(context, scratch, bufferIdx);
    LocalTensor<QuantScaleType> scaleBuffer =
        tokenScaleBuffer[context.quantTokenAlignBytes].template ReinterpretCast<QuantScaleType>();
    if constexpr (TopkWeightsPrefetch) {
        WaitFlag<AscendC::HardEvent::MTE2_S>(eventId);
        uint32_t weightOffsetInUb = context.quantTokenAlignBytes + context.quantScaleAlignBytes;
        LocalTensor<int32_t> weightBitsTensor = tokenScaleBuffer[weightOffsetInUb].template ReinterpretCast<int32_t>();
        int32_t topkSlot = scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].GetValue(TOPK_INDEX);
        int32_t weightBits = weightBitsTensor.GetValue(static_cast<uint32_t>(topkSlot));
        scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].SetValue(WEIGHT_INDEX, weightBits);
        SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
    }
    StorePulledField<false>(tokenRevGlobalTensor[copyIdx * scratch.revTokenElemCnt], tokenScaleBuffer,
                            scratch.revTokenElemCnt);
    StorePulledField<true>(scaleRevGlobalTensor[copyIdx * scratch.revScaleElemCnt], scaleBuffer,
                           scratch.revScaleElemCnt);
    WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
    DataCopy(metaInfoGlobalTensor[copyIdx * INT32_PER_256B], scratch.metaInfoTensor[bufferIdx * INT32_PER_256B],
             INT32_PER_256B);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
}

#ifdef DEEPEP_EP32_NATIVE
// Each slot owns a complete row snapshot and its metadata through the final MTE3 credit.
template <typename ActivationType>
__aicore__ inline void ProgressPushedRow(const TokenDispatchConfig& context, const Params& p,
                                        TokenDispatchScratch<ActivationType>& scratch, DispatchCopyProgress& q,
                                        uint32_t slot, bool submit)
{
    const uint32_t bit = 1U << slot;
    const auto event = static_cast<TEventID>(slot);
    const auto& row = q.rows[slot];
#ifdef DEEPEP_EP32_DIRECT96
    // A failed snapshot retries only this slot. Resolve the source once on admission.
    auto& input = q.inputs[slot];
    if (submit) {
        const uint32_t token = static_cast<uint32_t>(row.route) / 6U;
        const auto& mem = p.peermemInfo;
        if (row.source == q.pushRank)
            input = {mem.dispatchPacketPtr + token * Direct96::row, Direct96::data, token};
        else if (row.source == HierarchicalGateway(q.pushRank))
            input = {mem.relayPayloadPtr + token * NATIVE_ROW, NATIVE_ROW - 32U, token};
        else
            input = {mem.dispatchPacketPtr + E0Offset(p.tilingData, row.source) + token * NATIVE_ROW, NATIVE_ROW, token};
    }
    const uint32_t token = input.token, seq = p.tilingData->hierarchicalSequence;
    const bool self = input.bytes == NATIVE_DATA, direct = input.bytes == NATIVE_ROW - 32U;
#else
    const uint32_t token = row.route / p.tilingData->topK, seq = p.tilingData->hierarchicalSequence;
    const bool self = row.source == q.pushRank, direct = row.source == HierarchicalGateway(q.pushRank);
#endif
    auto buf = GetDispatchCopyBuffer(context, scratch, slot).template ReinterpretCast<uint8_t>();
    if (!(q.reading & bit)) {
#ifdef DEEPEP_EP32_DIRECT96
        auto* src = input.data;
#else
        auto* src = p.peermemInfo.dispatchPacketPtr + E0Offset(p.tilingData, row.source) + token * NATIVE_ROW;
#ifdef DEEPEP_EP32_DIRECT_INPUT
        if (self) src = p.peermemInfo.dispatchPacketPtr + token * NATIVE_ROW;
#else
        if (self) src = p.peermemInfo.quantTokenScalePtr + token * NATIVE_DATA;
#endif
        if (direct) src = p.peermemInfo.relayPayloadPtr + token * NATIVE_ROW;
#endif
#ifndef DEEPEP_EP32_DIRECT96
        if (direct) {
            if (!RoceTestFlagEquals(reinterpret_cast<__gm__ int32_t*>(src + NATIVE_ROW) - 2, seq)) return;
            SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        }
#endif
        if (q.writing & bit) {
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            WaitFlag<HardEvent::MTE3_S>(event);
            q.writing &= ~bit;
        }
        GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer(src);
        // Direct RoCE rows need only the payload. The last 32 B contain the independent SQ fence.
#ifdef DEEPEP_EP32_DIRECT96
        if (direct) {
            // Admit both candidates before polling. The SQ fence is outside the tail snapshot.
            const uint32_t offset = Direct96::RowEnd(token) - token * NATIVE_ROW - 32U;
            DataCopy(buf, source[offset], 32U);
        } else DataCopy(buf, source, self ? Direct96::data : NATIVE_ROW);
#else
        DataCopy(buf, source, self ? NATIVE_DATA : direct ? NATIVE_ROW - 32U : NATIVE_ROW);
#endif
        SetFlag<HardEvent::MTE2_S>(event);
        q.reading |= bit;
        if (submit) return;
    }
    WaitFlag<HardEvent::MTE2_S>(event);
    q.reading &= ~bit;
#ifdef DEEPEP_EP32_DIRECT96
    if (direct) {
        const bool hit = buf.template ReinterpretCast<uint32_t>().GetValue(7U) == seq;
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        if (!hit) return;
        GlobalTensor<uint8_t> payload;
        payload.SetGlobalBuffer(input.data);
        // Only MTE3 reads the body. Chain it to the stores below without another scalar poll.
        DataCopy(buf, payload, Direct96::data);
    }
#endif
    if (!self && !direct) {
        auto snapshot = buf.template ReinterpretCast<uint32_t>();
        for (uint32_t i = 127U; i < NATIVE_ROW / 4U; i += 128U) {
            if (snapshot.GetValue(i) == seq) continue;
            SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
            return;
        }
    }
    auto info = scratch.metaInfoTensor[slot * INT32_PER_256B];
    info.SetValue(RANK_ID, row.source);
    info.SetValue(TOKEN_ID, token);
    info.SetValue(TOPK_INDEX, row.route % p.tilingData->topK);
#ifdef DEEPEP_EP32_DIRECT96
    info.SetValue(Direct96::returnWord, Direct96::PackReturn(row.source, row.route));
#endif
    GlobalTensor<uint8_t> x, scale;
    GlobalTensor<int32_t> meta;
    x.SetGlobalBuffer(p.workspaceInfo.dispatchRevDataPtr + row.destination * NATIVE_H);
    scale.SetGlobalBuffer(p.workspaceInfo.dispatchRevScalePtr + row.destination * NATIVE_SF);
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.workspaceInfo.metaInfoPtr) + row.destination * INT32_PER_256B);
    SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID2>();
    SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
#ifdef DEEPEP_EP32_DIRECT_INPUT
    const bool dense = self || direct;
#else
    const bool dense = self;
#endif
    constexpr uint32_t full = NATIVE_H / DISPATCH_PACKET_DATA, tail = NATIVE_H % DISPATCH_PACKET_DATA;
    if (dense) DataCopy(x, buf, NATIVE_H);
    else {
        DataCopy(x, buf, DataCopyParams{full, 15U, 1U, 0U});
        if constexpr (tail) DataCopy(x[full * DISPATCH_PACKET_DATA], buf[full * 512U], tail);
    }
    // A scale row may straddle one packet marker. Preserve the packed GM scale stride.
    constexpr uint32_t packet = NATIVE_X / DISPATCH_PACKET_DATA, pos = NATIVE_X % DISPATCH_PACKET_DATA;
    constexpr uint32_t room = DISPATCH_PACKET_DATA - pos;
    const uint32_t offset = dense ? NATIVE_X : packet * 512U + pos;
    if constexpr (NATIVE_SF <= room && NATIVE_SF % 32U == 0U) {
        DataCopy(scale, buf[offset], NATIVE_SF);
    } else {
        const uint32_t first = dense || NATIVE_SF <= room ? NATIVE_SF : room;
        DataCopyPad(scale, buf[offset], {1U, first, 0U, 0U, 0U});
        if constexpr (NATIVE_SF > room)
            if (!dense) DataCopyPad(scale[room], buf[(packet + 1U) * 512U], {1U, NATIVE_SF - room, 0U, 0U, 0U});
    }
    DataCopy(meta, info, INT32_PER_256B);
    SetFlag<HardEvent::MTE3_MTE2>(event);
    SetFlag<HardEvent::MTE3_S>(event);
    q.writing |= bit;
    q.occupied &= ~bit;
}

template <typename ActivationType>
__aicore__ inline void PumpPushedRows(const TokenDispatchConfig& context, const Params& p,
                                     TokenDispatchScratch<ActivationType>& scratch, DispatchCopyProgress& q,
                                     const DispatchRow* next)
{
    const uint32_t slots = context.bufferConfig.bufferCount > 1 ? 2U : 1U;
    const uint32_t full = (1U << slots) - 1U;
    RoceWaitState wait;
    while (next ? q.occupied == full : q.occupied != 0U) {
        const uint32_t before = q.occupied;
        for (uint32_t i = 0; i < slots; ++i)
            if (q.occupied & (1U << i)) ProgressPushedRow(context, p, scratch, q, i, false);
        if (before == q.occupied)
            RoceCheckWait(wait, q.rows[q.occupied & 1U ? 0 : 1].source, nullptr, RoceWaitKind::Commit, 0U, before);
    }
    if (next) {
        const uint32_t i = q.occupied & 1U;
        q.rows[i] = *next;
        q.occupied |= 1U << i;
        ProgressPushedRow(context, p, scratch, q, i, true);
    } else {
        for (uint32_t i = 0; i < slots; ++i) {
            if (!(q.writing & (1U << i))) continue;
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(i));
            WaitFlag<HardEvent::MTE3_S>(static_cast<TEventID>(i));
        }
        q.writing = 0;
    }
}
#endif

// 环形槽持续跨 peer 使用：先发起下一行读，再写出上一行，避免每个小 peer 段都排空 MTE。
#ifdef DEEPEP_MEGAMOE_ROCE
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void IssueDispatchRow(const TokenDispatchConfig& context, const Params& params, GM_ADDR* winRankAddr,
                                        TokenDispatchScratch<ActivationType>& scratch, DispatchCopyProgress& progress,
                                        const DispatchRow& row)
{
    int32_t bufferCount = context.bufferConfig.bufferCount;
    GlobalTensor<ActivationType> remoteRankGlobalTensor;
    GM_ADDR payload;
    GM_ADDR packetPayload = nullptr;
#ifdef DEEPEP_EP32_NATIVE
    if (progress.pushRank < 32U) return PumpPushedRows(context, params, scratch, progress, &row);
#endif
    if (UseHierarchicalRoce(params.tilingData) && winRankAddr[row.source] == nullptr) {
        const uint64_t relayOffset = params.peermemInfo.relayPayloadPtr - params.peermemInfo.rankSyncInWorldPtr;
        payload = winRankAddr[HierarchicalGateway(row.source)] + relayOffset;
        packetPayload = payload;
    } else {
        payload = winRankAddr[row.source] + context.quantWinOffset;
    }
    remoteRankGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ ActivationType*>(payload));
    if (bufferCount == 1 && progress.pendingRow >= 0) {
        StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch, 0,
                                                                                           progress.pendingRow);
        progress.pendingRow = -1;
    }
    int32_t issueBufferIdx = progress.issuedRows % bufferCount;
    if (progress.issuedRows < static_cast<uint32_t>(bufferCount)) {
        FetchDispatchTokenAndMetaInfo<false, TopkWeightsPrefetch>(context, params, scratch, issueBufferIdx, row.route,
                                                                  row.source, remoteRankGlobalTensor, packetPayload);
    } else {
        FetchDispatchTokenAndMetaInfo<true, TopkWeightsPrefetch>(context, params, scratch, issueBufferIdx, row.route,
                                                                 row.source, remoteRankGlobalTensor, packetPayload);
    }
    if (progress.pendingRow >= 0) {
        StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
            context, params, scratch, (progress.issuedRows - 1U) % bufferCount, progress.pendingRow);
    }
    progress.pendingRow = row.destination;
    ++progress.issuedRows;
}

template <typename ActivationType>
__aicore__ inline void ObserveDispatchGateway(const Params& params, uint32_t source,
                                              TokenDispatchScratch<ActivationType>& scratch)
{
    const uint32_t slot = source % HIERARCHICAL_RANKS_PER_HOST;
    const uint32_t bit = 1U << slot;
    if (scratch.gatewayReady & bit) return;
    auto* hint =
        reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.gatewayPayloadReadyPtr + slot * HIERARCHICAL_FLAG_BYTES);
    if (static_cast<uint32_t>(ReadGmByPassDCache(hint)) == params.tilingData->hierarchicalSequence) {
        SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
        scratch.gatewayReady |= bit;
    }
}
#else
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void CopyTokensAndMetaForDispatch(const TokenDispatchConfig& context, const Params& params,
                                                    GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                                    int32_t rowDstOffset, int32_t remoteRankIdx, int32_t copyStartIdx,
                                                    int32_t copyNum, DispatchCopyProgress& progress)
{
    const MegaMoeDispatchBufferConfig& bufferConfig = context.bufferConfig;
    int32_t bufferCount = bufferConfig.bufferCount;

    GlobalTensor<ActivationType> remoteRankGlobalTensor;
    remoteRankGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ ActivationType*>(winRankAddr[remoteRankIdx] + context.quantWinOffset));
    for (int32_t issueIdx = 0; issueIdx < copyNum; ++issueIdx) {
        // 单槽没有读写重叠空间，必须先写出；否则 reuse 会等一个尚未发布的 MTE3 事件。
        if (bufferCount == 1 && progress.pendingRow >= 0) {
            StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch,
                                                                                               0, progress.pendingRow);
            progress.pendingRow = -1;
        }
        int32_t issueBufferIdx = progress.issuedRows % bufferCount;
        int32_t topkIndex = scratch.validTopkIndexTensor.GetValue(copyStartIdx + issueIdx);
        if (progress.issuedRows < static_cast<uint32_t>(bufferCount)) {
            FetchDispatchTokenAndMetaInfo<false, TopkWeightsPrefetch>(context, params, scratch, issueBufferIdx,
                                                                      topkIndex, remoteRankIdx, remoteRankGlobalTensor);
        } else {
            FetchDispatchTokenAndMetaInfo<true, TopkWeightsPrefetch>(context, params, scratch, issueBufferIdx,
                                                                     topkIndex, remoteRankIdx, remoteRankGlobalTensor);
        }
        if (progress.pendingRow >= 0) {
            StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, params, scratch, (progress.issuedRows - 1U) % bufferCount, progress.pendingRow);
        }
        progress.pendingRow = rowDstOffset + issueIdx;
        ++progress.issuedRows;
    }
}
#endif

#ifdef DEEPEP_MEGAMOE_ROCE
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void DrainDispatchCopyBuffers(const TokenDispatchConfig& context, const Params& params,
                                                TokenDispatchScratch<ActivationType>& scratch,
                                                DispatchCopyProgress& progress)
{
#else
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void DrainDispatchCopyBuffers(const TokenDispatchConfig& context, const Params& params,
                                                TokenDispatchScratch<ActivationType>& scratch,
                                                const DispatchCopyProgress& progress)
{
#endif
    uint32_t bufferCount = context.bufferConfig.bufferCount;
#ifdef DEEPEP_EP32_NATIVE
    if (progress.pushRank < 32U) return PumpPushedRows(context, params, scratch, progress, nullptr);
#endif
    if (progress.pendingRow >= 0) {
        StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
            context, params, scratch, (progress.issuedRows - 1U) % bufferCount, progress.pendingRow);
    }
    uint32_t used = progress.issuedRows < bufferCount ? progress.issuedRows : bufferCount;
    for (uint32_t bufferIdx = 0U; bufferIdx < used; ++bufferIdx) {
        TEventID eventId = static_cast<TEventID>(bufferIdx);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
        WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    progress.issuedRows = 0U;
    progress.pendingRow = -1;
#endif
}

// 发布一个 source-rank 段覆盖到的 GMM1 tile ready 计数。
__aicore__ inline void PublishGmm1TileReady(const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                            uint32_t localExpertId, int32_t gmm1TileRowCount,
                                            int32_t segmentExpertRowBegin, int32_t segmentExpertRowEnd)
{
    if (segmentExpertRowBegin >= segmentExpertRowEnd) {
        return;
    }
    SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID5>();
    __gm__ int32_t* gmm1TileReadyCount =
        reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.flagDispatchToGmm1Ptr) +
        static_cast<uint64_t>(localExpertId) * syncLayout.dispatchFlagSlotCountPerExpert;
    int32_t firstTileIdx = segmentExpertRowBegin / gmm1TileRowCount;
    int32_t lastTileIdx = (segmentExpertRowEnd - 1) / gmm1TileRowCount;
    for (int32_t tileIdx = firstTileIdx; tileIdx <= lastTileIdx; ++tileIdx) {
        int32_t tileExpertRowBegin = tileIdx * gmm1TileRowCount;
        int32_t tileExpertRowEnd = tileExpertRowBegin + gmm1TileRowCount;
        int32_t overlapRowBegin =
            segmentExpertRowBegin > tileExpertRowBegin ? segmentExpertRowBegin : tileExpertRowBegin;
        int32_t overlapRowEnd = segmentExpertRowEnd < tileExpertRowEnd ? segmentExpertRowEnd : tileExpertRowEnd;
        AtomicAdd(gmm1TileReadyCount + static_cast<int64_t>(tileIdx) * INT_CACHELINE, overlapRowEnd - overlapRowBegin);
    }
}

#ifdef DEEPEP_MEGAMOE_ROCE
// Each lane keeps its own gateway and route even when a batch spans sources.
template <typename ActivationType>
__aicore__ inline uint32_t ReadyDispatchRows(const TokenDispatchConfig& context, const Params& params, GM_ADDR* peers,
                                             TokenDispatchScratch<ActivationType>& scratch,
                                             const DispatchProbeRow* rows, uint32_t n)
{
    uint32_t acquired = 0U;
#ifdef DEEPEP_EP32_DIRECT96
    bool laneHit = false;
#endif
    for (uint32_t j = 0; j < n; ++j) {
        const auto& row = rows[j].copy;
        const uint32_t source = row.source, slot = source % HIERARCHICAL_RANKS_PER_HOST;
#ifdef DEEPEP_EP32_DIRECT96
        if (row.route < 0 || static_cast<uint32_t>(row.route) >= params.tilingData->bs * params.tilingData->topK ||
            row.destination < 0 || static_cast<uint32_t>(row.destination) >= context.maxOutputSize) trap();
#endif
        if (!j || rows[j - 1U].copy.source != source) ObserveDispatchGateway(params, source, scratch);
        if (scratch.gatewayReady & (1U << slot)) {
            acquired |= 1U << j;
        }
#ifdef DEEPEP_EP32_DIRECT96
        else if (scratch.laneHints) {
            const uint32_t token = static_cast<uint32_t>(row.route) / params.tilingData->topK;
            auto* lanes = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.gatewayPayloadReadyPtr +
                                                           slot * HIERARCHICAL_FLAG_BYTES + GATEWAY_LANE_OFFSET);
            if (static_cast<uint32_t>(ReadGmByPassDCache(lanes + token % HIERARCHICAL_DISPATCH_QPS)) ==
                params.tilingData->hierarchicalSequence) {
                acquired |= 1U << j;
                laneHit = true;  // Never promote a lane proof to gatewayReady or a reader ACK.
            }
        }
#endif
    }
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    const uint32_t pending = ((1U << n) - 1U) & ~acquired;
    if (!pending) {
#ifdef DEEPEP_EP32_DIRECT96
        // Mixed probes already acquire at the V -> S -> MTE2 handoff below.
        if (laneHit) SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
#endif
        return acquired;
    }
#ifdef DEEPEP_EP32_DIRECT_INPUT
    constexpr uint32_t packets = 1U;
#else
    const uint32_t packets = DispatchPacketCount(context.quantTokenScaleAlignBytes);
#endif
    const uint64_t offset = params.peermemInfo.relayPayloadPtr - params.peermemInfo.rankSyncInWorldPtr;
    const uint32_t base = params.tilingData->roceScratchUbOffset + HIERARCHICAL_ROCE_UB_BYTES;
    LocalTensor<uint32_t> snapshot(TPosition::VECCALC, base, DISPATCH_PROBE_ROWS * packets * 8U + 8U);
    auto result = snapshot[DISPATCH_PROBE_ROWS * packets * 8U];
    for (uint32_t j = 0; j < n; ++j) {
        if (!(pending & (1U << j))) continue;
        const DispatchRow& row = rows[j].copy;
        auto* payload = peers[HierarchicalGateway(row.source)] + offset;
        const uint32_t token = static_cast<uint32_t>(row.route) / params.tilingData->topK;
        GlobalTensor<uint32_t> tail;
#ifdef DEEPEP_EP32_DIRECT96
        tail.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(payload + Direct96::RowEnd(token) - 32U));
#elif defined(DEEPEP_EP32_DIRECT_INPUT)
        tail.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(payload + (token + 1U) * NATIVE_ROW - 32U));
#else
        tail.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(payload + (token * packets + 1U) * RAIL_PACKET_BYTES - 32U));
#endif
        DataCopy(snapshot[j * packets * 8U], tail, DataCopyParams{static_cast<uint16_t>(packets), 1U, 15U, 0U});
    }
    SyncFuncStatic<HardEvent::MTE2_V, MEGAMOE_ROCE_EVENT_ID>();
    asc_vf_call<CheckGatewayCombinePacketsVF>(reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ uint32_t*>(result.GetPhyAddr()), packets, n,
                                              pending, params.tilingData->hierarchicalSequence);
    SyncFuncStatic<HardEvent::V_S, MEGAMOE_ROCE_EVENT_ID>();
    const uint32_t ready = result.GetValue(0);
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    return acquired | (ready & pending);
#else
    return acquired;
#endif
}

#endif
// route-index 使用独立的 MTE2_S 事件 6，避免与持续存活的 token 槽 0..5 冲突。
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void FlushDispatchRouteBatch(const TokenDispatchConfig& context, const Params& params,
                                               GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                               DispatchRouteBatch& batch, DispatchCopyProgress& progress)
{
    if (batch.count == 0U) {
        return;
    }
    SyncFuncStatic<AscendC::HardEvent::MTE2_S, MAX_DISPATCH_BUFFER_COUNT>();
#ifdef DEEPEP_MEGAMOE_ROCE
    for (uint32_t i = 0; i < batch.count; ++i) {
#else
    for (uint32_t i = 0U; i < batch.count; ++i) {
#endif
        const auto& segment = batch.segments[i];
#ifdef DEEPEP_MEGAMOE_ROCE
        for (int32_t j = 0; j < segment.rowCount; ++j) {
            DispatchRow row{segment.sourceRank, scratch.validTopkIndexTensor.GetValue(segment.indexOffset + j),
                            segment.dstRow + j};
            IssueDispatchRow<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, winRankAddr, scratch,
                                                                                  progress, row);
        }
#else
        CopyTokensAndMetaForDispatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
            context, params, winRankAddr, scratch, segment.dstRow, segment.sourceRank, segment.indexOffset,
            segment.rowCount, progress);
#endif
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    SyncFuncStatic<HardEvent::S_MTE2, MAX_DISPATCH_BUFFER_COUNT>();
#endif
    batch.count = 0U;
    batch.usedItems = 0U;
#ifdef DEEPEP_MEGAMOE_ROCE
}

template <typename ActivationType>
__aicore__ inline void LoadDispatchIndices(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                           const Params& params, TokenDispatchScratch<ActivationType>& scratch,
                                           uint32_t localExpertId, uint32_t source, uint32_t ordinal, uint32_t take,
                                           uint32_t offset)
{
    const uint64_t slotOffset =
        (static_cast<uint64_t>(localExpertId) * common.worldSize + source) * context.routeIndexAlignSize;
    GlobalTensor<int32_t> remoteRouteIndexGlobal;
    remoteRouteIndexGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
        params.peermemInfo.maskRecvPtr + slotOffset + static_cast<uint64_t>(ordinal) * sizeof(int32_t)));
    DataCopyPad(scratch.validTopkIndexTensor[offset], remoteRouteIndexGlobal,
                {1U, take * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
}
#else
}
#endif

/*
 * 保持 Prefill 的 peer 选择、源 ordinal 和目标行不变，只合并多个 peer 的索引读取屏障。
 * 每段 UB 起点按 32B 对齐；容不下完整段时先消费旧 batch，不为填满 UB 切碎小 peer。
 */
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline int32_t DispatchRankTokens(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                             const Params& params, GM_ADDR* winRankAddr,
                                             TokenDispatchScratch<ActivationType>& scratch, uint32_t localExpertId,
                                             int32_t expertGlobalRowBegin, uint32_t remoteRankIdx,
                                             int32_t destinationRowBegin, int32_t segmentMatchOrdinalBegin,
                                             int32_t segmentMatchOrdinalEnd, DispatchRouteBatch& batch,
                                             DispatchCopyProgress& progress)
{
    constexpr uint32_t itemsPerBlock = ALIGN_32 / sizeof(int32_t);
    const uint32_t capacity = static_cast<uint32_t>(context.bufferConfig.routeItemsPerBatch);
    int32_t processed = 0;
    const int32_t rowCount = segmentMatchOrdinalEnd - segmentMatchOrdinalBegin;
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
    if (localExpertId < NativePushedExperts(common.moeExpertPerRank)) progress.pushRank = common.rankId;
    const bool pull = progress.pushRank == 32U;
#else
    constexpr bool pull = true;
#endif
    if (pull && UseHierarchicalRoce(params.tilingData) && !winRankAddr[remoteRankIdx]) {
        ObserveDispatchGateway(params, remoteRankIdx, scratch);
        if (!(scratch.gatewayReady & (1U << (remoteRankIdx % HIERARCHICAL_RANKS_PER_HOST)))) {
            batch.deferred[batch.deferredSources++] = {remoteRankIdx, segmentMatchOrdinalBegin,
                                                       expertGlobalRowBegin + destinationRowBegin, rowCount};
            return rowCount;
        }
    }
#endif
    while (processed < rowCount) {
        const uint32_t remaining = static_cast<uint32_t>(rowCount - processed);
        const uint32_t take = remaining < capacity ? remaining : capacity;
        const uint32_t padded = Ops::Base::CeilAlign(take, itemsPerBlock);
        if (batch.count == MAX_DISPATCH_BUFFER_COUNT || batch.usedItems + padded > capacity) {
            FlushDispatchRouteBatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, winRankAddr,
                                                                                         scratch, batch, progress);
        }
#ifdef DEEPEP_MEGAMOE_ROCE
        LoadDispatchIndices(context, common, params, scratch, localExpertId, remoteRankIdx,
                            segmentMatchOrdinalBegin + processed, take, batch.usedItems);
#else
        const uint64_t slotOffset =
            (static_cast<uint64_t>(localExpertId) * common.worldSize + remoteRankIdx) * context.routeIndexAlignSize;
        GlobalTensor<int32_t> remoteRouteIndexGlobal;
        remoteRouteIndexGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            params.peermemInfo.maskRecvPtr + slotOffset +
            static_cast<uint64_t>(segmentMatchOrdinalBegin + processed) * sizeof(int32_t)));
        DataCopyPad(scratch.validTopkIndexTensor[batch.usedItems], remoteRouteIndexGlobal,
                    {1U, take * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
#endif
        batch.segments[batch.count++] = {remoteRankIdx, expertGlobalRowBegin + destinationRowBegin + processed,
                                         batch.usedItems, static_cast<int32_t>(take)};
        batch.usedItems += padded;
        processed += static_cast<int32_t>(take);
    }
    return processed;
#ifdef DEEPEP_MEGAMOE_ROCE
}

template <bool MarkInUb, typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void SubmitDispatchProbe(const TokenDispatchConfig& context, const Params& params, GM_ADDR* peers,
                                           TokenDispatchScratch<ActivationType>& scratch, DispatchCopyProgress& progress,
                                           const DispatchProbeRow* candidates, uint32_t& count, uint32_t& remaining,
                                           uint32_t& waitingSource)
{
    if (!count) return;
    const uint32_t ready = ReadyDispatchRows(context, params, peers, scratch, candidates, count);
    for (uint32_t j = 0; j < count; ++j) {
        const auto& candidate = candidates[j];
        if (ready & (1U << j)) {
            IssueDispatchRow<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, peers, scratch,
                                                                                  progress, candidate.copy);
            if constexpr (MarkInUb) scratch.validTopkIndexTensor.SetValue(candidate.mark, -1);
            else *candidate.deliveredWindow |= candidate.mark;
            --remaining;
        } else {
            waitingSource = candidate.copy.source;
        }
    }
    count = 0U;
}

template <bool MarkInUb, typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void DispatchDeferredSources(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                               const Params& params, GM_ADDR* peers,
                                               TokenDispatchScratch<ActivationType>& scratch, uint32_t expert,
                                               DispatchRouteBatch& batch, DispatchCopyProgress& progress,
                                               uint32_t remaining, bool fits)
{
    constexpr uint32_t window = DISPATCH_PROBE_ROWS;
    uint8_t delivered[HIERARCHICAL_RANKS_PER_HOST][HIERARCHICAL_MAX_TOKENS / window]{};
    const bool resident = MarkInUb || fits;
    if (resident) {
        for (uint32_t i = 0; i < batch.deferredSources; ++i) {
            const auto& r = batch.deferred[i];
            LoadDispatchIndices(context, common, params, scratch, expert, r.source, r.firstOrdinal, r.count,
                                batch.segments[i].indexOffset);
        }
        SyncFuncStatic<HardEvent::MTE2_S, MAX_DISPATCH_BUFFER_COUNT>();
    }
    RoceWaitState wait{};
    while (remaining) {
        const uint32_t before = remaining;
        uint32_t waitingSource = 0U;
        DispatchProbeRow candidates[window];
        uint32_t count = 0U;
        for (uint32_t i = 0; i < batch.deferredSources; ++i) {
            const auto& r = batch.deferred[i];
            const uint32_t rows = static_cast<uint32_t>(r.count);
            const uint32_t step = MarkInUb ? rows : window;
            for (uint32_t first = 0; first < rows; first += step) {
                const uint32_t n = rows - first < step ? rows - first : step;
                uint8_t* done = nullptr;
                uint32_t pending = 0U;
                if constexpr (!MarkInUb) {
                    done = &delivered[i][first / window];
                    pending = ((1U << n) - 1U) & ~*done;
                    if (!pending) continue;
                }
                uint32_t offset = batch.segments[i].indexOffset + first;
                if (!resident) {
                    // Reuse a single aligned window and revisit every source on every sweep.
                    offset = 0U;
                    LoadDispatchIndices(context, common, params, scratch, expert, r.source, r.firstOrdinal + first, n,
                                        offset);
                    SyncFuncStatic<HardEvent::MTE2_S, MAX_DISPATCH_BUFFER_COUNT>();
                }
                for (uint32_t j = 0; j < n; ++j) {
                    if (!MarkInUb && !(pending & (1U << j))) continue;
                    const int32_t route = scratch.validTopkIndexTensor.GetValue(offset + j);
                    if (MarkInUb && route < 0) continue;
                    const uint32_t ordinal = first + j;
                    candidates[count++] = {{r.source, route, r.destination + static_cast<int32_t>(ordinal)},
                                           done, MarkInUb ? offset + j : 1U << j};
                    if (count == window) {
                        SubmitDispatchProbe<MarkInUb, ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                            context, params, peers, scratch, progress, candidates, count, remaining, waitingSource);
                    }
                }
                if (!resident) {
                    SubmitDispatchProbe<MarkInUb, ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                        context, params, peers, scratch, progress, candidates, count, remaining, waitingSource);
                    SyncFuncStatic<HardEvent::S_MTE2, MAX_DISPATCH_BUFFER_COUNT>();
                }
            }
        }
        SubmitDispatchProbe<MarkInUb, ActivationType, QuantScaleType, TopkWeightsPrefetch>(
            context, params, peers, scratch, progress, candidates, count, remaining, waitingSource);
        if (remaining == before) {
            DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch,
                                                                                          progress);
            RoceCheckWait(wait, waitingSource, nullptr, RoceWaitKind::LocalReadiness,
                          params.tilingData->hierarchicalSequence, 0U);
            const auto start = GetSystemCycle();
            while (GetSystemCycle() - start < GM_FLAG_POLL_BACKOFF_CYCLES) {
            }
        } else {
            wait = {};
        }
    }
    if (resident) SyncFuncStatic<HardEvent::S_MTE2, MAX_DISPATCH_BUFFER_COUNT>();
}

template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void FinishDispatchSources(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                             const Params& params, GM_ADDR* peers,
                                             TokenDispatchScratch<ActivationType>& scratch, uint32_t expert,
                                             DispatchRouteBatch& batch, DispatchCopyProgress& progress)
{
    FlushDispatchRouteBatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, peers, scratch, batch,
                                                                                 progress);
    if (batch.deferredSources) {
        constexpr uint32_t itemsPerBlock = ALIGN_32 / sizeof(int32_t);
        uint32_t extent = 0U, remaining = 0U;
        for (uint32_t i = 0; i < batch.deferredSources; ++i) {
            const uint32_t rows = batch.deferred[i].count;
            batch.segments[i].indexOffset = extent;
            extent += Ops::Base::CeilAlign(rows, itemsPerBlock);
            remaining += rows;
        }
        const bool fits = extent <= static_cast<uint32_t>(context.bufferConfig.routeItemsPerBatch);
        if (fits && params.tilingData->bf16Decode) {
            DispatchDeferredSources<true, ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, common, params, peers, scratch, expert, batch, progress, remaining, true);
        } else {
            DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, params, scratch, progress);
            DispatchDeferredSources<false, ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, common, params, peers, scratch, expert, batch, progress, remaining, fits);
        }
    }
    DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch, progress);
}
#else
}
#endif

/*
 * 在当前专家的 source-rank 累计行数中二分查找 globalRowIdx 所属的首个 rank。
 * 返回值作为 DispatchOwnedExpertRows 的扫描起点，后续只访问与本核范围相交的连续 rank 段。
 */
template <typename ActivationType>
__aicore__ inline uint32_t FindDispatchSourceRank(const MoeStageCommonConfig& common,
                                                  const TokenDispatchScratch<ActivationType>& scratch,
                                                  uint32_t localExpertId, uint32_t globalRowIdx)
{
    uint32_t expertRankBegin = localExpertId * common.worldSize;
    uint32_t searchBegin = expertRankBegin;
    uint32_t searchEnd = expertRankBegin + common.worldSize;
    while (searchBegin < searchEnd) {
        uint32_t middle = searchBegin + (searchEnd - searchBegin) / 2U;
        uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(middle));
        if (rankGlobalRowEnd <= globalRowIdx) {
            searchBegin = middle + 1U;
        } else {
            searchEnd = middle;
        }
    }
    return searchBegin - expertRankBegin;
}

#ifdef DEEPEP_EP32_NATIVE
// Two adjacent output rows can straddle empty sources. Only merge within one physical index slot.
template <typename ActivationType>
__aicore__ inline void DispatchPushedPair(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                          const Params& params, TokenDispatchScratch<ActivationType>& scratch,
                                          uint32_t expert, uint32_t first, uint32_t source, uint32_t count)
{
    const uint32_t index = expert * common.worldSize + source;
    const uint32_t base = index ? scratch.cumsumInfoTensor.GetValue(index - 1U) : 0U;
    const bool split = count == 2U && static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(index)) == first + 1U;
    LoadDispatchIndices(context, common, params, scratch, expert, source, first - base, split ? 1U : count, 0U);
    constexpr uint32_t block = ALIGN_32 / sizeof(int32_t);
    uint32_t second = source;
    if (split) {
        second = FindDispatchSourceRank(common, scratch, expert, first + 1U);
        LoadDispatchIndices(context, common, params, scratch, expert, second, 0U, 1U, block);
    }
    DispatchCopyProgress q{};
    q.pushRank = common.rankId;
    SyncFuncStatic<AscendC::HardEvent::MTE2_S, MAX_DISPATCH_BUFFER_COUNT>();
    DispatchRow row{source, scratch.validTopkIndexTensor.GetValue(0U), static_cast<int32_t>(first)};
    PumpPushedRows(context, params, scratch, q, &row);
    if (count == 2U) {
        row = {second, scratch.validTopkIndexTensor.GetValue(split ? block : 1U), static_cast<int32_t>(first + 1U)};
        PumpPushedRows(context, params, scratch, q, &row);
    }
    SyncFuncStatic<HardEvent::S_MTE2, MAX_DISPATCH_BUFFER_COUNT>();
    PumpPushedRows(context, params, scratch, q, nullptr);
}
#endif

#ifdef DEEPEP_EP32_DIRECT_INPUT
// Pull only. Each ordinal has an aligned slot, even for two rows from one source.
template <typename ActivationType, typename QuantScaleType>
__aicore__ inline void DispatchPullPair(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                        const Params& params, GM_ADDR* peers, TokenDispatchScratch<ActivationType>& scratch,
                                        uint32_t expert, uint32_t first, uint32_t source, uint32_t count)
{
    constexpr uint32_t block = ALIGN_32 / sizeof(int32_t);
    DispatchProbeRow rows[2];
    uint32_t index = expert * common.worldSize + source;
    uint32_t base = index ? scratch.cumsumInfoTensor.GetValue(index - 1U) : 0U;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t dst = first + i;
        while (i && static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(index)) <= dst) {
            if (++source >= common.worldSize) trap();
            ++index;
            base = dst;
        }
        if (dst < base || dst - base >= common.tokenNum * common.topK) trap();
        LoadDispatchIndices(context, common, params, scratch, expert, source, dst - base, 1U, i * block);
        rows[i].copy = {source, 0, static_cast<int32_t>(dst)};
    }
    SyncFuncStatic<HardEvent::MTE2_S, MAX_DISPATCH_BUFFER_COUNT>();
    DispatchCopyProgress progress{};
    uint32_t pending = 0;
    auto issue = [&](const DispatchRow& row) __aicore__ {
        IssueDispatchRow<ActivationType, QuantScaleType, false>(context, params, peers, scratch, progress, row);
    };
    for (uint32_t i = 0; i < count; ++i) {
        DispatchRow row = rows[i].copy;
        row.route = scratch.validTopkIndexTensor.GetValue(i * block);
        if (row.route < 0 || static_cast<uint32_t>(row.route) >= common.tokenNum * common.topK) trap();
        if (HierarchicalHost(row.source) == HierarchicalHost(common.rankId)) {
            if (!peers[row.source]) trap();
            issue(row);
        } else {
            if (peers[row.source] || !peers[HierarchicalGateway(row.source)]) trap();
            rows[pending++].copy = row;
        }
    }
    SyncFuncStatic<HardEvent::S_MTE2, MAX_DISPATCH_BUFFER_COUNT>();
    RoceWaitState wait{};
    while (pending) {
        const uint32_t ready = ReadyDispatchRows(context, params, peers, scratch, rows, pending);
        if (!ready) {
            DrainDispatchCopyBuffers<ActivationType, QuantScaleType, false>(context, params, scratch, progress);
            RoceCheckWait(wait, rows[0].copy.source, nullptr, RoceWaitKind::LocalReadiness,
                          params.tilingData->hierarchicalSequence, 0U);
            continue;
        }
        if (ready & 1U) issue(rows[0].copy);
        if (ready & 2U) issue(rows[1].copy);
        if (pending == 1U || ready == 3U) break;
        if (ready & 1U) rows[0].copy = rows[1].copy;
        pending = 1U;
        wait = {};
    }
    DrainDispatchCopyBuffers<ActivationType, QuantScaleType, false>(context, params, scratch, progress);
}
#endif

/*
 * 搬运当前物理 AIV1 在一个专家内负责的连续 row。
 * 该范围先按 source-rank prefix 拆段，再从 compact index 槽搬运 token/metadata；全部 rank 段完成后，
 * 按实际覆盖行数累加 GMM1 tile ready。AtomicAdd 允许同一 tile 被多个 range 分段发布。
 */
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM, bool TopkWeightsPrefetch>
__aicore__ inline void DispatchOwnedExpertRows(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                               const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                               GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                               uint32_t localExpertId, const ExpertDispatchCoreRange& coreRange)
{
    constexpr int32_t gmm1TileRowCount = static_cast<int32_t>(PipelineTileM);
    uint32_t coreGlobalRowBegin = coreRange.expertGlobalRowBegin + coreRange.localExpertRowBegin;
    uint32_t coreGlobalRowEnd = coreRange.expertGlobalRowBegin + coreRange.localExpertRowEnd;
    // prefix 单调递增，二分找到与本核首行相交的第一个 source rank，避免从 rank 0 线性扫描。
    uint32_t sourceRankIdx = FindDispatchSourceRank(common, scratch, localExpertId, coreGlobalRowBegin);
#ifdef DEEPEP_EP32_NATIVE
    const uint32_t rows = coreGlobalRowEnd - coreGlobalRowBegin;
    const bool pushed = localExpertId < NativePushedExperts(common.moeExpertPerRank);
#ifdef DEEPEP_EP32_DIRECT_INPUT
    const bool pull = coreGlobalRowEnd <= context.maxOutputSize && context.bufferConfig.copyBufferBytes >= NATIVE_DATA &&
                      UseHierarchicalRoce(params.tilingData);
#else
    constexpr bool pull = false;
#endif
    if (!TopkWeightsPrefetch && (pushed || pull) && rows && rows <= 2U && context.bufferConfig.bufferCount >= 2 &&
        context.bufferConfig.routeItemsPerBatch >= 16 && sourceRankIdx < common.worldSize) {
#ifdef DEEPEP_EP32_DIRECT_INPUT
        if (!pushed)
            DispatchPullPair<ActivationType, QuantScaleType>(context, common, params, winRankAddr, scratch,
                                                            localExpertId, coreGlobalRowBegin, sourceRankIdx, rows);
        else
#endif
            DispatchPushedPair(context, common, params, scratch, localExpertId, coreGlobalRowBegin, sourceRankIdx, rows);
        PublishGmm1TileReady(syncLayout, params, localExpertId, gmm1TileRowCount,
                             static_cast<int32_t>(coreRange.localExpertRowBegin),
                             static_cast<int32_t>(coreRange.localExpertRowEnd));
        return;
    }
#endif
    int32_t dispatchedRowCount = 0;
#ifdef DEEPEP_MEGAMOE_ROCE
    DispatchRouteBatch batch;
#else
    DispatchRouteBatch batch{};
#endif
    DispatchCopyProgress progress{};

    while (sourceRankIdx < common.worldSize) {
        uint32_t prefixIndex = localExpertId * common.worldSize + sourceRankIdx;
        uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(prefixIndex));
        uint32_t rankGlobalRowBegin =
            prefixIndex == 0U ? 0U : static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(prefixIndex - 1U));
        if (rankGlobalRowBegin >= coreGlobalRowEnd) {
            break;
        }

        uint32_t overlapGlobalRowBegin =
            coreGlobalRowBegin > rankGlobalRowBegin ? coreGlobalRowBegin : rankGlobalRowBegin;
        uint32_t overlapGlobalRowEnd = coreGlobalRowEnd < rankGlobalRowEnd ? coreGlobalRowEnd : rankGlobalRowEnd;
        if (overlapGlobalRowBegin < overlapGlobalRowEnd) {
            int32_t rankDispatchedRowCount = DispatchRankTokens<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, common, params, winRankAddr, scratch, localExpertId,
                static_cast<int32_t>(coreRange.expertGlobalRowBegin), sourceRankIdx,
                static_cast<int32_t>(overlapGlobalRowBegin - coreRange.expertGlobalRowBegin),
                static_cast<int32_t>(overlapGlobalRowBegin - rankGlobalRowBegin),
                static_cast<int32_t>(overlapGlobalRowEnd - rankGlobalRowBegin), batch, progress);
            dispatchedRowCount += rankDispatchedRowCount;
        }
        ++sourceRankIdx;
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    FinishDispatchSources<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, common, params, winRankAddr,
                                                                               scratch, localExpertId, batch, progress);
#else
    FlushDispatchRouteBatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, winRankAddr, scratch,
                                                                                 batch, progress);
    DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch, progress);
#endif
    // 所有 source-rank 子段完成后统一发布本核贡献；GMM1 按 tile 累计到完整行数后即可启动。
    PublishGmm1TileReady(syncLayout, params, localExpertId, gmm1TileRowCount,
                         static_cast<int32_t>(coreRange.localExpertRowBegin),
                         static_cast<int32_t>(coreRange.localExpertRowBegin) + dispatchedRowCount);
}

// 原 prefix 仍表示 [expert][source rank] 的真实路由数量，只改变 Dispatch 的目标行排列。
struct DispatchPeerCounts {
    LocalTensor<int32_t> prefix;
    uint32_t expertRankBegin;

    __aicore__ inline uint32_t Get(uint32_t peer) const
    {
        uint32_t index = expertRankBegin + peer;
        int32_t begin = index == 0U ? 0 : prefix.GetValue(index - 1U);
        return static_cast<uint32_t>(prefix.GetValue(index) - begin);
    }
};

// 同一 slice 内各 peer 分段取数，直接落入原连续工作区；GMM/timer 继续使用原 slice 边界。
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM, bool TopkWeightsPrefetch>
__aicore__ inline void DispatchPeerBalancedRows(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                                const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                                GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                                uint32_t expertIdx, const ExpertDispatchCoreRange& coreRange,
                                                uint32_t sliceBegin, uint32_t sliceEnd)
{
#ifdef DEEPEP_MEGAMOE_ROCE
    DispatchRouteBatch batch;
#else
    DispatchRouteBatch batch{};
#endif
    DispatchCopyProgress progress{};
    DispatchPeerCounts counts{scratch.cumsumInfoTensor, expertIdx * common.worldSize};
#if MEGAMOE_PREFILL_PEER_FAST_PATH
    const PeerRowLimits& limits =
        GetCachedPeerRowLimits(scratch.peerRowLimitsCache, counts, expertIdx, common.worldSize);
    bool regular = CanUseRegularPeerSlice(limits, common.worldSize, sliceBegin, sliceEnd);
#else
    PeerRowLimits limits = GetPeerRowLimits(counts, common.worldSize);
    bool regular = false;
#endif
    PeerRowCut beginCut{}, endCut{};
    RegularPeerSlice regularSlice{};
    uint32_t firstOrdinal = 0U;
    if (regular) {
        regularSlice = CreateRegularPeerSlice(common.worldSize, sliceBegin, sliceEnd);
        firstOrdinal =
            FindRegularPeerOrdinal(regularSlice, common.worldSize, coreRange.localExpertRowBegin - sliceBegin);
    } else {
        // 真实 peer 已耗尽：保留原配额算法及余数消耗顺序，不能套用均匀配额假设。
        beginCut = GetPeerRowCut(counts, common.worldSize, limits, sliceBegin);
        endCut = GetPeerRowCut(counts, common.worldSize, limits, sliceEnd);
    }
    uint32_t destination = sliceBegin + (regular ? regularSlice.Prefix(firstOrdinal) : 0U);
    for (uint32_t ordinal = firstOrdinal; ordinal < common.worldSize; ++ordinal) {
        uint32_t peer = GetDispatchPeer(ordinal, common.rankId, common.worldSize, context.ranksPerNode);
        uint32_t sourceBegin, sourceEnd;
        if (regular) {
            // 直接恢复本 peer 的源区间，不再读取无关 peer 的 count 或从 ordinal=0 扫描。
            sourceBegin = regularSlice.SourceBegin(ordinal);
            sourceEnd = regularSlice.SourceEnd(ordinal);
        } else {
            uint32_t count = counts.Get(peer);
            sourceBegin = TakePeerRowPrefix(count, beginCut);
            sourceEnd = TakePeerRowPrefix(count, endCut);
        }
        uint32_t destinationEnd = destination + sourceEnd - sourceBegin;
        uint32_t overlapBegin =
            destination > coreRange.localExpertRowBegin ? destination : coreRange.localExpertRowBegin;
        uint32_t overlapEnd =
            destinationEnd < coreRange.localExpertRowEnd ? destinationEnd : coreRange.localExpertRowEnd;
        if (overlapBegin < overlapEnd) {
            uint32_t first = sourceBegin + overlapBegin - destination;
            DispatchRankTokens<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, common, params, winRankAddr, scratch, expertIdx,
                static_cast<int32_t>(coreRange.expertGlobalRowBegin), peer, static_cast<int32_t>(overlapBegin),
                static_cast<int32_t>(first), static_cast<int32_t>(first + overlapEnd - overlapBegin), batch, progress);
        }
        destination = destinationEnd;
        if (destination >= coreRange.localExpertRowEnd) {
            break;
        }
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    FinishDispatchSources<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, common, params, winRankAddr,
                                                                               scratch, expertIdx, batch, progress);
#else
    FlushDispatchRouteBatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, winRankAddr, scratch,
                                                                                 batch, progress);
    DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch, progress);
#endif
    // 每个 owner 仍独占连续目标行；本核所有 peer 段落地后按目标行发布一次贡献。
    PublishGmm1TileReady(syncLayout, params, expertIdx, static_cast<int32_t>(PipelineTileM),
                         static_cast<int32_t>(coreRange.localExpertRowBegin),
                         static_cast<int32_t>(coreRange.localExpertRowEnd));
}

/*
 * Dispatch 唯一执行入口：搬运调用方给定的左闭右开专家 token 范围，并发布 GMM1 tile ready。
 * 调用方负责提前规划范围、推进 WAVE/专家位置以及在必要时恢复 prefix；本函数只做范围裁剪、AIV1 分工、
 * 专家/source-rank 拆段和数据发送。共享底层搬运与同步，仅 W4 非量化 token 路径选择 peer 均衡落位。
 */
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM, bool TopkWeightsPrefetch,
          bool PeerBalanced = false>
__aicore__ inline void DispatchTokenRange(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                          const BlockJobContext& blockJob, const MoeSyncWorkspaceLayout& syncLayout,
                                          const Params& params, GM_ADDR* winRankAddr,
                                          TokenDispatchScratch<ActivationType>& scratch, const ExpertTokenRange& range)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() != 1U || blockJob.totalJobs == 0U) {
        return;
    }

    // maxOutputSize 是 Dispatch workspace 的硬边界，先统一裁剪再做分核。
    uint32_t dispatchGlobalRowBegin = static_cast<uint32_t>(
        range.begin.globalTokenIndex < context.maxOutputSize ? range.begin.globalTokenIndex : context.maxOutputSize);
    uint32_t dispatchGlobalRowEnd = static_cast<uint32_t>(
        range.end.globalTokenIndex < context.maxOutputSize ? range.end.globalTokenIndex : context.maxOutputSize);
    if (dispatchGlobalRowEnd <= dispatchGlobalRowBegin) {
        return;
    }

    uint32_t dispatchRowCount = dispatchGlobalRowEnd - dispatchGlobalRowBegin;
    // 对整个输入范围一次连续均分；按全局起点轮转首 owner，避免余数长期集中在低编号 AIV1。
    WorkRange ownedRange =
        GetRotatedBalancedTokenRange(dispatchRowCount, blockJob.jobIndex, blockJob.totalJobs, dispatchGlobalRowBegin);
    if (ownedRange.count == 0U) {
        return;
    }
    uint32_t coreGlobalRowBegin = dispatchGlobalRowBegin + ownedRange.start;
    uint32_t coreGlobalRowEnd = coreGlobalRowBegin + ownedRange.count;

    // end 位于专家内部时需要包含该专家；恰好位于专家边界时 end.expertIdx 已指向下一专家。
    uint32_t lastExpertExclusive = range.end.expertIdx + (range.end.tokenIndexInExpert == 0U ? 0U : 1U);
    if (lastExpertExclusive > common.moeExpertPerRank) {
        lastExpertExclusive = common.moeExpertPerRank;
    }
    for (uint32_t expertIdx = range.begin.expertIdx; expertIdx < lastExpertExclusive; ++expertIdx) {
        uint32_t expertGlobalRowBegin =
            expertIdx == 0U
                ? 0U
                : static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(expertIdx * common.worldSize - 1U));
        uint32_t expertGlobalRowEnd =
            static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue((expertIdx + 1U) * common.worldSize - 1U));
        if (expertGlobalRowEnd <= coreGlobalRowBegin) {
            continue;
        }
        if (expertGlobalRowBegin >= coreGlobalRowEnd) {
            break;
        }
        uint32_t overlapGlobalRowBegin =
            coreGlobalRowBegin > expertGlobalRowBegin ? coreGlobalRowBegin : expertGlobalRowBegin;
        uint32_t overlapGlobalRowEnd = coreGlobalRowEnd < expertGlobalRowEnd ? coreGlobalRowEnd : expertGlobalRowEnd;
        if (overlapGlobalRowBegin < overlapGlobalRowEnd) {
            // 将本核的全局连续区间投影为当前专家内的局部 row 区间。
            ExpertDispatchCoreRange expertRange{expertGlobalRowBegin, overlapGlobalRowBegin - expertGlobalRowBegin,
                                                overlapGlobalRowEnd - expertGlobalRowBegin};
            if constexpr (PeerBalanced) {
                uint32_t sliceBegin =
                    dispatchGlobalRowBegin > expertGlobalRowBegin ? dispatchGlobalRowBegin - expertGlobalRowBegin : 0U;
                uint32_t sliceEnd = dispatchGlobalRowEnd < expertGlobalRowEnd
                                        ? dispatchGlobalRowEnd - expertGlobalRowBegin
                                        : expertGlobalRowEnd - expertGlobalRowBegin;
                DispatchPeerBalancedRows<ActivationType, QuantScaleType, PipelineTileM, TopkWeightsPrefetch>(
                    context, common, syncLayout, params, winRankAddr, scratch, expertIdx, expertRange, sliceBegin,
                    sliceEnd);
            } else {
                DispatchOwnedExpertRows<ActivationType, QuantScaleType, PipelineTileM, TopkWeightsPrefetch>(
                    context, common, syncLayout, params, winRankAddr, scratch, expertIdx, expertRange);
            }
        }
    }
}

template <typename ActivationType>
__aicore__ inline void LoadMteExpertCounts(const MoeStageCommonConfig& common, const Params& params,
                                           TokenDispatchScratch<ActivationType>& scratch, uint32_t expectedEpoch)
{
#ifdef DEEPEP_EP32_DIRECT96
    const auto seq = params.tilingData->hierarchicalSequence;
    LocalTensor<int32_t> snapshot(TPosition::VECCALC, static_cast<uint32_t>(scratch.validTopkIndexTensor.GetPhyAddr()),
                                  32U * 16U);
    auto* wire = reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr());
    auto* status = reinterpret_cast<__ubuf__ uint32_t*>(scratch.expertTokenNumsOutTensor.GetPhyAddr());
    GlobalTensor<int32_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr));
    SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID2>();
    WaitDirectRecords<32, 2, 7>(snapshot, global[8U], seq);
    // Re-read every count after acquiring all 32 full sequence words.
    DataCopy(snapshot, global, 32U * 16U);
    SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
    asc_vf_call<CheckTransposeExpertCountsVF>(wire,
        reinterpret_cast<__ubuf__ uint32_t*>(scratch.cumsumInfoTensor.GetPhyAddr()), status, 32U, 13U, 16U, 0U);
    SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
#else
    const uint32_t stride = static_cast<uint32_t>(CalcMteExpertCountRankStride(common.moeExpertPerRank));
    const uint32_t wireWords = common.worldSize * stride;
    const auto& buffers = params.tilingData->dispatchBufferConfig;
    const uint64_t availableBytes = static_cast<uint64_t>(buffers.routeItemsPerBatch) * sizeof(int32_t) +
                                    static_cast<uint64_t>(buffers.bufferCount) * buffers.copyBufferBytes;
    __gm__ int32_t* wire = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr);
    if (static_cast<uint64_t>(wireWords) * sizeof(int32_t) <= availableBytes) {
        const uint32_t stagingAddr = static_cast<uint32_t>(scratch.validTopkIndexTensor.GetPhyAddr());
        LocalTensor<int32_t> snapshot(TPosition::VECCALC, stagingAddr, wireWords);
        GlobalTensor<int32_t> global;
        global.SetGlobalBuffer(wire);
        uint32_t stale = 0;
        do {
            SyncFuncStatic<AscendC::HardEvent::V_MTE2, SYNC_EVENT_ID2>();
            DataCopyPad(snapshot, global, {1U, static_cast<uint32_t>(wireWords * sizeof(int32_t)), 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            SyncFuncStatic<AscendC::HardEvent::MTE2_V, SYNC_EVENT_ID2>();
            asc_vf_call<CheckTransposeExpertCountsVF>(
                reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(scratch.cumsumInfoTensor.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(scratch.expertTokenNumsOutTensor.GetPhyAddr()), common.worldSize,
                common.moeExpertPerRank, stride, expectedEpoch);
            SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();
            stale = static_cast<uint32_t>(scratch.expertTokenNumsOutTensor.GetValue(0));
            if (stale != 0U) {
                int64_t startCycle = AscendC::GetSystemCycle();
                while (AscendC::GetSystemCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
                }
            }
        } while (stale != 0U);
        return;
    }
    // Unusual small-token-buffer / large-expert-table shapes retain a bounded-UB path.
    for (uint32_t expert = 0; expert < common.moeExpertPerRank; ++expert) {
        for (uint32_t source = 0; source < common.worldSize; ++source) {
            __gm__ int32_t* address = wire + source * stride + expert;
            int32_t value = ReadGmByPassDCache(address);
            while ((static_cast<uint32_t>(value) >> 24) != expectedEpoch) {
                int64_t startCycle = AscendC::GetSystemCycle();
                while (AscendC::GetSystemCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
                }
                value = ReadGmByPassDCache(address);
            }
            scratch.cumsumInfoTensor.SetValue(expert * common.worldSize + source, value & 0x00FFFFFF);
        }
    }
#endif
}

// Wave 进入逐专家流水前一次准备完整 count 表；每个物理 block 只发布一次 ready。
// W4 Wave-ahead 路径同时将 prefix 持久化到 GM，避免后续 Activation 覆盖 UB 后丢失 Dispatch 状态。
template <bool NeedCumsumReload = false, typename ActivationType>
__aicore__ inline void PrepareMoeExpertTokenCountTable(const MoeStageCommonConfig& common,
                                                       const BlockWorkspaceContext& countWorkspace,
                                                       const Params& params,
                                                       TokenDispatchScratch<ActivationType>& scratch)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
#ifdef DEEPEP_EP32_NATIVE
    if (GetSubBlockIdx() != 1U || countWorkspace.blockIdx != 20U) return;
#elif defined(DEEPEP_MEGAMOE_ROCE)
    if (countWorkspace.shared ? (GetSubBlockIdx() != 0U || countWorkspace.blockIdx != 0U) : GetSubBlockIdx() != 1U)
        return;
#else
    if (GetSubBlockIdx() != 1U) {
        return;
    }
#endif

    uint32_t rawCountElementCount = common.worldSize * common.moeExpertPerRank;
    // 每次重新准备输入路由都失效缓存。不能仅靠 expertId，否则重复 launch 可能复用旧计数。
    scratch.peerRowLimitsCache = {};
#ifdef DEEPEP_EP32_NATIVE
    const uint32_t expectEpoch = ((params.tilingData->hierarchicalSequence >> params.tilingData->arena.domainBits) & 127U) | 128U;
#else
    __gm__ int32_t* launchCountSlot0 =
        reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr + RANK_SYNC_COUNTER_OFFSET_BYTES);
    int32_t expectEpoch = (ReadGmByPassDCache(launchCountSlot0) & 0x7F) | 0x80;
#endif
#if defined(DEEPEP_MEGAMOE_ROCE) && !defined(DEEPEP_EP32_NATIVE)
    if (countWorkspace.shared) {
        LoadGatheredRouteCounts(common, params, scratch);
    } else
#endif
    if (UseDecodeRailRouting(params.tilingData)) {
        LoadMteExpertCounts(common, params, scratch, static_cast<uint32_t>(expectEpoch));
    } else {
        GlobalTensor<int32_t> expertCountGlobal;
        expertCountGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr));
        DataCopyPad(scratch.cumsumInfoTensor, expertCountGlobal,
                    {1U, rawCountElementCount * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    {true, 0U, 0U, 0U});
        SyncFuncStatic<AscendC::HardEvent::MTE2_V, SYNC_EVENT_ID2>();

        /*
         * 到达校验：count 槽高 8 位为发送侧写入的 launch epoch(与 rankSync 计数槽同源,见
         * send_mask.h PublishExpertCounts)。跨卡同步信号与 count 数据跨源/跨通道无到达序,
         * 同步放行不代表 count 已落地——先向量校验整个快照，失败则按原协议从 GM 轮询。
         */
        asc_vf_call<CheckExpertCountEpochVF>(
            reinterpret_cast<__ubuf__ uint32_t*>(scratch.cumsumInfoTensor.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(scratch.expertTokenNumsOutTensor.GetPhyAddr()), rawCountElementCount,
            static_cast<uint32_t>(expectEpoch));
        SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();
        if (scratch.expertTokenNumsOutTensor.GetValue(0) != 0) {
            // 快照尚未全部到达：保留原 bypass-DCache 轮询，不引入反复 DMA 的可见性假设。
            // VF 已剥离 UB epoch，因此回退必须从 GM 重读，不能再次判断 UB 高位。
            __gm__ int32_t* rawCountGm = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr);
            for (uint32_t slotIdx = 0U; slotIdx < rawCountElementCount; ++slotIdx) {
                int32_t slotValue = AscendC::ReadGmByPassDCache(rawCountGm + slotIdx);
                while (((slotValue >> 24) & 0xFF) != expectEpoch) {
                    int64_t startCycle = AscendC::GetSystemCycle();
                    while (AscendC::GetSystemCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
                    }
                    slotValue = AscendC::ReadGmByPassDCache(rawCountGm + slotIdx);
                }
                scratch.cumsumInfoTensor.SetValue(slotIdx, slotValue & 0x00FFFFFF);
            }
        }
    }
    SyncFuncStatic<AscendC::HardEvent::S_V, SYNC_EVENT_ID2>();

    ComputeExpertCountTables(scratch.cumsumInfoTensor, scratch.expertTokenNumsOutTensor, common.moeExpertPerRank,
                             common.worldSize, params.tilingData->maxOutputSize
#ifdef DEEPEP_EP32_NATIVE
                             , scratch.metaInfoTensor  // G20 owns this slot until dispatch starts.
#endif
                             );
#ifdef DEEPEP_EP32_DIRECT96
    constexpr uint32_t countWords = Direct96::summaryWord + 1U;
#else
    SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();
    const uint32_t countWords = common.moeExpertPerRank;
#endif
    uint64_t countOffset = GetExpertCountWorkspaceOffset(countWorkspace, common.moeExpertPerRank, 0U, true);
    SyncFuncStatic<AscendC::HardEvent::V_MTE3, SYNC_EVENT_ID2>();
    auto writeTotals = [&]() __aicore__ {
        DataCopyPad(scratch.expertRevNumsGlobalTensor[countOffset], scratch.expertTokenNumsOutTensor,
                    {1U, countWords * 4U, 0U, 0U, 0U});
    };
#ifndef DEEPEP_EP32_DIRECT96
    writeTotals();
#endif
    if constexpr (NeedCumsumReload) {
        DataCopyPad(scratch.cumsumInfoGlobalTensor, scratch.cumsumInfoTensor,
                    {1U, rawCountElementCount * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
    }
#ifdef DEEPEP_EP32_DIRECT96
    // Totals include metadata[0]. Retire both transfers before any metadata reuse.
    writeTotals();
#endif
    SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID2>();

#ifdef DEEPEP_EP32_DIRECT96
    // The epoch protects both DMA writes, including the summary at the end of totals.
    DataSyncBarrier<MemDsbT::DDR>();
    auto* epoch = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.closurePtr +
                                                    PLAN_FLAG_SLOTS * HIERARCHICAL_FLAG_BYTES);
    WriteGmByPassDCache(epoch, static_cast<int32_t>(params.tilingData->hierarchicalSequence));
#else
    __gm__ int32_t* countTableReady =
        reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.flagSendCntCalToUpdParamsPtr) +
        static_cast<uint64_t>(countWorkspace.blockIdx) * INT_CACHELINE;
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
    if (countWorkspace.shared) {
        const uint32_t work = scratch.metaInfoTensor.GetValue(0);
        auto* epoch = reinterpret_cast<__gm__ uint64_t*>(params.peermemInfo.closurePtr +
                                                         PLAN_FLAG_SLOTS * HIERARCHICAL_FLAG_BYTES);
        DataSyncBarrier<MemDsbT::DDR>();
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.flagSendCntCalToUpdParamsPtr), 1);
        WriteGmByPassDCache(epoch, (static_cast<uint64_t>(work) << 32) |
                                   static_cast<uint32_t>(params.tilingData->hierarchicalSequence));
        return;
    }
#else
    if (countWorkspace.shared) return;
#endif
#endif
    WriteGmByPassDCache(countTableReady, static_cast<int32_t>(1));
#endif
}

/*
 * W4 的 Activation/SwiGLU 会覆盖 AIV1 UB 0 开始的 prefix 表。调用方在执行 DispatchTokenRange 前，
 * 从当前物理 block 的 GM 备份恢复“首专家前缀 + 本次范围覆盖的专家前缀”。
 */
template <typename ActivationType>
__aicore__ inline void ReloadDispatchCumsumRange(const MoeStageCommonConfig& common,
                                                 TokenDispatchScratch<ActivationType>& scratch, uint32_t firstExpertIdx,
                                                 uint32_t lastExpertIdx)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() != 1U) {
        return;
    }

    if (firstExpertIdx >= common.moeExpertPerRank || firstExpertIdx > lastExpertIdx) {
        return;
    }
    if (lastExpertIdx >= common.moeExpertPerRank) {
        lastExpertIdx = common.moeExpertPerRank - 1U;
    }
    constexpr uint32_t INT32_PER_32B = ALIGN_32 / sizeof(int32_t);
    uint32_t requiredBeginIndex = firstExpertIdx == 0U ? 0U : firstExpertIdx * common.worldSize - 1U;
    uint32_t alignedBeginIndex = requiredBeginIndex / INT32_PER_32B * INT32_PER_32B;
    uint32_t requiredEndIndex = (lastExpertIdx + 1U) * common.worldSize;
    uint32_t reloadElementCount = requiredEndIndex - alignedBeginIndex;
    DataCopyPad(scratch.cumsumInfoTensor[alignedBeginIndex], scratch.cumsumInfoGlobalTensor[alignedBeginIndex],
                {1U, reloadElementCount * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, {true, 0U, 0U, 0U});
    SyncFuncStatic<AscendC::HardEvent::MTE2_S, SYNC_EVENT_ID2>();
}

template <typename ActivationType>
__aicore__ inline void ExportCompactExpertTokenCounts(const MoeStageCommonConfig& common,
                                                      const BlockWorkspaceContext& countWorkspace, const Params& params,
                                                      TokenDispatchScratch<ActivationType>& scratch)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() != 1U || countWorkspace.blockIdx != 0U) {
        return;
    }

    uint64_t countOffset = GetExpertCountWorkspaceOffset(countWorkspace, common.moeExpertPerRank, 0U, true);
    GlobalTensor<int32_t> expertRevTokenNums;
    expertRevTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.expertRevTokenNumsPtr));
    DataCopyPad(scratch.expertTokenNumsOutTensor, expertRevTokenNums[countOffset],
                {1U, common.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, {true, 0U, 0U, 0U});
    SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID2>();

    GlobalTensor<int32_t> expertTokenNumsOut;
    expertTokenNumsOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertTokenNumsOutGmAddr));
#ifdef DEEPEP_EP32_ACCUMULATE
    if (reinterpret_cast<uint64_t>(params.expertTokenNumsOutGmAddr) % 32U) {
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        auto* dst = reinterpret_cast<__gm__ int32_t*>(params.expertTokenNumsOutGmAddr);
        for (uint32_t i = 0; i < common.moeExpertPerRank; ++i)
            AscendC::AtomicAdd(dst + i, scratch.expertTokenNumsOutTensor.GetValue(i));
        return;
    }
    AscendC::SetAtomicAdd<int32_t>();
#endif
    DataCopyPad(expertTokenNumsOut, scratch.expertTokenNumsOutTensor,
                {1U, common.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
#ifdef DEEPEP_EP32_ACCUMULATE
    AscendC::SetAtomicNone();
#endif
    SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_TOKEN_DISPATCH_H
