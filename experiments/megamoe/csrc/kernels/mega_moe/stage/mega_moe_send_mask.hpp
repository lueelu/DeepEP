// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_SEND_MASK_H
#define MEGA_MOE_SEND_MASK_H

#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"
#include "mega_moe_route_compact.hpp"
#ifdef DEEPEP_MEGAMOE_ROCE
#include "kernels/mega_moe_ep32/stage/mega_moe_route_host_masks.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_combine_vf.hpp"
#endif

namespace MegaMoeImpl {

using namespace AscendC;
#ifdef DEEPEP_MEGAMOE_ROCE

// Route metadata can arrive out of order over MTE. Sample every 32-byte
// packet trailer before forwarding a stripe or consuming a source record.
__aicore__ inline void AcquireRoutePackets(GM_ADDR record, uint32_t packets, uint32_t sequence,
                                           LocalTensor<int32_t>& storage)
{
    auto snapshot = storage.template ReinterpretCast<uint32_t>();
    GlobalTensor<uint32_t> tails;
    tails.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(record + RAIL_PACKET_BYTES - 32U));
    auto result = snapshot[packets * 8U];
    do {
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        DataCopy(snapshot, tails, DataCopyParams{static_cast<uint16_t>(packets), 1U, 15U, 0U});
        SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
        asc_vf_call<CheckGatewayCombinePacketsVF>(reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ uint32_t*>(result.GetPhyAddr()), packets,
                                                  1U, 1U, sequence);
        SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
    } while (result.GetValue(0U) != 1U);
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
}

__aicore__ inline void StoreCompactPlan(const MoeStageCommonConfig& common, const Params& params,
                                        LocalTensor<int32_t>& compactIds)
{
#ifdef DEEPEP_EP32_NATIVE
    const uint32_t stride = (common.tokenNum + 63U) & ~63U;
    const uint32_t words = ReturnPlanWords(common.tokenNum);
    // The final table reuses the IDs after V_S. Keep the VF result outside both views.
    const uint32_t addr = ReturnMaskOffset(common.tokenNum, common.topK);
    const uint32_t tempWords = common.topK <= 8U ? stride : 2U * stride;
#else
    const uint32_t stride = (common.tokenNum + 7U) / 8U * 8U;
    // Route-index output DMA has drained. The first UB slot still holds the
    // compact IDs; the following space is free up to the RoCE reservation.
    const uint32_t addr = (common.tokenNum * common.topK * 4U + 255U) / 256U * 256U;
    const uint32_t tempWords = 2U * stride + 8U;
#endif
    LocalTensor<int32_t> result(TPosition::VECCALC, addr, tempWords);
    auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(result.GetPhyAddr());
    auto* list = reinterpret_cast<__ubuf__ int32_t*>(masks + stride);
#ifdef DEEPEP_EP32_NATIVE
    __ubuf__ int32_t* count = nullptr;
#else
    auto* count = list + stride;
#endif
#ifdef DEEPEP_EP32_DIRECT96
    constexpr uint32_t shift = 10U, multiplier = 79U;  // Exact over host-relative 0..207.
#else
    const uint32_t e = common.moeExpertPerRank;
    const uint32_t shift = HostExpertShift(e), multiplier = HostExpertMultiplier(e);
#endif
    asc_vf_call<RouteHostMasksVF<true>>(
        reinterpret_cast<__ubuf__ uint32_t*>(compactIds.GetPhyAddr()), masks, list, count, common.tokenNum, common.topK,
        HierarchicalHost(common.rankId) * 16U * common.moeExpertPerRank, 16U * common.moeExpertPerRank, multiplier, shift);
    SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
#ifdef DEEPEP_EP32_NATIVE
    LocalTensor<uint32_t> packed(TPosition::VECCALC, 0U, words);
    const bool narrow = common.topK <= 8U;
    uint32_t n = 0;
    for (uint32_t t = 0; t < common.tokenNum; ++t) {
        const uint32_t bits = result.GetValue(t);
        if (!(narrow ? bits & 255U : bits)) continue;
        const uint32_t id = narrow ? t : t | (static_cast<uint32_t>(result.GetValue(stride + t)) << 8U);
        packed.SetValue(1U + 2U * n, id);
        packed.SetValue(2U + 2U * n, bits);
        ++n;
    }
    packed.SetValue(0U, n);
    for (uint32_t i = 1U + 2U * n; i < words; ++i) packed.SetValue(i, 0U);
    GlobalTensor<uint32_t> plan;
    plan.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.peermemInfo.compactPtr));
    SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
    DataCopy(plan, packed, words);
#else
    const uint32_t n = result.GetValue(2U * stride);
    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
    GlobalTensor<int32_t> plan;
    plan.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.compactPtr));
    DataCopyPad(plan[1], result, {1U, common.tokenNum * 4U, 0U, 0U, 0U});
    if (n) DataCopyPad(plan[1 + common.tokenNum], result[stride], {1U, n * 4U, 0U, 0U, 0U});
    DataCopyPad(plan[0], result[2U * stride], {1U, 4U, 0U, 0U, 0U});
#endif
    SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
}
#endif

struct SendMaskConfig {
    uint64_t expertCountWinOffset;
    uint64_t routeIndexAlignSize;
    uint64_t routeIndexWinOffset;
    uint64_t railTopkIdsWinOffset;
    uint64_t railTopkIdsSlotBytes;
    uint32_t serverNum;
#ifdef DEEPEP_MEGAMOE_ROCE
    uint32_t ranksPerServer;
#endif
    MegaMoeSendMaskBufferConfig bufferConfig;
};

// 装配 MTE 路径唯一的 compact route 发送配置。
__aicore__ inline SendMaskConfig CreateSendMaskConfig(const Params& params, uint32_t aivCoreIdx)
{
    uint64_t routeIndexWinOffset =
        static_cast<uint64_t>(params.peermemInfo.maskRecvPtr - params.peermemInfo.rankSyncInWorldPtr);
    uint64_t expertCountWinOffset =
        static_cast<uint64_t>(params.peermemInfo.expertCountRecvPtr - params.peermemInfo.rankSyncInWorldPtr);
    const MegaMoeSendMaskBufferConfig& bufferConfig = aivCoreIdx < params.tilingData->sendMaskCoreCountWithExtraExpert
                                                          ? params.tilingData->sendMaskConfigForCoreWithExtraExpert
                                                          : params.tilingData->sendMaskConfigForCoreWithoutExtraExpert;
#ifdef DEEPEP_MEGAMOE_ROCE
    return {.expertCountWinOffset = expertCountWinOffset,
            .routeIndexAlignSize = static_cast<uint64_t>(CalcDispatchRouteIndexAlignSize(params.tilingData)),
            .routeIndexWinOffset = routeIndexWinOffset,
            .railTopkIdsWinOffset = params.peermemInfo.railTopkIdsRecvPtr == nullptr
                                        ? 0U
                                        : static_cast<uint64_t>(params.peermemInfo.railTopkIdsRecvPtr -
                                                                params.peermemInfo.rankSyncInWorldPtr),
            .railTopkIdsSlotBytes = static_cast<uint64_t>(CalcRailTopkIdsSlotBytes(params.tilingData)),
            .serverNum =
                static_cast<uint32_t>(CalcServerNum(params.tilingData->epWorldSize, RailServerSize(params.tilingData))),
            .ranksPerServer = static_cast<uint32_t>(RailServerSize(params.tilingData)),
            .bufferConfig = bufferConfig};
#else
    return {.expertCountWinOffset = expertCountWinOffset,
            .routeIndexAlignSize = static_cast<uint64_t>(CalcDispatchRouteIndexAlignSize(params.tilingData)),
            .routeIndexWinOffset = routeIndexWinOffset,
            .railTopkIdsWinOffset = params.peermemInfo.railTopkIdsRecvPtr == nullptr
                                        ? 0U
                                        : static_cast<uint64_t>(params.peermemInfo.railTopkIdsRecvPtr -
                                                                params.peermemInfo.rankSyncInWorldPtr),
            .railTopkIdsSlotBytes = static_cast<uint64_t>(CalcRailTopkIdsSlotBytes(params.tilingData)),
            .serverNum = static_cast<uint32_t>(CalcServerNum(params.tilingData->epWorldSize)),
            .bufferConfig = bufferConfig};
#endif
}

#ifdef DEEPEP_EP32_DIRECT96
__aicore__ inline void WaitHierarchicalLocalSignal(const Params&, HierarchicalSignal, uint32_t, __ubuf__ uint8_t*);
#endif

struct SendMaskScratch {
    LocalTensor<int32_t> topkIdsTensor;
    LocalTensor<int32_t> topkIndexTensor;
    // Contiguous runtime-sized ring. Slot i starts at i * bufferConfig.bufferBytes.
    LocalTensor<uint8_t> routeRingTensor;
    LocalTensor<int32_t> sendCntAccTensor;
};

// MTE Wave：把当前 route batch 中命中某专家的全局 topkIndex 压紧后直接写入对端槽。
// 每个 slot 只保存 index；raw count 在所有 ring 写完成后由 PublishExpertCounts 独立发布。
__aicore__ inline void GatherAndSendExpertCompactRouteBatch(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                                            const SendMaskConfig& config, SendMaskScratch& scratch,
                                                            GlobalTensor<int32_t>& topkIdsGm,
                                                            GlobalTensor<int32_t>& dstRouteIndexGm,
                                                            int32_t ownedExpertBegin, int32_t ownedExpertNum,
                                                            int32_t batchIdx)
{
    const MegaMoeSendMaskBufferConfig& bufferConfig = config.bufferConfig;
    const uint32_t compareMaskBytes = static_cast<uint32_t>(bufferConfig.routeItemsPerBatch) / BITS_PER_BYTE;
    const int32_t batchStart = batchIdx * bufferConfig.routeItemsPerBatch;
    const int32_t realSendTotalNum =
        static_cast<int32_t>(static_cast<uint64_t>(common.tokenNum) * static_cast<uint64_t>(common.topK));
    const int32_t realRemain = realSendTotalNum - batchStart;
    int32_t validLen = bufferConfig.routeItemsPerBatch;
    if (realRemain < validLen) {
        validLen = realRemain > 0 ? realRemain : 0;
    }

    SyncFuncStatic<AscendC::HardEvent::V_MTE2, SYNC_EVENT_ID1>();
    if (validLen > 0) {
        DataCopyExtParams loadParams{1U, static_cast<uint32_t>(validLen * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> loadPad{false, 0U, 0U, 0U};
        DataCopyPad(scratch.topkIdsTensor, topkIdsGm[batchStart], loadParams, loadPad);
        SyncFuncStatic<AscendC::HardEvent::MTE2_V, SYNC_EVENT_ID1>();
        CreateVecIndex(scratch.topkIndexTensor, batchStart, validLen);
    }

    int32_t batchRingBegin = batchIdx * ownedExpertNum;
    for (int32_t ownedIdx = 0; ownedIdx < ownedExpertNum; ++ownedIdx) {
        int32_t globalExpertId = ownedExpertBegin + ownedIdx;
        int32_t dstRank = globalExpertId / static_cast<int32_t>(common.moeExpertPerRank);
        int32_t localExpertId = globalExpertId % static_cast<int32_t>(common.moeExpertPerRank);
        int32_t bufferIdx = (batchRingBegin + ownedIdx) % bufferConfig.bufferCount;
        TEventID eventId = static_cast<TEventID>(bufferIdx);
        uint32_t slotOffset = bufferIdx * bufferConfig.bufferBytes;
        LocalTensor<uint8_t> compareMaskTensor = scratch.routeRingTensor[slotOffset];
        LocalTensor<uint32_t> compareMaskU32Tensor = compareMaskTensor.template ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> tokValidIndexTensor =
            scratch.routeRingTensor[slotOffset + compareMaskBytes].template ReinterpretCast<int32_t>();

        WaitFlag<AscendC::HardEvent::MTE3_V>(eventId);
        uint64_t batchMatchedRouteCount = 0U;
        if (validLen > 0) {
            CompareScalar(compareMaskTensor, scratch.topkIdsTensor, globalExpertId, AscendC::CMPMODE::EQ, validLen);
            GatherMask(tokValidIndexTensor, scratch.topkIndexTensor, compareMaskU32Tensor, true,
                       static_cast<uint32_t>(validLen), {1, 1, 0, 0}, batchMatchedRouteCount);
        }
        SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();

        int32_t previousCount = scratch.sendCntAccTensor.GetValue(ownedIdx);
        int32_t remainingCapacity = static_cast<int32_t>(common.tokenNum) - previousCount;
        int32_t copiedCount = static_cast<int32_t>(batchMatchedRouteCount);
        if (copiedCount > remainingCapacity) {
            copiedCount = remainingCapacity > 0 ? remainingCapacity : 0;
        }
        scratch.sendCntAccTensor.SetValue(ownedIdx, previousCount + copiedCount);
        SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();

        if (copiedCount > 0) {
            uint64_t dstOffset = config.routeIndexWinOffset +
                                 static_cast<uint64_t>(localExpertId * static_cast<int32_t>(common.worldSize) +
                                                       static_cast<int32_t>(common.rankId)) *
                                     config.routeIndexAlignSize +
                                 static_cast<uint64_t>(previousCount) * sizeof(int32_t);
            dstRouteIndexGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(winRankAddr[dstRank] + dstOffset));
            DataCopyPad(dstRouteIndexGm, tokValidIndexTensor,
                        {1U, static_cast<uint32_t>(copiedCount * sizeof(int32_t)), 0U, 0U, 0U});
        }
        SetFlag<AscendC::HardEvent::MTE3_V>(eventId);
    }
}

// 将本核连续专家区间的 raw count 发布到各目标 rank 的 [localExpert][sourceRank] 表。
__aicore__ inline void PublishExpertCounts(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                           const SendMaskConfig& config, const SendMaskScratch& scratch,
                                           int32_t ownedExpertBegin, int32_t ownedExpertNum, int32_t arrivalEpoch)
{
    if (ownedExpertNum <= 0) {
        return;
    }
    /*
     * 到达标记内嵌：count 与跨卡同步信号走不同源核/不同通道(MTE3 vs scalar)，互连不保证
     * 到达序，接收端凭同步放行后可能读到在途 count(旧序靠共享 GMM1 时间垫层掩盖)。
     * 判据必须内嵌在数据自身的单次写内：高 8 位写 launch epoch(值域[0x80,0xFF]恒非零,
     * 避开窗口零初值)，低 24 位为真实 count(上限 maxOutputSize 远小于 2^24)。
     * 接收端逐槽校验 epoch 后取低 24 位(见 token_dispatch.h PrepareMoeExpertTokenCountTable)。
     */
    for (int32_t ownedIdx = 0; ownedIdx < ownedExpertNum; ++ownedIdx) {
        int32_t rawCount = scratch.sendCntAccTensor.GetValue(ownedIdx);
        scratch.sendCntAccTensor.SetValue(ownedIdx, (arrivalEpoch << 24) | rawCount);
    }

    int32_t sourceRank = static_cast<int32_t>(common.rankId);
    int32_t expertPerRank = static_cast<int32_t>(common.moeExpertPerRank);
    int32_t worldSize = static_cast<int32_t>(common.worldSize);
    int32_t ownedOffset = 0;
    GlobalTensor<int32_t> dstCountGm;

    SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();
    while (ownedOffset < ownedExpertNum) {
        int32_t globalExpertId = ownedExpertBegin + ownedOffset;
        int32_t dstRank = globalExpertId / expertPerRank;
        int32_t localExpertBegin = globalExpertId % expertPerRank;
        int32_t remainingInRank = expertPerRank - localExpertBegin;
        int32_t segmentExpertCount = ownedExpertNum - ownedOffset;
        segmentExpertCount = segmentExpertCount < remainingInRank ? segmentExpertCount : remainingInRank;

        uint64_t dstOffset = config.expertCountWinOffset +
                             static_cast<uint64_t>(localExpertBegin * worldSize + sourceRank) * sizeof(int32_t);
        dstCountGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(winRankAddr[dstRank] + dstOffset));
        DataCopyExtParams countCopyParams{
            static_cast<uint16_t>(segmentExpertCount), static_cast<uint32_t>(sizeof(int32_t)), 0,
            static_cast<int64_t>(worldSize - 1) * static_cast<int64_t>(sizeof(int32_t)), 0U};

        if (ownedOffset % static_cast<int32_t>(INT32_PER_256B) == 0) {
            DataCopyPad<int32_t, PaddingMode::Compact>(dstCountGm, scratch.sendCntAccTensor[ownedOffset],
                                                       countCopyParams);
        } else {
            // compact route 已发送完成，复用 topkIndexTensor 将非对齐 count 段重排到对齐起点。
            for (int32_t expertIdx = 0; expertIdx < segmentExpertCount; ++expertIdx) {
                scratch.topkIndexTensor.SetValue(expertIdx, scratch.sendCntAccTensor.GetValue(ownedOffset + expertIdx));
            }
            SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();
            DataCopyPad<int32_t, PaddingMode::Compact>(dstCountGm, scratch.topkIndexTensor, countCopyParams);
            SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID3>();
        }
        ownedOffset += segmentExpertCount;
    }
    SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID3>();
}

// Prefill 和不适用 rail 分组的形状保留直发 route：连续 quotient/remainder
// 专家分配，count 按目标 rank 合并成二维 strided copy。
__aicore__ inline void GatherAndSendExpertCompactRoutesDirect(const AivJobContext& job,
                                                              const MoeStageCommonConfig& common, const Params& params,
                                                              GM_ADDR* winRankAddr, const SendMaskConfig& config,
                                                              SendMaskScratch& scratch)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    const MegaMoeSendMaskBufferConfig& bufferConfig = config.bufferConfig;
    if (job.totalJobs == 0U || job.jobIndex >= job.totalJobs) {
        return;
    }

    int32_t totalExperts = static_cast<int32_t>(common.worldSize * common.moeExpertPerRank);
    int32_t jobIndex = static_cast<int32_t>(job.jobIndex);
    int32_t totalJobs = static_cast<int32_t>(job.totalJobs);
    int32_t expertsPerJob = totalExperts / totalJobs;
    int32_t jobCountWithExtraExpert = totalExperts % totalJobs;
    int32_t ownedExpertNum = expertsPerJob + (jobIndex < jobCountWithExtraExpert ? 1 : 0);
    int32_t ownedExpertBegin =
        jobIndex * expertsPerJob + (jobIndex < jobCountWithExtraExpert ? jobIndex : jobCountWithExtraExpert);
    if (ownedExpertNum <= 0) {
        return;
    }

    GlobalTensor<int32_t> topkIdsGm;
    topkIdsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
    GlobalTensor<int32_t> dstRouteIndexGm;
    Duplicate<int32_t>(scratch.sendCntAccTensor, 0, ownedExpertNum);
    SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();

    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.bufferCount; ++bufferIdx) {
        SetFlag<AscendC::HardEvent::MTE3_V>(static_cast<TEventID>(bufferIdx));
    }
    for (int32_t batchIdx = 0; batchIdx < bufferConfig.routeBatchCount; ++batchIdx) {
        GatherAndSendExpertCompactRouteBatch(common, winRankAddr, config, scratch, topkIdsGm, dstRouteIndexGm,
                                             ownedExpertBegin, ownedExpertNum, batchIdx);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.bufferCount; ++bufferIdx) {
        WaitFlag<AscendC::HardEvent::MTE3_V>(static_cast<TEventID>(bufferIdx));
    }
    __gm__ int32_t* launchCountSlot =
        reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr + RANK_SYNC_COUNTER_OFFSET_BYTES +
                                          static_cast<uint64_t>(GetBlockIdx()) * RANK_SYNC_COUNTER_SLOT_BYTES);
    // 本 launch epoch = 计数槽值+1(跨卡同步在本阶段之后执行,槽值仍为上一 launch)。
    int32_t arrivalEpoch = ((ReadGmByPassDCache(launchCountSlot) + 1) & 0x7F) | 0x80;
    PublishExpertCounts(common, winRankAddr, config, scratch, ownedExpertBegin, ownedExpertNum, arrivalEpoch);
}

// 一批 UB 可以容纳的完整 512B 包；每包最后一个 word 留给到达标记。
__aicore__ inline int32_t RailItemsPerBatch(const MegaMoeSendMaskBufferConfig& config)
{
    return config.routeItemsPerBatch / RAIL_PACKET_WORDS * RAIL_PACKET_DATA_WORDS;
}

// 只在所有包标记匹配后消费数据，允许网络以任意次序交付这些包。
// 第一个包的标记还给出实际 item 数，因而可变 BS 和零 token 不必发送定容 padding 包。
__aicore__ inline int32_t WaitRailPacketArrival(__gm__ int32_t* slot, int32_t expectEpoch)
{
    int32_t firstMarker = ReadGmByPassDCache(slot + RAIL_PACKET_DATA_WORDS);
    while ((static_cast<uint32_t>(firstMarker) >> 24) != static_cast<uint32_t>(expectEpoch)) {
        int64_t startCycle = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
        }
        firstMarker = ReadGmByPassDCache(slot + RAIL_PACKET_DATA_WORDS);
    }
    const int32_t totalItems = firstMarker & 0x00FFFFFF;
    const int32_t packetCount = (totalItems + RAIL_PACKET_DATA_WORDS - 1U) / RAIL_PACKET_DATA_WORDS;
    for (int32_t packet = 1; packet < packetCount; ++packet) {
        __gm__ int32_t* marker = slot + packet * RAIL_PACKET_WORDS + RAIL_PACKET_DATA_WORDS;
        while (ReadGmByPassDCache(marker) != firstMarker) {
            int64_t startCycle = AscendC::GetSystemCycle();
            while (AscendC::GetSystemCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
            }
        }
    }
    return totalItems;
}

// Compact MTE2 去掉每包的末尾标记，UB 中仍为原来的连续 topkIds。
// 最后一个包的无效 payload 最多多读 126 个 word；只有 validItems 参与后续计算。
__aicore__ inline void LoadRailTopkIdsBatch(const SendMaskConfig& config, SendMaskScratch& scratch,
                                            GlobalTensor<int32_t>& railGm, int32_t batchIdx, int32_t validItems)
{
    const int32_t packetsPerBatch = config.bufferConfig.routeItemsPerBatch / RAIL_PACKET_WORDS;
    const int32_t packetCount = (validItems + RAIL_PACKET_DATA_WORDS - 1U) / RAIL_PACKET_DATA_WORDS;
    DataCopyExtParams copyParams{static_cast<uint16_t>(packetCount), RAIL_PACKET_DATA_WORDS * sizeof(int32_t),
                                 sizeof(int32_t), 0U, 0U};
    DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0U};
    DataCopyPad<int32_t, PaddingMode::Compact>(scratch.topkIdsTensor,
                                               railGm[batchIdx * packetsPerBatch * RAIL_PACKET_WORDS], copyParams, pad);
    SyncFuncStatic<AscendC::HardEvent::MTE2_V, SYNC_EVENT_ID1>();
}

#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
// One vector lane per sender. Wide stripes may cross several 127-word payloads.
__simd_vf__ inline void RailHintsVF(__ubuf__ uint32_t* packets, uint32_t words, uint32_t rows,
                                    uint32_t topK, uint32_t experts, uint32_t first, bool rotate, uint32_t pushed,
                                    uint32_t multiplier, uint32_t shift)
{
    using namespace AscendC::Reg;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<int32_t> lanes;
    Arange(lanes, 0);
    RegTensor<uint32_t> hints, one, draftMask;
    Duplicate(hints, 0U, all);
    Duplicate(one, 1U, all);
    Duplicate(draftMask, ~60U, all);  // Keep the expert remainder and all out-of-host bits.
    for (uint32_t base = 0; base < rows; base += 16U) {
        uint32_t n = rows - base < 16U ? rows - base : 16U;
        auto active = UpdateMask<uint32_t>(n);
        RegTensor<uint32_t> offsets, hit, bit;
        // Aggregate by forwarding owner, keeping the original SQ lane in the row index.
        if (rotate) {
            RegTensor<uint32_t> low;
            Duplicate(low, 15U, all);
            Adds(offsets, reinterpret_cast<RegTensor<uint32_t>&>(lanes), 0U - 6U * (base / 16U), active);
            And(offsets, offsets, low, active);
            Muls(offsets, offsets, topK, active);
        } else Muls(offsets, reinterpret_cast<RegTensor<uint32_t>&>(lanes), topK, active);
        Adds(offsets, offsets, base * topK, active);
        Duplicate(hit, 0U, all);
        Duplicate(bit, 1U << (base / 16U), all);
        const uint32_t packet = base * topK / 127U;
        for (uint32_t k = 0; k < topK; ++k) {
            RegTensor<uint32_t> index, value;
            Adds(index, offsets, k, active);
            MaskReg crosses, selected;
            if (topK <= 8U) {
                Compares<uint32_t, AscendC::CMPMODE::GE>(crosses, index, (packet + 1U) * 127U, active);
                Add<uint32_t, MaskMergeMode::MERGING>(index, index, one, crosses);
                Gather(value, packets + packet, index, active);
            } else {
                // floor(slot / 127) for every slot through 8191.
                RegTensor<int32_t> right;
                Duplicate(right, 20, all);
                Muls(value, index, 8257U, active);
                ShiftRight(value, value, right, active);
                Add(index, index, value, active);
                Gather(value, packets, index, active);
            }
            Adds(value, value, 0U - first, active);
            if (experts == 13U || experts == 4U) {
                if (experts == 13U) Muls(value, value, 0xc4ec4ec5U, active);
                else And(value, value, draftMask, active);
                Compares<uint32_t, AscendC::CMPMODE::LT>(selected, value, experts == 13U ? 16U : pushed, active);
            } else {
                RegTensor<uint32_t> rank, bad;
                RegTensor<int32_t> right;
                Duplicate(right, static_cast<int32_t>(shift), all);
                Duplicate(bad, pushed, all);
                Muls(rank, value, multiplier, active);
                ShiftRight(rank, rank, right, active);
                Muls(rank, rank, experts, active);
                Compares<uint32_t, AscendC::CMPMODE::LT>(selected, value, 16U * experts, active);
                Sub(rank, value, rank, active);
                Select(rank, rank, bad, selected);
                Compares<uint32_t, AscendC::CMPMODE::LT>(selected, rank, pushed, active);
            }
            Select(hit, bit, hit, selected);
            if (experts == 13U && pushed == 2U) {
                Adds(value, value, 0U - 0xc4ec4ec5U, active);
                Compares<uint32_t, AscendC::CMPMODE::LT>(selected, value, 16U, active);
                Select(hit, bit, hit, selected);
            }
        }
        Add(hints, hints, hit, all);
    }
    uint32_t count = 31U;
    auto tail = UpdateMask<uint32_t>(count);
    StoreAlign(packets + words - 32U, hints, tail);
}
#endif
// The BF16 decode packer owns its stage UB until LocalRailPacked. The RoCE reservation is untouched.
__aicore__ inline void PackBf16DecodeRailMetadata(const MoeStageCommonConfig& common, const Params& params)
{
    const uint32_t items = common.tokenNum * common.topK;
    const uint32_t bytes = CalcRailTopkIdsSlotDataBytes(common.tokenNum, common.topK);
    const uint32_t packetCount = bytes / RAIL_PACKET_BYTES;
    LocalTensor<int32_t> packets(TPosition::VECCALC, 0, bytes / sizeof(int32_t));
    LocalTensor<float> weights(TPosition::VECCALC, bytes, items);
    GlobalTensor<int32_t> rail;
    GlobalTensor<float> coefficients, prefix;
    coefficients.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.probsGmAddr));
    auto* record = params.peermemInfo.railTopkIdsRecvPtr +
                   HierarchicalHost(common.rankId) * CalcRailTopkIdsSlotBytes(params.tilingData);
    rail.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(record));
    prefix.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(record - HierarchicalMetadataPrefixBytes(params.tilingData)));
    DataCopyPad(weights, coefficients, {1U, items * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
#ifdef DEEPEP_EP32_INT64_IDS
    LocalTensor<int32_t> wide(TPosition::VECCALC, bytes + Ops::Base::CeilAlign(items, 8U) * 4U, 2U * items);
    LoadWideRouteIds<true>(packets, wide, params.expertIdxGmAddr, 0, items);
#else
    GlobalTensor<int32_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
    DataCopyPadExtParams<int32_t> pad{true, 0U, 0U, 0U};
    const uint16_t full = static_cast<uint16_t>(items / RAIL_PACKET_DATA_WORDS);
    const uint32_t tail = items % RAIL_PACKET_DATA_WORDS;
    if (full != 0U) {
        DataCopyPad(packets, ids, {full, RAIL_PACKET_DATA_WORDS * sizeof(int32_t), 0U, 0U, 0U}, pad);
    }
    if (tail != 0U) {
        DataCopyPad(packets[full * RAIL_PACKET_WORDS], ids[full * RAIL_PACKET_DATA_WORDS],
                    {1U, tail * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, pad);
    }
#endif
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID0>();
    for (uint32_t p = 0; p < packetCount; ++p)
        packets.SetValue(p * RAIL_PACKET_WORDS + RAIL_PACKET_DATA_WORDS,
                         static_cast<int32_t>(params.tilingData->hierarchicalSequence));
    SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID3>();
#ifdef DEEPEP_EP32_NATIVE
    // Narrowing (if needed) has finished. The 31-word hint store excludes every packet marker.
    SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID1>();
    asc_vf_call<RailHintsVF>(reinterpret_cast<__ubuf__ uint32_t*>(packets.GetPhyAddr()), bytes / 4U,
                             common.tokenNum, common.topK, common.moeExpertPerRank,
                             (1U - common.rankId / 16U) * 16U * common.moeExpertPerRank, NativeMain96(params.tilingData),
                             NativePushedExperts(common.moeExpertPerRank),
                             HostExpertMultiplier(common.moeExpertPerRank), HostExpertShift(common.moeExpertPerRank));
    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
#endif
    DataCopyPad(prefix, weights, {1U, items * 4U, 0U, 0U, 0U});
    DataCopy(rail, packets, bytes / sizeof(int32_t));
    SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID3>();
}

/*
 * 每个目标 server 一个发送核。每个 512B 包携带本轮标记：普通 MTE 为 epoch/length，
 * 两机路径为完整32位 sequence，长度由全 rank 一致的实际 B 和 Top-k 确定。
 * 同批数据和标记用同一个连续 MTE3 写入，不再发独立 arrival，也不需要 data -> flag barrier。
 * 这里依赖平台的 512B 包内可见性约定，不依赖不同包或不同 MTE3 指令的完成顺序。
 */
__aicore__ inline void SendTopkIdsToRailServer(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                               const SendMaskConfig& config, const Params& params,
                                               SendMaskScratch& scratch, uint32_t targetServerIdx, uint32_t jobIdx)
{
#else
/*
 * 每个目标 server 一个发送核。每个 512B 包携带自身的 epoch/length 标记，
 * 同批数据和标记用同一个连续 MTE3 写入，不再发独立 arrival，也不需要 data -> flag barrier。
 * 这里依赖平台的 512B 包内可见性约定，不依赖不同包或不同 MTE3 指令的完成顺序。
 */
__aicore__ inline void SendTopkIdsToRailServer(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                               const SendMaskConfig& config, const Params& params,
                                               SendMaskScratch& scratch, uint32_t targetServerIdx)
{
#endif
    const int32_t itemsPerBatch = RailItemsPerBatch(config.bufferConfig);
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t railRank = targetServerIdx * config.ranksPerServer + common.rankId % config.ranksPerServer;
    const uint32_t srcServerIdx = common.rankId / config.ranksPerServer;
#else
    const uint32_t railRank = targetServerIdx * static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE) +
                              common.rankId % static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE);
    const uint32_t srcServerIdx = common.rankId / static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE);
#endif
    const uint64_t slotOffset =
        config.railTopkIdsWinOffset + static_cast<uint64_t>(srcServerIdx) * config.railTopkIdsSlotBytes;
    const int32_t totalItems = static_cast<int32_t>(static_cast<uint64_t>(common.tokenNum) * common.topK);
#ifdef DEEPEP_MEGAMOE_ROCE
    // The MTE epoch belongs to the packing AIV, independently of the target host.
    // Hierarchical packing selects the full invocation sequence below instead.
    __gm__ int32_t* launchCountSlot =
        reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr + RANK_SYNC_COUNTER_OFFSET_BYTES +
                                          static_cast<uint64_t>(jobIdx) * RANK_SYNC_COUNTER_SLOT_BYTES);
#else
    __gm__ int32_t* launchCountSlot =
        reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr + RANK_SYNC_COUNTER_OFFSET_BYTES +
                                          static_cast<uint64_t>(targetServerIdx) * RANK_SYNC_COUNTER_SLOT_BYTES);
#endif
    const uint32_t epoch = ((ReadGmByPassDCache(launchCountSlot) + 1) & 0x7F) | 0x80;
#ifdef DEEPEP_MEGAMOE_ROCE
    const int32_t marker = RailPacketMarker(params.tilingData, epoch, static_cast<uint32_t>(totalItems));
#else
    const int32_t marker = static_cast<int32_t>((epoch << 24) | static_cast<uint32_t>(totalItems));
#endif
    GlobalTensor<int32_t> topkIdsGm;
    topkIdsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
    GlobalTensor<int32_t> dstRailGm;
    dstRailGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(winRankAddr[railRank] + slotOffset));

    const int32_t batchCount = totalItems > 0 ? (totalItems + itemsPerBatch - 1) / itemsPerBatch : 1;
    for (int32_t batchIdx = 0; batchIdx < batchCount; ++batchIdx) {
        const int32_t start = batchIdx * itemsPerBatch;
        const int32_t remain = totalItems - start;
        const int32_t valid = remain < itemsPerBatch ? remain : itemsPerBatch;
        const int32_t fullPackets = valid / RAIL_PACKET_DATA_WORDS;
        const int32_t tailItems = valid % RAIL_PACKET_DATA_WORDS;
        const int32_t packetCount = valid > 0 ? fullPackets + (tailItems != 0) : 1;
        if (batchIdx > 0) {
            SyncFuncStatic<AscendC::HardEvent::MTE3_MTE2, SYNC_EVENT_ID0>();
        }
        DataCopyPadExtParams<int32_t> pad{true, 0U, 0U, 0U};
#ifdef DEEPEP_EP32_INT64_IDS
        const int32_t group = config.bufferConfig.routeItemsPerBatch / (2 * RAIL_PACKET_WORDS);
        for (int32_t packet = 0; packet < packetCount; packet += group) {
            const int32_t begin = packet * RAIL_PACKET_DATA_WORDS;
            const int32_t limit = group * RAIL_PACKET_DATA_WORDS;
            const int32_t count = valid - begin < limit ? valid - begin : limit;
            LoadWideRouteIds<true>(scratch.topkIdsTensor[packet * RAIL_PACKET_WORDS], scratch.topkIndexTensor,
                                   params.expertIdxGmAddr, start + begin, count);
        }
#else
        if (fullPackets > 0) {
            // Normal MTE2 pads each 508B data block to 512B, reserving the marker word.
            DataCopyPad(scratch.topkIdsTensor, topkIdsGm[start],
                        {static_cast<uint16_t>(fullPackets), RAIL_PACKET_DATA_WORDS * sizeof(int32_t), 0U, 0U, 0U},
                        pad);
        }
        if (tailItems > 0) {
            DataCopyPad(scratch.topkIdsTensor[fullPackets * RAIL_PACKET_WORDS],
                        topkIdsGm[start + fullPackets * RAIL_PACKET_DATA_WORDS],
                        {1U, static_cast<uint32_t>(tailItems * sizeof(int32_t)), 0U, 0U, 0U}, pad);
        }
#endif
        // MTE2 padding may touch the marker word; stamp it only after input loads complete.
        SyncFuncStatic<AscendC::HardEvent::MTE2_S, SYNC_EVENT_ID0>();
        for (int32_t packet = 0; packet < packetCount; ++packet) {
            scratch.topkIdsTensor.SetValue(packet * RAIL_PACKET_WORDS + RAIL_PACKET_DATA_WORDS, marker);
        }
        SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();
        DataCopyPad(dstRailGm[batchIdx * (itemsPerBatch / RAIL_PACKET_DATA_WORDS) * RAIL_PACKET_WORDS],
                    scratch.topkIdsTensor, {1U, static_cast<uint32_t>(packetCount) * RAIL_PACKET_BYTES, 0U, 0U, 0U});
    }
    SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID3>();
}

// 中转核按批处理 rail 槽内 src 卡的 topkIds：逐专家筛选出全局 topkIndex 并写入目标卡 compact 槽。
// 逐专家直发：topkIds 源为本卡 rail 槽；route/count 的 source 下标用 src 卡号。
__aicore__ inline void RelayExpertCompactRouteBatch(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                                    const SendMaskConfig& config, SendMaskScratch& scratch,
                                                    GlobalTensor<int32_t>& topkIdsGm,
                                                    GlobalTensor<int32_t>& dstRouteIndexGm, int32_t ownedExpertBegin,
                                                    int32_t ownedExpertNum, int32_t sourceRank, int32_t srcTokenNum,
                                                    int32_t realSendTotalNum, int32_t batchIdx)
{
    const MegaMoeSendMaskBufferConfig& bufferConfig = config.bufferConfig;
    const uint32_t compareMaskBytes = static_cast<uint32_t>(bufferConfig.routeItemsPerBatch) / BITS_PER_BYTE;
    const int32_t batchStart = batchIdx * RailItemsPerBatch(bufferConfig);
    const int32_t realRemain = realSendTotalNum - batchStart;
    int32_t validLen = RailItemsPerBatch(bufferConfig);
    if (realRemain < validLen) {
        validLen = realRemain > 0 ? realRemain : 0;
    }

    SyncFuncStatic<AscendC::HardEvent::V_MTE2, SYNC_EVENT_ID1>();
    if (validLen > 0) {
        LoadRailTopkIdsBatch(config, scratch, topkIdsGm, batchIdx, validLen);
        CreateVecIndex(scratch.topkIndexTensor, batchStart, validLen);
    }

    int32_t batchRingBegin = batchIdx * ownedExpertNum;
    for (int32_t ownedIdx = 0; ownedIdx < ownedExpertNum; ++ownedIdx) {
        int32_t globalExpertId = ownedExpertBegin + ownedIdx;
        int32_t dstRank = globalExpertId / static_cast<int32_t>(common.moeExpertPerRank);
        int32_t localExpertId = globalExpertId % static_cast<int32_t>(common.moeExpertPerRank);
        int32_t bufferIdx = (batchRingBegin + ownedIdx) % bufferConfig.bufferCount;
        TEventID eventId = static_cast<TEventID>(bufferIdx);
        uint32_t slotOffset = bufferIdx * bufferConfig.bufferBytes;
        LocalTensor<uint8_t> compareMaskTensor = scratch.routeRingTensor[slotOffset];
        LocalTensor<uint32_t> compareMaskU32Tensor = compareMaskTensor.template ReinterpretCast<uint32_t>();
        LocalTensor<int32_t> tokValidIndexTensor =
            scratch.routeRingTensor[slotOffset + compareMaskBytes].template ReinterpretCast<int32_t>();

        WaitFlag<AscendC::HardEvent::MTE3_V>(eventId);
        uint64_t batchMatchedRouteCount = 0U;
        if (validLen > 0) {
            CompareScalar(compareMaskTensor, scratch.topkIdsTensor, globalExpertId, AscendC::CMPMODE::EQ, validLen);
            GatherMask(tokValidIndexTensor, scratch.topkIndexTensor, compareMaskU32Tensor, true,
                       static_cast<uint32_t>(validLen), {1, 1, 0, 0}, batchMatchedRouteCount);
        }
        SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();

        int32_t previousCount = scratch.sendCntAccTensor.GetValue(ownedIdx);
        int32_t remainingCapacity = srcTokenNum - previousCount;
        int32_t copiedCount = static_cast<int32_t>(batchMatchedRouteCount);
        if (copiedCount > remainingCapacity) {
            copiedCount = remainingCapacity > 0 ? remainingCapacity : 0;
        }
        scratch.sendCntAccTensor.SetValue(ownedIdx, previousCount + copiedCount);
        SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();

        if (copiedCount > 0) {
            uint64_t dstOffset =
                config.routeIndexWinOffset +
                static_cast<uint64_t>(localExpertId * static_cast<int32_t>(common.worldSize) + sourceRank) *
                    config.routeIndexAlignSize +
                static_cast<uint64_t>(previousCount) * sizeof(int32_t);
            dstRouteIndexGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(winRankAddr[dstRank] + dstOffset));
            DataCopyPad(dstRouteIndexGm, tokValidIndexTensor,
                        {1U, static_cast<uint32_t>(copiedCount * sizeof(int32_t)), 0U, 0U, 0U});
        }
        SetFlag<AscendC::HardEvent::MTE3_V>(eventId);
    }
}

// route 已完成后复用 topkIndex UB，为每个目标 rank 准备独立的 32B 对齐 count 段。
// 所有段一次准备、连续提交、最后统一等待，避免复用同一段 UB 导致逐目标 rank 排空 MTE3。
__aicore__ inline bool TryPublishPackedExpertCounts(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                                    const SendMaskConfig& config, const SendMaskScratch& scratch,
                                                    int32_t ownedExpertBegin, int32_t ownedExpertNum,
                                                    int32_t sourceRank, int32_t arrivalEpoch)
{
    const int32_t expertPerRank = static_cast<int32_t>(common.moeExpertPerRank);
    const int32_t firstLocalExpert = ownedExpertBegin % expertPerRank;
    const int32_t targetRankCount = (firstLocalExpert + ownedExpertNum - 1) / expertPerRank + 1;
    // 每段最多补 7 个 int32；容量不足时继续使用原来的逐段路径。
    if (ownedExpertNum + targetRankCount * (INT32_PER_256B - 1U) >
        static_cast<uint32_t>(config.bufferConfig.routeItemsPerBatch)) {
        return false;
    }
    for (int32_t ownedOffset = 0, packedOffset = 0; ownedOffset < ownedExpertNum;) {
        const int32_t remainingInRank = expertPerRank - (ownedExpertBegin + ownedOffset) % expertPerRank;
        const int32_t remainingOwned = ownedExpertNum - ownedOffset;
        const int32_t segmentCount = remainingOwned < remainingInRank ? remainingOwned : remainingInRank;
        for (int32_t expertIdx = 0; expertIdx < segmentCount; ++expertIdx) {
            const uint32_t rawCount = static_cast<uint32_t>(scratch.sendCntAccTensor.GetValue(ownedOffset + expertIdx));
            scratch.topkIndexTensor.SetValue(
                packedOffset + expertIdx, static_cast<int32_t>((static_cast<uint32_t>(arrivalEpoch) << 24) | rawCount));
        }
        ownedOffset += segmentCount;
        packedOffset += (segmentCount + INT32_PER_256B - 1U) / INT32_PER_256B * INT32_PER_256B;
    }
    SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();
    GlobalTensor<int32_t> dstCountGm;
    for (int32_t ownedOffset = 0, packedOffset = 0; ownedOffset < ownedExpertNum;) {
        const int32_t globalExpertId = ownedExpertBegin + ownedOffset;
        const int32_t localExpertBegin = globalExpertId % expertPerRank;
        const int32_t remainingInRank = expertPerRank - localExpertBegin;
        const int32_t remainingOwned = ownedExpertNum - ownedOffset;
        const int32_t segmentCount = remainingOwned < remainingInRank ? remainingOwned : remainingInRank;
        const uint64_t dstOffset =
            config.expertCountWinOffset +
            (static_cast<uint64_t>(sourceRank) * CalcMteExpertCountRankStride(common.moeExpertPerRank) +
             localExpertBegin) *
                sizeof(int32_t);
        dstCountGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(winRankAddr[globalExpertId / expertPerRank] + dstOffset));
        DataCopyExtParams copyParams{1U, static_cast<uint32_t>(segmentCount * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad<int32_t, PaddingMode::Compact>(dstCountGm, scratch.topkIndexTensor[packedOffset], copyParams);
        ownedOffset += segmentCount;
        packedOffset += (segmentCount + INT32_PER_256B - 1U) / INT32_PER_256B * INT32_PER_256B;
    }
    SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID3>();
    return true;
}

// 将一段连续专家的 raw count 发布到各目标 rank 的 [sourceRank][localExpert] 表。
// sourceRank 为该批 route 数据的真实源卡号（rail 中转时是远端 src 卡，而非本卡）。
__aicore__ inline void PublishRailExpertCounts(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                               const SendMaskConfig& config, const SendMaskScratch& scratch,
                                               int32_t ownedExpertBegin, int32_t ownedExpertNum, int32_t sourceRank,
                                               int32_t arrivalEpoch)
{
    if (ownedExpertNum <= 0) {
        return;
    }
    if (TryPublishPackedExpertCounts(common, winRankAddr, config, scratch, ownedExpertBegin, ownedExpertNum, sourceRank,
                                     arrivalEpoch)) {
        return;
    }
    /*
     * 到达标记内嵌：count 与跨卡同步信号走不同源核/不同通道(MTE3 vs scalar)，互连不保证
     * 到达序，接收端凭同步放行后可能读到在途 count(旧序靠共享 GMM1 时间垫层掩盖)。
     * 判据必须内嵌在数据自身的单次写内：高 8 位写 launch epoch(值域[0x80,0xFF]恒非零,
     * 避开窗口零初值)，低 24 位为真实 count(上限 maxOutputSize 远小于 2^24)。
     * 接收端逐槽校验 epoch 后取低 24 位(见 token_dispatch.h PrepareMoeExpertTokenCountTable)。
     */
    for (int32_t ownedIdx = 0; ownedIdx < ownedExpertNum; ++ownedIdx) {
        int32_t rawCount = scratch.sendCntAccTensor.GetValue(ownedIdx);
        scratch.sendCntAccTensor.SetValue(ownedIdx, (arrivalEpoch << 24) | rawCount);
    }

    int32_t expertPerRank = static_cast<int32_t>(common.moeExpertPerRank);
    int32_t ownedOffset = 0;
    GlobalTensor<int32_t> dstCountGm;

    SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();
    while (ownedOffset < ownedExpertNum) {
        int32_t globalExpertId = ownedExpertBegin + ownedOffset;
        int32_t dstRank = globalExpertId / expertPerRank;
        int32_t localExpertBegin = globalExpertId % expertPerRank;
        int32_t remainingInRank = expertPerRank - localExpertBegin;
        int32_t segmentExpertCount = ownedExpertNum - ownedOffset;
        segmentExpertCount = segmentExpertCount < remainingInRank ? segmentExpertCount : remainingInRank;

        uint64_t dstOffset =
            config.expertCountWinOffset +
            (static_cast<uint64_t>(sourceRank) * CalcMteExpertCountRankStride(expertPerRank) + localExpertBegin) *
                sizeof(int32_t);
        dstCountGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(winRankAddr[dstRank] + dstOffset));
        DataCopyExtParams countCopyParams{1U, static_cast<uint32_t>(segmentExpertCount * sizeof(int32_t)), 0U, 0U, 0U};

        if (ownedOffset % static_cast<int32_t>(INT32_PER_256B) == 0) {
            DataCopyPad<int32_t, PaddingMode::Compact>(dstCountGm, scratch.sendCntAccTensor[ownedOffset],
                                                       countCopyParams);
        } else {
            // compact route 已发送完成，复用 topkIndexTensor 将非对齐 count 段重排到对齐起点。
            for (int32_t expertIdx = 0; expertIdx < segmentExpertCount; ++expertIdx) {
                scratch.topkIndexTensor.SetValue(expertIdx, scratch.sendCntAccTensor.GetValue(ownedOffset + expertIdx));
            }
            SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();
            DataCopyPad<int32_t, PaddingMode::Compact>(dstCountGm, scratch.topkIndexTensor, countCopyParams);
            SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID3>();
        }
        ownedOffset += segmentExpertCount;
    }
    SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID3>();
}

// 同一 rail 源的接收核按连续专家区间均分；每个 (sourceRank, expert) 只有一个写入者。
// relayCoreIdx 是去掉发送核后的核号。接收核少于源槽时，每个源槽由一个核处理全部专家。
__aicore__ inline void CalcRailRelayExpertRange(uint32_t serverExpertNum, uint32_t relayCoreIdx,
                                                uint32_t relayCoreCount, uint32_t serverNum, uint32_t relayIdx,
                                                uint32_t& expertOffset, uint32_t& expertCount)
{
    const uint32_t splitCount =
        relayCoreCount > relayIdx ? (relayCoreCount - relayIdx + serverNum - 1U) / serverNum : 1U;
    const uint32_t splitIdx = relayCoreIdx / serverNum;
    const uint32_t expertsPerSplit = serverExpertNum / splitCount;
    const uint32_t extraExpertSplits = serverExpertNum % splitCount;
    expertOffset = splitIdx * expertsPerSplit + (splitIdx < extraExpertSplits ? splitIdx : extraExpertSplits);
    expertCount = expertsPerSplit + (splitIdx < extraExpertSplits ? 1U : 0U);
}

// 单批且 UB 足够时，一次 VF 生成本核所有专家的 route/count，再连续提交 route DMA。
// 复用现有 ring 或 topkIndex 区，不增加 UB/tiling 空间；其余规格保持分批 ring 路径。
template <bool JoinWithCount = false>
__aicore__ inline bool TryRelayCompactRoutes(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                             const SendMaskConfig& config, SendMaskScratch& scratch,
                                             GlobalTensor<int32_t>& topkIdsGm, int32_t ownedExpertBegin,
                                             int32_t ownedExpertNum, int32_t sourceRank, int32_t srcTokenNum,
                                             int32_t realSendTotalNum, bool loaded = false, int32_t sparseHits = -1,
                                             uint32_t arrivalEpoch = 0U)
{
    const MegaMoeSendMaskBufferConfig& bufferConfig = config.bufferConfig;
    if (realSendTotalNum <= 0 || realSendTotalNum > RailItemsPerBatch(bufferConfig)) {
        return false;
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t routeStrideItems = (static_cast<uint32_t>(srcTokenNum) + 31U) / 32U * 32U;
#else
    const uint32_t routeStrideItems =
        (static_cast<uint32_t>(srcTokenNum) + INT32_PER_256B - 1U) / INT32_PER_256B * INT32_PER_256B;
#endif
    const uint64_t routeBytes = static_cast<uint64_t>(ownedExpertNum) * routeStrideItems * sizeof(int32_t);
    const uint64_t ringBytes = static_cast<uint64_t>(bufferConfig.bufferCount) * bufferConfig.bufferBytes;
    LocalTensor<int32_t> routeTensor = scratch.routeRingTensor.template ReinterpretCast<int32_t>();
    if (routeBytes > ringBytes) {
        if (routeBytes > static_cast<uint64_t>(bufferConfig.routeItemsPerBatch) * sizeof(int32_t)) {
            return false;
        }
        routeTensor = scratch.topkIndexTensor;
    }
#ifdef DEEPEP_EP32_NATIVE
    constexpr uint32_t localExperts = DEEPEP_EP32_NATIVE_E;
    uint32_t counts[localExperts];
    if (sparseHits >= 0) {
        // Ordered sparse entries already carry the original top-k position, including holes.
        if (routeBytes > ringBytes || sparseHits > 126 || ownedExpertNum != localExperts) return false;
        for (auto& count : counts) count = 0;
        uint32_t next = 0;
        for (int32_t i = 0; i < sparseHits; ++i) {
            const uint32_t entry = scratch.topkIndexTensor.GetValue(i);
#ifdef DEEPEP_EP32_DIRECT96
            const uint32_t slot = entry & Direct96::positionMask, e = entry >> Direct96::positionBits;
#else
            const uint32_t bits = SparsePositionBits(common.topK);
            const uint32_t slot = entry & ((1U << bits) - 1U), e = entry >> bits;
#endif
            if (slot < next || slot >= static_cast<uint32_t>(realSendTotalNum) ||
                e >= localExperts || counts[e] >= static_cast<uint32_t>(srcTokenNum)) return false;
            routeTensor.SetValue(e * routeStrideItems + counts[e]++, slot);
            next = slot + 1U;
        }
        if constexpr (!JoinWithCount)
            for (uint32_t e = 0; e < localExperts; ++e) scratch.sendCntAccTensor.SetValue(e, counts[e]);
        SyncFuncStatic<AscendC::HardEvent::S_MTE3, SYNC_EVENT_ID3>();
    } else
#endif
    {
        if (!loaded) LoadRailTopkIdsBatch(config, scratch, topkIdsGm, 0, realSendTotalNum);
        RelayCompactRoutesVF(reinterpret_cast<__ubuf__ int32_t*>(scratch.topkIdsTensor.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ int32_t*>(routeTensor.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ int32_t*>(scratch.sendCntAccTensor.GetPhyAddr()),
                             static_cast<uint32_t>(realSendTotalNum), common.topK, ownedExpertBegin,
                             static_cast<uint32_t>(ownedExpertNum), routeStrideItems);
        SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();
        SyncFuncStatic<AscendC::HardEvent::V_MTE3, SYNC_EVENT_ID3>();
    }
    GlobalTensor<int32_t> dstRouteGm;
    for (int32_t ownedIdx = 0; ownedIdx < ownedExpertNum; ++ownedIdx) {
        int32_t routeCount;
#ifdef DEEPEP_EP32_NATIVE
        if (JoinWithCount && sparseHits >= 0) {
            routeCount = counts[ownedIdx];
            scratch.sendCntAccTensor.SetValue(ownedIdx, routeCount);
        } else
#endif
        {
            routeCount = scratch.sendCntAccTensor.GetValue(ownedIdx);
#ifdef DEEPEP_EP32_DIRECT96
            if (arrivalEpoch) scratch.sendCntAccTensor.SetValue(
                ownedIdx, static_cast<int32_t>((arrivalEpoch << 24U) | static_cast<uint32_t>(routeCount)));
#endif
        }
        if (routeCount == 0) {
            continue;
        }
        const uint32_t globalExpertId = static_cast<uint32_t>(ownedExpertBegin + ownedIdx);
        const uint64_t dstOffset =
            config.routeIndexWinOffset +
            (static_cast<uint64_t>(globalExpertId % common.moeExpertPerRank) * common.worldSize + sourceRank) *
                config.routeIndexAlignSize;
        dstRouteGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(winRankAddr[globalExpertId / common.moeExpertPerRank] + dstOffset));
        DataCopyPad(dstRouteGm, routeTensor[static_cast<uint32_t>(ownedIdx) * routeStrideItems],
                    {1U, static_cast<uint32_t>(routeCount * sizeof(int32_t)), 0U, 0U, 0U});
    }
    // Only NativeDispatch joins the disjoint ring and count sources on this core's final MTE3.
    if (!JoinWithCount || routeBytes > ringBytes)
        SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID3>();
    return true;
}

/*
 * 多个中转核只读同一 rail 槽，每核重建并发布自己独占的连续专家区间。
 * route 保持 expert-major 接收布局，count 使用 source-major 布局；
 * count 的 epoch 同时承载原源卡输入就绪。
 */
#ifdef DEEPEP_MEGAMOE_ROCE
__aicore__ inline void RelayRailTopkIdsToExperts(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                                 const SendMaskConfig& config, const Params& params,
                                                 SendMaskScratch& scratch, uint32_t relayIdx, uint32_t aivCoreIdx,
                                                 int32_t ownedExpertBegin, int32_t ownedExpertNum, GM_ADDR gathered = nullptr,
                                                 int32_t gatheredRank = -1, bool* compactIds = nullptr)
{
#else
__aicore__ inline void RelayRailTopkIdsToExperts(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                                 const SendMaskConfig& config, const Params& params,
                                                 SendMaskScratch& scratch, uint32_t relayIdx, uint32_t aivCoreIdx,
                                                 int32_t ownedExpertBegin, int32_t ownedExpertNum)
{
#endif
    const MegaMoeSendMaskBufferConfig& bufferConfig = config.bufferConfig;
    // railTopkIdsRecvPtr 已是本卡 rail 区绝对基址（见 peermem.h PeermemInfo 布局），
    // 槽内偏移只需 relayIdx * slotBytes；不能再叠加 railTopkIdsWinOffset（那是相对
    // rankSyncInWorldPtr 的区域基址，会双倍偏移导致读不到发送核写入的槽）。
    const uint64_t slotOffset = static_cast<uint64_t>(relayIdx) * config.railTopkIdsSlotBytes;
    __gm__ int32_t* railSlotBase =
        reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.railTopkIdsRecvPtr) + slotOffset / sizeof(int32_t);
#ifdef DEEPEP_MEGAMOE_ROCE
    if (gathered) railSlotBase = reinterpret_cast<__gm__ int32_t*>(gathered);
#endif
    // 本轮输入 epoch = 本核计数槽值 +1；与发送核/接收端的预测公式同源。
    // 必须读取本核槽：同源的其他分片核可能已完成并推进了自己的 epoch。
    __gm__ int32_t* launchCountSlot =
        reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr + RANK_SYNC_COUNTER_OFFSET_BYTES +
                                          static_cast<uint64_t>(aivCoreIdx) * RANK_SYNC_COUNTER_SLOT_BYTES);
    int32_t expectEpoch = ((ReadGmByPassDCache(launchCountSlot) + 1) & 0x7F) | 0x80;
#ifdef DEEPEP_MEGAMOE_ROCE
    const int32_t sourceRank =
        gathered ? gatheredRank
                 : static_cast<int32_t>(relayIdx * config.ranksPerServer + common.rankId % config.ranksPerServer);
    // Hierarchical callers have acquired LocalRailPacked or MetaReady. Their
    // packet markers hold the full 32-bit invocation, not epoch/length. The
    // public API requires the same actual B/top-k on every rank; do not decode
    // length from those markers or repeat the leader's network acquisition.
    int32_t realSendTotalNum = static_cast<int32_t>(common.tokenNum * common.topK);
    if (!UseHierarchicalRoce(params.tilingData)) {
        realSendTotalNum = WaitRailPacketArrival(railSlotBase, expectEpoch);
    }
#else
    const int32_t realSendTotalNum = WaitRailPacketArrival(railSlotBase, expectEpoch);
#endif
    const int32_t srcTokenNum = realSendTotalNum / static_cast<int32_t>(common.topK);
#ifndef DEEPEP_MEGAMOE_ROCE
    const int32_t sourceRank = static_cast<int32_t>(relayIdx * static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE) +
                                                    common.rankId % static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE));
#endif

    GlobalTensor<int32_t> topkIdsGm;
    topkIdsGm.SetGlobalBuffer(railSlotBase);
    if (TryRelayCompactRoutes(common, winRankAddr, config, scratch, topkIdsGm, ownedExpertBegin, ownedExpertNum,
                              sourceRank, srcTokenNum, realSendTotalNum)) {
#ifdef DEEPEP_MEGAMOE_ROCE
        if (compactIds) *compactIds = true;
#endif
        PublishRailExpertCounts(common, winRankAddr, config, scratch, ownedExpertBegin, ownedExpertNum, sourceRank,
                                expectEpoch);
        return;
    }
    GlobalTensor<int32_t> dstRouteIndexGm;
    Duplicate<int32_t>(scratch.sendCntAccTensor, 0, ownedExpertNum);
    SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();

    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.bufferCount; ++bufferIdx) {
        SetFlag<AscendC::HardEvent::MTE3_V>(static_cast<TEventID>(bufferIdx));
    }
    const int32_t itemsPerBatch = RailItemsPerBatch(bufferConfig);
    const int32_t actualBatchCount = (realSendTotalNum + itemsPerBatch - 1) / itemsPerBatch;
    for (int32_t batchIdx = 0; batchIdx < actualBatchCount; ++batchIdx) {
        RelayExpertCompactRouteBatch(common, winRankAddr, config, scratch, topkIdsGm, dstRouteIndexGm, ownedExpertBegin,
                                     ownedExpertNum, sourceRank, srcTokenNum, realSendTotalNum, batchIdx);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.bufferCount; ++bufferIdx) {
        WaitFlag<AscendC::HardEvent::MTE3_V>(static_cast<TEventID>(bufferIdx));
    }

    int32_t arrivalEpoch = expectEpoch;
    PublishRailExpertCounts(common, winRankAddr, config, scratch, ownedExpertBegin, ownedExpertNum, sourceRank,
                            arrivalEpoch);
}

/*
 * MTE Wave 的 route 唯一入口（rail 中转版）：
 *   - 核 [0, serverNum)：发送核，把本卡 topkIds 整段发给 server j 的同号卡；
 *   - 核 [serverNum, totalJobs)：全部用于中转，先轮转分配到源 server，再在同源核之间均分专家；
 *   - 64 AIV / 64 rank / 384 expert 时：8 个发送核，56 个中转核，每源 7 核，每核 6 或 7 专家。
 * 需要 totalJobs > serverNum。接收核不足 serverNum 时，每核顺序处理多个源槽。
 */
__aicore__ inline void GatherAndSendExpertCompactRoutesRail(const AivJobContext& job,
                                                            const MoeStageCommonConfig& common, const Params& params,
                                                            GM_ADDR* winRankAddr, const SendMaskConfig& config,
                                                            SendMaskScratch& scratch)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (job.totalJobs == 0U || job.jobIndex >= job.totalJobs) {
        return;
    }

    const uint32_t serverNum = config.serverNum;
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t myServer = common.rankId / config.ranksPerServer;
#else
    const uint32_t myServer = common.rankId / static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE);
#endif
    const uint32_t jobIdx = job.jobIndex;

    if (jobIdx < serverNum) {
#ifdef DEEPEP_MEGAMOE_ROCE
        SendTopkIdsToRailServer(common, winRankAddr, config, params, scratch, jobIdx, jobIdx);
#else
        SendTopkIdsToRailServer(common, winRankAddr, config, params, scratch, jobIdx);
#endif
        return;
    }
    if (job.totalJobs <= serverNum) {
        return;
    }
    const uint32_t relayCoreIdx = jobIdx - serverNum;
    const uint32_t relayCoreCount = job.totalJobs - serverNum;
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t serverRankBegin = myServer * config.ranksPerServer;
#else
    const uint32_t serverRankBegin = myServer * static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE);
#endif
    const uint32_t remainingRanks = common.worldSize - serverRankBegin;
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t serverCardCount = remainingRanks < config.ranksPerServer ? remainingRanks : config.ranksPerServer;
#else
    const uint32_t serverCardCount = remainingRanks < static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE)
                                         ? remainingRanks
                                         : static_cast<uint32_t>(MEGA_MOE_SERVER_SIZE);
#endif
    const uint32_t serverExpertBegin = serverRankBegin * common.moeExpertPerRank;
    const uint32_t serverExpertNum = serverCardCount * common.moeExpertPerRank;
    for (uint32_t relayIdx = relayCoreIdx % serverNum; relayIdx < serverNum; relayIdx += relayCoreCount) {
        uint32_t expertOffset;
        uint32_t expertCount;
        CalcRailRelayExpertRange(serverExpertNum, relayCoreIdx, relayCoreCount, serverNum, relayIdx, expertOffset,
                                 expertCount);
        if (expertCount == 0U) {
            continue;
        }
        RelayRailTopkIdsToExperts(common, winRankAddr, config, params, scratch, relayIdx, jobIdx,
                                  static_cast<int32_t>(serverExpertBegin + expertOffset),
                                  static_cast<int32_t>(expertCount));
    }
}

// Decode uses rail packets and source-major counts; prefill keeps its original wire protocol.
__aicore__ inline void GatherAndSendExpertCompactRoutes(const AivJobContext& job, const MoeStageCommonConfig& common,
                                                        const Params& params, GM_ADDR* winRankAddr,
                                                        const SendMaskConfig& config, SendMaskScratch& scratch)
{
    if (UseDecodeRailRouting(params.tilingData)) {
        GatherAndSendExpertCompactRoutesRail(job, common, params, winRankAddr, config, scratch);
    } else {
        GatherAndSendExpertCompactRoutesDirect(job, common, params, winRankAddr, config, scratch);
    }
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_SEND_MASK_H
