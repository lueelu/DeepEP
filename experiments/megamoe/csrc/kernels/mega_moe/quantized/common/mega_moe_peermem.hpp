// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mega_moe_peermem.h
 * \brief peermem 跨卡对称窗口的布局与尺寸计算。
 *        窗口各区容量按全卡一致的 numMaxTokensPerRank 上界推导。公开 API 要求各 rank 同 BS、
 *        同模式调用；decode/prefill 协议选择也必须一致，跨卡读写共用逐字节一致的偏移。
 *        本文件是 host 侧 tiling 校验与 device 侧地址装配的唯一事实源，两侧不得各写一份公式。
 */

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_PEERMEM_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_PEERMEM_H

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "kernel_operator.h"
#include "op_common/op_kernel/math_util.h"
#define HOST_DEVICE __forceinline__[aicore]
#else
#define GM_ADDR uint8_t*
// host 侧命名空间级自由函数需显式 inline 保 ODR；类内成员函数本就隐式 inline，加之无副作用。
#define HOST_DEVICE inline
// host 侧自洽：Ops::Base::CeilAlign/CeilDiv 的提供方，不再依赖包含方的 include 顺序。
#include "op_common/op_host/util/math_util.h"
#endif
#include "../mega_moe_tiling.hpp"
#include "mega_moe_constants.hpp"
#include "mega_moe_dispatch_record.hpp"
#include "../../common/mega_moe_count_epoch.hpp"

namespace MegaMoeOptimizedImpl {

// 窗口首部的跨卡同步区（rankSyncInWorld）字节数，数据区从此偏移起。
constexpr int64_t PEERMEM_DATA_OFFSET = 1024 * 60LL;

// 当前 MegaMoE 只支持 MTE；tiling 中保留字段以保持 ABI。
constexpr int64_t TOPO_TYPE_MTE = 0U;  // mte

// 每个 (localExpert, srcRank) 槽直接保存有序 topkIndex。
// 同一 token 的 topK expert id 不重复，因此单专家从一张源卡最多接收 numMaxTokensPerRank 个 index。
HOST_DEVICE int64_t CalcDispatchRouteIndexAlignSize(const MegaMoeOptimizedTilingData* tilingData)
{
    return Ops::Base::CeilAlign(
        static_cast<int64_t>(tilingData->numMaxTokensPerRank) * static_cast<int64_t>(sizeof(int32_t)), ALIGN_32);
}

// compact route 接收区不再携带槽尾 count；count 继续使用下方独立连续表。
HOST_DEVICE int64_t CalcRouteIndexRecvSize(int64_t routeIndexAlignSize, int64_t moeExpertPerRank, int64_t epWorldSize)
{
    return Ops::Base::CeilAlign(moeExpertPerRank * epWorldSize * routeIndexAlignSize, ALIGN_512);
}

// MTE count 按 [sourceRank][localExpert] 排列，每个 source 段 32B 对齐。
// 同一 owner 发给同一目标卡的 count 连续写入，不再逐专家跨步写 4B。
HOST_DEVICE int64_t CalcMteExpertCountRankStride(int64_t moeExpertPerRank)
{
    return Ops::Base::CeilAlign(moeExpertPerRank, static_cast<int64_t>(ALIGN_32 / sizeof(int32_t)));
}

HOST_DEVICE int64_t CalcMteExpertCountRecvSize(int64_t moeExpertPerRank, int64_t epWorldSize)
{
    return Ops::Base::CeilAlign(
        CalcMteExpertCountRankStride(moeExpertPerRank) * epWorldSize * static_cast<int64_t>(sizeof(int32_t)),
        ALIGN_512);
}

// 每服务器卡数。rank r 的 rail rank 在目标 server u 上为 u * SERVER_SIZE + r % SERVER_SIZE。
constexpr int64_t MEGA_MOE_SERVER_SIZE = 8;
// Platform contract: an aligned 512B peer-write packet becomes visible as a unit.
// Reserve the last int32 of EVERY packet for (epoch << 24) | totalItems.
// Slot and packet starts must remain 512B aligned; checking only the last packet is unsafe.
constexpr uint32_t RAIL_PACKET_BYTES = 512U;
constexpr uint32_t RAIL_PACKET_WORDS = RAIL_PACKET_BYTES / sizeof(int32_t);
constexpr uint32_t RAIL_PACKET_DATA_WORDS = RAIL_PACKET_WORDS - 1U;

HOST_DEVICE int64_t CalcServerNum(int64_t epWorldSize)
{
    return Ops::Base::CeilDiv(epWorldSize, MEGA_MOE_SERVER_SIZE);
}

// 每个 512B 包含 127 个 topkId 和 1 个标记，空输入也发送一个带标记的包。
HOST_DEVICE int64_t CalcRailTopkIdsSlotDataBytes(int64_t numMaxTokensPerRank, int64_t topK)
{
    int64_t items = numMaxTokensPerRank * topK;
    int64_t packets =
        Ops::Base::CeilDiv(items > 0 ? items : static_cast<int64_t>(1), static_cast<int64_t>(RAIL_PACKET_DATA_WORDS));
    return packets * RAIL_PACKET_BYTES;
}

// 不再追加独立 arrival 区：每个包的标记随该包的数据一起发送。
HOST_DEVICE int64_t CalcRailTopkIdsSlotBytes(const MegaMoeOptimizedTilingData* tilingData)
{
    return CalcRailTopkIdsSlotDataBytes(static_cast<int64_t>(tilingData->numMaxTokensPerRank),
                                        static_cast<int64_t>(tilingData->topK));
}

// 每卡接收来自各 server 同号卡的 topkIds，槽数 = serverNum（含本 server 自己那份，路径统一）。
HOST_DEVICE int64_t CalcRailTopkIdsRecvSize(const MegaMoeOptimizedTilingData* tilingData)
{
    return Ops::Base::CeilAlign(
        CalcServerNum(static_cast<int64_t>(tilingData->epWorldSize)) * CalcRailTopkIdsSlotBytes(tilingData), ALIGN_512);
}

// Rail grouping follows the donor's eight-rank servers. A partial final server
// falls back to direct routing; single-server EP2..8 is also supported.
HOST_DEVICE bool UseDecodeRailRouting(const MegaMoeOptimizedTilingData* t)
{
    return t->variableTokenCounts == 0U && t->topoType == TOPO_TYPE_MTE &&
           UsesCountEpochInputReady(t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4, t->bs) &&
           (t->epWorldSize <= MEGA_MOE_SERVER_SIZE || t->epWorldSize % MEGA_MOE_SERVER_SIZE == 0) &&
           t->blockAivNum > CalcServerNum(t->epWorldSize);
}

// On one server with a single expert per rank, the source itself is the
// only relay. Each active route job owns one complete destination.
HOST_DEVICE bool UseLocalSingleExpertDecode(const MegaMoeOptimizedTilingData* t)
{
    return t->epWorldSize == 8U && t->moeExpertPerRank == 1U && t->blockAivNum >= 8U &&
           t->topkWeightsPrefetch == 0U && t->peerPutMode == 0U && t->bs > 0U &&
           MegaMoeCountEpoch::RouteSharedExperts(*t) == 0U && UseDecodeRailRouting(t);
}

HOST_DEVICE bool IsFlashCountShape(const MegaMoeOptimizedTilingData* t)
{
    // Only the pre-quant weighting contract requires optimized MTE on every
    // rank. Otherwise a peer with legacy weights still uses rail / direct.
    return t->topkWeightsPrefetch != 0 && t->topoType == TOPO_TYPE_MTE && t->epWorldSize == 64U &&
           t->aicNum == 32U && t->blockAivNum == 64U &&
           t->h == 5120U && t->hiddenDim == 4608U && t->topK == 6U &&
           MegaMoeCountEpoch::RouteSharedExperts(*t) == 1U &&
           (t->moeExpertPerRank == 6U || t->moeExpertPerRank == 7U) && t->variableTokenCounts == 0U &&
           t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4;
}

// Only Flash EP64 changes the count layout and the number of destinations per job.
HOST_DEVICE bool FlashDenseCounts(const MegaMoeOptimizedTilingData* t)
{
    return IsFlashCountShape(t) && t->bs > SHARED_DECODE_MAX_BS && t->bs <= MegaMoeCountEpoch::PREFILL_MAX_BS;
}

// AIV1 still routes after WaitForLocalInput. Only the subsequent handshake
// is replaced by the receiver's per-slot epoch check.
HOST_DEVICE bool UsePrefillCountEpoch(const MegaMoeOptimizedTilingData* t)
{
    if (FlashDenseCounts(t)) return true;
    return MegaMoeCountEpoch::DirectPrefillWorld(t->epWorldSize) && t->topoType == TOPO_TYPE_MTE &&
           t->bs <= MegaMoeCountEpoch::PREFILL_MAX_BS &&
           SelectInputPreparationMode(t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4, MegaMoeCountEpoch::RouteSharedExperts(*t),
                                      t->bs, t->variableTokenCounts != 0U) == InputPreparationMode::Aiv1RouteOverlap;
}

HOST_DEVICE bool FlashCompactPair(const MegaMoeOptimizedTilingData* t)
{
    return IsFlashCountShape(t) && t->bs > 0U && UseDecodeRailRouting(t);
}

// Host buffer budgeting and device UB binding must use the same relay bound.
HOST_DEVICE uint32_t CalcSendMaskExpertCapacity(const MegaMoeOptimizedTilingData* t, uint32_t routeCores)
{
    uint32_t capacity = Ops::Base::CeilDiv(t->epWorldSize * t->moeExpertPerRank, routeCores);
    if (UseDecodeRailRouting(t)) {
        uint32_t serverRanks = t->epWorldSize < MEGA_MOE_SERVER_SIZE ? t->epWorldSize : MEGA_MOE_SERVER_SIZE;
        uint32_t serverExperts = serverRanks * t->moeExpertPerRank;
        capacity = capacity > serverExperts ? capacity : serverExperts;
    }
    return capacity;
}

// 对称窗口中的行步长必须与 Dispatch 拷贝槽一致。
HOST_DEVICE int64_t CalcQuantTokenScaleBytes(int64_t h, uint32_t elemsPerByte, bool withWeights = true)
{
    return MakeMxDispatchRecord(static_cast<uint32_t>(h), elemsPerByte, withWeights).quantTokenScaleAlignBytes;
}

// Combine 回传一行 BF16，不附带量化 scale。
HOST_DEVICE int64_t CalcCombineTokenBytes(int64_t h, int64_t yDtypeSize)
{
    return h * yDtypeSize;
}

// 计算窗口总大小的入参（供 host 侧 tiling 校验 cclBufferSize 使用）。
struct PeermemSizeParams {
    int64_t numMaxTokensPerRank;
    int64_t topK;
    int64_t h;
    int64_t moeExpertPerRank;
    int64_t epWorldSize;
    int64_t yDtypeSize;
    uint32_t elemsPerByte;
};

/*
 * MTE 路径下 peermem 窗口所需的最小字节数，逐段与下方 PeermemInfo 构造函数的偏移推进同源：
 *   同步区 + route 接收区 + 对齐的 count 区 + rail 区 + 量化 token 区 + combine 区。
 * host 侧 tiling 用它校验用户传入的 cclBufferSize，不再各自手写一份布局公式。
 */
HOST_DEVICE int64_t CalcPeermemLeastSize(const PeermemSizeParams& params)
{
    const int64_t routeIndexAlignSize =
        Ops::Base::CeilAlign(params.numMaxTokensPerRank * static_cast<int64_t>(sizeof(int32_t)), ALIGN_32);
    const int64_t routeRecvSize =
        CalcRouteIndexRecvSize(routeIndexAlignSize, params.moeExpertPerRank, params.epWorldSize);
    const int64_t expertCountRecvSize = CalcMteExpertCountRecvSize(params.moeExpertPerRank, params.epWorldSize);
    const int64_t railBytes =
        CalcServerNum(params.epWorldSize) * CalcRailTopkIdsSlotDataBytes(params.numMaxTokensPerRank, params.topK);

    int64_t tokenScaleBytes = CalcQuantTokenScaleBytes(params.h, params.elemsPerByte);
    int64_t quantTokenScaleSize = Ops::Base::CeilAlign(params.numMaxTokensPerRank * tokenScaleBytes, ALIGN_512);
    int64_t combineTokenBytes = CalcCombineTokenBytes(params.h, params.yDtypeSize);
    int64_t combineSendSize =
        Ops::Base::CeilAlign(params.numMaxTokensPerRank * params.topK * combineTokenBytes, ALIGN_512);
    return PEERMEM_DATA_OFFSET + routeRecvSize + expertCountRecvSize + railBytes + quantTokenScaleSize +
           combineSendSize;
}

// Keep the same window offsets across launches sharing a SymmBuffer.
struct PeermemInfo {
    GM_ADDR rankSyncInWorldPtr;
    GM_ADDR maskRecvPtr;
    GM_ADDR expertCountRecvPtr;
    GM_ADDR railTopkIdsRecvPtr{nullptr};
    GM_ADDR quantTokenScalePtr;
    GM_ADDR combineSendPtr;

    HOST_DEVICE PeermemInfo() = default;
    HOST_DEVICE PeermemInfo(GM_ADDR base, const MegaMoeOptimizedTilingData* tilingData, uint32_t elemsPerByte = 1,
                            uint32_t serverNum = 1)
    {
        rankSyncInWorldPtr = base;
        int64_t offset = PEERMEM_DATA_OFFSET;
        maskRecvPtr = base + offset;
        {
            offset += CalcRouteIndexRecvSize(CalcDispatchRouteIndexAlignSize(tilingData),
                                             static_cast<int64_t>(tilingData->moeExpertPerRank),
                                             static_cast<int64_t>(tilingData->epWorldSize));
        }

        expertCountRecvPtr = base + offset;
        // Dense prefill writes fewer words. Never put FP8 bytes in the unused
        // decode count slots or rail markers, where they could mimic an epoch.
        offset += CalcMteExpertCountRecvSize(tilingData->moeExpertPerRank, tilingData->epWorldSize);
        if (UseDecodeRailRouting(tilingData)) {
            railTopkIdsRecvPtr = base + offset;
        }
        offset += CalcRailTopkIdsRecvSize(tilingData);

        const int64_t tokenScaleBytes =
            CalcQuantTokenScaleBytes(tilingData->h, elemsPerByte, tilingData->topkWeightsPrefetch != 0);
        {
            quantTokenScalePtr = base + offset;
            offset += Ops::Base::CeilAlign(static_cast<int64_t>(tilingData->numMaxTokensPerRank) * tokenScaleBytes,
                                           ALIGN_512);
        }
        combineSendPtr = base + offset;
    }
};

}  // namespace MegaMoeOptimizedImpl

#endif  // DEEPEP_OPTIMIZED_MEGA_MOE_PEERMEM_H
