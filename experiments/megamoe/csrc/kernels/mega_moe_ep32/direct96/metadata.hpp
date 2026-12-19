// Copyright (c) 2026, Lu Lu
// Included in MegaMoeImpl. UB is private to a notice producer until its staging DMA retires.
#pragma once

#ifdef DEEPEP_EP32_DIRECT96
__aicore__ inline void PostDirectNotice(const MoeStageCommonConfig& c, const Params& p,
                                        const SendMaskConfig& cfg, uint32_t lane)
{
    SendMaskScratch ub;
    ub.topkIdsTensor = LocalTensor<int32_t>(TPosition::VECCALC, 0, Direct96::items);
    ub.topkIndexTensor = LocalTensor<int32_t>(TPosition::VECCALC, 2560U, Direct96::items);
    ub.sendCntAccTensor = LocalTensor<int32_t>(TPosition::VECCALC, 5120U, 8U);
#ifdef DEEPEP_EP32_INT64_IDS
    LocalTensor<int32_t> wide(TPosition::VECCALC, 5632U, 2U * Direct96::items);
    LoadWideRouteIds<false>(ub.topkIdsTensor, wide, p.expertIdxGmAddr, 0, Direct96::items);
    PipeBarrier<PIPE_V>();
#else
    GlobalTensor<int32_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.expertIdxGmAddr));
    DataCopy(ub.topkIdsTensor, ids, Direct96::items);
    SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
#endif
    auto* full = p.peermemInfo.railTopkIdsRecvPtr + HierarchicalHost(c.rankId) * cfg.railTopkIdsSlotBytes;
    PostNativeNotice(c, p, ub, full, lane);
    SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID2>();
    SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID2>();
}
#endif

__aicore__ inline int32_t LoadDirectNotice(__gm__ int32_t* end, LocalTensor<int32_t> packet)
{
    // The publication word and hit count share the last sector. Fetch the long form only on demand.
    GlobalTensor<int32_t> src;
    src.SetGlobalBuffer(end - 32U);
    DataCopy(packet, src, 32U);
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
    const uint32_t hits = packet.GetValue(30U);
    if (hits > 30U) {
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        if (hits > 126U) return -1;
        src.SetGlobalBuffer(end - 128U);
        DataCopy(packet, src, 128U);
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
    }
    return static_cast<int32_t>(hits);
}
