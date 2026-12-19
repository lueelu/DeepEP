// Included in MegaMoeImpl after the common rail helpers.
#pragma once

// Preserve the original flattened position, including holes left by masked IDs.
__simd_vf__ inline void SparseRoutesVF(__ubuf__ uint32_t* ids, __ubuf__ int32_t* dst, __ubuf__ int32_t* count,
                                       uint32_t items, uint32_t first, uint32_t width, uint32_t positionBits)
{
    using namespace AscendC::Reg;
    constexpr uint32_t lanes = AscendC::GetVecLen() / 4U;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<int32_t> total, one;
    Duplicate(total, 0, all);
    Duplicate(one, 1, all);
    ClearSpr<SpecialPurposeReg::AR>();
    UnalignRegForStore stream;
    for (uint32_t i = 0; i < items; i += lanes) {
        uint32_t left = items - i;
        auto active = UpdateMask<uint32_t>(left);
        RegTensor<uint32_t> value;
        LoadAlign(value, ids + i);
        Adds(value, value, 0U - first, active);
        MaskReg match;
        Compares<uint32_t, AscendC::CMPMODE::LT>(match, value, width, active);
        RegTensor<int32_t> index, packed;
        Arange(index, static_cast<int32_t>(i));
#ifdef DEEPEP_EP32_DIRECT96
        Muls(value, value, 1U << Direct96::positionBits, active);
#else
        Muls(value, value, 1U << positionBits, active);
#endif
        Add(index, index, reinterpret_cast<RegTensor<int32_t>&>(value), active);
        GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(packed, index, match);
        StoreUnAlign(dst, packed, stream);
        Add<int32_t, MaskMergeMode::MERGING>(total, total, one, match);
    }
    StoreUnAlignPost(dst, stream);
    RegTensor<int32_t> sum;
    Reduce<ReduceType::SUM>(sum, total, all);
    UnalignRegForStore tail;
    StoreUnAlign<int32_t, PostLiteral::POST_MODE_UPDATE>(count, sum, tail, 1U);
    StoreUnAlignPost(count, tail, 0);
}

// Source and token identify a single packet row even if multiple routes need it.
__aicore__ inline void PushRow(const Params& p, GM_ADDR* peers, LocalTensor<uint8_t> row, uint32_t rank,
                              uint32_t source, uint32_t t, uint32_t targets)
{
    const auto& mem = p.peermemInfo;
    const uint64_t offset = mem.dispatchPacketPtr - mem.rankSyncInWorldPtr + E0Offset(p.tilingData, source) + t * NATIVE_ROW;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer((rank == source ? mem.dispatchPacketPtr : mem.relayPayloadPtr) + t * NATIVE_ROW);
#ifdef DEEPEP_EP32_DIRECT_INPUT
    // Expand 480-byte bodies. Each gap gets 28 in-row bytes and one padded epoch word.
    DataCopy(row, src, DataCopyParams{NATIVE_PACKETS, 15U, 0U, 1U});
    GlobalTensor<uint32_t> words;
    words.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src.GetPhyAddr(0U)));
    DataCopyPad(row[480U].ReinterpretCast<uint32_t>(), words, DataCopyExtParams{NATIVE_PACKETS, 28U, 0U, 15U, 0U},
                DataCopyPadExtParams<uint32_t>{true, 0U, 1U, static_cast<uint32_t>(p.tilingData->hierarchicalSequence)});
    SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID3>();
#else
    if (source != rank && t + 16U >= p.tilingData->bs) {
        // The last SQ fence can still be in flight. Restore the eleventh MTE packet tail.
        DataCopyPad(row, src, {1U, NATIVE_ROW - 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID3>();
        row.ReinterpretCast<uint32_t>().SetValue(NATIVE_ROW / 4U - 1U, p.tilingData->hierarchicalSequence);
        SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID3>();
    } else {
        DataCopy(row, src, NATIVE_ROW);
    }
    SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID3>();
#endif
    for (uint32_t r = 0; targets; ++r, targets >>= 1U) {
        if (!(targets & 1U)) continue;
        dst.SetGlobalBuffer(peers[rank / 16U * 16U + r] + offset);
        DataCopy(dst, row, NATIVE_ROW);
    }
}

// Only the forwarder changes. Sender QPs and the per-stripe permutation stay with the source.
__aicore__ inline uint32_t ForwardLane(uint32_t group, bool main96)
{
    if (group == 20U) return 16U;
    if (group < 16U) {
        if (!main96) return group < 5U ? group : 16U;
        // First five owners are (8 + 5*i) mod 16, their lanes are (14 + 5*i) mod 16.
        const uint32_t order = ((group - 8U) * 13U) & 15U;
        return order < 5U ? (group + 6U) & 15U : 16U;
    }
    const uint32_t order = group < 20U ? group - 11U : group - 12U;
    return main96 ? (14U + 5U * order) & 15U : order;
}

__aicore__ inline void ReleaseForwardRows(uint32_t issued)
{
    for (uint32_t i = 0; i < issued && i < FORWARD_SLOTS; ++i)
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(3U + i));
}

__aicore__ inline uint32_t ForwardPriority(const MoeStageCommonConfig& c, const Params& p, GM_ADDR* peers,
                                           uint32_t group, uint32_t base = 0U)
{
    const bool main96 = NativeMain96(p.tilingData);
    const uint32_t lane = ForwardLane(group, main96);
    if (lane >= 16U || lane >= c.tokenNum) return 0U;
    const auto& mem = p.peermemInfo;
    const uint32_t source = HierarchicalGateway(c.rankId), seq = p.tilingData->hierarchicalSequence;
    auto* end = mem.railTopkIdsRecvPtr + source / 16U * CalcRailTopkIdsSlotBytes(p.tilingData) +
                CalcRailTopkIdsSlotDataBytes(c.tokenNum, c.topK);
#ifndef DEEPEP_EP32_DIRECT96
    RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(end) - 1, seq, source);
#endif
    LocalTensor<uint32_t> tails(TPosition::VECCALC, base, 128U);
    GlobalTensor<uint32_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(end - 128U));
#ifdef DEEPEP_EP32_DIRECT96
    // Words 608..639 belong to one HNS release packet. Zero is a valid current mask.
    RoceWaitState metaWait;
    for (;;) {
        DataCopy(tails, src, 32U);
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        const uint32_t seen = tails.GetValue(31U);
        if (seen == seq) break;
        RoceCheckWait(metaWait, source, nullptr, RoceWaitKind::Commit, seq, seen);
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
    }
#else
    DataCopy(tails, src, 32U);
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
#endif
    const uint32_t count = (c.tokenNum - lane + 15U) / 16U;
    const uint32_t rotation = main96 ? 6U : 0U;
    uint32_t pending = tails.GetValue(lane) & ((1U << count) - 1U), issued = 0;
    RoceWaitState wait;
    while (pending) {
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
#ifdef DEEPEP_EP32_DIRECT96
        for (uint32_t bits = pending; bits; bits &= bits - 1U) {
            const uint32_t i = __builtin_ctz(bits);
#else
        for (uint32_t i = 0; i < count; ++i) {
            if (!(pending & (1U << i))) continue;
#endif
            const uint32_t t = i * 16U + ((lane - rotation * i) & 15U);
#ifdef DEEPEP_EP32_DIRECT96
            src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(mem.relayPayloadPtr + Direct96::RowEnd(t) - 32U));
#else
            src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(mem.relayPayloadPtr + (t + 1U) * NATIVE_ROW - 32U));
#endif
            DataCopy(tails[i * 8U], src, 8U);
        }
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
#ifdef DEEPEP_EP32_DIRECT96
        for (uint32_t bits = pending; bits; bits &= bits - 1U) {
            const uint32_t i = __builtin_ctz(bits);
            constexpr uint32_t marker = 7U;
#else
        for (uint32_t i = 0; i < count; ++i) {
            if (!(pending & (1U << i))) continue;
            constexpr uint32_t marker = 6U;
#endif
            if (tails.GetValue(i * 8U + marker) != seq) continue;
            pending &= ~(1U << i);
            const uint32_t targets = tails.GetValue(i * 8U + marker - 1U) & ~(1U << (c.rankId % 16U));
            if (!targets) continue;
            const uint32_t slot = issued % FORWARD_SLOTS;
            const auto event = static_cast<TEventID>(3U + slot);
            if (issued >= FORWARD_SLOTS) {
                WaitFlag<HardEvent::MTE3_MTE2>(event);
            }
            LocalTensor<uint8_t> row(TPosition::VECCALC, base + 512U + slot * NATIVE_ROW, NATIVE_ROW);
            const uint32_t t = i * 16U + ((lane - rotation * i) & 15U);
            PushRow(p, peers, row, c.rankId, source, t, targets);
            SetFlag<HardEvent::MTE3_MTE2>(event);
            ++issued;
        }
        if (pending) RoceCheckWait(wait, source, nullptr, RoceWaitKind::Commit, 0U, pending);
    }
    if (!base) ReleaseForwardRows(issued);
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
    return base ? issued : 0U;
}

#ifdef DEEPEP_EP32_DIRECT96
// Six padded rows. Keep "any remote expert" separate from the E0/E1 push set.
__simd_vf__ inline void ClassifyLaneVF(__ubuf__ uint32_t* ids, uint32_t remoteFirst)
{
    using namespace AscendC::Reg;
    uint32_t rows = 6U;
    auto active = UpdateMask<uint32_t>(rows);
    RegTensor<int32_t> offsets;
    Arange(offsets, 0);
    Muls(offsets, offsets, 8, active);
    RegTensor<uint32_t> targets, need, one, zero, shift;
    Duplicate(targets, 0U, active);
    Duplicate(need, 0U, active);
    Duplicate(one, 1U, active);
    Duplicate(zero, 0U, active);
    Duplicate(shift, 13U, active);
    for (uint32_t k = 0; k < 6U; ++k) {
        RegTensor<uint32_t> id, rank, tmp;
        Gather(id, ids + k, reinterpret_cast<RegTensor<uint32_t>&>(offsets), active);
        MaskReg remote, valid, priority;
        Adds(tmp, id, 0U - remoteFirst, active);
        Compares<uint32_t, AscendC::CMPMODE::LT>(remote, tmp, 208U, active);
        Select(need, one, need, remote);
        Compares<uint32_t, AscendC::CMPMODE::LT>(valid, id, 416U, active);
        Select(id, id, zero, valid);
        Muls(rank, id, 631U, active);  // floor(x / 13) over the full physical range
        ShiftRight(rank, rank, reinterpret_cast<RegTensor<int32_t>&>(shift), active);
        Muls(tmp, rank, 13U, active);
        Sub(tmp, id, tmp, active);
        Compares<uint32_t, AscendC::CMPMODE::LT>(priority, tmp, 2U, valid);
        ShiftLeft(tmp, one, reinterpret_cast<RegTensor<int32_t>&>(rank), active);
        Select(tmp, tmp, zero, priority);
        Or(targets, targets, tmp, active);
    }
    StoreAlign(ids + 64U, targets, active);
    StoreAlign(ids + 72U, need, active);
}
#endif

__aicore__ inline void SendNativeLane(const MoeStageCommonConfig& c, const Params& p, GM_ADDR* peers,
                                     LocalTensor<int32_t> ids, uint32_t lane)
{
    if (lane >= c.tokenNum) return;
    const auto& mem = p.peermemInfo;
    const uint32_t host = c.rankId / 16U, paired = HierarchicalGateway(c.rankId);
    const uint32_t count = (c.tokenNum - lane + 15U) / 16U, last = count - 1U;
    const bool padded = NativeMain96(p.tilingData);
    const uint32_t pushed = NativePushedExperts(c.moeExpertPerRank);
    uint32_t local[16], need = 0, priority = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t t = lane + 16U * i;
#ifdef DEEPEP_EP32_DIRECT96
        const uint32_t targets = ids.GetValue(64U + i);
        need |= static_cast<uint32_t>(ids.GetValue(72U + i)) << i;
#else
        uint32_t targets = 0;
        for (uint32_t k = 0; k < c.topK; ++k) {
            const uint32_t id = ids.GetValue((padded ? i * 8U : t * c.topK) + k);
            if (id >= 32U * c.moeExpertPerRank) continue;
            const uint32_t dst = id / c.moeExpertPerRank;
            if (dst / 16U != host) need |= 1U << i;
            if (id % c.moeExpertPerRank < pushed) targets |= 1U << dst;
        }
#endif
        local[i] = ((targets & ~(1U << c.rankId)) >> (host * 16U)) & 65535U;
        const uint32_t remote = (targets >> ((1U - host) * 16U)) & 65535U;
#ifdef DEEPEP_EP32_DIRECT96
        if (!(need & (1U << i))) continue;
        if (remote) priority |= 1U << i;
#else
        if (!remote) continue;
        priority |= 1U << i;
        // Leave every 480-byte packet body intact. Use the last trailer words for
        // the destination mask and row epoch. HNS orders the final 4 B fence on this SQ.
        auto* end = reinterpret_cast<__gm__ int32_t*>(mem.dispatchPacketPtr + (t + 1U) * NATIVE_ROW);
        WriteGmByPassDCache(end - 3, static_cast<int32_t>(remote));
        WriteGmByPassDCache(end - 2, static_cast<int32_t>(p.tilingData->hierarchicalSequence));
#endif
    }
#ifndef DEEPEP_EP32_DIRECT96
    DataSyncBarrier<MemDsbT::DDR>();
#endif
    auto* roce = HierarchicalRoceScratch(p);
    for (uint32_t pass = 0; pass < 2U; ++pass) {
        uint32_t rows = pass == 0U ? priority : need & ~priority & ~(1U << last);
        while (rows) {
            const uint32_t i = __builtin_ctz(rows);
            rows &= rows - 1U;
            const uint32_t offset = (lane + 16U * i) * NATIVE_ROW;
            auto* dst = mem.relayPayloadPtr + offset;
            auto* src = mem.dispatchPacketPtr + offset;
            if (NativeMain96(p.tilingData) && i == last) {
                // The row-ready pair belongs to the priority push. The final SQ fence must stay private.
                RocePutBytes(dst, src, NATIVE_ROW - 32U, paired, roce, lane + 1U);
#ifndef DEEPEP_EP32_DIRECT96
                RocePutBytes(dst + NATIVE_ROW - 12U, src + NATIVE_ROW - 12U, 8U, paired, roce, lane + 1U);
#endif
            } else RocePutBytes(dst, src, i == last ? NATIVE_ROW - 4U : NATIVE_ROW, paired, roce, lane + 1U);
        }
    }
    const uint32_t bytes = ((need & ~priority) & (1U << last)) ? NATIVE_ROW : 4U;
    const uint32_t offset = (lane + 16U * last + 1U) * NATIVE_ROW - bytes;
    auto* tail = mem.dispatchPacketPtr + offset;
#ifdef DEEPEP_EP32_BS96
    if (bytes == 4U) {
#ifdef DEEPEP_EP32_DIRECT96
        const auto ticket = NativeSqTicket(paired, lane + 1U, roce, Direct96::tickets);
        tail = mem.combinePartialSendPtr + Direct96::ticketOffset +
               (lane * Direct96::tickets + ticket % Direct96::tickets) * sizeof(uint32_t);
#else
        constexpr uint32_t slots = HIERARCHICAL_FLAG_BYTES / sizeof(uint32_t);
        const uint32_t ticket = NativeSqTicket(paired, lane + 1U, roce, slots);
        tail = mem.closurePtr + (PLAN_FLAG_SLOTS + 1U + lane) * HIERARCHICAL_FLAG_BYTES + (ticket % slots) * 4U;
#endif
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(tail), static_cast<int32_t>(p.tilingData->hierarchicalSequence));
        DataSyncBarrier<MemDsbT::DDR>();
    }
#endif
    RocePutBytes(mem.relayPayloadPtr + offset, tail, bytes, paired, roce, lane + 1U);
#ifdef DEEPEP_EP32_DIRECT96
    uint32_t issued = 0;
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
#else
    LocalTensor<uint8_t> row(TPosition::VECCALC, p.tilingData->routeStripeUbOffset, NATIVE_ROW);
#endif
    for (uint32_t i = 0; i < count; ++i) {
        if (!local[i]) continue;
#ifdef DEEPEP_EP32_DIRECT96
        const uint32_t slot = issued % 3U;
        const auto event = static_cast<TEventID>(3U + slot);
        if (issued++ >= 3U) WaitFlag<HardEvent::MTE3_MTE2>(event);
        LocalTensor<uint8_t> row(TPosition::VECCALC, 512U + slot * NATIVE_ROW, NATIVE_ROW);
        PushRow(p, peers, row, c.rankId, c.rankId, lane + 16U * i, local[i]);
        SetFlag<HardEvent::MTE3_MTE2>(event);
#else
        PushRow(p, peers, row, c.rankId, c.rankId, lane + 16U * i, local[i]);
        SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID3>();
#endif
    }
#ifdef DEEPEP_EP32_DIRECT96
    for (uint32_t i = 0; i < issued && i < 3U; ++i)
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(3U + i));
#endif
}

// HNS indexes SQ/CQ by (peer, qp). Only the gateway shares a peer with payload and combine.
__aicore__ inline bool NativeNoticeOwner(uint32_t job, const Params& p, uint32_t rank)
{
    return job < 32U && !(job & 1U) && job / 2U != rank % 16U && UseEarlyClosure(p.tilingData);
}

__aicore__ inline GM_ADDR LoadNativeRail(const MoeStageCommonConfig& c, const Params& p, const SendMaskConfig& cfg,
                                         SendMaskScratch& ub)
{
    auto* full = p.peermemInfo.railTopkIdsRecvPtr + HierarchicalHost(c.rankId) * cfg.railTopkIdsSlotBytes;
    GlobalTensor<int32_t> rail;
    rail.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(full));
    LoadRailTopkIdsBatch(cfg, ub, rail, 0, c.tokenNum * c.topK);
    return full;
}

__aicore__ inline void PostNativeNotice(const MoeStageCommonConfig& c, const Params& p, SendMaskScratch& ub,
                                        GM_ADDR full, uint32_t lane)
{
    const uint32_t local = c.rankId % 16U, peer = HierarchicalGateway(c.rankId) / 16U * 16U + lane;
    const uint32_t experts = c.moeExpertPerRank, items = c.tokenNum * c.topK;
    const uint32_t stride = CalcRailTopkIdsSlotDataBytes(p.tilingData->numMaxTokensPerRank, c.topK);
    const auto& mem = p.peermemInfo;
    auto* notices = mem.gatherPtr + 32U * stride;
    auto* roce = HierarchicalRoceScratch(p);
    auto packet = ub.topkIndexTensor;
    asc_vf_call<SparseRoutesVF>(reinterpret_cast<__ubuf__ uint32_t*>(ub.topkIdsTensor.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int32_t*>(packet.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int32_t*>(ub.sendCntAccTensor.GetPhyAddr()), items, peer * experts, experts,
        SparsePositionBits(c.topK));
    SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
    const uint32_t hits = ub.sendCntAccTensor.GetValue(0);
    if (hits > 126U) {
#ifdef DEEPEP_EP32_DIRECT96
        WaitHierarchicalLocalSignal(p, HierarchicalSignal::LocalRailPacked, peer, nullptr);
#endif
        const uint32_t bytes = CalcRailTopkIdsSlotDataBytes(c.tokenNum, c.topK);
        RocePutBytes(mem.gatherPtr + c.rankId * stride, full, bytes, peer, roce, lane + 1U);
    }
    const uint32_t words = hits <= 30U || hits > 126U ? 32U : 128U;
    packet.SetValue(words - 2U, hits);
    packet.SetValue(words - 1U, static_cast<int32_t>(p.tilingData->hierarchicalSequence));
    GlobalTensor<int32_t> staging;
    auto* src = notices + (17U + lane) * 512U - words * 4U;
    staging.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src));
    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
    SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
    DataCopy(staging, packet, words);
    SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
    RocePutBytes(notices + (local + 1U) * 512U - words * 4U, src, words * 4U, peer, roce, lane + 1U);
}

#include "../direct96/metadata.hpp"

#ifdef DEEPEP_EP32_BS96
__aicore__ inline void LoadLaneIds(const Params& p, SendMaskScratch& ub, uint32_t lane)
{
    // Six strided TopK6 rows. DMA pads each to 32 B (64 B before int64 narrowing).
    GlobalTensor<int32_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.expertIdxGmAddr));
#ifdef DEEPEP_EP32_INT64_IDS
    DataCopyPad(ub.topkIndexTensor, ids[lane * 12U], {6U, 48U, 720U, 0U, 0U}, {true, 0U, 0U, 0U});
    SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
    asc_vf_call<NarrowRouteIdsVF<false>>(reinterpret_cast<__ubuf__ uint32_t*>(ub.topkIdsTensor.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(ub.topkIndexTensor.GetPhyAddr()), 48U);
#ifdef DEEPEP_EP32_DIRECT96
    PipeBarrier<PIPE_V>();
#else
    SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
#endif
#else
    DataCopyPad(ub.topkIdsTensor, ids[lane * 6U], {6U, 24U, 360U, 0U, 0U}, {true, 0U, 0U, 0U});
#endif
#ifdef DEEPEP_EP32_DIRECT96
#ifndef DEEPEP_EP32_INT64_IDS
    SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
#endif
#endif
}
#endif

__aicore__ inline void NativeDispatch(uint32_t job, const MoeStageCommonConfig& c, const Params& p,
                                      GM_ADDR* peers, const SendMaskConfig& cfg, SendMaskScratch& ub)
{
    const uint32_t lane = HierarchicalDispatchLane(job);
    const uint32_t host = c.rankId / 16U, local = c.rankId % 16U, paired = HierarchicalGateway(c.rankId);
    if (lane < 16U) {
        const bool notice = lane != local && !UseEarlyClosure(p.tilingData);
        if (!notice && lane >= c.tokenNum) return;
#ifdef DEEPEP_EP32_BS96
#ifndef DEEPEP_EP32_DIRECT96
        LoadLaneIds(p, ub, lane);
#endif
#else
        auto* full = LoadNativeRail(c, p, cfg, ub);
        if (notice) PostNativeNotice(c, p, ub, full, lane);
#endif
#ifndef DEEPEP_EP32_DIRECT96
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
#endif
        SendNativeLane(c, p, peers, ub.topkIdsTensor, lane);
        if (notice) RoceFinishOutstanding((1U - host) * 16U + lane, HierarchicalRoceScratch(p), lane + 1U);
        return;
    }
    const uint32_t experts = c.moeExpertPerRank, items = c.tokenNum * c.topK;
    const uint32_t bytes = CalcRailTopkIdsSlotDataBytes(c.tokenNum, c.topK);
    const uint32_t stride = CalcRailTopkIdsSlotDataBytes(p.tilingData->numMaxTokensPerRank, c.topK);
    const auto& mem = p.peermemInfo;
    auto* full = mem.railTopkIdsRecvPtr + host * cfg.railTopkIdsSlotBytes;
    auto* notices = mem.gatherPtr + 32U * stride;  // 16 incoming + 16 stable SQ sources
    const uint32_t seq = p.tilingData->hierarchicalSequence;
#if defined(DEEPEP_EP32_DIRECT96)
    if ((job & 1U) && job >= 41U) {
        const uint64_t offset = mem.gatherPtr - mem.rankSyncInWorldPtr + c.rankId * stride;
        // Lane zero packs the rail before staging. G20 also acquires all rows before building counts.
        // Each release is stable through reader closure. Never re-read lanes already acquired.
        auto* staged = reinterpret_cast<__gm__ int32_t*>(mem.closurePtr + LANE_STAGED_SLOT * HIERARCHICAL_FLAG_BYTES);
        RoceWaitState wait;
        for (uint32_t i = 0; i < Direct96::lanes; ++i) {
            uint32_t seen;
            while ((seen = ReadGmByPassDCache(staged + i * (HIERARCHICAL_FLAG_BYTES / 4U))) != seq)
                RoceCheckWait(wait, i, nullptr, RoceWaitKind::LocalReadiness, seq, seen);
        }
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        const uint32_t worker = (job - 41U) / 2U;
        BroadcastRouteBlock(peers, offset, full, bytes, host * 16U + worker, 8U,
                            (local & 7U) == worker ? local / 8U : 2U, p, 2U);
        return;
    }
    const uint32_t source = DirectRouteSource(job);
#else
    // G20 AIV1 builds the transposed count table. Eight AIV0s fan out two local copies each.
    if ((job & 1U) == 0U && job < 16U) {
        const uint64_t offset = mem.gatherPtr - mem.rankSyncInWorldPtr + c.rankId * stride;
        BroadcastRouteBlock(peers, offset, full, bytes, host * 16U + job, 1U, 4U, p, 2U);
    }
    if ((job & 1U) && job >= 41U) return;
    const uint32_t source = !job ? 31U : (job & 1U) ? 27U + (job - 33U) / 2U : job / 2U - 1U;
#endif
    auto* record = mem.gatherPtr + source * stride;
    bool loaded = false;
    int32_t sparseHits = -1;
    GlobalTensor<int32_t> routes;
#ifdef DEEPEP_EP32_DIRECT96
    if (source == c.rankId) {
        // Count the local rail immediately. The prefix owner separately waits for every raw lane.
        WaitHierarchicalLocalSignal(p, HierarchicalSignal::LocalRailPacked);
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(full));
        LoadRailTopkIdsBatch(cfg, ub, routes, 0, items);
        loaded = true;
    } else
#endif
    if (source == paired) {
        record = mem.railTopkIdsRecvPtr + (1U - host) * cfg.railTopkIdsSlotBytes;
        RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(record + bytes) - 1, seq, source);
    } else if (source / 16U != host) {
        auto* end = reinterpret_cast<__gm__ int32_t*>(notices + (source % 16U + 1U) * 512U);
        RoceWaitCommit(end - 1, seq, source, nullptr, local + 1U);
        sparseHits = LoadDirectNotice(end, ub.topkIndexTensor);
        loaded = sparseHits >= 0;
    }
    if (!loaded) {
        AcquireRoutePackets(record, bytes / RAIL_PACKET_BYTES, seq, ub.topkIndexTensor);
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(record));
        LoadRailTopkIdsBatch(cfg, ub, routes, 0, items);
    }
#ifdef DEEPEP_EP32_DIRECT96
    constexpr bool joinWithCount = true;
    constexpr uint32_t epoch = 0U;
#else
    constexpr bool joinWithCount = false;
    const uint32_t epoch = ((seq >> p.tilingData->arena.domainBits) & 127U) | 128U;
#endif
    // SendMaskConfig budgets one complete route table, even for a single-token invocation.
    if (!TryRelayCompactRoutes<joinWithCount>(c, peers, cfg, ub, routes, c.rankId * experts, experts, source,
                                             c.tokenNum, items, true, sparseHits, epoch)) trap();
#ifndef DEEPEP_EP32_DIRECT96
    // Release counts last. A consumer that observes the table can immediately read this plan.
    if (source == paired) StoreCompactPlan(c, p, ub.topkIdsTensor);
    PublishRailExpertCounts(c, peers, cfg, ub, c.rankId * experts, experts, source, epoch);
#else
    // One completion covers the route ring and all counts, including zero hits.
    const uint32_t countStride = CalcMteExpertCountRankStride(experts);
    GlobalTensor<int32_t> counts;
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mem.expertCountRecvPtr) +
                           source * countStride);
    SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID3>();
    DataCopyExtParams copy{1U, experts * 4U, 0U, 0U, 0U};
    DataCopyPad<int32_t, PaddingMode::Compact>(counts, ub.sendCntAccTensor, copy);
    SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID3>();
    DataSyncBarrier<MemDsbT::DDR>();
    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(mem.expertCountRecvPtr) + (source + 1U) * countStride - 1U,
                        static_cast<int32_t>(seq));
    if (source == paired) {
        // Compact IDs in [0,2304) are still live.
        SyncFuncStatic<HardEvent::S_V, SYNC_EVENT_ID2>();
        StoreCompactPlan(c, p, ub.topkIdsTensor);
        DataSyncBarrier<MemDsbT::DDR>();
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(mem.closurePtr + RETURN_PLAN_SLOT * HIERARCHICAL_FLAG_BYTES),
                            static_cast<int32_t>(seq));
    }
#endif
#ifndef DEEPEP_EP32_DIRECT96
    // The notice and full-table sources are stable GM. Overlap SQ retirement with local relay.
    if (NativeNoticeOwner(job, p, c.rankId))
        RoceFinishOutstanding((1U - host) * 16U + job / 2U, HierarchicalRoceScratch(p), job / 2U + 1U);
#endif
}
