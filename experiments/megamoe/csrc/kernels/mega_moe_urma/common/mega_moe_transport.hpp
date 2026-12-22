// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "shmem.h"
#include <c_api/asc_simd.h>
#include <simt_api/asc_simt.h>
#include <hcomm/hcomm.h>
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_compute_contract.hpp"

// RO/SO transport, peer handshake and local completion accounting.

namespace MegaMoeUrma {
inline constexpr aclshmemx_udma_op_config_t kUrmaRO{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};

// Defaults/capacity only. Kernel calls pass the active Config::world.
constexpr uint32_t kWorldSize = 16U;
constexpr uint32_t kSignalSlotBytes = 128U;
constexpr uint32_t kSignalCopyBytes = 32U;
constexpr uint32_t kMaxPutBytes = 256U * 1024U * 1024U;
constexpr uint32_t kCommunicationQp = 0U;

// One AIV1 owns QP0 for each remote peer. Dispatch submissions precede Combine.
// The SO atomic API uses QP0; all payloads must use that same ordered queue.
__aicore__ inline uint32_t PeerForOwner(uint32_t rank, uint32_t owner)
{
    return owner < rank ? owner : owner + 1U;
}

// dstOffset names a LOCAL symmetric-window address; SHMEM translates it for
// peer. Do not pass an already translated MTE peer pointer to this function.
// The caller completes local GM producers before submitting and retains src
// unchanged until Quiet(peer, qp) returns. This transport deliberately has no GET.
__aicore__ inline void Put(__gm__ uint8_t* symmetricBase, uint64_t dstOffset, __gm__ uint8_t* src, uint32_t bytes,
                           uint32_t peer)
{
    if (bytes == 0U) return;
    if (bytes > kMaxPutBytes) {
        aclshmemi_kernel_abort("MegaMoE URMA PUT exceeds 256 MiB: bytes=%u peer=%u\n", bytes, peer);
        return;
    }
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, kUrmaRO>(symmetricBase + dstOffset, src, nullptr, bytes, peer,
                                                        kCommunicationQp, 0U);
}

// The receiver resets this invocation's slots before publishing its start.
// SO is ordered after every preceding RO/SO on this PE/QP. Ordinary NO PUTs
// would not provide this guarantee. This is async and has no per-CV quiet.
__aicore__ inline void PublishOrdered(__gm__ uint8_t* symmetricBase, uint64_t signalOffset, uint32_t peer,
                                      uint64_t epoch)
{
    aclshmemx_udma_atomic_add<uint64_t, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
        reinterpret_cast<__gm__ uint64_t*>(symmetricBase + signalOffset), epoch, peer);
}

// Blocking completion of all local submissions, including the final SO flag.
// The one-owner rule also applies here: no second worker may poll the same CQ.
__aicore__ inline void Quiet(uint32_t peer)
{
    aclshmemx_udma_qp_quiet(peer, kCommunicationQp);
}

// Direct UBC_CTP WQE transport on the widest discovered plane (1 QP per remote peer).
struct DirectUrmaLane {
    static constexpr uint32_t kWqeBytes = 64U;
    static constexpr uint32_t kWriteSqeBytes = 48U;
    static constexpr uint32_t kSgeBytes = 16U;
    static constexpr uint32_t kMaxSgePerWrite = 13U;
    static constexpr uint32_t kMaxSgeWriteBbs = 4U;
    // DW0: tokenEn=1 (bit 28), rmtJettyType=1 (bit 29); DW1: opcode=WRITE(3) at w0[47:40].
    static constexpr uint64_t kWriteHeaderBase = 0x0000030030000000ULL;
    // SQE flag byte at w0[23:16]: odr=flag[2:0], fence=flag[3] (bit 19), se=flag[4] (bit 20), cqe=flag[5] (bit 21).
    static constexpr uint64_t kFlagOdrRo = static_cast<uint64_t>(ACLSHMEMX_UDMA_ODR_RO) << 16;
    static constexpr uint64_t kFlagOdrSo = static_cast<uint64_t>(ACLSHMEMX_UDMA_ODR_SO) << 16;
    static constexpr uint64_t kFlagFence = 1ULL << 19;
    static constexpr uint64_t kFlagCqe = 1ULL << 21;

    __aicore__ static inline constexpr uint32_t WriteBbCountForSges(uint32_t sgeNum)
    {
        return (kWriteSqeBytes + sgeNum * kSgeBytes + kWqeBytes - 1U) / kWqeBytes;
    }

    __aicore__ static inline constexpr uint32_t MultiSgeTotalBbs(uint32_t count)
    {
        if (count == 0U) return 0U;
        const uint32_t fullGroups = count / kMaxSgePerWrite;
        const uint32_t rem = count % kMaxSgePerWrite;
        return fullGroups * kMaxSgeWriteBbs + (rem != 0U ? WriteBbCountForSges(rem) : 0U);
    }

    uint64_t sqVa = 0;
    uint64_t sqDoorbell = 0;
    uint64_t cqVa = 0;
    uint64_t cqDoorbell = 0;
    __gm__ uint32_t* sqHeadPtr = nullptr;
    __gm__ uint32_t* sqTailPtr = nullptr;
    __gm__ uint32_t* cqHeadPtr = nullptr;
    __gm__ uint32_t* cqTailPtr = nullptr;
    uint32_t sqDepth = 0;
    uint32_t cqDepth = 0;
    uint32_t cqeBytes = 0;
    uint32_t head = 0;
    uint32_t startHead = 0;
    uint32_t completions = 0;
    uint32_t completed = 0;
    uint32_t sinceCqe = 0;

    uint64_t tpToken = 0;
    uint64_t eid0 = 0;
    uint64_t eid1 = 0;
    uint64_t tokenValue = 0;
    uint64_t remoteBase = 0;

    __aicore__ inline void Init(uint64_t tableAddr, uint32_t peer, uint32_t qpIdx = 0U, uint32_t world = 0U)
    {
        auto* table = reinterpret_cast<__gm__ uint64_t*>(tableAddr);
        auto* ch = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(asc_load_dev(table + qpIdx * world + peer));
        const auto sq = ch->sqContextAddr[AscendC::HCOMM_URMA_DEFAULT_QP_IDX].contextInfo.ubJfs;
        const auto cq = ch->cqContextAddr[AscendC::HCOMM_URMA_DEFAULT_QP_IDX].contextInfo.ubJfc;
        const auto remote = ch->remoteBufferAddr[0].bufferInfo.rma;

        sqVa = sq.sqVa;
        sqDoorbell = sq.dbVa;
        cqVa = cq.scqVa;
        cqDoorbell = cq.dbVa;
        sqHeadPtr = &ch->sqHead;
        sqTailPtr = &ch->sqTail;
        cqHeadPtr = &ch->cqHead;
        cqTailPtr = &ch->cqTail;
        sqDepth = sq.sqDepth;
        cqDepth = cq.cqDepth;
        cqeBytes = cq.cqeSize;

        head = asc_load_dev(sqHeadPtr);
        startHead = asc_load_dev(sqTailPtr);
        completions = asc_load_dev(cqHeadPtr);
        completed = asc_load_dev(cqTailPtr);
        sinceCqe = 0U;

        tpToken = static_cast<uint64_t>(sq.tpID & 0xFFFFFFU) | (1ULL << 24) |
                  (static_cast<uint64_t>(remote.protectionInfo.memInfo.ub.tokenId & 0xFFFFFU) << 32);
        tokenValue = remote.protectionInfo.memInfo.ub.tokenValue;
        remoteBase = remote.addr;
        eid0 = 0ULL;
        eid1 = 0ULL;
        for (uint32_t b = 0U; b < 8U; ++b) {
            eid0 |= static_cast<uint64_t>(sq.remoteEID[b]) << (8U * b);
            eid1 |= static_cast<uint64_t>(sq.remoteEID[b + 8U]) << (8U * b);
        }
    }

    __aicore__ inline bool PollOne()
    {
        if (completed == completions) return false;
        auto* cqe =
            reinterpret_cast<__gm__ uint32_t*>(cqVa + static_cast<uint64_t>(completed & (cqDepth - 1U)) * cqeBytes);
        const uint32_t hdr = asc_load_dev(cqe);
        const uint32_t expectedOwner = (completed & cqDepth) == 0U ? 1U : 0U;
        if (((hdr >> 2) & 1U) != expectedOwner) return false;
        if ((hdr >> 16) != 0U) {
            aclshmemi_kernel_abort("DirectUrma CQE error: hdr=0x%x completed=%u completions=%u\n", hdr, completed,
                                   completions);
            return false;
        }
        // CQE entry_idx (DW1[15:0]) is the 16-bit monotonic next-WQE-BB index.
        const uint32_t entryIdx = asc_load_dev(cqe + 1) & 0xFFFFU;
        uint32_t compHead = (startHead & ~0xFFFFU) | entryIdx;
        if (compHead < startHead) {
            compHead += 0x10000U;
        }
        ++completed;
        startHead = compHead;
        asc_store_dev(cqTailPtr, completed);
        asc_store_dev(sqTailPtr, compHead);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(cqDoorbell), completed & 0x00ffffffu);
        return true;
    }

    __aicore__ inline void EnsureSpace(uint32_t needWqes, uint32_t needCqes)
    {
        while ((head - startHead) + needWqes + 4U >= sqDepth || (completions - completed) + needCqes >= cqDepth) {
            PollOne();
        }
    }

    __aicore__ inline void WriteWqe(uint64_t dstOffset, uint64_t srcAddr, uint32_t bytes, bool ordered, bool cqe)
    {
        if (bytes == 0U) return;
        const uint32_t slotIdx = head & (sqDepth - 1U);
        const uint64_t owner = static_cast<uint64_t>((head & sqDepth) == 0U) << 31;
        uint64_t w0 = kWriteHeaderBase | (ordered ? kFlagOdrSo : kFlagOdrRo) | owner | slotIdx;
        if (cqe) {
            w0 |= kFlagCqe;
            ++completions;
            sinceCqe = 0U;
        } else {
            ++sinceCqe;
        }
        auto* wqe = reinterpret_cast<__gm__ uint64_t*>(sqVa + static_cast<uint64_t>(slotIdx) * kWqeBytes);
        asc_store_dev(wqe + 0, w0);
        asc_store_dev(wqe + 1, tpToken);
        asc_store_dev(wqe + 2, eid0);
        asc_store_dev(wqe + 3, eid1);
        asc_store_dev(wqe + 4, tokenValue);
        asc_store_dev(wqe + 5, remoteBase + dstOffset);
        asc_store_dev(wqe + 6, static_cast<uint64_t>(bytes));
        asc_store_dev(wqe + 7, srcAddr);
        ++head;
    }

    __aicore__ inline uint32_t CqeInterval() const
    {
        const uint32_t quarter = sqDepth >> 2U;
        if (quarter < 8U) return 8U;
        return quarter < 64U ? quarter : 64U;
    }

    __aicore__ inline uint64_t MakeHeader0(uint32_t bbHead, bool ordered, bool cqe) const
    {
        const uint32_t slotIdx = bbHead & (sqDepth - 1U);
        const uint64_t owner = static_cast<uint64_t>((bbHead & sqDepth) == 0U) << 31;
        return kWriteHeaderBase | (ordered ? kFlagOdrSo : kFlagOdrRo) | (cqe ? kFlagCqe : 0ULL) | owner | slotIdx;
    }

    __aicore__ inline uint64_t MakeHeader1(uint32_t sgeNum) const
    {
        return (tpToken & ~(0xFFULL << 24)) | (static_cast<uint64_t>(sgeNum & 0xFFU) << 24);
    }

    __aicore__ inline void StageSingleWqeUb(__ubuf__ uint64_t* dst, uint32_t bbHead, uint64_t dstOffset,
                                            uint64_t srcAddr, uint32_t bytes, bool ordered, bool cqe) const
    {
        dst[0] = MakeHeader0(bbHead, ordered, cqe);
        dst[1] = tpToken;
        dst[2] = eid0;
        dst[3] = eid1;
        dst[4] = tokenValue;
        dst[5] = remoteBase + dstOffset;
        dst[6] = static_cast<uint64_t>(bytes);
        dst[7] = srcAddr;
    }

    // Batch-copy prebuilt WQEBBs from UB to the circular SQ with CACHE_MODE_DISABLE,
    // advancing head/completions and optionally ringing one merged SQ doorbell.
    __aicore__ inline void SubmitUbWqes(uint32_t ubByteOffset, uint32_t bbCount, uint32_t cqeCount,
                                        bool ringDoorbell = true)
    {
        if (bbCount == 0U) return;
        EnsureSpace(bbCount, cqeCount);
        const uint32_t slotIdx = head & (sqDepth - 1U);
        const uint32_t firstBbs = (bbCount <= sqDepth - slotIdx) ? bbCount : (sqDepth - slotIdx);
        const uint32_t secondBbs = bbCount - firstBbs;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::GlobalTensor<uint8_t> sqFirst;
        sqFirst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(sqVa + static_cast<uint64_t>(slotIdx) * kWqeBytes));
        sqFirst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::LocalTensor<uint8_t> ubFirst(AscendC::TPosition::VECCALC, ubByteOffset, firstBbs * kWqeBytes);
        AscendC::DataCopyPad(sqFirst, ubFirst, {1U, firstBbs * kWqeBytes, 0U, 0U, 0U});
        if (secondBbs != 0U) {
            AscendC::GlobalTensor<uint8_t> sqSecond;
            sqSecond.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(sqVa));
            sqSecond.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::LocalTensor<uint8_t> ubSecond(AscendC::TPosition::VECCALC, ubByteOffset + firstBbs * kWqeBytes,
                                                   secondBbs * kWqeBytes);
            AscendC::DataCopyPad(sqSecond, ubSecond, {1U, secondBbs * kWqeBytes, 0U, 0U, 0U});
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        head += bbCount;
        completions += cqeCount;
        if (cqeCount != 0U) {
            sinceCqe = 0U;
        } else {
            sinceCqe += bbCount;
        }
        if (ringDoorbell) {
            Commit();
        }
    }

    __aicore__ inline void Commit()
    {
        asc_store_dev(sqHeadPtr, head);
        asc_store_dev(cqHeadPtr, completions);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(sqDoorbell), head);
        PollOne();
    }

    __aicore__ inline void Drain()
    {
        while (completed != completions) {
            PollOne();
        }
    }
};

// 64-thread SIMT WQE builder: builds `count` (<=128) 64B Direct-WQE WRITE entries in UB
// reading discrete local x[flat[i]/topk] and writing contiguous peer receiveX[remoteRow+i].
// Uses explicit caller-provided UB pointers (zero static SIMT UB allocation).
__simt_vf__ __aicore__ __launch_bounds__(64) inline void BuildZeroPackXWqeSimt(
    __ubuf__ uint64_t* wqes, __ubuf__ const int32_t* flats, uint32_t count, uint32_t baseHead, uint32_t sqDepth,
    uint64_t tpToken, uint64_t eid0, uint64_t eid1, uint64_t tokenValue, uint64_t remoteDstBase, uint64_t localXBase,
    uint32_t hiddenBytes, uint32_t topk, uint32_t cqeIdx)
{
    const uint32_t mask = sqDepth - 1U;
    for (uint32_t i = threadIdx.x; i < count; i += 64U) {
        const uint32_t tokenRow = static_cast<uint32_t>(flats[i]) / topk;
        const uint32_t curHead = baseHead + i;
        const uint32_t slotIdx = curHead & mask;
        const uint64_t owner = static_cast<uint64_t>((curHead & sqDepth) == 0U) << 31;
        uint64_t w0 = DirectUrmaLane::kWriteHeaderBase | DirectUrmaLane::kFlagOdrRo | owner | slotIdx;
        if (i == cqeIdx) w0 |= DirectUrmaLane::kFlagCqe;
        auto* wqe = wqes + static_cast<uint64_t>(i) * 8U;
        wqe[0] = w0;
        wqe[1] = tpToken;
        wqe[2] = eid0;
        wqe[3] = eid1;
        wqe[4] = tokenValue;
        wqe[5] = remoteDstBase + static_cast<uint64_t>(i) * hiddenBytes;
        wqe[6] = static_cast<uint64_t>(hiddenBytes);
        wqe[7] = localXBase + static_cast<uint64_t>(tokenRow) * hiddenBytes;
    }
}

// 64-thread SIMT Combine WQE builder: builds `count` (<=64) 64B Direct-WQE WRITE entries in UB
// from compact 32B span descriptors {dstOffset, srcAddr, spanBytes, 0} staged in UB.
__simt_vf__ __aicore__ __launch_bounds__(64) inline void BuildZeroReorderCombineWqeSimt(
    __ubuf__ uint64_t* wqes, __ubuf__ const uint64_t* spans, uint32_t count, uint32_t baseHead, uint32_t sqDepth,
    uint64_t tpToken, uint64_t eid0, uint64_t eid1, uint64_t tokenValue, uint64_t remoteBase, uint32_t cqeIdx)
{
    const uint32_t mask = sqDepth - 1U;
    for (uint32_t i = threadIdx.x; i < count; i += 64U) {
        const auto* sp = spans + static_cast<uint64_t>(i) * 4U;
        const uint32_t curHead = baseHead + i;
        const uint32_t slotIdx = curHead & mask;
        const uint64_t owner = static_cast<uint64_t>((curHead & sqDepth) == 0U) << 31;
        uint64_t w0 = DirectUrmaLane::kWriteHeaderBase | DirectUrmaLane::kFlagOdrRo | owner | slotIdx;
        if (i == cqeIdx) w0 |= DirectUrmaLane::kFlagCqe;
        auto* wqe = wqes + static_cast<uint64_t>(i) * 8U;
        wqe[0] = w0;
        wqe[1] = tpToken;
        wqe[2] = eid0;
        wqe[3] = eid1;
        wqe[4] = tokenValue;
        wqe[5] = remoteBase + sp[0];
        wqe[6] = sp[2];
        wqe[7] = sp[1];
    }
}

// Scalar AIV1 WQE builder fallback.
__aicore__ inline void BuildZeroPackXWqe(
    __ubuf__ uint64_t* wqes, __ubuf__ const int32_t* flats, uint32_t count, uint32_t baseHead, uint32_t sqDepth,
    uint64_t tpToken, uint64_t eid0, uint64_t eid1, uint64_t tokenValue, uint64_t remoteDstBase, uint64_t localXBase,
    uint32_t hiddenBytes, uint32_t topk, uint32_t cqeIdx)
{
    const uint32_t mask = sqDepth - 1U;
    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t tokenRow = static_cast<uint32_t>(flats[i]) / topk;
        const uint32_t curHead = baseHead + i;
        const uint32_t slotIdx = curHead & mask;
        const uint64_t owner = static_cast<uint64_t>((curHead & sqDepth) == 0U) << 31;
        uint64_t w0 = DirectUrmaLane::kWriteHeaderBase | DirectUrmaLane::kFlagOdrRo | owner | slotIdx;
        if (i == cqeIdx) w0 |= DirectUrmaLane::kFlagCqe;
        auto* wqe = wqes + static_cast<uint64_t>(i) * 8U;
        wqe[0] = w0;
        wqe[1] = tpToken;
        wqe[2] = eid0;
        wqe[3] = eid1;
        wqe[4] = tokenValue;
        wqe[5] = remoteDstBase + static_cast<uint64_t>(i) * hiddenBytes;
        wqe[6] = static_cast<uint64_t>(hiddenBytes);
        wqe[7] = localXBase + static_cast<uint64_t>(tokenRow) * hiddenBytes;
    }
}

// Scalar AIV1 Multi-SGE builder: builds ceil(count/13) Multi-SGE WRITE WQEs (each up to 13 SGEs = 4 WQEBBs)
// gathering discrete local xScale[flat[t]/topk] into contiguous peer receiveScale[remoteRow..+count].
// Caller guarantees count in [1, 32] and scaleBytes > 0 (no zero-length SGE is ever emitted).
__aicore__ inline void BuildZeroPackScaleMultiSge(
    __ubuf__ uint64_t* wqes, __ubuf__ const int32_t* flats, uint32_t count, uint32_t baseHead, uint32_t sqDepth,
    uint64_t tpTokenNoSge, uint64_t eid0, uint64_t eid1, uint64_t tokenValue, uint64_t remoteScaleBase,
    uint64_t localScaleBase, uint32_t scaleBytes, uint32_t topk, bool cqeOnLast)
{
    const uint32_t mask = sqDepth - 1U;
    const uint32_t numGroups = (count + DirectUrmaLane::kMaxSgePerWrite - 1U) / DirectUrmaLane::kMaxSgePerWrite;
    uint32_t t = 0U;
    for (uint32_t g = 0U; g < numGroups; ++g) {
        const uint32_t rem = count - t;
        const uint32_t sgeNum = rem < DirectUrmaLane::kMaxSgePerWrite ? rem : DirectUrmaLane::kMaxSgePerWrite;
        const uint32_t curHead = baseHead + g * DirectUrmaLane::kMaxSgeWriteBbs;
        const uint32_t slotIdx = curHead & mask;
        const uint64_t owner = static_cast<uint64_t>((curHead & sqDepth) == 0U) << 31;
        uint64_t w0 = DirectUrmaLane::kWriteHeaderBase | DirectUrmaLane::kFlagOdrRo | owner | slotIdx;
        if (cqeOnLast && (g + 1U == numGroups)) w0 |= DirectUrmaLane::kFlagCqe;
        auto* wqe = wqes + static_cast<uint64_t>(g) * DirectUrmaLane::kMaxSgeWriteBbs * 8U;
        wqe[0] = w0;
        wqe[1] = tpTokenNoSge | (static_cast<uint64_t>(sgeNum & 0xFFU) << 24);
        wqe[2] = eid0;
        wqe[3] = eid1;
        wqe[4] = tokenValue;
        wqe[5] = remoteScaleBase + static_cast<uint64_t>(t) * scaleBytes;
        for (uint32_t k = 0U; k < sgeNum; ++k, ++t) {
            const uint32_t tokenRow = static_cast<uint32_t>(flats[t]) / topk;
            wqe[6U + 2U * k] = static_cast<uint64_t>(scaleBytes);
            wqe[7U + 2U * k] = localScaleBase + static_cast<uint64_t>(tokenRow) * scaleBytes;
        }
        if (g + 1U == numGroups) {
            const uint32_t lastBbs = DirectUrmaLane::WriteBbCountForSges(sgeNum);
            const uint32_t maxSlots = lastBbs * 4U - 3U;
            for (uint32_t k = sgeNum; k < maxSlots; ++k) {
                wqe[6U + 2U * k] = 0ULL;
                wqe[7U + 2U * k] = 0ULL;
            }
        }
    }
}

// Builds coalesced Multi-SGE WRITE WQEs (up to 13 SGEs / 4 WQEBBs per WQE) in UB
// from flat route indices flats[0..count). Adjacent entries whose tokenRow (= flat/topk)
// are consecutive merge into a single SGE (srcAddr, runRows * rowBytes).
// Strictly never emits a zero-length SGE (runRows >= 1, rowBytes > 0).
// Returns total WQEBBs written into `wqes`.
__aicore__ inline uint32_t BuildCoalescedMultiSgeFromFlats(
    __ubuf__ uint64_t* wqes, __ubuf__ const int32_t* flats, uint32_t count, uint32_t baseHead, uint32_t sqDepth,
    uint64_t tpTokenNoSge, uint64_t eid0, uint64_t eid1, uint64_t tokenValue, uint64_t remoteDstBase,
    uint64_t localSrcBase, uint32_t rowBytes, uint32_t topk, bool cqeOnLast)
{
    if (count == 0U) return 0U;
    const uint32_t mask = sqDepth - 1U;
    uint32_t totalBbs = 0U;
    uint32_t lastWqeUbOff = 0U;
    uint32_t i = 0U;
    while (i < count) {
        const uint32_t wqeFirstRow = i;
        const uint32_t curHead = baseHead + totalBbs;
        auto* wqe = wqes + static_cast<uint64_t>(totalBbs) * 8U;
        lastWqeUbOff = totalBbs * 8U;
        uint32_t sgeNum = 0U;
        while (i < count && sgeNum < DirectUrmaLane::kMaxSgePerWrite) {
            const uint32_t tok0 = static_cast<uint32_t>(flats[i]) / topk;
            uint32_t run = 1U;
            while (i + run < count && (static_cast<uint32_t>(flats[i + run]) / topk) == tok0 + run) {
                ++run;
            }
            wqe[6U + 2U * sgeNum] = static_cast<uint64_t>(run) * rowBytes;
            wqe[7U + 2U * sgeNum] = localSrcBase + static_cast<uint64_t>(tok0) * rowBytes;
            ++sgeNum;
            i += run;
        }
        const uint32_t bbs = DirectUrmaLane::WriteBbCountForSges(sgeNum);
        const uint32_t slotIdx = curHead & mask;
        const uint64_t owner = static_cast<uint64_t>((curHead & sqDepth) == 0U) << 31;
        wqe[0] = DirectUrmaLane::kWriteHeaderBase | DirectUrmaLane::kFlagOdrRo | owner | slotIdx;
        wqe[1] = tpTokenNoSge | (static_cast<uint64_t>(sgeNum & 0xFFU) << 24);
        wqe[2] = eid0;
        wqe[3] = eid1;
        wqe[4] = tokenValue;
        wqe[5] = remoteDstBase + static_cast<uint64_t>(wqeFirstRow) * rowBytes;
        const uint32_t maxSlots = bbs * 4U - 3U;
        for (uint32_t k = sgeNum; k < maxSlots; ++k) {
            wqe[6U + 2U * k] = 0ULL;
            wqe[7U + 2U * k] = 0ULL;
        }
        totalBbs += bbs;
    }
    if (cqeOnLast && totalBbs != 0U) {
        wqes[lastWqeUbOff] |= DirectUrmaLane::kFlagCqe;
    }
    return totalBbs;
}

template <class S>
__aicore__ inline uint32_t DirectQpsPerPeer(const Arguments& a)
{
    if (a.directUrmaChannels == 0U) return 1U;
    const uint32_t q = static_cast<uint32_t>(
        asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(a.directUrmaChannels) + a.config.rank));
    if (q <= 1U) return 1U;
    return (q * CommunicationWorkers<S>() <= S::kCubeCores) ? q : 1U;
}

template <class S>
__aicore__ inline bool UseMultiQp(const Arguments& a)
{
    return DirectQpsPerPeer<S>(a) > 1U;
}

template <class S>
__aicore__ inline uint32_t ActiveCommWorkers(const Arguments& a)
{
    return DirectQpsPerPeer<S>(a) * CommunicationWorkers<S>();
}

// Each 128B ready slot holds up to 4 independent per-QP uint64 epoch flags in its
// first 32 bytes. Single-QP and mainline CV-owner publishes write all `qps` entries;
// multi-QP intra-CV splits have each QP write its own entry slot[qpIdx] with SO ordering.
__aicore__ inline bool IsCvReady(uint64_t slotAddr, uint64_t epoch, uint32_t qps)
{
    auto* p = reinterpret_cast<__gm__ uint64_t*>(slotAddr);
    for (uint32_t q = 0U; q < qps; ++q) {
        if (AscendC::ReadGmByPassDCache(p + q) != epoch) return false;
    }
    return true;
}

__aicore__ inline void DirectUrmaQuiet(const Arguments& a, uint32_t owner, uint32_t qpIdx = 0U)
{
    const uint32_t peer = PeerForOwner(a.config.rank, owner);
    if (a.directUrmaChannels != 0U) {
        DirectUrmaLane lane;
        lane.Init(a.directUrmaChannels, peer, qpIdx, a.config.world);
        lane.Drain();
    } else if (qpIdx == 0U) {
        Quiet(peer);
    }
}

// MTE publication is retained only for the invocation start/barrier handshake.
// Each (source peer, CV chunk, phase) owns a separate 128B destination slot.
// The caller supplies 32B of UB and a free event ID; no hidden TPipe/UB state
// is introduced. MTE3_S protects both publication and immediate UB reuse.
__aicore__ inline void PublishDone(__gm__ uint8_t* symmetricBase, uint64_t signalOffset, uint32_t peer,
                                   uint64_t sequence, AscendC::LocalTensor<uint64_t> signalUb,
                                   AscendC::TEventID eventId)
{
    signalUb.SetValue(0, sequence);
    signalUb.SetValue(1, 0U);
    signalUb.SetValue(2, 0U);
    signalUb.SetValue(3, 0U);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
    auto* remoteSlot = reinterpret_cast<__gm__ uint64_t*>(aclshmem_ptr(symmetricBase + signalOffset, peer));
    AscendC::GlobalTensor<uint64_t> done;
    done.SetGlobalBuffer(remoteSlot);
    done.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    AscendC::DataCopy(done, signalUb, kSignalCopyBytes / sizeof(uint64_t));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
}

// Local polling only: this is not a remote read/GET and may be used by AIC or
// AIV. ReadGmByPassDCache avoids a stale locally cached signal. Payload consumers
// must likewise use the stage's coherent/cache-bypassing input access policy.
__aicore__ inline void WaitLocalDone(__gm__ uint8_t* localSlot, uint64_t sequence)
{
    auto* value = reinterpret_cast<__gm__ uint64_t*>(localSlot);
    while (AscendC::ReadGmByPassDCache(value) != sequence) {
    }
}

// Empty peer edges may advance to the next invocation before the slow owner
// observes the old start. Accept a later start only here; CV data readiness
// still requires the exact epoch. Any nonempty edge prevents such advancement
// until its old payload has been consumed and locally reduced.
__aicore__ inline void WaitStartAtLeast(__gm__ uint8_t* localSlot, uint64_t sequence)
{
    auto* value = reinterpret_cast<__gm__ uint64_t*>(localSlot);
    while (AscendC::ReadGmByPassDCache(value) < sequence) {
    }
}

// Only one local leader enters this function AFTER joining all local workers
// and their per-peer Quiet calls. All remote reads are of this rank's own flag
// slots. Each source rank owns one cache line in every destination rank.
// sequence must increase across phases and invocations; >= tolerates a fast
// peer reaching the next barrier before a slow peer observes this barrier.
// Protect returnY reuse after reduce with a final barrier or a next-invocation
// peer handshake whose publication follows completion of every local reducer.
__aicore__ inline void RankBarrier(__gm__ uint8_t* symmetricBase, uint64_t barrierOffset, uint32_t rank,
                                   uint64_t sequence, AscendC::LocalTensor<uint64_t> signalUb,
                                   AscendC::TEventID eventId, uint32_t world = kWorldSize)
{
    for (uint32_t peer = 0; peer < world; ++peer) {
        PublishDone(symmetricBase, barrierOffset + static_cast<uint64_t>(rank) * kSignalSlotBytes, peer, sequence,
                    signalUb, eventId);
    }
    for (uint32_t peer = 0; peer < world; ++peer) {
        auto* localSlot = reinterpret_cast<__gm__ uint64_t*>(symmetricBase + barrierOffset +
                                                             static_cast<uint64_t>(peer) * kSignalSlotBytes);
        while (AscendC::ReadGmByPassDCache(localSlot) < sequence) {
        }
    }
}

}  // namespace MegaMoeUrma

namespace MegaMoeUrma {

__aicore__ inline __gm__ int32_t* LocalCompletionFlag(const Arguments& args, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(args.localFlags + static_cast<uint64_t>(index) * kFlagBytes);
}

template <class S>
__aicore__ inline uint64_t PeerPhaseSlot(const Arguments& args, uint32_t phase, uint32_t source)
{
    return args.config.barrierOffset + (static_cast<uint64_t>(phase) * S::kEp + source) * kFlagBytes;
}

// AIC completion certifies contiguous scratch, not self returnY. Communication
// owners must also finish their self-CV stores before the aggregate bypass.
__aicore__ inline void UrmaAtomicAdd(__gm__ int32_t* address, int32_t value)
{
    if constexpr (g_coreType == AscendC::AIC) {
        (void)__builtin_cce_atom_add_G_s32(address, value, 0U);
    } else {
        AscendC::AtomicAdd(address, value);
    }
}

__aicore__ inline void MarkCubeComplete(const Arguments& args)
{
    UrmaAtomicAdd(LocalCompletionFlag(args, kLocalFlagAicDone), 1);
}

__aicore__ inline void MarkReorderComplete(const Arguments& args)
{
    AscendC::AtomicAdd(LocalCompletionFlag(args, kLocalFlagReorderDone), 1);
}

// Nonblocking: call once before each Combine quiet, then poll at the tail.
// Each peer has exactly one local observer. Once counted, it never reads that
// flag again in this invocation. Outbound completion alone is NOT incoming
// completion: inspect the peer-owned slot in this rank's symmetric window.
// These observations also permit single-slot route-inbox reuse: all peers
// publish finished only after acquiring their incoming summary, even for
// empty streams. Keep the observers and final local join before returning.
template <class S>
__aicore__ inline bool ObserveIncomingCompletion(const Arguments& args, uint32_t owner, bool& peerCounted,
                                                 bool& selfCounted)
{
    using namespace AscendC;
    if (!peerCounted) {
        const uint32_t peer = PeerForOwner(args.config.rank, owner);
        auto* finished = reinterpret_cast<__gm__ uint64_t*>(args.symmetric + PeerPhaseSlot<S>(args, 1U, peer));
        // Empty peer streams can finish a later invocation before this owner
        // observes the prior one. A later finished epoch also certifies the
        // current return data; per-CV payload flags still require exact epochs.
        if (ReadGmByPassDCache(finished) >= args.config.epoch) {
            AtomicAdd(LocalCompletionFlag(args, kLocalFlagIncomingDone), 1);
            peerCounted = true;
        }
    }
    // Only owner 0 contributes self. Empty AIC/AIV1 workloads still report.
    // All remote finished flags plus AIC28 alone must NOT bypass self reads:
    // scratch can be complete while the last AIV1's self scatter is pending.
    if (owner == 0U && !selfCounted &&
        ReadGmByPassDCache(LocalCompletionFlag(args, kLocalFlagAicDone)) == static_cast<int32_t>(S::kCubeCores) &&
        ReadGmByPassDCache(LocalCompletionFlag(args, kLocalFlagReorderDone)) ==
            static_cast<int32_t>(CommunicationWorkers<S>())) {
        AtomicAdd(LocalCompletionFlag(args, kLocalFlagIncomingDone), 1);
        selfCounted = true;
    }
    return peerCounted && (owner != 0U || selfCounted);
}

// The caller has already submitted SO finished and completed its final quiet.
// Only incoming observations remain; Reduce gets no additional timer/poll work.
template <class S>
__aicore__ inline void FinishCombinePeer(const Arguments& args, uint32_t owner, bool& peerCounted, bool& selfCounted)
{
    using namespace AscendC;
    while (!ObserveIncomingCompletion<S>(args, owner, peerCounted, selfCounted)) {
        const uint64_t start = GetSystemCycle();
        while (GetSystemCycle() - start < 200U) {
        }
    }
}

}  // namespace MegaMoeUrma
