// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernel_operator.h"
#include <simt_api/asc_simt.h>
#include <simt_api/device_atomic_functions.h>
#include <simt_api/device_sync_functions.h>
#include <simt_api/device_warp_functions.h>
#include "kernels/mega_moe_urma/common/mega_moe_route_plan.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_route_views.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_timer.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_pack.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_input_quant.hpp"

// Invocation flag reset, local routes, peer route exchange and receive summary.

namespace MegaMoeUrma {
constexpr uint32_t kExpertRouteBatch = 4096U;  // preserve the E<=384 path
constexpr uint32_t kExpertWideBatch = 3072U;
constexpr uint32_t kExpertRouteStorageItems = 10U * kExpertWideBatch;
static_assert(7U * kExpertRouteBatch <= kExpertRouteStorageItems);
constexpr uint32_t kExpertRoutesPerWorker = (kExperts + 2U * kMinAic - 1U) / (2U * kMinAic);

// A worker owns complete experts. Each output slot can hold the entire input
// batch, including repeated expert IDs in one token's top-k list. Flat route
// IDs retain the top-k slot; only Pack divides by top-k to read X.
__simd_vf__ inline void CompactOwnedExpertsVF(__ubuf__ int32_t* ids, __ubuf__ int32_t* routes, __ubuf__ int32_t* counts,
                                              uint32_t valid, uint32_t flatBegin, uint32_t expertBegin,
                                              uint32_t expertCount, uint32_t outputStride)
{
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(int32_t);
    static_assert(kExpertRoutesPerWorker <= lanes);
    auto full = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<int32_t> idsReg, flat, compact, ones, totals, reduced, broadcast, packed, laneIndex;
    AscendC::Reg::RegTensor<uint32_t> zeroIndex;
    AscendC::Reg::Duplicate(ones, 1, full);
    AscendC::Reg::Duplicate(zeroIndex, 0U, full);
    AscendC::Reg::Duplicate(packed, 0, full);
    AscendC::Reg::Arange(laneIndex, 0);
    for (uint32_t e = 0; e < expertCount; ++e) {
        AscendC::Reg::Duplicate(totals, 0, full);
        auto* dst = routes + e * outputStride;
        AscendC::Reg::UnalignRegForStore tail;
        AscendC::Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
        for (uint32_t offset = 0; offset < valid; offset += lanes) {
            uint32_t remaining = valid - offset;
            auto active = AscendC::Reg::UpdateMask<int32_t>(remaining);
            AscendC::Reg::LoadAlign(idsReg, ids + offset);
            AscendC::Reg::Arange(flat, static_cast<int32_t>(flatBegin + offset));
            AscendC::Reg::MaskReg match;
            AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::EQ>(match, idsReg, static_cast<int32_t>(expertBegin + e),
                                                                  active);
            AscendC::Reg::GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(compact, flat, match);
            AscendC::Reg::StoreUnAlign(dst, compact, tail);
            AscendC::Reg::Add<int32_t, AscendC::Reg::MaskMergeMode::MERGING>(totals, totals, ones, match);
        }
        if (valid) AscendC::Reg::StoreUnAlignPost(dst, tail);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(reduced, totals, full);
        AscendC::Reg::Gather(broadcast, reduced, zeroIndex);
        AscendC::Reg::MaskReg lane;
        AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::EQ>(lane, laneIndex, static_cast<int32_t>(e), full);
        AscendC::Reg::Select(packed, broadcast, packed, lane);
    }
    AscendC::Reg::StoreAlign(counts, packed, full);
}
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
using namespace AscendC;
constexpr uint32_t kRouteInfoUb = 96U * 1024U;
struct ExpertRouteUb {
    static constexpr uint32_t ids = 0U, raw = 16U * 1024U, counts = 48U * 1024U;
    static constexpr uint32_t mask = 50U * 1024U, totals = 52U * 1024U, routes = 64U * 1024U;
    static constexpr uint32_t end = routes + kExpertRouteStorageItems * 4U;
};
static_assert(ExpertRouteUb::end <= kRequiredUbBytes);
static_assert(kRouteInfoUb + sizeof(DeviceRouteInfo) <= kRequiredUbBytes);

template <HardEvent E>
__aicore__ inline void RouteFence()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void RouteLoad(uint64_t gm, uint32_t ub, uint32_t bytes)
{
    RouteFence<HardEvent::S_MTE2>();
    GlobalTensor<uint8_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm));
    src.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> dst(TPosition::VECCALC, ub, bytes);
    DataCopyPad(dst, src, {1U, bytes, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
    RouteFence<HardEvent::MTE2_S>();
}
__aicore__ inline void RouteSave(uint64_t gm, uint32_t ub, uint32_t bytes)
{
    if (!bytes) return;
    GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm));
    dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> src(TPosition::VECCALC, ub, bytes);
    RouteFence<HardEvent::S_MTE3>();
    DataCopyPad(dst, src, {1U, bytes, 0U, 0U, 0U});
    RouteFence<HardEvent::MTE3_S>();
}
__aicore__ inline void RouteEnqueueSaveUncached(uint64_t gm, uint32_t ub, uint32_t bytes)
{
    if (!bytes) return;
    GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm));
    dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> src(TPosition::VECCALC, ub, bytes);
    DataCopyPad(dst, src, {1U, bytes, 0U, 0U, 0U});
}
// Startup-only scratch at UB offset 0 is retired before RouteOwnedExperts
// reuses it. Assign whole 128B slots so AIV workers never share a cache line.
// All resets read the same immutable zero UB[0..4096) and write disjoint GM
// regions, so caller brackets all ResetFlagRegion calls with one single MTE3 fence.
template <class S>
__aicore__ inline void ResetFlagRegion(uint64_t address, uint64_t bytes, uint32_t worker)
{
    const uint64_t slots = bytes / kFlagBytes;
    uint64_t offset = (slots * worker / S::kVectorCores) * kFlagBytes;
    const uint64_t end = (slots * (worker + 1U) / S::kVectorCores) * kFlagBytes;
    while (offset < end) {
        const uint32_t size = static_cast<uint32_t>(end - offset < 4096U ? end - offset : 4096U);
        RouteEnqueueSaveUncached(address + offset, 0U, size);
        offset += size;
    }
}

template <class S>
__aicore__ inline void ResetInvocationFlags(const Arguments& a, uint32_t worker)
{
    LocalTensor<int32_t> zeros(TPosition::VECCALC, 0U, 1024U);
    Duplicate<int32_t>(zeros, 0, 1024U);
    RouteFence<HardEvent::V_MTE3>();
    const auto& c = a.config;
    const uint64_t chunks = uint64_t(S::kEp) * c.maxPeerChunks;
    const uint64_t groups = RouteGroupCapacity(uint64_t(S::kEp) * S::kSourceRowCapacity, S::kLocalExperts);
    // Match the Host allocation's minimum size, including its unused padding.
    const uint64_t groupBytes = groups * kFlagBytes < 512U ? 512U : groups * kFlagBytes;
    ResetFlagRegion<S>(a.symmetric + c.dispatchReadyOffset, chunks * kFlagBytes, worker);
    ResetFlagRegion<S>(a.symmetric + c.combineReadyOffset, chunks * kFlagBytes, worker);
    ResetFlagRegion<S>(a.symmetric + c.barrierOffset + uint64_t(S::kEp) * kFlagBytes, uint64_t(S::kEp) * kFlagBytes,
                       worker);
    ResetFlagRegion<S>(a.inputScaleDone, groupBytes, worker);
    ResetFlagRegion<S>(a.activationDone, groupBytes, worker);
    ResetFlagRegion<S>(a.gmm2Done, groupBytes, worker);
    if (a.gmm2SlotFree != 0U && a.gmm2RingCvs != 0U) {
        ResetFlagRegion<S>(a.gmm2SlotFree, uint64_t(kWorld) * uint64_t(a.gmm2RingCvs) * kFlagBytes, worker);
    }
    if (a.directUrmaChannels != 0U && a.directUrmaEpoch != 0U) {
        ResetFlagRegion<S>(a.directUrmaEpoch, uint64_t(S::kCubeCores) * 8ULL * kFlagBytes, worker);
    }
    ResetFlagRegion<S>(a.gmmIssued, S::kCubeCores * kFlagBytes, worker);
    ResetFlagRegion<S>(a.localFlags, 32U * kFlagBytes, worker);
    if (a.sharedExperts) {
        ResetFlagRegion<S>(a.localFlags + kLocalFlagSharedL1Released * kFlagBytes,
                           (SharedLocalFlagCount(S::kCubeCores) - kLocalFlagSharedL1Released) * kFlagBytes, worker);
    }
    ResetFlagRegion<S>(a.packReady, chunks * kFlagBytes, worker);
    if (a.sharedExperts) {
        const uint64_t maxTokens = S::kSourceRowCapacity / S::kTopK;
        const uint64_t sharedGroups = (maxTokens + 255U) / 256U;
        const uint64_t sharedM128Groups = (maxTokens + 127U) / 128U;
        const uint64_t tileBytes = sharedM128Groups * (a.sharedIntermediate / 256U) * kFlagBytes;
        const uint64_t activationBytes = sharedGroups * kFlagBytes;
        const uint64_t sharedFlagBytes = activationBytes < 512U ? 512U : activationBytes;
        ResetFlagRegion<S>(a.sharedGmm1Done, tileBytes < 512U ? 512U : tileBytes, worker);
        ResetFlagRegion<S>(a.sharedActivationDone, sharedFlagBytes, worker);
        // Reuse the head of sharedRoutedOutput as per-group SharedGmm2 completion flags for fused Reduce+SharedAdd.
        ResetFlagRegion<S>(a.sharedRoutedOutput, sharedFlagBytes, worker);
    }
    // Drain all pipelined MTE3 flag resets before RouteOwnedExperts reuses UB[0..4096].
    RouteFence<HardEvent::MTE3_S>();
    RouteFence<HardEvent::MTE3_MTE2>();
    RouteFence<HardEvent::V_MTE2>();
    RouteFence<HardEvent::V_S>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // RouteSave drains each MTE3 write. The existing first route SyncAll joins
    // every reset worker before any Start, route-ready or compute publication.
    // Persistent Start and route epoch slots deliberately remain untouched.
}

// Caller provides one S_MTE3 edge before the batch and one MTE3_S edge after
// it. Every UB source remains immutable until that final completion edge.
__aicore__ inline void RouteEnqueueSave(uint64_t gm, uint32_t ub, uint32_t bytes)
{
    if (bytes == 0U) return;
    GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm));
    LocalTensor<uint8_t> src(TPosition::VECCALC, ub, bytes);
    DataCopyPad(dst, src, {1U, bytes, 0U, 0U, 0U});
}
// Descriptor writes are contiguous metadata, never scalar token payload I/O.
// Each array has one writer; flush complete cache lines before the local join.
template <class T>
__aicore__ inline void RouteStore(uint64_t address, uint32_t index, const T& value)
{
    auto* dst = reinterpret_cast<__gm__ uint32_t*>(address + uint64_t(index) * sizeof(T));
    const auto* src = reinterpret_cast<const uint32_t*>(&value);
    for (uint32_t i = 0; i < sizeof(T) / 4U; ++i) dst[i] = src[i];
}
__aicore__ inline void RouteFlush(uint64_t address, uint64_t bytes)
{
    if (bytes == 0U) return;
    if (bytes >= 512U) {
        GlobalTensor<uint32_t> dummy;
        dummy.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(address));
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(dummy);
        return;
    }
    constexpr uint64_t lineBytes = 64U;
    for (uint64_t p = address & ~(lineBytes - 1U); p < address + bytes; p += lineBytes) {
        GlobalTensor<uint32_t> line;
        line.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p));
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(line);
    }
}
// Compile has already copied the inbox into RouteInfo before constructing
// this writer. The low 40KiB is dead scratch until emit; RouteInfo at 96KiB
// and the live CSR at 128KiB+ are untouched.
struct RouteDescriptorUb {
    static constexpr uint32_t stride = 4096U;
    // 3840 is divisible by 32 and every ordinary descriptor size (4/8/24/40).
    // Flushes never split a typed record, and every full DMA is 32B aligned.
    static constexpr uint32_t batchBytes = 3840U;
    // PackChunk x16 + PackRows = one 648B PackRound. Four complete rounds are
    // 2592B, divisible by 32; the mixed 40B/8B append stream cannot overflow.
    static constexpr uint32_t packBatchBytes = 4U * sizeof(PackRound);
    static constexpr uint32_t end = 10U * stride;
};
static_assert(RouteDescriptorUb::batchBytes % 32U == 0U);
static_assert(RouteDescriptorUb::batchBytes % sizeof(Fragment) == 0U);
static_assert(RouteDescriptorUb::batchBytes % sizeof(RowSegment) == 0U);
static_assert(RouteDescriptorUb::batchBytes % sizeof(Chunk) == 0U);
static_assert(RouteDescriptorUb::batchBytes % sizeof(ComputeBatch) == 0U);
static_assert(RouteDescriptorUb::batchBytes % sizeof(ComputeBatchTask) == 0U);
static_assert(RouteDescriptorUb::packBatchBytes % 32U == 0U);
static_assert(RouteDescriptorUb::packBatchBytes <= RouteDescriptorUb::stride);
static_assert(RouteDescriptorUb::end <= kRouteInfoUb);
#if MEGAMOE_URMA_ROUTE_REORDER
static_assert(RouteDescriptorUb::batchBytes % sizeof(PeerReorderSpan) == 0U);
static_assert(RouteDescriptorUb::batchBytes % sizeof(PeerReorderRange) == 0U);
#endif

template <uint32_t UbOffset, uint32_t CapacityBytes = RouteDescriptorUb::batchBytes>
class RouteDescriptorDmaStream {
public:
    __aicore__ explicit RouteDescriptorDmaStream(uint64_t address) : address_(address) {}

    // CompileDeviceRoutes writes each table in increasing, contiguous byte
    // order. Keep the supplied offset for a buffer's first record; no hidden
    // producer-side read, atomic append, lookup or descriptor reorder.
    template <class T>
    __aicore__ inline void Append(uint64_t byteOffset, const T& value)
    {
        static_assert(sizeof(T) % sizeof(uint32_t) == 0U);
        static_assert(UbOffset % 32U == 0U && CapacityBytes % 32U == 0U);
        if (usedBytes_ == 0U) firstByte_ = byteOffset;
        LocalTensor<uint32_t> buffer(TPosition::VECCALC, UbOffset, CapacityBytes / 4U);
        const auto* words = reinterpret_cast<const uint32_t*>(&value);
        for (uint32_t word = 0U; word < sizeof(T) / 4U; ++word) buffer.SetValue(usedBytes_ / 4U + word, words[word]);
        usedBytes_ += sizeof(T);
        if (usedBytes_ == CapacityBytes) Flush();
    }

    __aicore__ inline void Flush()
    {
        if (usedBytes_ == 0U) return;
        // RouteSave does S_MTE3 -> DataCopyPad -> MTE3_S. The buffer is only
        // reused after that completion edge; at most one DMA is outstanding.
        RouteSave(address_ + firstByte_, UbOffset, usedBytes_);
        usedBytes_ = 0U;
    }

private:
    uint64_t address_;
    uint64_t firstByte_ = 0U;
    uint32_t usedBytes_ = 0U;
};

// Prefix data becomes immutable after the final local join. Invalidating at
// entry avoids retaining last launch's summary in consumers' scalar caches.
__aicore__ inline void InvalidateRouteSummary(const Arguments& a)
{
    RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
}

__aicore__ inline void RoutePublishDynamicConfig(const Arguments& a)
{
    const auto& c = a.config;
    auto* dst = reinterpret_cast<__gm__ uint64_t*>(a.routeConfig);
    AscendC::WriteGmByPassDCache(dst + 0U, uint64_t(c.fragmentCount) | (uint64_t(c.computeTaskCount) << 32U));
    AscendC::WriteGmByPassDCache(dst + 1U, uint64_t(c.packRoundCount) | (uint64_t(c.sendChunkCount) << 32U));
    AscendC::WriteGmByPassDCache(dst + 2U, uint64_t(c.recvChunkCount) | (uint64_t(c.receiveRows) << 32U));
    AscendC::WriteGmByPassDCache(dst + 3U, uint64_t(c.gmm1Tiles) | (uint64_t(c.gmm2Tiles) << 32U));
    AscendC::WriteGmByPassDCache(dst + 4U, uint64_t(c.selfSendRow) | (uint64_t(c.selfRows) << 32U));
    AscendC::WriteGmByPassDCache(dst + 5U, c.selfRecvRow);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

template <class S>
__aicore__ inline void RouteOwnedExperts(const Arguments& a, uint32_t worker)
{
    const uint32_t experts = S::kExperts;
    const uint32_t each = experts / S::kVectorCores, extra = experts % S::kVectorCores;
    const uint32_t first = worker * each + (worker < extra ? worker : extra);
    const uint32_t owned = each + (worker < extra ? 1U : 0U);
    if (owned == 0U) return;  // empty owners still participate in the enclosing joins
    const uint32_t total = a.config.bs * S::kTopK;
    const uint32_t batchItems =
        owned <= 7U ? kExpertRouteBatch
                    : (owned <= 10U ? kExpertWideBatch : (kExpertRouteStorageItems / owned / 64U) * 64U);
    LocalTensor<int32_t> ids(TPosition::VECCALC, ExpertRouteUb::ids, kExpertRouteBatch);
    LocalTensor<int32_t> routes(TPosition::VECCALC, ExpertRouteUb::routes, kExpertRouteStorageItems);
    LocalTensor<uint32_t> counts(TPosition::VECCALC, ExpertRouteUb::counts, 64U);
    LocalTensor<uint32_t> totals(TPosition::VECCALC, ExpertRouteUb::totals, kExpertRoutesPerWorker);
    for (uint32_t e = 0; e < owned; ++e) totals.SetValue(e, 0U);
    for (uint32_t start = 0; start < total; start += batchItems) {
        const uint32_t valid = RouteMin(batchItems, total - start);
        if (a.topkIdBytes == 4U)
            RouteLoad(a.topkIds + uint64_t(start) * 4U, ExpertRouteUb::ids, valid * 4U);
        else {
            RouteLoad(a.topkIds + uint64_t(start) * 8U, ExpertRouteUb::raw, valid * 8U);
            LocalTensor<int32_t> raw(TPosition::VECCALC, ExpertRouteUb::raw, 2U * kExpertRouteBatch);
            LocalTensor<uint32_t> mask(TPosition::VECCALC, ExpertRouteUb::mask, kExpertRouteBatch / 16U);
            for (uint32_t i = 0; i < (2U * valid + 31U) / 32U; ++i) mask.SetValue(i, 0x55555555U);
            RouteFence<HardEvent::S_V>();
            uint64_t selected = 0U;
            GatherMask(ids, raw, mask, true, 2U * valid, {1, 1, 0, 0}, selected);
            RouteFence<HardEvent::V_S>();
        }
        RouteFence<HardEvent::S_V>();
        asc_vf_call<CompactOwnedExpertsVF>(reinterpret_cast<__ubuf__ int32_t*>(ids.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ int32_t*>(routes.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ int32_t*>(counts.GetPhyAddr()), valid, start,
                                           first, owned, batchItems);
        RouteFence<HardEvent::V_S>();
        RouteFence<HardEvent::S_MTE3>();
        for (uint32_t e = 0; e < owned; ++e) {
            const uint32_t n = counts.GetValue(e), written = totals.GetValue(e);
            RouteEnqueueSave(a.expertRoutes + (uint64_t(first + e) * S::kSourceRowCapacity + written) * 4U,
                             ExpertRouteUb::routes + e * batchItems * 4U, n * 4U);
            totals.SetValue(e, written + n);
        }
        // All bucket sources stay untouched until this one batch completion.
        RouteFence<HardEvent::MTE3_S>();
    }
    // Different owners may share a GM line: publish exact ranges with MTE,
    // never scalar cached writes or per-line DCCI from concurrent writers.
    RouteSave(a.routeHistogram + uint64_t(first) * 4U, ExpertRouteUb::totals, owned * 4U);
}

template <class S>
__aicore__ inline void RouteExpertPrefix(const Arguments& a)
{
    const uint32_t experts = S::kExperts;
    RouteLoad(a.routeHistogram, 0U, experts * 4U);
    LocalTensor<uint32_t> counts(TPosition::VECCALC, 0U, experts);
    LocalTensor<uint64_t> exportCounts(TPosition::VECCALC, 8192U, experts);
    LocalTensor<uint64_t> exportOffsets(TPosition::VECCALC, 24576U, experts + 1U);
    auto* r = reinterpret_cast<__ubuf__ DeviceRouteInfo*>(static_cast<uint64_t>(kRouteInfoUb));
    uint32_t total = 0U;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t n = counts.GetValue(e);
        r->outgoing[e] = total;
        exportOffsets.SetValue(e, uint64_t(total));
        exportCounts.SetValue(e, uint64_t(n));
        total += n;
    }
    r->outgoing[experts] = total;
    exportOffsets.SetValue(experts, uint64_t(total));
    RouteFence<HardEvent::S_MTE3>();
    RouteEnqueueSaveUncached(a.routeCounts, 8192U, experts * 8U);
    RouteEnqueueSaveUncached(a.routeOffsets, 24576U, (experts + 1U) * 8U);
    RouteEnqueueSaveUncached(a.routeInfo, kRouteInfoUb, (experts + 1U) * 4U);
    RouteFence<HardEvent::MTE3_S>();
}

template <class S>
__aicore__ inline void RouteExchange(const Arguments& a, uint32_t worker)
{
    if (worker >= S::kEp) return;
    const uint32_t le = S::kLocalExperts;
    // The leader may build RouteInfo while a slower local sender is still
    // publishing. Read the immutable, separately stored outgoing prefix here;
    // no sender races a DMA overwrite of the shared RouteInfo snapshot.
    RouteLoad(a.routeOffsets + uint64_t(worker) * le * 8U, 2048U, (le + 1U) * 8U);
    LocalTensor<uint64_t> prefix(TPosition::VECCALC, 2048U, le + 1U);
    const uint32_t base = static_cast<uint32_t>(prefix.GetValue(0U));
    LocalTensor<uint64_t> ret(TPosition::VECCALC, 0U, 4U);
    ret.SetValue(0, base);
    LocalTensor<uint32_t> counts(TPosition::VECCALC, 8U, le + 1U);
    for (uint32_t e = 0; e <= le; ++e) counts.SetValue(e, static_cast<uint32_t>(prefix.GetValue(e)) - base);
    auto* sym = reinterpret_cast<__gm__ uint8_t*>(a.symmetric);
    const uint64_t target = reinterpret_cast<uint64_t>(
        aclshmem_ptr(sym + a.config.routeInboxOffset + uint64_t(a.config.rank) * kRouteMailboxBytes, worker));
    RouteSave(target, 0U, 8U + (le + 1U) * 4U);
    LocalTensor<uint64_t> flag(TPosition::VECCALC, 1024U, 4U);
    // RouteSave has completed the payload MTE before publishing its exact
    // epoch into the single ready slot. Do not use an additive SO flag.
    PublishDone(sym, a.config.routeReadyOffset + uint64_t(a.config.rank) * kFlagBytes, worker, a.config.epoch, flag,
                EVENT_ID0);
}

// The small stage order remains explicit to preserve the existing lookahead
// and EP4 wave12 policies. Per-row and per-CV descriptors are not generated.
struct RouteScheduleOutput {
    RouteDescriptorDmaStream<0U> batches;
    RouteDescriptorDmaStream<4096U> tasks;
    __aicore__ explicit RouteScheduleOutput(const Arguments& a) : batches(a.computeBatches), tasks(a.computeTasks) {}
    __aicore__ inline void Batch(uint32_t i, const ComputeBatch& x)
    {
        batches.Append(uint64_t(i) * sizeof(x), x);
    }
    __aicore__ inline void Task(uint32_t i, const ComputeBatchTask& x)
    {
        tasks.Append(uint64_t(i) * sizeof(x), x);
    }
    __aicore__ inline void Finish()
    {
        batches.Flush();
        tasks.Flush();
    }
};

template <class S>
__aicore__ inline void RouteSummary(Arguments& a)
{
    RouteLoad(a.routeInfo, kRouteInfoUb, (S::kExperts + 1U) * 4U);
    RouteLoad(a.symmetric + a.config.routeInboxOffset, 0U, S::kEp * kRouteMailboxBytes);
    auto* r = reinterpret_cast<__ubuf__ DeviceRouteInfo*>(static_cast<uint64_t>(kRouteInfoUb));
    LocalTensor<uint32_t> inbox(TPosition::VECCALC, 0U, S::kEp * kRouteMailboxBytes / 4U);
    for (uint32_t s = 0; s < S::kEp; ++s) {
        const uint32_t at = s * kRouteMailboxBytes / 4U;
        r->returnBase[s] = uint64_t(inbox.GetValue(at)) | (uint64_t(inbox.GetValue(at + 1U)) << 32U);
        for (uint32_t e = 0; e <= S::kLocalExperts; ++e) r->incoming[s][e] = inbox.GetValue(at + 2U + e);
    }
    const bool wave12 = (S::kEp == 4U && a.sharedExperts != 0U) || WaveScheduleActive<S>(a);
    const uint32_t waveGroups = WaveScheduleActive<S>(a) ? ResolveWaveGroups<S>(a) : 12U;
    BuildRouteSummary<S>(a.config, *r, wave12, waveGroups);
    // There is no materialized Segment/Link table in this protocol.
    a.config.routeSegmentCount = 0U;
    a.config.routeLinkCount = 0U;
    // Never rewrite the prefix/cache lines used by concurrent Pack/Dispatch.
    constexpr uint32_t receiveOffset = offsetof(DeviceRouteInfo, incoming);
    RouteSave(a.routeInfo + receiveOffset, kRouteInfoUb + receiveOffset, sizeof(DeviceRouteInfo) - receiveOffset);
    RouteScheduleOutput out(a);
    EmitRouteTasks<S>(a.config, *r, out, wave12, waveGroups);
    out.Finish();
    RoutePublishDynamicConfig(a);
}

__aicore__ inline void RouteReloadConfig(Arguments& a)
{
    auto& c = a.config;
    auto* src = reinterpret_cast<__gm__ uint64_t*>(a.routeConfig);
    const uint64_t w0 = AscendC::ReadGmByPassDCache(src + 0U);
    const uint64_t w1 = AscendC::ReadGmByPassDCache(src + 1U);
    const uint64_t w2 = AscendC::ReadGmByPassDCache(src + 2U);
    const uint64_t w3 = AscendC::ReadGmByPassDCache(src + 3U);
    const uint64_t w4 = AscendC::ReadGmByPassDCache(src + 4U);
    const uint64_t w5 = AscendC::ReadGmByPassDCache(src + 5U);
    c.fragmentCount = static_cast<uint32_t>(w0);
    c.computeTaskCount = static_cast<uint32_t>(w0 >> 32U);
    c.packRoundCount = static_cast<uint32_t>(w1);
    c.sendChunkCount = static_cast<uint32_t>(w1 >> 32U);
    c.recvChunkCount = static_cast<uint32_t>(w2);
    c.receiveRows = static_cast<uint32_t>(w2 >> 32U);
    c.gmm1Tiles = static_cast<uint32_t>(w3);
    c.gmm2Tiles = static_cast<uint32_t>(w3 >> 32U);
    c.selfSendRow = static_cast<uint32_t>(w4);
    c.selfRows = static_cast<uint32_t>(w4 >> 32U);
    c.selfRecvRow = w5;
    c.routeSegmentCount = 0U;
    c.routeLinkCount = 0U;
}

// Only local counts are required to issue Pack/Dispatch, including self rows.
// Keep these values in each engine's Arguments until it acquires the receive
// summary. RouteConfig GM is published only once, by the summary owner.
template <class S>
__aicore__ inline void RouteLocalConfig(Arguments& a)
{
    // Single ENTIRE_DATA_CACHE invalidate covers outgoing (just DMA-published) AND
    // pre-cleans [incoming..end) + computeBatches/Tasks before RouteSummary writes them.
    RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
    const auto* info = RouteInfo(a);
    a.config.packRoundCount = 0U;
    a.config.sendChunkCount = 0U;
    for (uint32_t peer = 0; peer < S::kEp; ++peer) {
        const uint32_t begin = peer * S::kLocalExperts;
        const uint32_t rows = info->outgoing[begin + S::kLocalExperts] - info->outgoing[begin];
        const uint32_t cvs = (rows + a.config.cvRows - 1U) / a.config.cvRows;
        a.config.packRoundCount = RouteMax(a.config.packRoundCount, cvs);
        a.config.sendChunkCount += cvs;
    }
    const uint32_t own = a.config.rank * S::kLocalExperts;
    a.config.selfSendRow = info->outgoing[own];
    a.config.selfRows = info->outgoing[own + S::kLocalExperts] - info->outgoing[own];
    a.config.selfRecvRow = uint64_t(a.config.rank) * S::kSourceRowCapacity;
    a.config.fragmentCount = a.config.recvChunkCount = a.config.computeTaskCount = 0U;
    a.config.receiveRows = a.config.gmm1Tiles = a.config.gmm2Tiles = 0U;
}

template <class S>
__aicore__ inline void WaitAivResetDone(const Arguments& a)
{
    auto* f = reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 1U * kFlagBytes);
    while (AscendC::ReadGmByPassDCache(f) < static_cast<int32_t>(S::kVectorCores)) {
        const uint64_t tick = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - tick < 64U) {
        }
    }
}

// ============================================================================
// SIMT RoutePrepare & RouteSummary (DeepGEMM-Ascend style __simt_vf__ routing)
// Single caller-provided UB base pointer -> zero static SIMT UB & zero stack spill.
// Zero spin-wait loops inside __simt_vf__ (all barriers/waits stay in scalar AIV).
// ============================================================================
constexpr uint32_t kRouteSimtThreads = 256U;
struct RouteSimtUb {
    // RoutePrepare scratch (< 32 KiB)
    static constexpr uint32_t counts = 0U;            // 128 x uint32 (512 B)
    static constexpr uint32_t outgoing = 4096U;       // (kExperts+1) x uint32 (<= 8200 B)
    static constexpr uint32_t warpSums = 16384U;      // 32 x uint32 (128 B)
    static constexpr uint32_t prepArgs = 20480U;      // RoutePrepareSimtArgs (<= 512 B)
    static constexpr uint32_t mailbox = 24576U;       // 8 + (kMaxLocalExperts+1)*4 (<= 524 B)
    static constexpr uint32_t signal = 28672U;        // 32 B PublishDone signal buffer
    // RouteSummary scratch (< 64 KiB)
    static constexpr uint32_t sumIncoming = 0U;       // kWorld * (kMaxLocalExperts+1) x uint32 (8256 B)
    static constexpr uint32_t sumRows = 16384U;       // kMaxLocalExperts x uint32 (512 B)
    static constexpr uint32_t sumGroups = 17408U;     // kMaxLocalExperts x uint32 (512 B)
    static constexpr uint32_t sumGroupBase = 18432U;  // (kMaxLocalExperts+1) x uint32 (516 B)
    static constexpr uint32_t sumWarpSums = 20480U;   // 32 x uint32 (128 B)
    static constexpr uint32_t sumArgs = 21504U;       // RouteSummarySimtArgs (<= 512 B)
    static constexpr uint32_t sumBatchCnt = 24576U;   // <= 8320 x uint32 (<= 33280 B)
};
static_assert(RouteSimtUb::sumBatchCnt + 8320U * sizeof(uint32_t) <= kRequiredUbBytes);

struct RoutePrepareSimtArgs {
    uint64_t topkIds;
    uint64_t expertRoutes;
    uint64_t order;
    uint64_t reduceIndex;
    uint64_t routeHistogram;
    uint64_t routeInfo;
    uint64_t inputScaleDone;
    uint64_t activationDone;
    uint64_t gmm2Done;
    uint64_t gmm2SlotFree;
    uint64_t gmmIssued;
    uint64_t localFlags;
    uint64_t packReady;
    uint64_t sharedGmm1Done;
    uint64_t sharedActivationDone;
    uint64_t sharedRoutedOutput;
    uint32_t worker;
    uint32_t bs;
    uint32_t topkIdBytes;
    uint32_t maxPeerChunks;
    uint32_t gmm2RingCvs;
    uint32_t sharedExperts;
    uint32_t sharedIntermediate;
    uint32_t pad;
};

struct RouteSummarySimtArgs {
    uint64_t symmetric;
    uint64_t routeInboxOffset;
    uint64_t routeInfo;
    uint64_t routeConfig;
    uint64_t expertCountsOutput;
    uint64_t computeBatches;
    uint64_t computeTasks;
    uint64_t localFlags;
    uint32_t rank;
    uint32_t cvRows;
    uint32_t gmm1AheadMGroups;
    uint32_t wave12;
    uint32_t waveGroups;
    uint32_t pad;
};

__simt_callee__ __aicore__ inline uint32_t SimtWarpPrefixSum(uint32_t value, uint32_t lane)
{
    // Avoid unrolling inside outer loops: hoisting 5 lane>=delta predicates exhausts
    // the 7-predicate SIMT register file and triggers P2R -> STK.NMFV warp stack spills.
#pragma clang loop unroll(disable)
    for (uint32_t delta = 1U; delta < 32U; delta <<= 1U) {
        const uint32_t prev = asc_shfl_up(value, delta);
        if (lane >= delta) value += prev;
    }
    return value;
}

__simt_callee__ __aicore__ inline uint32_t SimtWarpPrefixMax(uint32_t value, uint32_t lane)
{
#pragma clang loop unroll(disable)
    for (uint32_t delta = 1U; delta < 32U; delta <<= 1U) {
        const uint32_t prev = asc_shfl_up(value, delta);
        if (lane >= delta && prev > value) value = prev;
    }
    return value;
}

__simt_callee__ __aicore__ inline void SimtZeroFlagSlots(uint64_t base, uint64_t slots, uint32_t globalTid,
                                                         uint32_t globalStride)
{
    for (uint64_t s = globalTid; s < slots; s += globalStride) {
        asc_stcg(reinterpret_cast<__gm__ uint64_t*>(base + s * kFlagBytes), 0ULL);
    }
}

template <class S>
__simt_vf__ __aicore__ __launch_bounds__(kRouteSimtThreads) inline void SimtRoutePreparePart1VF(
    __ubuf__ uint8_t* ubBase)
{
    const uint32_t tid = threadIdx.x;
    const auto* p = reinterpret_cast<const __ubuf__ RoutePrepareSimtArgs*>(ubBase + RouteSimtUb::prepArgs);
    auto* ubCounts = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::counts);
    const uint32_t worker = p->worker;
    const uint32_t globalTid = worker * kRouteSimtThreads + tid;
    const uint32_t globalStride = S::kVectorCores * kRouteSimtThreads;

    // 1. Reset all local GM flag slots (offset 0 of each 128B slot) in parallel across 16384 SIMT threads.
    {
        const uint64_t chunks = static_cast<uint64_t>(S::kEp) * p->maxPeerChunks;
        const uint64_t groups =
            (static_cast<uint64_t>(S::kEp) * S::kSourceRowCapacity + 255ULL) / 256ULL + S::kLocalExperts;
        const uint64_t groupSlots = groups < 4U ? 4U : groups;
        SimtZeroFlagSlots(p->inputScaleDone, groupSlots, globalTid, globalStride);
        SimtZeroFlagSlots(p->activationDone, groupSlots, globalTid, globalStride);
        SimtZeroFlagSlots(p->gmm2Done, groupSlots, globalTid, globalStride);
        if (p->gmm2SlotFree != 0ULL && p->gmm2RingCvs != 0U) {
            SimtZeroFlagSlots(p->gmm2SlotFree, static_cast<uint64_t>(kWorld) * p->gmm2RingCvs, globalTid, globalStride);
        }
        SimtZeroFlagSlots(p->gmmIssued, S::kCubeCores, globalTid, globalStride);
        SimtZeroFlagSlots(p->localFlags, 32U, globalTid, globalStride);
        if (p->sharedExperts != 0U) {
            SimtZeroFlagSlots(p->localFlags + kLocalFlagSharedL1Released * kFlagBytes, 2ULL * S::kCubeCores, globalTid,
                              globalStride);
        }
        SimtZeroFlagSlots(p->packReady, chunks, globalTid, globalStride);
        if (p->sharedExperts != 0U) {
            const uint64_t maxTokens = S::kSourceRowCapacity / S::kTopK;
            const uint64_t sharedGroups = (maxTokens + 255U) / 256U;
            const uint64_t sharedM128Groups = (maxTokens + 127U) / 128U;
            const uint64_t tileSlots = sharedM128Groups * (p->sharedIntermediate / 256U);
            const uint64_t actSlots = sharedGroups < 4U ? 4U : sharedGroups;
            SimtZeroFlagSlots(p->sharedGmm1Done, tileSlots < 4U ? 4U : tileSlots, globalTid, globalStride);
            SimtZeroFlagSlots(p->sharedActivationDone, actSlots, globalTid, globalStride);
            SimtZeroFlagSlots(p->sharedRoutedOutput, actSlots, globalTid, globalStride);
        }
    }

    // 2. Single-pass SIMT RouteOwnedExperts: scan topkIds once, atomic-count in UB, scatter into expertRoutes.
    const uint32_t experts = S::kExperts;
    const uint32_t each = experts / S::kVectorCores;
    const uint32_t extra = experts % S::kVectorCores;
    const uint32_t first = worker * each + (worker < extra ? worker : extra);
    const uint32_t owned = each + (worker < extra ? 1U : 0U);
    if (tid < owned) ubCounts[tid] = 0U;
    asc_syncthreads();

    if (owned > 0U) {
        const uint32_t total = p->bs * S::kTopK;
        auto* routesDst = reinterpret_cast<__gm__ int32_t*>(p->expertRoutes);
        if (p->topkIdBytes == 4U) {
            auto* ids = reinterpret_cast<__gm__ int32_t*>(p->topkIds);
            for (uint32_t flat = tid; flat < total; flat += kRouteSimtThreads) {
                const uint32_t e = static_cast<uint32_t>(asc_ldcg(ids + flat));
                if (e >= first && e < first + owned) {
                    const uint32_t slot = asc_atomic_add(ubCounts + (e - first), 1U);
                    asc_stcg(routesDst + static_cast<uint64_t>(e) * S::kSourceRowCapacity + slot,
                             static_cast<int32_t>(flat));
                }
            }
        } else {
            auto* ids = reinterpret_cast<__gm__ int64_t*>(p->topkIds);
            const int64_t firstI64 = static_cast<int64_t>(first);
            const int64_t endI64 = static_cast<int64_t>(first + owned);
            for (uint32_t flat = tid; flat < total; flat += kRouteSimtThreads) {
                const int64_t raw = asc_ldcg(ids + flat);
                if (raw >= firstI64 && raw < endI64) {
                    const uint32_t e = static_cast<uint32_t>(raw);
                    const uint32_t slot = asc_atomic_add(ubCounts + (e - first), 1U);
                    asc_stcg(routesDst + static_cast<uint64_t>(e) * S::kSourceRowCapacity + slot,
                             static_cast<int32_t>(flat));
                }
            }
        }
        asc_syncthreads();
        if (tid < owned) {
            asc_stcg(reinterpret_cast<__gm__ uint32_t*>(p->routeHistogram) + first + tid, ubCounts[tid]);
        }
    }
    asc_threadfence();
    asc_syncthreads();
}

template <class S>
__simt_vf__ __aicore__ __launch_bounds__(kRouteSimtThreads) inline void SimtRoutePreparePart2VF(
    __ubuf__ uint8_t* ubBase)
{
    const uint32_t tid = threadIdx.x;
    const auto* p = reinterpret_cast<const __ubuf__ RoutePrepareSimtArgs*>(ubBase + RouteSimtUb::prepArgs);
    auto* ubOutgoing = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::outgoing);
    auto* ubWarpSums = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::warpSums);

    // 1. Parallel 256-thread exclusive prefix sum of routeHistogram[0..S::kExperts) into ubOutgoing[0..S::kExperts].
    {
        const uint32_t warp = tid >> 5U;
        const uint32_t lane = tid & 31U;
        auto* hist = reinterpret_cast<__gm__ uint32_t*>(p->routeHistogram);
        uint32_t carry = 0U;
        for (uint32_t base = 0U; base < S::kExperts; base += kRouteSimtThreads) {
            const uint32_t idx = base + tid;
            const uint32_t val = (idx < S::kExperts) ? asc_ldcg(hist + idx) : 0U;
            const uint32_t warpInc = SimtWarpPrefixSum(val, lane);
            if (lane == 31U) ubWarpSums[warp] = warpInc;
            asc_syncthreads();
            if (warp == 0U) {
                const uint32_t wv = (lane < 8U) ? ubWarpSums[lane] : 0U;
                const uint32_t wi = SimtWarpPrefixSum(wv, lane);
                if (lane < 8U) ubWarpSums[lane] = wi - wv;
                if (lane == 7U) ubWarpSums[8] = wi;
            }
            asc_syncthreads();
            if (idx < S::kExperts) {
                ubOutgoing[idx] = carry + ubWarpSums[warp] + (warpInc - val);
            }
            carry += ubWarpSums[8];
            asc_syncthreads();
        }
        if (tid == 0U) ubOutgoing[S::kExperts] = carry;
        asc_syncthreads();
    }

    const uint32_t worker = p->worker;

    // 2. Worker 0 publishes routeInfo->outgoing[0..S::kExperts] into shared L2.
    if (worker == 0U) {
        auto* info = reinterpret_cast<__gm__ DeviceRouteInfo*>(p->routeInfo);
        for (uint32_t i = tid; i <= S::kExperts; i += kRouteSimtThreads) {
            asc_stcg(&info->outgoing[i], ubOutgoing[i]);
        }
    }

    // 3. All 64 AIVs compact owned experts into contiguous 1D args.order[0..BS*K) AND write args.reduceIndex[flat].
    {
        constexpr uint32_t experts = S::kExperts;
        constexpr uint32_t each = experts / S::kVectorCores;
        constexpr uint32_t extra = experts % S::kVectorCores;
        const uint32_t first = worker * each + (worker < extra ? worker : extra);
        const uint32_t owned = each + (worker < extra ? 1U : 0U);
        auto* routesSrc = reinterpret_cast<__gm__ int32_t*>(p->expertRoutes);
        auto* orderDst = reinterpret_cast<__gm__ int32_t*>(p->order);
        auto* reduceIdxDst = reinterpret_cast<__gm__ int64_t*>(p->reduceIndex);
        for (uint32_t localE = 0U; localE < owned; ++localE) {
            const uint32_t e = first + localE;
            const uint32_t outBase = ubOutgoing[e];
            const uint32_t cnt = ubOutgoing[e + 1U] - outBase;
            if (cnt == 0U) continue;
            auto* src = routesSrc + static_cast<uint64_t>(e) * S::kSourceRowCapacity;
            for (uint32_t slot = tid; slot < cnt; slot += kRouteSimtThreads) {
                const int32_t flat = asc_ldcg(src + slot);
                asc_stcg(orderDst + outBase + slot, flat);
                asc_stcg(reduceIdxDst + flat, static_cast<int64_t>(outBase + slot));
            }
        }
    }
    asc_threadfence();
    asc_syncthreads();
}

template <class S>
__simt_vf__ __aicore__ __launch_bounds__(kRouteSimtThreads) inline void SimtRouteSummaryVF(__ubuf__ uint8_t* ubBase)
{
    static_assert(S::kLocalExperts <= 128U);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5U;
    const uint32_t lane = tid & 31U;
    constexpr uint32_t le = S::kLocalExperts;
    constexpr uint32_t ep = S::kEp;
    constexpr uint32_t kGmm1TilesPerGroup = Gmm1ComputeTileCount<S>(kComputeTileM);

    const auto* p = reinterpret_cast<const __ubuf__ RouteSummarySimtArgs*>(ubBase + RouteSimtUb::sumArgs);
    auto* ubIncoming = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumIncoming);
    auto* ubRows = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumRows);
    auto* ubGroups = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumGroups);
    auto* ubGroupBase = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumGroupBase);
    auto* ubWarpSums = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumWarpSums);

    // 1. Snapshot all EP mailboxes (scalar caller already waited on all EP routeReady slots) into UB + L2.
    auto* info = reinterpret_cast<__gm__ DeviceRouteInfo*>(p->routeInfo);
    constexpr uint32_t strideIn = le + 1U;
    {
        auto* inboxWords = reinterpret_cast<__gm__ uint32_t*>(p->symmetric + p->routeInboxOffset);
        constexpr uint32_t mailboxWords = kRouteMailboxBytes / 4U;
        if (tid < ep) {
            const uint32_t at = tid * mailboxWords;
            const uint64_t rb = static_cast<uint64_t>(asc_ldcg(inboxWords + at)) |
                                (static_cast<uint64_t>(asc_ldcg(inboxWords + at + 1U)) << 32U);
            asc_stcg(&info->returnBase[tid], rb);
        }
        constexpr uint32_t totalIn = ep * strideIn;
        for (uint32_t idx = tid; idx < totalIn; idx += kRouteSimtThreads) {
            const uint32_t s = idx / strideIn;
            const uint32_t e = idx % strideIn;
            const uint32_t v = asc_ldcg(inboxWords + s * mailboxWords + 2U + e);
            ubIncoming[idx] = v;
            asc_stcg(&info->incoming[s][e], v);
        }
    }
    asc_syncthreads();

    // 2. Per-expert source prefix sum + expertCountsOutput + per-expert group counts (1 thread per local expert).
    if (tid < le) {
        uint32_t acc = 0U;
        asc_stcg(&info->sources[tid][0], 0U);
        for (uint32_t s = 0U; s < ep; ++s) {
            const uint32_t inVal = ubIncoming[s * strideIn + tid];
            asc_stcg(&info->incomingByExpert[tid][s], inVal);
            acc += ubIncoming[s * strideIn + tid + 1U] - inVal;
            asc_stcg(&info->sources[tid][s + 1U], acc);
        }
        asc_stcg(reinterpret_cast<__gm__ int32_t*>(p->expertCountsOutput) + tid, static_cast<int32_t>(acc));
        ubRows[tid] = acc;
        ubGroups[tid] = (acc + 255U) / 256U;
    }
    asc_syncthreads();

    // 3. Parallel prefix sums:
    //    - Warps 0..3 (tid < 128): groupBase[0..le], compactBase[0..le], gmm1Base[0..le].
    //    - Warp 4 (tid in [128..160)): sendCvBase[0..ep], recvCvBase[0..ep], packRoundCount.
    if (warp < 4U) {
        const uint32_t valG = (tid < le) ? ubGroups[tid] : 0U;
        const uint32_t valR = (tid < le) ? ubRows[tid] : 0U;
        const uint32_t incG = SimtWarpPrefixSum(valG, lane);
        const uint32_t incR = SimtWarpPrefixSum(valR, lane);
        if (lane == 31U) {
            ubWarpSums[warp] = incG;
            ubWarpSums[4U + warp] = incR;
        }
    } else if (warp == 4U) {
        const uint32_t peer = lane;
        uint32_t sends = 0U;
        uint32_t recvs = 0U;
        if (peer < ep) {
            const uint32_t outRows =
                asc_ldcg(&info->outgoing[(peer + 1U) * le]) - asc_ldcg(&info->outgoing[peer * le]);
            sends = (outRows + p->cvRows - 1U) / p->cvRows;
            recvs = (ubIncoming[peer * strideIn + le] + p->cvRows - 1U) / p->cvRows;
        }
        const uint32_t incS = SimtWarpPrefixSum(sends, lane);
        const uint32_t incR = SimtWarpPrefixSum(recvs, lane);
        const uint32_t maxS = SimtWarpPrefixMax(sends, lane);
        if (peer < ep) {
            asc_stcg(&info->sendCvBase[peer], incS - sends);
            asc_stcg(&info->recvCvBase[peer], incR - recvs);
        }
        if (peer == ep - 1U) {
            asc_stcg(&info->sendCvBase[ep], incS);
            asc_stcg(&info->recvCvBase[ep], incR);
            ubWarpSums[10] = incS;  // sendChunkCount
            ubWarpSums[11] = incR;  // recvChunkCount
            ubWarpSums[12] = maxS;  // packRoundCount
        }
    }
    asc_syncthreads();

    if (warp == 0U) {
        const uint32_t wg = (lane < 4U) ? ubWarpSums[lane] : 0U;
        const uint32_t wr = (lane < 4U) ? ubWarpSums[4U + lane] : 0U;
        const uint32_t wgInc = SimtWarpPrefixSum(wg, lane);
        const uint32_t wrInc = SimtWarpPrefixSum(wr, lane);
        if (lane < 4U) {
            ubWarpSums[lane] = wgInc - wg;
            ubWarpSums[4U + lane] = wrInc - wr;
        }
        if (lane == 3U) {
            ubWarpSums[8] = wgInc;  // fragmentCount
            ubWarpSums[9] = wrInc;  // receiveRows
        }
    }
    asc_syncthreads();

    if (warp < 4U) {
        const uint32_t valG = (tid < le) ? ubGroups[tid] : 0U;
        const uint32_t valR = (tid < le) ? ubRows[tid] : 0U;
        const uint32_t incG = SimtWarpPrefixSum(valG, lane);
        const uint32_t incR = SimtWarpPrefixSum(valR, lane);
        if (tid < le) {
            const uint32_t gb = ubWarpSums[warp] + (incG - valG);
            const uint32_t cb = ubWarpSums[4U + warp] + (incR - valR);
            ubGroupBase[tid] = gb;
            asc_stcg(&info->groupBase[tid], gb);
            asc_stcg(&info->compactBase[tid], cb);
            asc_stcg(&info->gmm1Base[tid], static_cast<uint64_t>(gb) * kGmm1TilesPerGroup);
        }
    }
    if (tid == 0U) {
        const uint32_t totalG = ubWarpSums[8];
        const uint32_t totalR = ubWarpSums[9];
        ubGroupBase[le] = totalG;
        asc_stcg(&info->groupBase[le], totalG);
        asc_stcg(&info->compactBase[le], totalR);
        asc_stcg(&info->gmm1Base[le], static_cast<uint64_t>(totalG) * kGmm1TilesPerGroup);
    }
    asc_syncthreads();

    // 4. Emit computeBatches & computeTasks directly to shared L2.
    const uint32_t fragmentCount = ubWarpSums[8];
    const uint32_t receiveRows = ubWarpSums[9];
    uint32_t computeTaskCount = 0U;
    {
        auto* batchDst = reinterpret_cast<__gm__ uint64_t*>(p->computeBatches);
        auto* taskDst = reinterpret_cast<__gm__ uint64_t*>(p->computeTasks);
        if (p->wave12 != 0U) {
            const uint32_t wg = p->waveGroups != 0U ? p->waveGroups : 12U;
            const uint32_t waves = (fragmentCount + wg - 1U) / wg;
            computeTaskCount = 2U * waves;
            for (uint32_t w = tid; w < waves; w += kRouteSimtThreads) {
                const uint32_t first = w * wg;
                const uint32_t cnt = (fragmentCount - first < wg) ? (fragmentCount - first) : wg;
                asc_stcg(batchDst + w, static_cast<uint64_t>(first) | (static_cast<uint64_t>(cnt) << 32U));
                if (w == 0U) {
                    asc_stcg(taskDst + 0U,
                             static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm1)) | (0ULL << 32U));
                } else {
                    asc_stcg(taskDst + (2U * w - 1U),
                             static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm1)) |
                                 (static_cast<uint64_t>(w) << 32U));
                    asc_stcg(taskDst + (2U * w),
                             static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm2)) |
                                 (static_cast<uint64_t>(w - 1U) << 32U));
                }
                if (w + 1U == waves) {
                    asc_stcg(taskDst + (2U * waves - 1U),
                             static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm2)) |
                                 (static_cast<uint64_t>(w) << 32U));
                }
            }
        } else if (tid == 0U) {
            auto* ubBatchCnt = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumBatchCnt);
            uint32_t numBatches = 0U;
            for (uint32_t e = 0U; e < le; ++e) {
                const uint32_t first = ubGroupBase[e];
                const uint32_t count = ubGroupBase[e + 1U] - first;
                if (count == 0U) {
                    asc_stcg(batchDst + numBatches, static_cast<uint64_t>(first));
                    ubBatchCnt[numBatches++] = 0U;
                } else {
                    for (uint32_t off = 0U; off < count; off += kMaxExpertBatchGroups) {
                        const uint32_t rem = count - off;
                        const uint32_t len = rem < kMaxExpertBatchGroups ? rem : kMaxExpertBatchGroups;
                        asc_stcg(batchDst + numBatches,
                                 static_cast<uint64_t>(first + off) | (static_cast<uint64_t>(len) << 32U));
                        ubBatchCnt[numBatches++] = len;
                    }
                }
            }
            uint32_t task = 0U, g1 = 0U, pending = 0U;
            for (uint32_t g2 = 0U; g2 < numBatches; ++g2) {
                const uint32_t lookahead = (g2 + 2U < numBatches) ? (g2 + 2U) : numBatches;
                while (g1 < numBatches && (g1 < lookahead || pending < p->gmm1AheadMGroups)) {
                    asc_stcg(taskDst + task, static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm1)) |
                                                 (static_cast<uint64_t>(g1) << 32U));
                    ++task;
                    pending += ubBatchCnt[g1];
                    ++g1;
                }
                asc_stcg(taskDst + task, static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm2)) |
                                             (static_cast<uint64_t>(g2) << 32U));
                ++task;
                pending -= ubBatchCnt[g2];
            }
            computeTaskCount = task;
        }
    }

    // 5. Publish dynamic routeConfig + commit everything before setting RouteSummaryDone = 1.
    if (tid == 0U) {
        const uint32_t packRounds = ubWarpSums[12];
        const uint32_t sendChunks = ubWarpSums[10];
        const uint32_t recvChunks = ubWarpSums[11];
        const uint32_t gmm1Tiles = fragmentCount * kGmm1TilesPerGroup;
        const uint32_t gmm2Tiles = fragmentCount * (S::kHidden / 256U);
        const uint32_t selfSendRow = asc_ldcg(&info->outgoing[p->rank * le]);
        const uint32_t selfRows = ubIncoming[p->rank * strideIn + le];
        const uint64_t selfRecvRow = static_cast<uint64_t>(p->rank) * S::kSourceRowCapacity;
        auto* cfgDst = reinterpret_cast<__gm__ uint64_t*>(p->routeConfig);
        asc_stcg(cfgDst + 0U, static_cast<uint64_t>(fragmentCount) | (static_cast<uint64_t>(computeTaskCount) << 32U));
        asc_stcg(cfgDst + 1U, static_cast<uint64_t>(packRounds) | (static_cast<uint64_t>(sendChunks) << 32U));
        asc_stcg(cfgDst + 2U, static_cast<uint64_t>(recvChunks) | (static_cast<uint64_t>(receiveRows) << 32U));
        asc_stcg(cfgDst + 3U, static_cast<uint64_t>(gmm1Tiles) | (static_cast<uint64_t>(gmm2Tiles) << 32U));
        asc_stcg(cfgDst + 4U, static_cast<uint64_t>(selfSendRow) | (static_cast<uint64_t>(selfRows) << 32U));
        asc_stcg(cfgDst + 5U, selfRecvRow);
    }
    asc_threadfence();
    asc_syncthreads();
    if (tid == 0U) {
        asc_stcg(reinterpret_cast<__gm__ int32_t*>(p->localFlags + kLocalFlagRouteSummaryDone * kFlagBytes), 1);
    }
}

template <class S>
__aicore__ inline void ResetRdmaFlagsIfNeeded(const Arguments& a, uint32_t worker)
{
    if (a.config.epoch > 1ULL && a.directUrmaChannels != 0U) return;
    LocalTensor<int32_t> zeros(TPosition::VECCALC, 0U, 1024U);
    Duplicate<int32_t>(zeros, 0, 1024U);
    RouteFence<HardEvent::V_MTE3>();
    const auto& c = a.config;
    const uint64_t chunks = uint64_t(S::kEp) * c.maxPeerChunks;
    ResetFlagRegion<S>(a.symmetric + c.dispatchReadyOffset, chunks * kFlagBytes, worker);
    ResetFlagRegion<S>(a.symmetric + c.combineReadyOffset, chunks * kFlagBytes, worker);
    ResetFlagRegion<S>(a.symmetric + c.barrierOffset + uint64_t(S::kEp) * kFlagBytes, uint64_t(S::kEp) * kFlagBytes,
                       worker);
    if (a.directUrmaChannels != 0U && a.directUrmaEpoch != 0U) {
        ResetFlagRegion<S>(a.directUrmaEpoch, uint64_t(S::kCubeCores) * 8ULL * kFlagBytes, worker);
    }
    RouteFence<HardEvent::MTE3_S>();
    RouteFence<HardEvent::MTE3_MTE2>();
    RouteFence<HardEvent::V_S>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

template <class S>
__aicore__ inline void StageRoutePrepareSimtArgs(const Arguments& a, uint32_t worker)
{
    auto* dst = reinterpret_cast<__ubuf__ RoutePrepareSimtArgs*>(static_cast<uint64_t>(RouteSimtUb::prepArgs));
    dst->topkIds = a.topkIds;
    dst->expertRoutes = a.expertRoutes;
    dst->order = a.order;
    dst->reduceIndex = a.reduceIndex;
    dst->routeHistogram = a.routeHistogram;
    dst->routeInfo = a.routeInfo;
    dst->inputScaleDone = a.inputScaleDone;
    dst->activationDone = a.activationDone;
    dst->gmm2Done = a.gmm2Done;
    dst->gmm2SlotFree = a.gmm2SlotFree;
    dst->gmmIssued = a.gmmIssued;
    dst->localFlags = a.localFlags;
    dst->packReady = a.packReady;
    dst->sharedGmm1Done = a.sharedGmm1Done;
    dst->sharedActivationDone = a.sharedActivationDone;
    dst->sharedRoutedOutput = a.sharedRoutedOutput;
    dst->worker = worker;
    dst->bs = a.config.bs;
    dst->topkIdBytes = a.topkIdBytes;
    dst->maxPeerChunks = a.config.maxPeerChunks;
    dst->gmm2RingCvs = a.gmm2RingCvs;
    dst->sharedExperts = a.sharedExperts;
    dst->sharedIntermediate = a.sharedIntermediate;
    dst->pad = 0U;
}

// Scalar peer-start publish right after Sync1/SyncAll #1 using proven MTE3 PublishDone.
template <class S>
__aicore__ inline void RoutePublishPeerStartScalar(const Arguments& a, uint32_t block, uint32_t subblock)
{
    if (subblock != 1U || block >= CommunicationWorkers<S>()) return;
    const uint32_t peer = PeerForOwner(a.config.rank, block);
    LocalTensor<uint64_t> sigUb(TPosition::VECCALC, RouteSimtUb::signal, 4U);
    PublishDone(reinterpret_cast<__gm__ uint8_t*>(a.symmetric), PeerPhaseSlot<S>(a, 0U, a.config.rank), peer,
                a.config.epoch, sigUb, EVENT_ID0);
}

// Scalar post-Part2 finalization: exchange per-peer mailbox via MTE3, compute local
// send config directly from UB outgoing[], and join all 64 AIVs on sync2.
template <class S>
__aicore__ inline void FinishRoutePreparePart2Scalar(Arguments& a, uint32_t worker)
{
    constexpr uint32_t le = S::kLocalExperts;
    auto* ubOutgoing = reinterpret_cast<const __ubuf__ uint32_t*>(static_cast<uint64_t>(RouteSimtUb::outgoing));
    auto* sync2 = reinterpret_cast<__gm__ int32_t*>(a.localFlags + kLocalFlagAivRouteSync2 * kFlagBytes);
    AscendC::AtomicAdd(sync2, 1);

    if (worker < S::kEp) {
        const uint32_t peerBase = ubOutgoing[worker * le];
        LocalTensor<uint64_t> ret(TPosition::VECCALC, RouteSimtUb::mailbox, 4U);
        ret.SetValue(0, static_cast<uint64_t>(peerBase));
        LocalTensor<uint32_t> counts(TPosition::VECCALC, RouteSimtUb::mailbox + 8U, le + 1U);
        for (uint32_t e = 0U; e <= le; ++e) {
            counts.SetValue(e, ubOutgoing[worker * le + e] - peerBase);
        }
        auto* sym = reinterpret_cast<__gm__ uint8_t*>(a.symmetric);
        const uint64_t target = reinterpret_cast<uint64_t>(
            aclshmem_ptr(sym + a.config.routeInboxOffset + uint64_t(a.config.rank) * kRouteMailboxBytes, worker));
        RouteSave(target, RouteSimtUb::mailbox, 8U + (le + 1U) * 4U);
        LocalTensor<uint64_t> flag(TPosition::VECCALC, RouteSimtUb::signal, 4U);
        PublishDone(sym, a.config.routeReadyOffset + uint64_t(a.config.rank) * kFlagBytes, worker, a.config.epoch, flag,
                    EVENT_ID0);
    }

    uint32_t packRounds = 0U;
    uint32_t sendChunks = 0U;
    const uint32_t cvRows = a.config.cvRows;
    for (uint32_t peer = 0U; peer < S::kEp; ++peer) {
        const uint32_t rows = ubOutgoing[(peer + 1U) * le] - ubOutgoing[peer * le];
        const uint32_t cvs = (rows + cvRows - 1U) / cvRows;
        if (cvs > packRounds) packRounds = cvs;
        sendChunks += cvs;
    }
    const uint32_t own = a.config.rank * le;
    a.config.packRoundCount = packRounds;
    a.config.sendChunkCount = sendChunks;
    a.config.selfSendRow = ubOutgoing[own];
    a.config.selfRows = ubOutgoing[own + le] - ubOutgoing[own];
    a.config.selfRecvRow = uint64_t(a.config.rank) * S::kSourceRowCapacity;
    a.config.fragmentCount = a.config.recvChunkCount = a.config.computeTaskCount = 0U;
    a.config.receiveRows = a.config.gmm1Tiles = a.config.gmm2Tiles = 0U;

    while (AscendC::ReadGmByPassDCache(sync2) < static_cast<int32_t>(S::kVectorCores)) {
        const uint64_t tick = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - tick < 64U) {
        }
    }
}

// AIV-only route preparation used when SharedGmm1 runs concurrently on AIC
// from t=0 without a cross-core SyncAll stall.
template <class S>
__aicore__ inline void PrepareDeviceRoutesAivOnly(Arguments& a, Timer& timer)
{
    timer.CoarseBegin(CoarsePhase::Route);
    const uint64_t start = timer.TraceBegin();
    const uint32_t block = GetBlockIdx() / GetTaskRation();
    const uint32_t subblock = GetSubBlockIdx();
    const uint32_t worker = LocalWorkerIndex(block, subblock);
    // Invalidate stale L1 D-cache lines for routeInfo/computeBatches/computeTasks once at entry.
    RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
    ResetRdmaFlagsIfNeeded<S>(a, worker);
    if (a.config.inputIsBf16 != 0U) {
        QuantizeInputBf16ToMxfp8<S>(a, worker);
    } else if constexpr (S::kSharedBf16) {
        DequantizeInputMxfp8ToBf16<S>(a, worker);
    }
    StageRoutePrepareSimtArgs<S>(a, worker);
    LocalTensor<uint8_t> simtUb(TPosition::VECCALC, 0U, kRequiredUbBytes);
    auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(simtUb.GetPhyAddr());
    RouteFence<HardEvent::S_V>();
    asc_vf_call<SimtRoutePreparePart1VF<S>>(dim3(kRouteSimtThreads), ubBase);
    RouteFence<HardEvent::V_S>();
    auto* sync1 = reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 1U * kFlagBytes);
    AscendC::AtomicAdd(sync1, 1);
    WaitAivResetDone<S>(a);
    RoutePublishPeerStartScalar<S>(a, block, subblock);
    RouteFence<HardEvent::S_V>();
    asc_vf_call<SimtRoutePreparePart2VF<S>>(dim3(kRouteSimtThreads), ubBase);
    RouteFence<HardEvent::V_S>();
    if (a.config.inputIsBf16 != 0U) {
        a.x = a.quantX;
        a.xScale = a.quantXScale;
    }
    FinishRoutePreparePart2Scalar<S>(a, worker);
    timer.TraceEnd(TraceEvent::RoutePrepare, start);
    timer.CoarseEnd(CoarsePhase::Route);
}

struct NoPreSyncHook {
    __aicore__ inline void operator()() const {}
};

template <class S, class PreSyncHook = NoPreSyncHook>
__aicore__ inline void PrepareDeviceRoutes(Arguments& a, Timer& timer, PreSyncHook&& preSync = NoPreSyncHook{})
{
    timer.CoarseBegin(CoarsePhase::Route);
    uint64_t start = 0U;
    if constexpr (g_coreType == AIV) start = timer.TraceBegin();
    const uint32_t block = GetBlockIdx() / GetTaskRation();
    if constexpr (g_coreType != AIV) {
        InvalidateRouteSummary(a);
    }
    if constexpr (g_coreType == AIV) {
        const uint32_t subblock = GetSubBlockIdx();
        const uint32_t worker = LocalWorkerIndex(block, subblock);
        RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
        ResetRdmaFlagsIfNeeded<S>(a, worker);
        if (a.config.inputIsBf16 != 0U) {
            QuantizeInputBf16ToMxfp8<S>(a, worker);
        } else if constexpr (S::kSharedBf16) {
            DequantizeInputMxfp8ToBf16<S>(a, worker);
        }
        StageRoutePrepareSimtArgs<S>(a, worker);
        LocalTensor<uint8_t> simtUb(TPosition::VECCALC, 0U, kRequiredUbBytes);
        auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(simtUb.GetPhyAddr());
        RouteFence<HardEvent::S_V>();
        asc_vf_call<SimtRoutePreparePart1VF<S>>(dim3(kRouteSimtThreads), ubBase);
        RouteFence<HardEvent::V_S>();
    } else {
        preSync();
        start = timer.TraceBegin();
    }
    // #1: all flag resets, input quant/dequant, count stores and cache invalidations complete.
    SyncAll<false>();
    if (a.config.inputIsBf16 != 0U) {
        a.x = a.quantX;
        a.xScale = a.quantXScale;
    }
    if constexpr (g_coreType == AIV) {
        const uint32_t subblock = GetSubBlockIdx();
        const uint32_t worker = LocalWorkerIndex(block, subblock);
        RoutePublishPeerStartScalar<S>(a, block, subblock);
        LocalTensor<uint8_t> simtUb(TPosition::VECCALC, 0U, kRequiredUbBytes);
        auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(simtUb.GetPhyAddr());
        RouteFence<HardEvent::S_V>();
        asc_vf_call<SimtRoutePreparePart2VF<S>>(dim3(kRouteSimtThreads), ubBase);
        RouteFence<HardEvent::V_S>();
        FinishRoutePreparePart2Scalar<S>(a, worker);
    }
    timer.TraceEnd(TraceEvent::RoutePrepare, start);
    timer.CoarseEnd(CoarsePhase::Route);
}
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
__aicore__ inline __gm__ int32_t* RoutePhaseFlag(const Arguments& a, uint32_t index)
{
    return reinterpret_cast<__gm__ int32_t*>(a.localFlags + uint64_t(index) * kFlagBytes);
}
__aicore__ inline void WaitRoutePhase(const Arguments& a, uint32_t index, uint32_t value)
{
    while (AscendC::ReadGmByPassDCache(RoutePhaseFlag(a, index)) != static_cast<int32_t>(value)) {
        const uint64_t tick = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - tick < 64U) {
        }
    }
    RouteFence<AscendC::HardEvent::S_MTE2>();
}

// Each active source owner snapshots one mailbox. MTE stores are byte-exact:
// adjacent incoming rows/returnBase entries may share GM cache lines, so no
// concurrent Scalar cached writes or DCCI are allowed on these output arrays.
template <class S>
__aicore__ inline void ReadRouteSource(const Arguments& a, uint32_t source)
{
    if (source >= S::kEp) return;
    WaitLocalDone(reinterpret_cast<__gm__ uint8_t*>(a.symmetric + a.config.routeReadyOffset + source * kFlagBytes),
                  a.config.epoch);
    RouteLoad(a.symmetric + a.config.routeInboxOffset + uint64_t(source) * kRouteMailboxBytes, 0U,
              8U + (S::kLocalExperts + 1U) * 4U);
    LocalTensor<uint32_t> inbox(TPosition::VECCALC, 0U, kRouteMailboxBytes / 4U);
    LocalTensor<uint32_t> prefix(TPosition::VECCALC, 2048U, kMaxLocalExperts + 1U);
    LocalTensor<uint64_t> base(TPosition::VECCALC, 4096U, 4U);
    for (uint32_t e = 0; e <= S::kLocalExperts; ++e) prefix.SetValue(e, inbox.GetValue(e + 2U));
    base.SetValue(0, uint64_t(inbox.GetValue(0)) | (uint64_t(inbox.GetValue(1)) << 32U));
    RouteFence<HardEvent::S_MTE3>();
    RouteEnqueueSaveUncached(
        a.routeInfo + offsetof(DeviceRouteInfo, incoming) + uint64_t(source) * (kMaxLocalExperts + 1U) * 4U, 2048U,
        (S::kLocalExperts + 1U) * 4U);
    RouteEnqueueSaveUncached(a.routeInfo + offsetof(DeviceRouteInfo, returnBase) + uint64_t(source) * 8U, 4096U, 8U);
    RouteFence<HardEvent::MTE3_S>();
    AscendC::AtomicAdd(RoutePhaseFlag(a, kLocalFlagRouteSourcesDone), 1);
}

template <class S>
__aicore__ inline void BuildOwnedRouteExperts(const Arguments& a, uint32_t core)
{
    const uint32_t begin = uint64_t(S::kLocalExperts) * core / S::kCubeCores;
    const uint32_t end = uint64_t(S::kLocalExperts) * (core + 1U) / S::kCubeCores;
    if (begin != end) {
        // Only incoming is needed and it is immutable after SourcesDone.
        // Do not read the per-expert output arrays while other workers write.
        constexpr uint32_t incomingOffset = offsetof(DeviceRouteInfo, incoming);
        constexpr uint32_t incomingBytes = S::kEp * (kMaxLocalExperts + 1U) * sizeof(uint32_t);
        RouteLoad(a.routeInfo + incomingOffset, kRouteInfoUb + incomingOffset, incomingBytes);
        auto* r = reinterpret_cast<__ubuf__ DeviceRouteInfo*>(static_cast<uint64_t>(kRouteInfoUb));
        SummarizeRouteExperts<S>(a.config, *r, begin, end);
        constexpr uint32_t quota = (kMaxLocalExperts + S::kCubeCores - 1U) / S::kCubeCores;
        LocalTensor<uint32_t> sources(TPosition::VECCALC, 0U, quota * (kWorld + 1U));
        LocalTensor<uint32_t> groups(TPosition::VECCALC, 4096U, quota);
        LocalTensor<uint32_t> rows(TPosition::VECCALC, 6144U, quota);
        LocalTensor<uint64_t> tiles(TPosition::VECCALC, 8192U, quota);
        for (uint32_t e = begin; e < end; ++e) {
            for (uint32_t s = 0; s <= kWorld; ++s) sources.SetValue((e - begin) * (kWorld + 1U) + s, r->sources[e][s]);
            groups.SetValue(e - begin, r->groupBase[e + 1U]);
            rows.SetValue(e - begin, r->compactBase[e + 1U]);
            tiles.SetValue(e - begin, r->gmm1Base[e + 1U]);
        }
        RouteFence<HardEvent::S_MTE3>();
        RouteEnqueueSaveUncached(a.routeInfo + offsetof(DeviceRouteInfo, sources) + uint64_t(begin) * (kWorld + 1U) * 4U,
                                 0U, (end - begin) * (kWorld + 1U) * 4U);
        RouteEnqueueSaveUncached(a.routeInfo + offsetof(DeviceRouteInfo, groupBase) + uint64_t(begin + 1U) * 4U, 4096U,
                                 (end - begin) * 4U);
        RouteEnqueueSaveUncached(a.routeInfo + offsetof(DeviceRouteInfo, compactBase) + uint64_t(begin + 1U) * 4U, 6144U,
                                 (end - begin) * 4U);
        RouteEnqueueSaveUncached(a.routeInfo + offsetof(DeviceRouteInfo, gmm1Base) + uint64_t(begin + 1U) * 8U, 8192U,
                                 (end - begin) * 8U);
        RouteFence<HardEvent::MTE3_S>();
    }
    AscendC::AtomicAdd(RoutePhaseFlag(a, kLocalFlagRouteExpertsDone), 1);
}

// Called only by block0 AIV0, after all 28 expert shards are committed.
template <class S>
__aicore__ inline void FinishParallelRouteSummary(Arguments& a)
{
    RouteLoad(a.routeInfo, kRouteInfoUb, sizeof(DeviceRouteInfo));
    auto* r = reinterpret_cast<__ubuf__ DeviceRouteInfo*>(static_cast<uint64_t>(kRouteInfoUb));
    const bool wave12 =
        (S::kEp == 4U && (!MEGAMOE_URMA_ROUTE_REORDER || a.sharedExperts != 0U)) || WaveScheduleActive<S>(a);
    const uint32_t waveGroups = WaveScheduleActive<S>(a) ? ResolveWaveGroups<S>(a) : 12U;
    FinishRouteSummaryPrefix<S>(a.config, *r, wave12, waveGroups);
    LocalTensor<int32_t> exported(TPosition::VECCALC, 0U, kMaxLocalExperts);
    for (uint32_t e = 0; e < S::kLocalExperts; ++e) exported.SetValue(e, static_cast<int32_t>(r->sources[e][S::kEp]));
    RouteSave(a.expertCountsOutput, 0U, S::kLocalExperts * sizeof(int32_t));
    constexpr uint32_t receiveOffset = offsetof(DeviceRouteInfo, incoming);
    RouteSave(a.routeInfo + receiveOffset, kRouteInfoUb + receiveOffset, sizeof(DeviceRouteInfo) - receiveOffset);
    RouteScheduleOutput out(a);
    EmitRouteTasks<S>(a.config, *r, out, wave12, waveGroups);
    out.Finish();
    RoutePublishDynamicConfig(a);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::WriteGmByPassDCache(RoutePhaseFlag(a, kLocalFlagRouteSummaryDone), int32_t{1});
}

// No SyncAll: AIV1 continues Pack/Dispatch throughout this AIV0-only phase.
// Only core 0 waits for EP peer routeReady flags (scalar) then runs the single 256-thread SIMT summary VF.
template <class S>
__aicore__ inline void RunAiv0RouteSummary(Arguments& a, uint32_t core, Timer& timer)
{
    if (core != 0U) return;
    timer.CoarseBegin(CoarsePhase::RouteSummary);
    const uint64_t start = timer.TraceBegin();
    for (uint32_t s = 0U; s < S::kEp; ++s) {
        WaitLocalDone(
            reinterpret_cast<__gm__ uint8_t*>(a.symmetric + a.config.routeReadyOffset + uint64_t(s) * kFlagBytes),
            a.config.epoch);
    }
    const bool wave12 =
        (S::kEp == 4U && (!MEGAMOE_URMA_ROUTE_REORDER || a.sharedExperts != 0U)) || WaveScheduleActive<S>(a);
    const uint32_t waveGroups = WaveScheduleActive<S>(a) ? ResolveWaveGroups<S>(a) : 12U;
    auto* dst = reinterpret_cast<__ubuf__ RouteSummarySimtArgs*>(static_cast<uint64_t>(RouteSimtUb::sumArgs));
    dst->symmetric = a.symmetric;
    dst->routeInboxOffset = a.config.routeInboxOffset;
    dst->routeInfo = a.routeInfo;
    dst->routeConfig = a.routeConfig;
    dst->expertCountsOutput = a.expertCountsOutput;
    dst->computeBatches = a.computeBatches;
    dst->computeTasks = a.computeTasks;
    dst->localFlags = a.localFlags;
    dst->rank = a.config.rank;
    dst->cvRows = a.config.cvRows;
    dst->gmm1AheadMGroups = a.config.gmm1AheadMGroups;
    dst->wave12 = wave12 ? 1U : 0U;
    dst->waveGroups = waveGroups;
    dst->pad = 0U;
    LocalTensor<uint8_t> simtUb(TPosition::VECCALC, 0U, kRequiredUbBytes);
    auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(simtUb.GetPhyAddr());
    RouteFence<HardEvent::S_V>();
    asc_vf_call<SimtRouteSummaryVF<S>>(dim3(kRouteSimtThreads), ubBase);
    RouteFence<HardEvent::V_S>();
    timer.TraceEnd(TraceEvent::RouteSummary, start);
    timer.CoarseEnd(CoarsePhase::RouteSummary);
}
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
__aicore__ inline __gm__ int32_t* RouteSummaryFlag(const Arguments& a)
{
    return reinterpret_cast<__gm__ int32_t*>(a.localFlags + kLocalFlagRouteSummaryDone * kFlagBytes);
}
__aicore__ inline bool RouteSummaryReady(const Arguments& a)
{
    return AscendC::ReadGmByPassDCache(RouteSummaryFlag(a)) == 1;
}
__aicore__ inline void AcquireRouteSummary(Arguments& a, bool skipRouteInfoFlush = false)
{
    if (!skipRouteInfoFlush) {
        RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
    }
    RouteReloadConfig(a);
    if (!skipRouteInfoFlush) {
        RouteFence<AscendC::HardEvent::S_MTE2>();
    }
}
__aicore__ inline void WaitRouteSummary(Arguments& a, Timer& timer, bool skipRouteInfoFlush = false)
{
    const uint64_t start = timer.TraceWaitBegin();
    while (!RouteSummaryReady(a)) {
        const uint64_t tick = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - tick < 64U) {
        }
    }
    AcquireRouteSummary(a, skipRouteInfoFlush);
}

// Called after the existing startup quotas. Pack assignments never change:
// this loop advances the SAME nextPackRound cursor used by normal activation.
// AIV0 builds the summary; helpers never wait for a remote source while they
// still have local Pack work. No low-UB ownership is transferred to this loop.
template <class S>
__aicore__ inline void PrepareActivationRoutes(Arguments& a, uint32_t helper, uint32_t& nextPackRound,
                                               PackBatch<S>& pack, Timer& timer)
{
    const uint32_t packOwner = helper + CommunicationWorkers<S>();
    while (!RouteSummaryReady(a)) {
        if (nextPackRound < a.config.packRoundCount) {
            PackOneRound<S>(a, nextPackRound++, packOwner, S::kCubeCores, pack);
        } else {
            pack.Close();
            const uint64_t tick = AscendC::GetSystemCycle();
            while (AscendC::GetSystemCycle() - tick < 64U) {
            }
        }
    }
    // No UB payload is touched here; non-owner helpers may retain their Pack
    // ring until the first actual activation/scale-gather task closes it.
    WaitRouteSummary(a, timer);
}
}  // namespace MegaMoeUrma
