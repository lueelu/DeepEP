// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernel_operator.h"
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
        ResetFlagRegion<S>(a.directUrmaEpoch, uint64_t(kWorld) * 8ULL * kFlagBytes, worker);
    }
    ResetFlagRegion<S>(a.gmmIssued, S::kCubeCores * kFlagBytes, worker);
    ResetFlagRegion<S>(a.localFlags, 9U * kFlagBytes, worker);
    ResetFlagRegion<S>(a.localFlags + kLocalFlagCombineSecondaryDone * kFlagBytes, 3U * kFlagBytes, worker);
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

// AIV-only route preparation used when S1 BF16 SharedGmm1 runs concurrently on AIC
// from t=0 without a cross-core SyncAll stall.
template <class S>
__aicore__ inline void PrepareDeviceRoutesAivOnly(Arguments& a, Timer& timer)
{
    timer.CoarseBegin(CoarsePhase::Route);
    const uint64_t start = timer.TraceBegin();
    const uint32_t block = GetBlockIdx() / GetTaskRation();
    const uint32_t worker = LocalWorkerIndex(block, GetSubBlockIdx());
    ResetInvocationFlags<S>(a, worker);
    if (a.config.inputIsBf16 != 0U) {
        QuantizeInputBf16ToMxfp8<S>(a, worker);
    } else if constexpr (S::kSharedBf16) {
        DequantizeInputMxfp8ToBf16<S>(a, worker);
    }
    RouteOwnedExperts<S>(a, worker);
    // AIV-only barrier #1: all flag resets, input quant/dequant, and route counts complete.
    AscendC::PipeBarrier<PIPE_ALL>();
    auto* sync1 = reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 1U * kFlagBytes);
    AscendC::AtomicAdd(sync1, 1);
    WaitAivResetDone<S>(a);
    if (a.config.inputIsBf16 != 0U) {
        a.x = a.quantX;
        a.xScale = a.quantXScale;
    }
    auto* sync2 = reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 2U * kFlagBytes);
    if (block == 0U && GetSubBlockIdx() == 0U) {
        RouteExpertPrefix<S>(a);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::WriteGmByPassDCache(sync2, 1);
    } else {
        while (AscendC::ReadGmByPassDCache(sync2) == 0) {
            const uint64_t tick = AscendC::GetSystemCycle();
            while (AscendC::GetSystemCycle() - tick < 64U) {
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    RouteExchange<S>(a, worker);
    RouteLocalConfig<S>(a);
    AscendC::PipeBarrier<PIPE_ALL>();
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
    // No entry rank barrier: before this owner's previous invocation returned,
    // every peer owner observed that peer's finished epoch, including empty
    // edges. A peer publishes finished only AFTER RouteSummary copied all
    // inboxes to its private RouteInfo. The next serialized invocation can
    // therefore reuse even a single remote mailbox; no benchmark collective
    // or double buffer is part of this argument. Keep the tail observers/join.
    if constexpr (g_coreType == AIV) {
        const uint32_t worker = LocalWorkerIndex(block, GetSubBlockIdx());
        if (a.config.inputIsBf16 != 0U) {
            QuantizeInputBf16ToMxfp8<S>(a, worker);
        } else if constexpr (S::kSharedBf16) {
            DequantizeInputMxfp8ToBf16<S>(a, worker);
        }
        ResetInvocationFlags<S>(a, worker);
        RouteOwnedExperts<S>(a, worker);
    } else {
        preSync();
        start = timer.TraceBegin();
    }
    // #1: all flag resets, input quant/dequant, count DMA stores and consumers'
    // cache invalidations precede the leader's first RouteInfo/Config update.
    SyncAll<false>();
    if (a.config.inputIsBf16 != 0U) {
        a.x = a.quantX;
        a.xScale = a.quantXScale;
    }
    if constexpr (g_coreType == AIV)
        if (block == 0U && GetSubBlockIdx() == 0U) RouteExpertPrefix<S>(a);
    // #2: count prefixes are immutable and ready for the exchange senders.
    SyncAll<false>();
    if constexpr (g_coreType == AIV) RouteExchange<S>(a, LocalWorkerIndex(block, GetSubBlockIdx()));
    // The first activation helper will build the incoming summary while other
    // engines progress independently. No receiver wait or full-core join here.
    RouteLocalConfig<S>(a);
    PipeBarrier<PIPE_ALL>();
    // Incoming metadata is acquired later, per role. This fence only releases
    // this core's route-exchange UB/events before its Pack/compute path.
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

// No SyncAll: AIV1 continues Pack/Dispatch throughout these AIV0-only phases.
// S0 invokes this AFTER the existing startup Pack join, not before it.
template <class S>
__aicore__ inline void RunAiv0RouteSummary(Arguments& a, uint32_t core, Timer& timer)
{
    timer.CoarseBegin(CoarsePhase::RouteSummary);
    const uint64_t start = timer.TraceBegin();
    ReadRouteSource<S>(a, core);
    WaitRoutePhase(a, kLocalFlagRouteSourcesDone, S::kEp);
    BuildOwnedRouteExperts<S>(a, core);
    if (core == 0U) {
        WaitRoutePhase(a, kLocalFlagRouteExpertsDone, S::kCubeCores);
        FinishParallelRouteSummary<S>(a);
    }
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
    RouteFence<AscendC::HardEvent::S_MTE2>();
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
