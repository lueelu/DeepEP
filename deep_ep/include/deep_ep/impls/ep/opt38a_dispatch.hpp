// Copyright (c) 2026
// opt38 A / token_in_dispatch: 32-rank, 16-per-host, 56-AIV Dispatch kernel.
//
// Fixed-shape reproduction kernel. The GM layout, per-core roles, UB regions
// and the 658080-byte six-table buffer are the frozen A contract. This file is
// independent from the general LL dispatch kernel.
#pragma once

#include <cstdint>

#include <kernel_operator.h>
#ifdef DEEPEP_LL_RDMA
#include <shmem.h>
#endif

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/common/ub.hpp>
#include <deep_ep/comm/transport.hpp>
#include <deep_ep/comm/comm_args.hpp>

namespace deep_ep {
namespace opt38a {

// ---------------------------------------------------------------------------
// Fixed geometry and layouts (A sections 2, 8, 9, 17, 22)
// ---------------------------------------------------------------------------
constexpr uint32_t kRanks = 32U;
constexpr uint32_t kRanksPerHost = 16U;
constexpr uint32_t kTokens = 32U;
constexpr uint32_t kHidden = 3584U;
constexpr uint32_t kTopk = 8U;
constexpr uint32_t kExperts = 384U;
constexpr uint32_t kLocalExperts = 12U;
constexpr uint32_t kCores = 56U;

constexpr uint32_t kScaleGroups = (kHidden + 127U) / 128U;
constexpr uint32_t kScaleBytes = kScaleGroups * 4U;
constexpr uint32_t kXBytes = kTokens * kHidden;
constexpr uint32_t kScalesBytes = kTokens * kScaleBytes;
constexpr uint32_t kDenseBytes = kXBytes + kScalesBytes;
constexpr uint32_t kTopkBytes = kTokens * kTopk * 4U * 2U;
constexpr uint32_t kIdsBytes = kTokens * kTopk * 4U;
constexpr uint32_t kWeightsBytes = kTokens * kTopk * 4U;

constexpr uint32_t kPacketStride = 4096U;
constexpr uint32_t kPacketSend = kHidden + kScaleBytes + 16U;
constexpr uint32_t kPacketPadOffset = kHidden + kScaleBytes;
constexpr uint32_t kPacketBlocks = 8U;

constexpr uint32_t kMirrorSlotBytes = 2048U;
constexpr uint32_t kMirrorBytes = kRanks * kMirrorSlotBytes;
constexpr uint32_t kInboxBytes = 2048U;
constexpr uint32_t kTopkRegionBytes = kMirrorBytes + kInboxBytes;

constexpr uint64_t kTBase = 16ULL << 20;
constexpr uint64_t kTStride = kTopkRegionBytes;
constexpr uint64_t kVBase = 128ULL << 20;
constexpr uint64_t kVStride = kDenseBytes;
constexpr uint64_t kFBase = 256ULL << 20;
constexpr uint64_t kFStride = 32ULL << 20;

constexpr uint32_t kSenderCacheOffset = 65536U;
constexpr uint32_t kCountOffset = 132096U;
constexpr uint32_t kCountStride = 512U;
constexpr uint32_t kPacketArenaOffset = 1048576U;
constexpr uint32_t kPacketArenaBytes = kRanks * kTokens * kPacketStride;
constexpr uint32_t kPacketArenaReserve = 32U << 20;
constexpr uint32_t kFUsedBytes = kPacketArenaOffset + kPacketArenaBytes;

constexpr uint32_t kSentinel = 0x7FFF7FFFU;
constexpr uint32_t kOneBits = 0x3F800000U;

constexpr uint32_t kCountRecordWords = 16U;
constexpr uint32_t kCountRecordBytes = 64U;

constexpr uint32_t kMetaBytes = 658080U;
constexpr uint32_t kMetaDescriptor = 0U;
constexpr uint32_t kMetaSendCounts = 32U;
constexpr uint32_t kMetaTokenType = 1568U;
constexpr uint32_t kMetaDestination = 34336U;
constexpr uint32_t kMetaRelay = 132640U;
constexpr uint32_t kMetaSourceMask = 656928U;
constexpr uint32_t kMetaSourceWeights = 657056U;
constexpr uint32_t kDescriptorMagic = 0x434D4431U;
constexpr uint32_t kDescriptorVersion = 1U;

constexpr uint32_t kTypeLocal = 1U;
constexpr uint32_t kTypeFirstHop = 2U;
constexpr uint32_t kTypeTerminal = 3U;

constexpr uint64_t kTimeoutCycles = 10000000000ULL;

// UB map, sender / output cores (A 22.1)
constexpr uint32_t kUbIds = 0U;
constexpr uint32_t kUbWeightHalf = 1024U;
constexpr uint32_t kUbFrames = 2048U;
constexpr uint32_t kUbSenderIds = 16384U;
constexpr uint32_t kUbRouteQ = 16384U;
constexpr uint32_t kUbGroupMasks = 17408U;
constexpr uint32_t kUbGroupFirstK = 18432U;
constexpr uint32_t kUbGroupCounts = 19456U;
// 1.25 KiB vector scratch inside the free witness range.
constexpr uint32_t kUbVecScratch = 32768U;
constexpr uint32_t kUbVecBin = kUbVecScratch;
constexpr uint32_t kUbVecQ = kUbVecScratch + 256U;
constexpr uint32_t kUbVecHistLow = kUbVecScratch + 512U;
constexpr uint32_t kUbVecHistHigh = kUbVecScratch + 768U;
constexpr uint32_t kUbVecScan = kUbVecScratch + 1024U;
constexpr uint32_t kUbVecMask = kUbVecScratch + 1280U;
constexpr uint32_t kUbWitness = 32768U;
constexpr uint32_t kUbHistAcc = 32768U;   // 256 B
constexpr uint32_t kUbSelfCounts = 36864U;
constexpr uint32_t kUbPending = 36928U;
constexpr uint32_t kUbCounts = 40960U;
constexpr uint32_t kUbTotal = 45056U;
constexpr uint32_t kUbBefore = 45120U;
constexpr uint32_t kUbBase = 49152U;
constexpr uint32_t kUbPacked = 49280U;
constexpr uint32_t kUbTotals64 = 49408U;
constexpr uint32_t kUbSelected = 50176U;
constexpr uint32_t kUbLengths = 51200U;   // four 32B length slots (128B)
constexpr uint32_t kBatchCount = 4U;
constexpr uint32_t kLengthSlotWords = 8U;
constexpr uint32_t kMetaLengthSlotWords = 8U;
constexpr uint32_t kUbCountRecord = 51456U;
constexpr uint32_t kUbJobs = 51840U;
constexpr uint32_t kUbIdentities = 54016U;
constexpr uint32_t kUbPackets = 65536U;
constexpr uint32_t kUbLocalType = 196608U;
constexpr uint32_t kUbLocalDest = 204800U;
constexpr uint32_t kUbLocalRelay = 212992U;
constexpr uint32_t kUbLocalHist = 237568U;
constexpr uint32_t kUbLocalPacked = 237632U;
constexpr uint32_t kUbLocalRows = 237696U;

// UB map, remote metadata cores (A 22.2)
constexpr uint32_t kUbMetaSeen = 6144U;
constexpr uint32_t kUbMetaSelected = 8192U;
constexpr uint32_t kUbMetaLengths = 9216U;
constexpr uint32_t kUbMetaRows = 12288U;
constexpr uint32_t kUbMetaHistAcc = 12288U;
constexpr uint32_t kUbQuiet = 24576U;
constexpr uint32_t kUbMetaPacked = 32768U;
constexpr uint32_t kUbMetaRouteQ = 36864U;
constexpr uint32_t kUbMetaVecScratch = 37888U;
constexpr uint32_t kUbMetaVecBin = kUbMetaVecScratch;
constexpr uint32_t kUbMetaVecQ = kUbMetaVecScratch + 256U;
constexpr uint32_t kUbMetaVecHistLow = kUbMetaVecScratch + 512U;
constexpr uint32_t kUbMetaVecHistHigh = kUbMetaVecScratch + 768U;
constexpr uint32_t kUbMetaVecScan = kUbMetaVecScratch + 1024U;
constexpr uint32_t kUbMetaVecMask = kUbMetaVecScratch + 1280U;
constexpr uint32_t kUbMetaCounts = 40960U;
constexpr uint32_t kUbMetaType = 49152U;
constexpr uint32_t kUbMetaDest = 86016U;
constexpr uint32_t kUbMetaRelay = 122880U;

constexpr uint32_t kStageBytes = 131072U;

static_assert(kDenseBytes == 118272U, "dense layout");
static_assert(kPacketSend == 3712U, "packet send length");
static_assert(kTopkRegionBytes == 67584U, "top-k region");
static_assert(kMetaSourceWeights + 1024U == kMetaBytes, "six-table end");
static_assert(kUbLocalRows + 64U <= 237760U, "A UB ceiling");

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void Fail()
{
    AscendC::Trap();
}

__aicore__ __forceinline__ void Sync2S()
{
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

__aicore__ __forceinline__ void Sync3S()
{
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ __forceinline__ void SyncS3()
{
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
}

__aicore__ __forceinline__ void Sync23()
{
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
}

__aicore__ __forceinline__ void Drain()
{
    asc_sync_pipe(PIPE_ALL);
}

__aicore__ __forceinline__ bool Expired(uint64_t start)
{
    return uint64_t(AscendC::GetSystemCycle()) - start > kTimeoutCycles;
}

template <class T>
__aicore__ __forceinline__ __ubuf__ T* Ub(uint32_t offset)
{
    return reinterpret_cast<__ubuf__ T*>(uint64_t(offset));
}

__aicore__ __forceinline__ void LoadUb(__ubuf__ void* dst, __gm__ void* src, uint32_t bytes, bool polling)
{
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src),
                         1U, bytes, 0U, 0U, false,
                         polling ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
                                 : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         bytes + 0U, math::align(bytes, 32U) + 0U);
}

__aicore__ __forceinline__ void LoadUbStrided(__ubuf__ void* dst, __gm__ void* src, uint32_t bursts,
                                              uint32_t bytes, uint64_t gmPitch, bool polling)
{
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src),
                         bursts, bytes, 0U, 0U, false,
                         polling ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
                                 : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         gmPitch, math::align(bytes, 32U) + 0U);
}

__aicore__ __forceinline__ void StoreUb(__gm__ void* dst, __ubuf__ void* src, uint32_t bytes,
                                        bool uncached = false)
{
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src),
                         1U, bytes,
                         uncached ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
                                  : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         bytes + 0U, math::align(bytes, 32U) + 0U);
}

// Byte pitch semantics: adjacent burst starts, including the copied bytes.
__aicore__ __forceinline__ void StoreUbStrided(__gm__ void* dst, __ubuf__ void* src, uint32_t bursts,
                                               uint32_t bytes, uint64_t gmPitch, uint32_t ubPitch)
{
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src),
                         bursts, bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         gmPitch, ubPitch);
}

__aicore__ __forceinline__ bool AllWordsNotSentinel(__ubuf__ uint32_t* words, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i)
        if (words[i] == kSentinel) return false;
    return true;
}

__aicore__ __forceinline__ void FillSentinel(__ubuf__ uint32_t* dst, uint32_t words)
{
    for (uint32_t i = 0; i < words; ++i) dst[i] = kSentinel;
}

// ---------------------------------------------------------------------------
// Kernel context and symmetric addressing
// ---------------------------------------------------------------------------
struct Context {
    comm::TransportView view{};
    __gm__ uint8_t* topk_in = nullptr;
    __gm__ uint8_t* dense_in = nullptr;
    __gm__ uint8_t* expand_x = nullptr;
    __gm__ uint8_t* out_scales = nullptr;
    __gm__ uint8_t* identities = nullptr;
    __gm__ uint8_t* totals = nullptr;
    __gm__ uint8_t* meta = nullptr;

    uint32_t rank = 0U, core = 0U, sample = 0U;
    uint32_t host = 0U, other = 0U, group = 0U, lane = 0U, localRank = 0U;
    uint32_t pairedSource = 0U;
    // RDMA target: same-numbered card in the opposite host. `other` is only a
    // host base / assigned-source index and is never used as a PUT peer.
    uint32_t pairedRank = 0U;
    uint64_t tOff = 0U, vOff = 0U, fOff = 0U;
    __gm__ uint8_t* self = nullptr;

    __aicore__ __forceinline__ __gm__ uint8_t* Peer(uint32_t peer, uint64_t offset) const
    {
        return comm::Address(view, peer, offset);
    }
    __aicore__ __forceinline__ __gm__ uint8_t* Local(uint64_t offset) const
    {
        return self + offset;
    }
    __aicore__ __forceinline__ __gm__ uint8_t* Mirror(uint32_t peer, uint32_t source) const
    {
        return Peer(peer, tOff + uint64_t(kMirrorSlotBytes) * source);
    }
    __aicore__ __forceinline__ __gm__ uint8_t* PacketSlot(uint32_t source, uint32_t token) const
    {
        return Local(fOff + uint64_t(kPacketArenaOffset) +
                     uint64_t(kRanks * source + token) * kPacketStride);
    }
    __aicore__ __forceinline__ __gm__ uint8_t* CountSlot(uint32_t source) const
    {
        return Local(fOff + uint64_t(kCountOffset) + uint64_t(kCountStride) * source);
    }
    __aicore__ __forceinline__ __gm__ uint8_t* Stage() const
    {
        return view.rdma_stage_base + uint64_t(core) * kStageBytes;
    }
};

// ---------------------------------------------------------------------------
// Arrival waits. Mirror/count/cache readers accept either cache view so a
// local MTE3 writer and a peer-card writer can both make progress.
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void PollCopy(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes,
                                         uint32_t words, uint64_t start)
{
    for (;;) {
        LoadUb(dst, src, bytes, true);
        Sync2S();
        if (AllWordsNotSentinel(reinterpret_cast<__ubuf__ uint32_t*>(dst), words)) return;
        LoadUb(dst, src, bytes, false);
        Sync2S();
        if (AllWordsNotSentinel(reinterpret_cast<__ubuf__ uint32_t*>(dst), words)) return;
        if (Expired(start)) Fail();
    }
}

__aicore__ __forceinline__ void WaitHalf(const Context& c, uint32_t peer, uint32_t source,
                                         uint32_t halfOffset, __ubuf__ uint8_t* ub)
{
    PollCopy(ub, c.Mirror(peer, source) + halfOffset, kIdsBytes, kIdsBytes / 4U,
             uint64_t(AscendC::GetSystemCycle()));
}

__aicore__ __forceinline__ void WaitIds(const Context& c, uint32_t peer, uint32_t source, __ubuf__ uint8_t* ub)
{
    WaitHalf(c, peer, source, 0U, ub);
}

__aicore__ __forceinline__ void WaitWeights(const Context& c, uint32_t peer, uint32_t source,
                                            __ubuf__ uint8_t* ub)
{
    WaitHalf(c, peer, source, kIdsBytes, ub);
}

__aicore__ __forceinline__ void WaitInboxHalf(const Context& c, uint32_t halfOffset, __ubuf__ uint8_t* ub)
{
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    for (;;) {
        LoadUb(ub, c.Local(c.tOff + kMirrorBytes + uint64_t(halfOffset)), kIdsBytes, true);
        Sync2S();
        if (AllWordsNotSentinel(reinterpret_cast<__ubuf__ uint32_t*>(ub), kIdsBytes / 4U)) return;
        if (Expired(start)) Fail();
    }
}

__aicore__ __forceinline__ void IssueCounts(const Context& c, __ubuf__ uint32_t* ub)
{
    LoadUbStrided(ub, c.Local(c.fOff + kCountOffset), kRanks, kCountRecordBytes, kCountStride, false);
}

__aicore__ __forceinline__ bool CheckCounts(__ubuf__ uint32_t* ub)
{
    return AllWordsNotSentinel(ub, kRanks * kCountRecordWords);
}

__aicore__ __forceinline__ void WaitAllCounts(const Context& c, __ubuf__ uint32_t* ub)
{
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    for (;;) {
        IssueCounts(c, ub);
        Sync2S();
        if (CheckCounts(ub)) return;
        if (Expired(start)) Fail();
    }
}

__aicore__ __forceinline__ void WaitPairedDense(const Context& c)
{
    const uint32_t blocks[8] = {28U, 57U, 86U, 115U, 144U, 173U, 202U, 230U};
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    __ubuf__ uint8_t* scratch = Ub<uint8_t>(kUbWitness);
    for (;;) {
        bool ready = true;
        for (uint32_t i = 0; i < 8U && ready; ++i) {
            LoadUb(scratch + i * 32U, c.Local(c.vOff + uint64_t(blocks[i]) * 512U), 32U, true);
            Sync2S();
            if (!AllWordsNotSentinel(reinterpret_cast<__ubuf__ uint32_t*>(scratch + i * 32U), 8U))
                ready = false;
        }
        if (ready) return;
        if (Expired(start)) Fail();
    }
}

__aicore__ __forceinline__ void WaitSenderCache(const Context& c, __ubuf__ uint8_t* ub)
{
    PollCopy(ub, c.Local(c.fOff + kSenderCacheOffset), kIdsBytes, kIdsBytes / 4U,
             uint64_t(AscendC::GetSystemCycle()));
}

__aicore__ __forceinline__ void WaitFullMirror(const Context& c)
{
    PollCopy(Ub<uint8_t>(0U), c.Local(c.tOff), kMirrorBytes, kMirrorBytes / 4U,
             uint64_t(AscendC::GetSystemCycle()));
}

// ---------------------------------------------------------------------------
// RDMA staging (paired card) and intra-host MTE3 stores
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void StageAndPut(const Context& c, uint32_t peer, uint64_t offset,
                                            __ubuf__ uint8_t* source, uint32_t bytes)
{
    if (bytes % 512U != 0U) Fail();
    Sync23();
    StoreUb(c.Stage(), source, bytes, true);
    Sync3S();
    aclshmemx_roce_qp_put_nbi(comm::Address(c.view, peer, offset), c.Stage(),
                              Ub<uint8_t>(kUbQuiet), bytes, peer, c.core, 7U);
}

__aicore__ __forceinline__ void QuietPeer(const Context& c, uint32_t peer)
{
    aclshmemx_roce_qp_quiet(peer, c.core, Ub<uint8_t>(kUbQuiet), 7U);
}

// ---------------------------------------------------------------------------
// Routing helpers
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ bool IsLocalExpert(uint32_t expert, uint32_t rank)
{
    return expert >= kLocalExperts * rank && expert < kLocalExperts * (rank + 1U);
}

__aicore__ __forceinline__ bool IsRemoteHost(uint32_t expert, uint32_t source)
{
    return (expert / kLocalExperts) / kRanksPerHost != source / kRanksPerHost;
}

struct TokenRemote {
    uint32_t mask;
    uint32_t count;
    uint32_t ownerK;
};

__aicore__ __forceinline__ TokenRemote ClassifyToken(__ubuf__ uint32_t* ids, uint32_t token,
                                                     uint32_t source)
{
    TokenRemote result{0U, 0U, 0U};
    for (uint32_t k = 0; k < kTopk; ++k) {
        if (IsRemoteHost(ids[token * kTopk + k], source)) {
            if (result.count == 0U) result.ownerK = k;
            result.mask |= 1U << k;
            ++result.count;
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Vector histogram, register unpack and stable compact (R5)
// ---------------------------------------------------------------------------
__simd_vf__ inline void HistogramAccumulate(__ubuf__ int32_t* data, __ubuf__ uint16_t* acc,
                                            int num_i32_elems, int offset, int num_bins)
{
    static constexpr int kIdsPerVector = sizeof(vector_int32_t) / sizeof(int32_t);
    vector_bool mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_int32_t value_vec;
    vector_uint16_t count_vec;
    asc_duplicate_scalar(count_vec, static_cast<uint16_t>(0));
    uint32_t remaining = static_cast<uint32_t>(num_i32_elems);
    for (int elem_offset = 0; elem_offset < num_i32_elems; elem_offset += kIdsPerVector) {
        uint32_t active_bytes = remaining * static_cast<uint32_t>(sizeof(int32_t));
        const vector_bool mask_b32 = asc_update_mask_b32(remaining);
        asc_loadalign(value_vec, data + elem_offset);
        asc_max_scalar(value_vec, value_vec, offset - 1, mask_b32);
        asc_min_scalar(value_vec, value_vec, offset + num_bins, mask_b32);
        asc_add_scalar(value_vec, value_vec, 1 - offset, mask_b32);
        const vector_bool mask_b8 = asc_update_mask_b8(active_bytes);
        asc_frequency_histogram_bin0(count_vec, (vector_uint8_t&)value_vec, mask_b8);
    }
    asc_storealign(acc, count_vec, mask_b16);
}

// Unpack bins 1..12, produce the count record, the exclusive packed offsets
// (with total in word 12) in registers, and store all three results.
__simd_vf__ inline void UnpackCounts12(__ubuf__ uint16_t* acc, __ubuf__ uint32_t* record,
                                       __ubuf__ uint32_t* packed, __ubuf__ uint32_t* scanTemp)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t pairs;
    asc_loadalign(pairs, reinterpret_cast<__ubuf__ uint32_t*>(acc));
    vector_int32_t lane = asc_arange(0);
    vector_int32_t index;
    asc_add_scalar(index, lane, 1, all);
    asc_shiftright_scalar(index, index, 1, all);
    vector_uint32_t gathered;
    asc_gather(gathered, reinterpret_cast<__ubuf__ uint32_t*>(acc),
               (vector_uint32_t&)index, all);
    vector_uint32_t mask16, low, high;
    asc_duplicate_scalar(mask16, 0xFFFFU);
    asc_and(low, gathered, mask16, all);
    asc_shiftright_scalar(high, gathered, 16, all);
    vector_int32_t one, parity;
    asc_duplicate_scalar(one, int32_t(1));
    asc_and(parity, lane, one, all);
    vector_bool even = asc_eq_scalar(parity, 0, all);
    vector_uint32_t counts;
    asc_select(counts, high, low, even);

    uint32_t twelve = 12U;
    const auto mask12 = asc_update_mask_b32(twelve);
    asc_storealign(record, counts, mask12);

    // Inclusive scan over the 12 count lanes (distances 1, 2, 4, 8).
    vector_uint32_t inclusive = counts;
    vector_int32_t shiftIndex;
    vector_uint32_t shifted, added;
    vector_bool active;
    const uint32_t distances[4] = {1U, 2U, 4U, 8U};
    for (uint32_t di = 0; di < 4U; ++di) {
        const uint32_t d = distances[di];
        asc_add_scalar(shiftIndex, lane, -int32_t(d), all);
        asc_max_scalar(shiftIndex, shiftIndex, 0, all);
        asc_gather(shifted, inclusive, (vector_uint32_t&)shiftIndex);
        asc_ge_scalar(active, lane, int32_t(d), all);
        asc_add(added, inclusive, shifted, all);
        asc_select(inclusive, added, inclusive, active);
    }
    vector_uint32_t exclusive;
    asc_sub(exclusive, inclusive, counts, all);
    vector_uint32_t total;
    asc_reduce_sum(total, counts, mask12);
    vector_uint32_t zeroIndex;
    asc_duplicate_scalar(zeroIndex, uint32_t(0));
    vector_uint32_t totalBroadcast;
    asc_gather(totalBroadcast, total, (vector_uint32_t&)zeroIndex);
    vector_int32_t laneTwelve;
    asc_duplicate_scalar(laneTwelve, int32_t(12));
    vector_bool isLane12;
    asc_eq_scalar(isLane12, lane, int32_t(12), all);
    vector_uint32_t packedVec;
    asc_select(packedVec, totalBroadcast, exclusive, isLane12);
    // One aligned store from the packed base: offsets 0..11, total in lane 12.
    uint32_t thirteen = 13U;
    asc_storealign(packed, packedVec, asc_update_mask_b32(thirteen));
    (void)scanTemp;
}

// Stable compact of one 64-route batch. The squeezed routes stay in original
// token/k order; the caller concatenates batches and copies them to jobs.
__simd_vf__ inline void CompactBatch(__ubuf__ int32_t* ids, uint32_t batch, uint32_t source,
                                     uint32_t lo, uint32_t hi, __ubuf__ uint32_t* selected,
                                     __ubuf__ uint32_t* lengths, uint32_t slotWords)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t src;
    asc_loadalign(src, ids + batch * 64U);
    vector_bool ge, lt, inRange;
    asc_ge_scalar(ge, src, int32_t(lo), all);
    asc_lt_scalar(lt, src, int32_t(hi), all);
    asc_and(inRange, ge, lt, all);
    vector_int32_t route = asc_arange(0);
    asc_add_scalar(route, route, int32_t(kRanks * kTopk * source + batch * 64U), all);
    vector_int32_t squeezed;
    asc_squeeze(squeezed, route, inRange);
    asc_storealign(reinterpret_cast<__ubuf__ int32_t*>(selected + batch * 64U), squeezed, all);

    vector_uint32_t ones, zero;
    asc_duplicate_scalar(ones, uint32_t(1));
    asc_duplicate_scalar(zero, uint32_t(0));
    vector_uint32_t selectedOnes;
    asc_select(selectedOnes, ones, zero, inRange);
    vector_uint32_t sum;
    asc_reduce_sum(sum, selectedOnes, all);
    // Each batch owns a 32-byte slot; only its first word is a valid length.
    uint32_t oneWord = 1U;
    asc_storealign(lengths + batch * slotWords, sum, asc_update_mask_b32(oneWord));
}

__aicore__ __forceinline__ void BuildCountsRecord(__ubuf__ uint32_t* ids, uint32_t rank,
                                                  __ubuf__ uint16_t* acc, __ubuf__ uint32_t* record,
                                                  __ubuf__ uint32_t* packed,
                                                  __ubuf__ uint32_t* scanTemp)
{
    HistogramAccumulate(reinterpret_cast<__ubuf__ int32_t*>(ids), acc, int(kTokens * kTopk),
                        int(kLocalExperts * rank), int(kLocalExperts));
    UnpackCounts12(acc, record, packed, scanTemp);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    record[12] = record[13] = record[14] = record[15] = 0U;
}

// Four-batch route grouping plus the two 128-bin byte histograms. The query
// for token t observes only tokens before t; the current token's eight experts
// are added afterwards. Results are reused by weights and table construction.
// Four 64-lane classification batches; each token owns an eight-lane group.
__simd_vf__ inline void GroupMaskBatch(__ubuf__ uint32_t* ids, uint32_t batch, uint32_t source,
                                       __ubuf__ uint32_t* flags)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t values;
    asc_loadalign(values, reinterpret_cast<__ubuf__ int32_t*>(ids + batch * 64U));
    const int32_t hostStart = int32_t(192U * (source / kRanksPerHost));
    const int32_t hostEnd = hostStart + 192;
    vector_bool low, high, remote;
    asc_lt_scalar(low, values, hostStart, all);
    asc_ge_scalar(high, values, hostEnd, all);
    asc_or(remote, low, high, all);
    vector_uint32_t one, zero, flag;
    asc_duplicate_scalar(one, uint32_t(1));
    asc_duplicate_scalar(zero, uint32_t(0));
    asc_select(flag, one, zero, remote);
    asc_storealign(flags, flag, all);
}

__aicore__ __forceinline__ void BuildGroupBatches(__ubuf__ uint32_t* ids, uint32_t source,
                                                  __ubuf__ uint32_t* masks,
                                                  __ubuf__ uint32_t* firstK,
                                                  __ubuf__ uint32_t* gcounts,
                                                  __ubuf__ uint32_t* maskTemp)
{
    for (uint32_t batch = 0; batch < kBatchCount; ++batch) {
        GroupMaskBatch(ids, batch, source, maskTemp);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t token = 0; token < 8U; ++token) {
            const uint32_t t = batch * 8U + token;
            uint32_t mask = 0U, count = 0U, owner = 0U;
            for (uint32_t k = 0; k < kTopk; ++k) {
                if (maskTemp[token * kTopk + k] == 0U) continue;
                if (count == 0U) owner = k;
                mask |= 1U << k;
                ++count;
            }
            masks[t] = mask;
            gcounts[t] = count;
            firstK[t] = owner;
        }
    }
}

__simd_vf__ inline void GroupQuery(__ubuf__ uint16_t* histLow, __ubuf__ uint16_t* histHigh,
                                   __ubuf__ uint32_t* binTemp, __ubuf__ uint32_t* qTemp)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t one;
    asc_duplicate_scalar(one, int32_t(1));
    vector_uint32_t mask16v, zeroU;
    asc_duplicate_scalar(mask16v, uint32_t(0xFFFFU));
    asc_duplicate_scalar(zeroU, uint32_t(0));
    uint32_t eight = 8U;
    const auto mask8 = asc_update_mask_b32(eight);

    vector_int32_t bins, lane = asc_arange(0);
    asc_loadalign(bins, reinterpret_cast<__ubuf__ int32_t*>(binTemp));
    vector_bool ge1, le192, valid, laneValid, lowBin, highBin, lowMask, highMask;
    asc_ge_scalar(ge1, bins, int32_t(1), all);
    asc_le_scalar(le192, bins, int32_t(192), all);
    asc_and(valid, ge1, le192, all);
    asc_lt_scalar(laneValid, lane, int32_t(8), all);
    asc_and(laneValid, laneValid, valid, all);
    asc_lt_scalar(lowBin, bins, int32_t(128), all);
    asc_ge_scalar(highBin, bins, int32_t(128), all);
    asc_and(lowMask, laneValid, lowBin, all);
    asc_and(highMask, laneValid, highBin, all);
    vector_int32_t mask127, zeroIdx, packedIndex, safeIndex;
    asc_duplicate_scalar(mask127, int32_t(127));
    asc_duplicate_scalar(zeroIdx, int32_t(0));
    asc_and(packedIndex, bins, mask127, all);
    asc_shiftright_scalar(packedIndex, packedIndex, 1, all);
    asc_select(safeIndex, packedIndex, zeroIdx, laneValid);
    vector_uint32_t gatherLow, gatherHigh;
    asc_gather(gatherLow, reinterpret_cast<__ubuf__ uint32_t*>(histLow),
               (vector_uint32_t&)safeIndex, lowMask);
    asc_gather(gatherHigh, reinterpret_cast<__ubuf__ uint32_t*>(histHigh),
               (vector_uint32_t&)safeIndex, highMask);
    vector_uint32_t lowLo, lowHi, highLo, highHi;
    asc_and(lowLo, gatherLow, mask16v, all);
    asc_shiftright_scalar(lowHi, gatherLow, 16, all);
    asc_and(highLo, gatherHigh, mask16v, all);
    asc_shiftright_scalar(highHi, gatherHigh, 16, all);
    vector_int32_t parity;
    asc_and(parity, bins, one, all);
    vector_bool odd;
    asc_eq_scalar(odd, parity, int32_t(1), all);
    vector_uint32_t lowSel, highSel, q;
    asc_select(lowSel, lowHi, lowLo, odd);
    asc_select(highSel, highHi, highLo, odd);
    asc_select(q, highSel, lowSel, highMask);
    asc_select(q, q, zeroU, laneValid);
    asc_storealign(qTemp, q, mask8);
}

__simd_vf__ inline void GroupAdd(__ubuf__ uint16_t* histLow, __ubuf__ uint16_t* histHigh,
                                 __ubuf__ uint32_t* binTemp)
{
    vector_bool mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t histLowVec, histHighVec;
    asc_loadalign(histLowVec, histLow);
    asc_loadalign(histHighVec, histHigh);
    vector_int32_t addBins;
    asc_loadalign(addBins, reinterpret_cast<__ubuf__ int32_t*>(binTemp));
    uint32_t bytes = 32U;
    vector_bool mask_b8 = asc_update_mask_b8(bytes);
    asc_frequency_histogram_bin0(histLowVec, (vector_uint8_t&)addBins, mask_b8);
    asc_frequency_histogram_bin1(histHighVec, (vector_uint8_t&)addBins, mask_b8);
    asc_storealign(histLow, histLowVec, mask_b16);
    asc_storealign(histHigh, histHighVec, mask_b16);
}

__aicore__ __forceinline__ void BuildGroupQ(__ubuf__ uint32_t* ids, uint32_t source,
                                            uint32_t expertOrigin, __ubuf__ uint32_t* routeQ,
                                            __ubuf__ uint32_t* masks, __ubuf__ uint32_t* firstK,
                                            __ubuf__ uint32_t* gcounts, __ubuf__ uint32_t* binTemp,
                                            __ubuf__ uint32_t* qTemp, __ubuf__ uint32_t* histLow,
                                            __ubuf__ uint32_t* histHigh, __ubuf__ uint32_t* maskTemp)
{
    __ubuf__ uint16_t* low = reinterpret_cast<__ubuf__ uint16_t*>(histLow);
    __ubuf__ uint16_t* high = reinterpret_cast<__ubuf__ uint16_t*>(histHigh);
    for (uint32_t i = 0; i < 128U; ++i) { low[i] = 0U; high[i] = 0U; }
    BuildGroupBatches(ids, source, masks, firstK, gcounts, maskTemp);
    const uint32_t expertEnd = expertOrigin + 192U;

    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t i = 0; i < 64U; ++i) binTemp[i] = 255U;
        for (uint32_t k = 0; k < kTopk; ++k) {
            const uint32_t expert = ids[t * kTopk + k];
            binTemp[k] = (expert >= expertOrigin && expert < expertEnd)
                             ? expert - expertOrigin + 1U : 255U;
        }
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        GroupQuery(low, high, binTemp, qTemp);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

        for (uint32_t k = 0; k < kTopk; ++k) {
            uint32_t value = qTemp[k];
            for (uint32_t kk = 0; kk < k; ++kk)
                if (ids[t * kTopk + kk] == ids[t * kTopk + k]) ++value;
            routeQ[t * kTopk + k] = value;
        }
        GroupAdd(low, high, binTemp);
        // GroupAdd's last read of binTemp must finish before the next scalar
        // rewrite of the same buffer (G2 input lifetime).
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
    }
}

__aicore__ __forceinline__ void PublishCount(const Context& c, uint32_t source,
                                             __ubuf__ uint32_t* record)
{
    SyncS3();
    StoreUb(c.CountSlot(source), reinterpret_cast<__ubuf__ uint8_t*>(record), kCountRecordBytes);
    Sync3S();
}

// Concatenate four squeezed batches into the two-word job list. Route word is
// exactly 256s + 8t + k; the final row is filled during row planning.
__aicore__ __forceinline__ uint32_t BuildJobs(__ubuf__ uint32_t* selected, __ubuf__ uint32_t* lengths,
                                              __ubuf__ uint32_t* jobs, uint32_t slotWords)
{
    uint32_t base = 0U;
    for (uint32_t batch = 0; batch < kBatchCount; ++batch) {
        const uint32_t count = lengths[batch * slotWords];
        if (count > 64U) Fail();
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t route = selected[batch * 64U + i];
            jobs[(base + i) * 2U] = route;
            jobs[(base + i) * 2U + 1U] = 0U;
        }
        base += count;
    }
    if (base > kTokens * kTopk) Fail();
    return base;
}

__aicore__ __forceinline__ void CompactToJobs(__ubuf__ uint32_t* ids, uint32_t source, uint32_t rank,
                                              __ubuf__ uint32_t* selected, __ubuf__ uint32_t* lengths,
                                              __ubuf__ uint32_t* jobs, uint32_t& jobCount,
                                              uint32_t slotWords)
{
    for (uint32_t batch = 0; batch < kBatchCount; ++batch)
        CompactBatch(reinterpret_cast<__ubuf__ int32_t*>(ids), batch, source,
                     kLocalExperts * rank, kLocalExperts * (rank + 1U), selected, lengths, slotWords);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    jobCount = BuildJobs(selected, lengths, jobs, slotWords);
}

// ---------------------------------------------------------------------------
// Metadata table staging and publication (R11/R12)
// ---------------------------------------------------------------------------
struct TableBuffers {
    __ubuf__ uint8_t* ids;
    __ubuf__ uint8_t* weights;
    __ubuf__ uint32_t* counts;   // 12
    __ubuf__ uint32_t* packed;   // 12
    __ubuf__ uint8_t* type;
    __ubuf__ uint8_t* dest;
    __ubuf__ uint8_t* relay;
};

__aicore__ __forceinline__ bool NeedFirstHopWeights(__ubuf__ uint32_t* ids, uint32_t rank,
                                                    __ubuf__ uint32_t* firstK,
                                                    __ubuf__ uint32_t* gcounts)
{
    for (uint32_t t = 0; t < kTokens; ++t) {
        if (gcounts[t] > 1U) {
            const uint32_t owner = ids[t * kTopk + firstK[t]];
            if (owner / kLocalExperts == rank) return true;
        }
    }
    return false;
}

// Build packed type/destination/relay rows from the verified IDs + route q.
__aicore__ __forceinline__ uint32_t BuildTableContent(uint32_t source, bool remote, uint32_t rank,
                                                      const TableBuffers& tb, bool weightsValid,
                                                      __ubuf__ uint32_t* routeQ,
                                                      __ubuf__ uint32_t* firstK,
                                                      __ubuf__ uint32_t* gcounts)
{
    __ubuf__ uint32_t* ids = reinterpret_cast<__ubuf__ uint32_t*>(tb.ids);
    __ubuf__ uint32_t* relayWords = reinterpret_cast<__ubuf__ uint32_t*>(tb.relay);
    const uint32_t total = tb.packed[12];
    if (total > kTokens * kTopk) Fail();
    for (uint32_t i = 0; i < total * 16U; ++i) relayWords[i] = 0U;

    for (uint32_t t = 0; t < kTokens; ++t) {
        const uint32_t remoteCount = remote ? gcounts[t] : 0U;
        const uint32_t ownerK = remote ? firstK[t] : 0U;
        for (uint32_t k = 0; k < kTopk; ++k) {
            const uint32_t expert = ids[t * kTopk + k];
            if (!IsLocalExpert(expert, rank)) continue;
            const uint32_t a = expert - kLocalExperts * rank;
            const uint32_t q = routeQ[t * kTopk + k];
            if (q >= 32U) Fail();
            const uint32_t pos = tb.packed[a] + q;
            if (pos >= kTokens * kTopk) Fail();
            __ubuf__ uint32_t* type = reinterpret_cast<__ubuf__ uint32_t*>(tb.type + pos * 32U);
            __ubuf__ uint32_t* dest = reinterpret_cast<__ubuf__ uint32_t*>(tb.dest + pos * 32U);
            __ubuf__ uint32_t* relay = reinterpret_cast<__ubuf__ uint32_t*>(tb.relay + pos * 64U);

            uint32_t kind = kTypeLocal;
            if (remote) {
                if (!IsRemoteHost(expert, source) || remoteCount <= 1U) kind = kTypeLocal;
                else if (k == ownerK) kind = kTypeFirstHop;
                else kind = kTypeTerminal;
            }
            if (kind == kTypeTerminal) {
                uint32_t ordinal = 0U;
                for (uint32_t kk = 0; kk <= k; ++kk) {
                    const uint32_t other = ids[t * kTopk + kk];
                    if (IsRemoteHost(other, source) && kk != ownerK) ++ordinal;
                }
                const uint32_t ownerExpert = ids[t * kTopk + ownerK];
                dest[0] = (((source + rank) % kRanks) * kLocalExperts + a) * kTokens + q;
                dest[1] = ownerExpert / kLocalExperts;
                dest[2] = (kRanks * source + t) * kTopk + ordinal;
            } else {
                dest[0] = source;
                dest[1] = t;
                dest[2] = k;
            }
            if (kind == kTypeFirstHop) {
                if (!weightsValid) Fail();
                __ubuf__ uint32_t* weights = reinterpret_cast<__ubuf__ uint32_t*>(tb.weights);
                relay[0] = remoteCount - 1U;
                relay[1] = weights[t * kTopk + k];
                uint32_t pair = 1U;
                for (uint32_t kk = 0; kk < kTopk && pair <= remoteCount - 1U; ++kk) {
                    if (kk == ownerK || !IsRemoteHost(ids[t * kTopk + kk], source)) continue;
                    const uint32_t memberExpert = ids[t * kTopk + kk];
                    const uint32_t memberQ = routeQ[t * kTopk + kk];
                    relay[pair * 2U] = memberExpert | (memberQ << 16U);
                    relay[pair * 2U + 1U] = weights[t * kTopk + kk];
                    ++pair;
                }
            }
            type[0] = kind;
        }
    }
    SyncS3();
    return total;
}

// Vector total/source_before/expert_base from the packed 32x16-word snapshot.
__simd_vf__ inline void PrefixVf(__ubuf__ uint32_t* countsAll, uint32_t source,
                                 __ubuf__ uint32_t* totalOut, __ubuf__ uint32_t* beforeOut,
                                 __ubuf__ uint32_t* baseOut, __ubuf__ uint32_t* scanTemp)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t twelve = 12U;
    const auto mask12 = asc_update_mask_b32(twelve);
    vector_int32_t lane = asc_arange(0);
    vector_int32_t fifteen, sixteen, sixtyThree;
    asc_duplicate_scalar(fifteen, int32_t(15));
    asc_duplicate_scalar(sixteen, int32_t(16));
    asc_duplicate_scalar(sixtyThree, int32_t(63));
    vector_int32_t expert;
    asc_and(expert, lane, fifteen, all);
    vector_bool valid;
    asc_lt_scalar(valid, expert, int32_t(kLocalExperts), all);
    vector_uint32_t zero;
    asc_duplicate_scalar(zero, uint32_t(0));

    vector_uint32_t totalVec, beforeVec;
    asc_duplicate_scalar(totalVec, uint32_t(0));
    asc_duplicate_scalar(beforeVec, uint32_t(0));
    for (uint32_t batch = 0; batch < 8U; ++batch) {
        vector_uint32_t values;
        asc_loadalign(values, countsAll + batch * 64U);
        vector_int32_t srcLane;
        asc_shiftright_scalar(srcLane, lane, 4, all);
        asc_add_scalar(srcLane, srcLane, int32_t(batch * 4U), all);
        vector_bool beforeSrc;
        asc_lt_scalar(beforeSrc, srcLane, int32_t(source), all);
        vector_bool beforeValid;
        asc_and(beforeValid, valid, beforeSrc, all);
        vector_uint32_t partTotal, partBefore;
        asc_select(partTotal, values, zero, valid);
        asc_select(partBefore, values, zero, beforeValid);
        asc_add(totalVec, totalVec, partTotal, all);
        asc_add(beforeVec, beforeVec, partBefore, all);
    }

    vector_int32_t index;
    vector_uint32_t g16, g32, g48;
    asc_add_scalar(index, lane, 16, all);
    asc_and(index, index, sixtyThree, all);
    asc_gather(g16, totalVec, (vector_uint32_t&)index);
    asc_add_scalar(index, lane, 32, all);
    asc_and(index, index, sixtyThree, all);
    asc_gather(g32, totalVec, (vector_uint32_t&)index);
    asc_add_scalar(index, lane, 48, all);
    asc_and(index, index, sixtyThree, all);
    asc_gather(g48, totalVec, (vector_uint32_t&)index);
    vector_uint32_t totalSum;
    asc_add(totalSum, totalVec, g16, all);
    asc_add(totalSum, totalSum, g32, all);
    asc_add(totalSum, totalSum, g48, all);
    asc_storealign(totalOut, totalSum, mask12);

    asc_add_scalar(index, lane, 16, all);
    asc_and(index, index, sixtyThree, all);
    asc_gather(g16, beforeVec, (vector_uint32_t&)index);
    asc_add_scalar(index, lane, 32, all);
    asc_and(index, index, sixtyThree, all);
    asc_gather(g32, beforeVec, (vector_uint32_t&)index);
    asc_add_scalar(index, lane, 48, all);
    asc_and(index, index, sixtyThree, all);
    asc_gather(g48, beforeVec, (vector_uint32_t&)index);
    vector_uint32_t beforeSum;
    asc_add(beforeSum, beforeVec, g16, all);
    asc_add(beforeSum, beforeSum, g32, all);
    asc_add(beforeSum, beforeSum, g48, all);
    asc_storealign(beforeOut, beforeSum, mask12);

    // Exclusive scan of the twelve totals.
    vector_uint32_t inclusive = totalSum;
    vector_int32_t shiftIndex;
    vector_uint32_t shifted, added;
    vector_bool active;
    const uint32_t distances[4] = {1U, 2U, 4U, 8U};
    for (uint32_t di = 0; di < 4U; ++di) {
        const uint32_t d = distances[di];
        asc_add_scalar(shiftIndex, lane, -int32_t(d), all);
        asc_max_scalar(shiftIndex, shiftIndex, 0, all);
        asc_gather(shifted, inclusive, (vector_uint32_t&)shiftIndex);
        asc_ge_scalar(active, lane, int32_t(d), all);
        asc_add(added, inclusive, shifted, all);
        asc_select(inclusive, added, inclusive, active);
    }
    vector_uint32_t exclusive;
    asc_sub(exclusive, inclusive, totalSum, all);
    asc_storealign(baseOut, exclusive, mask12);
    (void)scanTemp;
}

__aicore__ __forceinline__ void PrefixForSource(__ubuf__ uint32_t* countsAll, uint32_t source,
                                                __ubuf__ uint32_t* total, __ubuf__ uint32_t* before,
                                                __ubuf__ uint32_t* base)
{
    PrefixVf(countsAll, source, total, before, base, Ub<uint32_t>(24960U));
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
}

// Submit only: per non-empty expert, one 4B type burst, one 12B destination
// burst and one contiguous relay range. No per-expert drain.
__aicore__ __forceinline__ void SubmitTable(const Context& c, uint32_t source, const TableBuffers& tb,
                                            __ubuf__ uint32_t* countsAll, __ubuf__ uint32_t* total,
                                            __ubuf__ uint32_t* before, __ubuf__ uint32_t* base)
{
    PrefixForSource(countsAll, source, total, before, base);
    SyncS3();
    for (uint32_t a = 0; a < kLocalExperts; ++a) {
        const uint32_t rows = tb.counts[a];
        if (!rows) continue;
        const uint32_t rowStart = base[a] + before[a];
        const uint32_t packed = tb.packed[a];
        StoreUbStrided(c.meta + kMetaTokenType + uint64_t(rowStart) * 4U, tb.type + packed * 32U,
                       rows, 4U, 4U, 32U);
        StoreUbStrided(c.meta + kMetaDestination + uint64_t(rowStart) * 12U, tb.dest + packed * 32U,
                       rows, 12U, 12U, 32U);
        StoreUb(c.meta + kMetaRelay + uint64_t(rowStart) * 64U, tb.relay + packed * 64U, rows * 64U);
    }
}

// ---------------------------------------------------------------------------
// Output pipeline (R8/R9)
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ uint32_t NeededTokenMask(__ubuf__ uint32_t* jobs, uint32_t count)
{
    uint32_t mask = 0U;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t route = jobs[i * 2U];
        mask |= 1U << ((route >> 3U) & (kTokens - 1U));
    }
    return mask;
}

__aicore__ __forceinline__ bool PacketReady(__ubuf__ uint32_t* packet)
{
    for (uint32_t block = 0; block < kPacketBlocks; ++block)
        if (!AllWordsNotSentinel(packet + block * 128U, 8U)) return false;
    return true;
}

__aicore__ __forceinline__ void IssuePacket(const Context& c, uint32_t source, uint32_t token, bool polling)
{
    LoadUb(Ub<uint8_t>(kUbPackets + token * kPacketStride), c.PacketSlot(source, token),
           kPacketStride, polling);
}

// One receive round: start packet loads and the count load together, then
// re-probe only the packets that are still missing through the other cache
// view. Ready packets stay in place; counts are checked every round.
__aicore__ __forceinline__ void ReceiveStep(const Context& c, uint32_t source, uint32_t& missing,
                                            bool& countsReady)
{
    IssueCounts(c, Ub<uint32_t>(kUbCounts));
    for (uint32_t t = 0; t < kTokens; ++t)
        if (missing & (1U << t)) IssuePacket(c, source, t, true);
    Sync2S();
    countsReady = CheckCounts(Ub<uint32_t>(kUbCounts));
    uint32_t still = 0U, retry = 0U;
    for (uint32_t t = 0; t < kTokens; ++t) {
        if (!(missing & (1U << t))) continue;
        if (PacketReady(Ub<uint32_t>(kUbPackets + t * kPacketStride))) continue;
        still |= 1U << t;
        retry |= 1U << t;
    }
    if (retry) {
        for (uint32_t t = 0; t < kTokens; ++t)
            if (retry & (1U << t)) IssuePacket(c, source, t, false);
        Sync2S();
        for (uint32_t t = 0; t < kTokens; ++t)
            if (retry & (1U << t) &&
                PacketReady(Ub<uint32_t>(kUbPackets + t * kPacketStride)))
                still &= ~(1U << t);
    }
    missing = still;
}

__aicore__ __forceinline__ void RetryPackets(const Context& c, uint32_t source, uint32_t& missing)
{
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    while (missing) {
        bool countsReady = true;
        ReceiveStep(c, source, missing, countsReady);
        if (Expired(start)) Fail();
    }
}

__aicore__ __forceinline__ void PlanRowsAndIdentities(const Context& c, uint32_t source,
                                                      __ubuf__ uint32_t* ids, __ubuf__ uint32_t* routeQ,
                                                      __ubuf__ uint32_t* jobs, uint32_t jobCount,
                                                      __ubuf__ uint32_t* countsAll, bool writeTotals)
{
    __ubuf__ uint32_t* total = Ub<uint32_t>(kUbTotal);
    __ubuf__ uint32_t* before = Ub<uint32_t>(kUbBefore);
    __ubuf__ uint32_t* base = Ub<uint32_t>(kUbBase);
    PrefixForSource(countsAll, source, total, before, base);
    if (writeTotals) {
        __ubuf__ uint32_t* packedTotals = Ub<uint32_t>(kUbTotals64);
        for (uint32_t a = 0; a < kLocalExperts; ++a) {
            packedTotals[a * 2U] = total[a];
            packedTotals[a * 2U + 1U] = 0U;
        }
        SyncS3();
        StoreUb(c.totals, reinterpret_cast<__ubuf__ uint8_t*>(packedTotals), 96U);
    }
    __ubuf__ uint32_t* identity = Ub<uint32_t>(kUbIdentities);
    for (uint32_t i = 0; i < jobCount; ++i) {
        const uint32_t route = jobs[i * 2U];
        const uint32_t token = (route >> 3U) & (kTokens - 1U);
        const uint32_t k = route & (kTopk - 1U);
        const uint32_t expert = ids[token * kTopk + k];
        if (!IsLocalExpert(expert, c.rank)) Fail();
        const uint32_t a = expert - kLocalExperts * c.rank;
        const uint32_t q = routeQ[token * kTopk + k];
        if (q >= 32U) Fail();
        jobs[i * 2U + 1U] = base[a] + before[a] + q;
        __ubuf__ uint32_t* slot = identity + i * 8U;
        slot[0] = source;
        slot[1] = token;
        slot[2] = k;
        slot[3] = expert;
    }
    SyncS3();
}

__aicore__ __forceinline__ void OutputJobs(const Context& c, uint32_t source, __ubuf__ uint32_t* jobs,
                                           uint32_t jobCount)
{
    __ubuf__ uint32_t* identity = Ub<uint32_t>(kUbIdentities);
    for (uint32_t i = 0; i < jobCount; ++i) {
        const uint32_t route = jobs[i * 2U];
        const uint32_t row = jobs[i * 2U + 1U];
        const uint32_t token = (route >> 3U) & (kTokens - 1U);
        __ubuf__ uint8_t* packet = Ub<uint8_t>(kUbPackets + token * kPacketStride);
        StoreUb(c.expand_x + uint64_t(row) * kHidden, packet, kHidden);
        StoreUb(c.out_scales + uint64_t(row) * kScaleBytes, packet + kHidden, kScaleBytes);
        StoreUb(c.identities + uint64_t(row) * 16U,
                reinterpret_cast<__ubuf__ uint8_t*>(identity + i * 8U), 16U);
    }
    (void)source;
    Sync3S();
}

// ---------------------------------------------------------------------------
// Sender (R7): three immutable frames, one completion point per round
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ bool SendRound(const Context& c, uint32_t source, const uint32_t* tokens,
                                          uint32_t count, __gm__ uint8_t* denseX, __gm__ uint8_t* denseS,
                                          __ubuf__ uint32_t* ids, bool defer)
{
    if (count > 3U) Fail();
    for (uint32_t idx = 0; idx < count; ++idx) {
        const uint32_t token = tokens[idx];
        __ubuf__ uint8_t* frame = Ub<uint8_t>(kUbFrames + idx * kPacketStride);
        for (uint32_t i = 0; i < kPacketSend; ++i) frame[i] = 0U;
        LoadUb(frame, denseX + uint64_t(token) * kHidden, kHidden, false);
        LoadUb(frame + kHidden, denseS + uint64_t(token) * kScaleBytes, kScaleBytes, false);
    }
    Sync2S();
    SyncS3();
    bool submitted = false;
    for (uint32_t idx = 0; idx < count; ++idx) {
        const uint32_t token = tokens[idx];
        __ubuf__ uint8_t* frame = Ub<uint8_t>(kUbFrames + idx * kPacketStride);
        uint32_t mask = 0U;
        for (uint32_t k = 0; k < kTopk; ++k) {
            const uint32_t dest = ids[token * kTopk + k] / kLocalExperts;
            if (dest / kRanksPerHost == c.rank / kRanksPerHost)
                mask |= 1U << (dest % kRanksPerHost);
        }
        for (uint32_t d = 0; d < kRanksPerHost; ++d) {
            if (!(mask & (1U << d))) continue;
            StoreUb(c.Peer(c.host + d, c.fOff + uint64_t(kPacketArenaOffset) +
                           uint64_t(kRanks * source + token) * kPacketStride), frame, kPacketSend);
            submitted = true;
        }
    }
    if (!defer) Sync3S();
    return submitted;
}

// ---------------------------------------------------------------------------
// Control diffusion (R10)
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ uint32_t PublisherTarget(const Context& c, uint32_t worker)
{
    if (worker < 4U) return c.host + 4U * c.group + (c.lane + worker) % 4U;
    return c.host + 4U * ((c.group + (worker - 3U)) % 4U) + c.lane;
}

__aicore__ __forceinline__ uint32_t OwnerSource(const Context& c, uint32_t worker)
{
    const uint32_t group = (c.group + 1U + worker / 2U) % 4U;
    const uint32_t host = (worker % 2U == 0U) ? c.host : c.other;
    return host + 4U * group + c.lane;
}

__aicore__ __forceinline__ void PublishLocalSource(const Context& c, uint32_t worker)
{
    LoadUb(Ub<uint8_t>(0U), c.topk_in, kTopkBytes, false);
    Sync2S();
    Sync23();
    const uint32_t target = PublisherTarget(c, worker);
    const uint64_t slot = c.tOff + uint64_t(kMirrorSlotBytes) * c.rank;
    StoreUb(c.Peer(target, slot), Ub<uint8_t>(0U), kIdsBytes);
    StoreUb(c.Peer(target, slot + kIdsBytes), Ub<uint8_t>(kIdsBytes), kWeightsBytes);
    Sync3S();
}

__aicore__ __forceinline__ void PairedPublish(const Context& c, uint32_t worker)
{
    __ubuf__ uint8_t* ids = Ub<uint8_t>(0U);
    WaitInboxHalf(c, 0U, ids);
    Sync23();
    const uint32_t target = PublisherTarget(c, worker);
    const uint64_t slot = c.tOff + uint64_t(kMirrorSlotBytes) * c.pairedSource;
    StoreUb(c.Peer(target, slot), ids, kIdsBytes);
    if (worker == 0U) StoreUb(c.Local(c.fOff + kSenderCacheOffset), ids, kIdsBytes);
    __ubuf__ uint8_t* weights = Ub<uint8_t>(kUbWeightHalf);
    WaitInboxHalf(c, kIdsBytes, weights);
    Sync23();
    StoreUb(c.Peer(target, slot + kIdsBytes), weights, kWeightsBytes);
    Sync3S();
}

__aicore__ __forceinline__ void OwnerForward(const Context& c, uint32_t worker)
{
    const uint32_t src = OwnerSource(c, worker);
    __ubuf__ uint8_t* ids = Ub<uint8_t>(0U);
    WaitIds(c, c.rank, src, ids);
    Sync23();
    for (uint32_t j = 1U; j <= 3U; ++j) {
        const uint32_t target = c.host + 4U * c.group + (c.lane + j) % 4U;
        StoreUb(c.Peer(target, c.tOff + uint64_t(kMirrorSlotBytes) * src), ids, kIdsBytes);
    }
    __ubuf__ uint8_t* weights = Ub<uint8_t>(kUbWeightHalf);
    WaitWeights(c, c.rank, src, weights);
    Sync23();
    for (uint32_t j = 1U; j <= 3U; ++j) {
        const uint32_t target = c.host + 4U * c.group + (c.lane + j) % 4U;
        StoreUb(c.Peer(target, c.tOff + uint64_t(kMirrorSlotBytes) * src + kIdsBytes), weights,
                kWeightsBytes);
    }
    Sync3S();
}

// ---------------------------------------------------------------------------
// Remote metadata worker (R11/R12/R13)
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void RemoteTables(const Context& c, uint32_t source, const TableBuffers& tb,
                                             bool quietAfterContent, bool prefetchCounts)
{
    __ubuf__ uint32_t* ids = reinterpret_cast<__ubuf__ uint32_t*>(tb.ids);
    __ubuf__ uint32_t* routeQ = Ub<uint32_t>(kUbMetaRouteQ);
    __ubuf__ uint32_t* masks = Ub<uint32_t>(kUbGroupMasks);
    __ubuf__ uint32_t* firstK = Ub<uint32_t>(kUbGroupFirstK);
    __ubuf__ uint32_t* gcounts = Ub<uint32_t>(kUbGroupCounts);
    BuildCountsRecord(ids, c.rank, Ub<uint16_t>(kUbMetaHistAcc), tb.counts, tb.packed,
                      Ub<uint32_t>(kUbMetaVecScan));
    BuildGroupQ(ids, source, 192U * (c.rank / kRanksPerHost), routeQ, masks, firstK, gcounts,
                Ub<uint32_t>(kUbMetaVecBin), Ub<uint32_t>(kUbMetaVecQ),
                Ub<uint32_t>(kUbMetaVecHistLow), Ub<uint32_t>(kUbMetaVecHistHigh),
                Ub<uint32_t>(kUbMetaVecMask));
    const bool needWeights = NeedFirstHopWeights(ids, c.rank, firstK, gcounts);
    if (needWeights) LoadUb(tb.weights, c.Mirror(c.rank, source) + kIdsBytes, kIdsBytes, true);
    if (prefetchCounts) IssueCounts(c, Ub<uint32_t>(kUbMetaCounts));
    if (needWeights) {
        Sync2S();
        if (!AllWordsNotSentinel(reinterpret_cast<__ubuf__ uint32_t*>(tb.weights), kIdsBytes / 4U)) {
            WaitWeights(c, c.rank, source, tb.weights);
        }
    }
    BuildTableContent(source, true, c.rank, tb, needWeights, routeQ, firstK, gcounts);
    if (quietAfterContent) QuietPeer(c, c.pairedRank);

    if (prefetchCounts) {
        Sync2S();
        if (!CheckCounts(Ub<uint32_t>(kUbMetaCounts))) WaitAllCounts(c, Ub<uint32_t>(kUbMetaCounts));
    } else {
        WaitAllCounts(c, Ub<uint32_t>(kUbMetaCounts));
    }
    SubmitTable(c, source, tb, Ub<uint32_t>(kUbMetaCounts), Ub<uint32_t>(kUbMetaRows),
                Ub<uint32_t>(kUbMetaRows + 64U), Ub<uint32_t>(kUbMetaRows + 128U));
    Sync3S();
}

// ---------------------------------------------------------------------------
// Per-core roles (A 12.2)
// ---------------------------------------------------------------------------
// Transpose source-major counts into six 64-lane expert-major vectors and run
// a continuous inclusive scan with a carry into the next vector.
__simd_vf__ inline void SendCountsVf(__ubuf__ uint32_t* countsAll, __ubuf__ uint32_t* out,
                                     __ubuf__ uint32_t* scanTemp)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_int32_t thirtyOne, sixteen, sixtyThree;
    asc_duplicate_scalar(thirtyOne, int32_t(31));
    asc_duplicate_scalar(sixteen, int32_t(16));
    asc_duplicate_scalar(sixtyThree, int32_t(63));
    vector_int32_t sourceLane, expertLane, index;
    asc_and(sourceLane, lane, thirtyOne, all);
    asc_shiftright_scalar(expertLane, lane, 5, all);
    vector_uint32_t carry;
    asc_duplicate_scalar(carry, uint32_t(0));
    vector_int32_t index63;
    asc_duplicate_scalar(index63, int32_t(63));

    const uint32_t distances[6] = {1U, 2U, 4U, 8U, 16U, 32U};
    for (uint32_t pair = 0; pair < 6U; ++pair) {
        asc_add_scalar(expertLane, expertLane, 0, all);
        vector_int32_t pairExpert;
        asc_add_scalar(pairExpert, expertLane, int32_t(2U * pair), all);
        asc_mul_scalar(index, sourceLane, 16, all);
        asc_add(index, index, pairExpert, all);
        vector_uint32_t values;
        asc_gather(values, countsAll, (vector_uint32_t&)index, all);
        vector_uint32_t inclusive = values;
        vector_int32_t shiftIndex;
        vector_uint32_t shifted, added;
        vector_bool active;
        for (uint32_t di = 0; di < 6U; ++di) {
            const uint32_t d = distances[di];
            asc_add_scalar(shiftIndex, lane, -int32_t(d), all);
            asc_max_scalar(shiftIndex, shiftIndex, 0, all);
            asc_gather(shifted, inclusive, (vector_uint32_t&)shiftIndex);
            asc_ge_scalar(active, lane, int32_t(d), all);
            asc_add(added, inclusive, shifted, all);
            asc_select(inclusive, added, inclusive, active);
        }
        asc_add(inclusive, inclusive, carry, all);
        asc_storealign(out + pair * 64U, inclusive, all);
        asc_gather(carry, inclusive, (vector_uint32_t&)index63);
    }
    (void)scanTemp;
}

__aicore__ __forceinline__ void CoreZero(const Context& c)
{
    LoadUb(Ub<uint8_t>(0U), c.topk_in, kTopkBytes, false);
    Sync2S();
    StageAndPut(c, c.pairedRank, c.tOff + kMirrorBytes, Ub<uint8_t>(0U), kTopkBytes);
    QuietPeer(c, c.pairedRank);

    WaitAllCounts(c, Ub<uint32_t>(kUbCounts));
    __ubuf__ uint32_t* counts = Ub<uint32_t>(kUbCounts);
    __ubuf__ uint32_t* out = Ub<uint32_t>(kUbMetaRows);
    SendCountsVf(counts, out, Ub<uint32_t>(24960U));
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    const uint32_t flat = out[kLocalExperts * kRanks - 1U];
    __ubuf__ uint32_t* desc = Ub<uint32_t>(14336U);
    desc[0] = kDescriptorMagic;
    desc[1] = kDescriptorVersion;
    desc[2] = flat;
    desc[3] = 0U;
    desc[4] = kRanks;
    desc[5] = kTokens;
    desc[6] = kTopk;
    desc[7] = kExperts;
    SyncS3();
    StoreUb(c.meta + kMetaSendCounts, reinterpret_cast<__ubuf__ uint8_t*>(out),
            kLocalExperts * kRanks * 4U);
    StoreUb(c.meta + kMetaDescriptor, reinterpret_cast<__ubuf__ uint8_t*>(desc), 32U);
    Sync3S();
}

__aicore__ __forceinline__ void CoreDense(const Context& c)
{
    const uint32_t index = c.core - 1U;
    const uint32_t starts[9] = {0U, 14848U, 29696U, 44544U, 59392U, 74240U, 89088U, 103936U, 118272U};
    const uint32_t start = starts[index], bytes = starts[index + 1U] - starts[index];
    LoadUb(Ub<uint8_t>(0U), c.dense_in + start, bytes, false);
    Sync2S();
    StageAndPut(c, c.pairedRank, c.vOff + start, Ub<uint8_t>(0U), bytes);

    const uint32_t source = c.other + index;
    WaitIds(c, c.rank, source, Ub<uint8_t>(0U));
    TableBuffers tb{Ub<uint8_t>(0U), Ub<uint8_t>(kUbWeightHalf), Ub<uint32_t>(kUbMetaSeen),
                    Ub<uint32_t>(kUbMetaPacked), Ub<uint8_t>(kUbMetaType), Ub<uint8_t>(kUbMetaDest),
                    Ub<uint8_t>(kUbMetaRelay)};
    RemoteTables(c, source, tb, true, false);
}

__aicore__ __forceinline__ void CorePaired(const Context& c)
{
    const uint32_t worker = c.core - 9U;
    PairedPublish(c, worker);
    if (c.core <= 12U) {
        const uint32_t source = c.other + 8U + worker;
        WaitIds(c, c.rank, source, Ub<uint8_t>(0U));
        TableBuffers tb{Ub<uint8_t>(0U), Ub<uint8_t>(kUbWeightHalf), Ub<uint32_t>(kUbMetaSeen),
                        Ub<uint32_t>(kUbMetaPacked), Ub<uint8_t>(kUbMetaType), Ub<uint8_t>(kUbMetaDest),
                        Ub<uint8_t>(kUbMetaRelay)};
        RemoteTables(c, source, tb, false, true);
    }
}

__aicore__ __forceinline__ void CoreOwner(const Context& c)
{
    const uint32_t worker = c.core - 16U;
    OwnerForward(c, worker);
    if ((c.core & 1U) == 0U) {
        const uint32_t source = c.other + 12U + (c.core - 16U) / 2U;
        WaitIds(c, c.rank, source, Ub<uint8_t>(0U));
        TableBuffers tb{Ub<uint8_t>(0U), Ub<uint8_t>(kUbWeightHalf), Ub<uint32_t>(kUbMetaSeen),
                        Ub<uint32_t>(kUbMetaPacked), Ub<uint8_t>(kUbMetaType), Ub<uint8_t>(kUbMetaDest),
                        Ub<uint8_t>(kUbMetaRelay)};
        RemoteTables(c, source, tb, false, true);
    }
}

// Shared output receive + row plan + output for a source whose counts/jobs are ready.
__aicore__ __forceinline__ void FinishOutput(const Context& c, uint32_t source, __ubuf__ uint32_t* ids,
                                             __ubuf__ uint32_t* jobs, uint32_t jobCount,
                                             const __ubuf__ uint32_t* preloadedCounts,
                                             __ubuf__ uint32_t* selected, __ubuf__ uint32_t* lengths,
                                             bool pendingSender, bool writeTotals)
{
    if (jobCount) {
        BuildGroupQ(ids, source, 192U * (c.rank / kRanksPerHost), Ub<uint32_t>(kUbRouteQ),
                    Ub<uint32_t>(kUbGroupMasks), Ub<uint32_t>(kUbGroupFirstK),
                    Ub<uint32_t>(kUbGroupCounts), Ub<uint32_t>(kUbVecBin), Ub<uint32_t>(kUbVecQ),
                    Ub<uint32_t>(kUbVecHistLow), Ub<uint32_t>(kUbVecHistHigh),
                    Ub<uint32_t>(kUbVecMask));
    }
    (void)preloadedCounts;
    uint32_t missing = NeededTokenMask(jobs, jobCount);
    bool countsReady = false;
    if (preloadedCounts) {
        Sync2S();
        countsReady = CheckCounts(const_cast<__ubuf__ uint32_t*>(preloadedCounts));
    }
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    while (!countsReady) {
        ReceiveStep(c, source, missing, countsReady);
        if (!countsReady && Expired(start)) Fail();
    }
    PlanRowsAndIdentities(c, source, ids, Ub<uint32_t>(kUbRouteQ), jobs, jobCount,
                          Ub<uint32_t>(kUbCounts), writeTotals);
    RetryPackets(c, source, missing);
    if (pendingSender) Sync3S();
    Sync23();
    OutputJobs(c, source, jobs, jobCount);
    (void)selected;
    (void)lengths;
}

__aicore__ __forceinline__ void CoreSenderOutput(const Context& c)
{
    const uint32_t worker = c.core - 22U;
    const uint32_t outputSource = c.host + worker;
    uint32_t localTokens[3] = {0U, 0U, 0U}, pairedTokens[3] = {0U, 0U, 0U};
    uint32_t localCount = 0U, pairedCount = 0U;
    for (uint32_t flat = 0; flat < 2U * kTokens; ++flat) {
        if (flat % 15U != worker) continue;
        if (flat < kTokens) localTokens[localCount++] = flat;
        else pairedTokens[pairedCount++] = flat - kTokens;
    }

    LoadUb(Ub<uint8_t>(kUbSenderIds), c.topk_in, kIdsBytes, false);
    Sync2S();
    SendRound(c, c.rank, localTokens, localCount, c.dense_in, c.dense_in + kXBytes,
              Ub<uint32_t>(kUbSenderIds), false);

    WaitIds(c, outputSource, outputSource, Ub<uint8_t>(kUbIds));
    __ubuf__ uint32_t* ids = Ub<uint32_t>(kUbIds);
    __ubuf__ uint32_t* countsSelf = Ub<uint32_t>(kUbSelfCounts);
    BuildCountsRecord(ids, c.rank, Ub<uint16_t>(kUbHistAcc), countsSelf, Ub<uint32_t>(kUbPacked),
                      Ub<uint32_t>(kUbVecScan));
    PublishCount(c, outputSource, countsSelf);
    uint32_t jobCount = 0U;
    CompactToJobs(ids, outputSource, c.rank, Ub<uint32_t>(kUbSelected), Ub<uint32_t>(kUbLengths),
                  Ub<uint32_t>(kUbJobs), jobCount, kLengthSlotWords);

    WaitSenderCache(c, Ub<uint8_t>(kUbSenderIds));
    WaitPairedDense(c);
    const bool pending = SendRound(c, c.pairedSource, pairedTokens, pairedCount, c.Local(c.vOff),
                                   c.Local(c.vOff + kXBytes), Ub<uint32_t>(kUbSenderIds), true);
    FinishOutput(c, outputSource, ids, Ub<uint32_t>(kUbJobs), jobCount, nullptr,
                 Ub<uint32_t>(kUbSelected), Ub<uint32_t>(kUbLengths), pending, false);
}

__aicore__ __forceinline__ void CoreOutputOnly(const Context& c)
{
    const uint32_t outputSource = c.host + 15U;
    WaitIds(c, outputSource, outputSource, Ub<uint8_t>(kUbIds));
    __ubuf__ uint32_t* ids = Ub<uint32_t>(kUbIds);
    __ubuf__ uint32_t* countsSelf = Ub<uint32_t>(kUbSelfCounts);
    BuildCountsRecord(ids, c.rank, Ub<uint16_t>(kUbHistAcc), countsSelf, Ub<uint32_t>(kUbPacked),
                      Ub<uint32_t>(kUbVecScan));
    PublishCount(c, outputSource, countsSelf);
    uint32_t jobCount = 0U;
    CompactToJobs(ids, outputSource, c.rank, Ub<uint32_t>(kUbSelected), Ub<uint32_t>(kUbLengths),
                  Ub<uint32_t>(kUbJobs), jobCount, kLengthSlotWords);
    FinishOutput(c, outputSource, ids, Ub<uint32_t>(kUbJobs), jobCount, nullptr,
                 Ub<uint32_t>(kUbSelected), Ub<uint32_t>(kUbLengths), false, true);
}

__aicore__ __forceinline__ void CoreLocalAndRemote(const Context& c)
{
    const uint32_t index = c.core - 38U;
    if (c.core >= 49U) PublishLocalSource(c, c.core - 49U);
    const uint32_t localSource = c.host + index;
    const uint32_t remoteSource = c.other + index;

    /* ---- Uj LOCAL content, high UB, no weights/token/counts ---- */
    WaitIds(c, localSource, localSource, Ub<uint8_t>(kUbIds));
    __ubuf__ uint32_t* ids = Ub<uint32_t>(kUbIds);
    __ubuf__ uint32_t* localCounts = Ub<uint32_t>(kUbLocalHist);
    BuildCountsRecord(ids, c.rank, Ub<uint16_t>(kUbHistAcc), localCounts,
                      Ub<uint32_t>(kUbLocalPacked), Ub<uint32_t>(kUbVecScan));
    __ubuf__ uint32_t* routeQ = Ub<uint32_t>(kUbRouteQ);
    __ubuf__ uint32_t* groupMasks = Ub<uint32_t>(kUbGroupMasks);
    __ubuf__ uint32_t* groupFirstK = Ub<uint32_t>(kUbGroupFirstK);
    __ubuf__ uint32_t* groupCounts = Ub<uint32_t>(kUbGroupCounts);
    BuildGroupQ(ids, localSource, 192U * (c.rank / kRanksPerHost), routeQ, groupMasks,
                groupFirstK, groupCounts, Ub<uint32_t>(kUbVecBin), Ub<uint32_t>(kUbVecQ),
                Ub<uint32_t>(kUbVecHistLow), Ub<uint32_t>(kUbVecHistHigh),
                Ub<uint32_t>(kUbVecMask));
    TableBuffers local{Ub<uint8_t>(kUbIds), Ub<uint8_t>(kUbWeightHalf), localCounts,
                       Ub<uint32_t>(kUbLocalPacked), Ub<uint8_t>(kUbLocalType),
                       Ub<uint8_t>(kUbLocalDest), Ub<uint8_t>(kUbLocalRelay)};
    BuildTableContent(localSource, false, c.rank, local, false, routeQ, groupFirstK, groupCounts);

    /* ---- switch to Xj: publish counts, jobs, prefetch counts ---- */
    WaitIds(c, c.rank, remoteSource, Ub<uint8_t>(kUbIds));
    __ubuf__ uint32_t* xCounts = Ub<uint32_t>(kUbSelfCounts);
    BuildCountsRecord(ids, c.rank, Ub<uint16_t>(kUbHistAcc), xCounts, Ub<uint32_t>(kUbPacked),
                      Ub<uint32_t>(kUbVecScan));
    BuildGroupQ(ids, remoteSource, 192U * (c.rank / kRanksPerHost), routeQ, groupMasks,
                groupFirstK, groupCounts, Ub<uint32_t>(kUbVecBin), Ub<uint32_t>(kUbVecQ),
                Ub<uint32_t>(kUbVecHistLow), Ub<uint32_t>(kUbVecHistHigh),
                Ub<uint32_t>(kUbVecMask));
    PublishCount(c, remoteSource, xCounts);
    IssueCounts(c, Ub<uint32_t>(kUbCounts));
    uint32_t jobCount = 0U;
    CompactToJobs(ids, remoteSource, c.rank, Ub<uint32_t>(kUbSelected), Ub<uint32_t>(kUbLengths),
                  Ub<uint32_t>(kUbJobs), jobCount, kLengthSlotWords);

    /* ---- counts ready: Uj row starts, submit LOCAL tables, Xj plan ---- */
    bool countsReady = false;
    uint32_t missing = NeededTokenMask(Ub<uint32_t>(kUbJobs), jobCount);
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    while (!countsReady) {
        ReceiveStep(c, remoteSource, missing, countsReady);
        if (!countsReady && Expired(start)) Fail();
    }
    __ubuf__ uint32_t* ujTotal = Ub<uint32_t>(kUbTotal);
    __ubuf__ uint32_t* ujBefore = Ub<uint32_t>(kUbBefore);
    __ubuf__ uint32_t* ujBase = Ub<uint32_t>(kUbBase);
    PrefixForSource(Ub<uint32_t>(kUbCounts), localSource, ujTotal, ujBefore, ujBase);
    __ubuf__ uint32_t* ujRows = Ub<uint32_t>(kUbLocalRows);
    for (uint32_t a = 0; a < kLocalExperts; ++a) ujRows[a] = ujBase[a] + ujBefore[a];
    SubmitTable(c, localSource, local, Ub<uint32_t>(kUbCounts), ujTotal, ujBefore, ujBase);
    PlanRowsAndIdentities(c, remoteSource, ids, routeQ, Ub<uint32_t>(kUbJobs), jobCount,
                          Ub<uint32_t>(kUbCounts), false);
    RetryPackets(c, remoteSource, missing);
    Sync3S();  // LOCAL metadata must finish before the Xj output
    Sync23();
    OutputJobs(c, remoteSource, Ub<uint32_t>(kUbJobs), jobCount);
}

__aicore__ __forceinline__ void CoreSourceAndRemote(const Context& c)
{
    PublishLocalSource(c, 6U);

    LoadUb(Ub<uint8_t>(0U), c.topk_in, kTopkBytes, false);
    Sync2S();
    __ubuf__ uint32_t* ids = Ub<uint32_t>(0U);
    __ubuf__ uint32_t* weights = Ub<uint32_t>(kWeightsBytes);
    __ubuf__ uint32_t* masks = Ub<uint32_t>(kUbGroupMasks);
    __ubuf__ uint32_t* firstK = Ub<uint32_t>(kUbGroupFirstK);
    __ubuf__ uint32_t* gcounts = Ub<uint32_t>(kUbGroupCounts);
    __ubuf__ uint32_t* outWeights = Ub<uint32_t>(20480U);
    BuildGroupQ(ids, c.rank, 192U * (c.rank / kRanksPerHost), Ub<uint32_t>(kUbMetaRouteQ),
                masks, firstK, gcounts, Ub<uint32_t>(kUbMetaVecBin), Ub<uint32_t>(kUbMetaVecQ),
                Ub<uint32_t>(kUbMetaVecHistLow), Ub<uint32_t>(kUbMetaVecHistHigh),
                Ub<uint32_t>(kUbMetaVecMask));
    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t k = 0; k < kTopk; ++k) outWeights[t * kTopk + k] = weights[t * kTopk + k];
        if (gcounts[t] > 1U) outWeights[t * kTopk + firstK[t]] = kOneBits;
    }
    SyncS3();
    StoreUb(c.meta + kMetaSourceMask, reinterpret_cast<__ubuf__ uint8_t*>(masks), 128U);
    StoreUb(c.meta + kMetaSourceWeights, reinterpret_cast<__ubuf__ uint8_t*>(outWeights), 1024U);
    Sync3S();

    const uint32_t source = c.other + 15U;
    WaitIds(c, c.rank, source, Ub<uint8_t>(kUbIds));
    TableBuffers tb{Ub<uint8_t>(kUbIds), Ub<uint8_t>(kUbWeightHalf), Ub<uint32_t>(kUbMetaSeen),
                    Ub<uint32_t>(kUbMetaPacked), Ub<uint8_t>(kUbMetaType), Ub<uint8_t>(kUbMetaDest),
                    Ub<uint8_t>(kUbMetaRelay)};
    RemoteTables(c, source, tb, false, true);
}

__aicore__ __forceinline__ void DispatchCore(const Context& c)
{
    if (c.core == 0U) return CoreZero(c);
    if (c.core <= 8U) return CoreDense(c);
    if (c.core <= 15U) return CorePaired(c);
    if (c.core <= 21U) return CoreOwner(c);
    if (c.core <= 36U) return CoreSenderOutput(c);
    if (c.core == 37U) return CoreOutputOnly(c);
    if (c.core <= 53U) return CoreLocalAndRemote(c);
    if (c.core == 54U) {
        PublishLocalSource(c, 5U);
        WaitFullMirror(c);
        return;
    }
    return CoreSourceAndRemote(c);
}

// ---------------------------------------------------------------------------
// Sentinel prefill and timed entry
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void FillRegion(__gm__ uint8_t* base, uint64_t bytes, uint32_t core)
{
    __ubuf__ uint32_t* chunk = Ub<uint32_t>(0U);
    FillSentinel(chunk, 1024U);
    SyncS3();
    for (uint64_t offset = uint64_t(core) * 4096U; offset < bytes; offset += uint64_t(kCores) * 4096U) {
        const uint32_t remain = uint32_t(bytes - offset);
        StoreUb(base + offset, reinterpret_cast<__ubuf__ uint8_t*>(chunk),
                remain < 4096U ? remain : 4096U, true);
    }
    Sync3S();
}

__aicore__ inline void prefill_impl(__gm__ uint8_t* comm_args, int64_t ffts_val, int32_t num_samples)
{
    if (AscendC::GetBlockNum() != kCores || num_samples < 1 || num_samples > 113) Fail();
    util_set_ffts_config(uint64_t(ffts_val));
    const auto view = comm::MakeTransportView(reinterpret_cast<const __gm__ CommArgs*>(comm_args));
    const uint32_t core = uint32_t(AscendC::GetBlockIdx());
    __gm__ uint8_t* self = view.local_ptr();
    for (uint32_t sample = 0; sample < uint32_t(num_samples); ++sample) {
        FillRegion(self + kTBase + uint64_t(sample) * kTStride, kTopkRegionBytes, core);
        FillRegion(self + kVBase + uint64_t(sample) * kVStride, kDenseBytes, core);
        FillRegion(self + kFBase + uint64_t(sample) * kFStride, kFUsedBytes, core);
    }
    Drain();
}

__aicore__ inline void dispatch_impl(__gm__ uint8_t* topk_in, __gm__ uint8_t* dense_in,
                                     __gm__ uint8_t* expand_x, __gm__ uint8_t* out_scales,
                                     __gm__ uint8_t* identities, __gm__ uint8_t* totals,
                                     __gm__ uint8_t* meta, __gm__ uint8_t* comm_args,
                                     int32_t rank, int32_t sample, int64_t ffts_val)
{
    if (AscendC::GetBlockNum() != kCores) Fail();
    util_set_ffts_config(uint64_t(ffts_val));
    Context c{};
    c.view = comm::MakeTransportView(reinterpret_cast<const __gm__ CommArgs*>(comm_args));
    if (!c.view.is_rdma()) Fail();
    c.topk_in = topk_in;
    c.dense_in = dense_in;
    c.expand_x = expand_x;
    c.out_scales = out_scales;
    c.identities = identities;
    c.totals = totals;
    c.meta = meta;
    c.rank = uint32_t(rank);
    c.core = uint32_t(AscendC::GetBlockIdx());
    c.sample = uint32_t(sample);
    c.host = c.rank / kRanksPerHost * kRanksPerHost;
    c.other = (c.host + kRanksPerHost) % kRanks;
    c.localRank = c.rank % kRanksPerHost;
    c.group = c.localRank / 4U;
    c.lane = c.localRank % 4U;
    c.pairedSource = c.other + c.localRank;
    c.pairedRank = (c.rank + kRanksPerHost) % kRanks;
    c.tOff = kTBase + uint64_t(c.sample) * kTStride;
    c.vOff = kVBase + uint64_t(c.sample) * kVStride;
    c.fOff = kFBase + uint64_t(c.sample) * kFStride;
    c.self = c.view.local_ptr();
    DispatchCore(c);
    Drain();
}

}  // namespace opt38a
}  // namespace deep_ep
