// Copyright (c) 2026
// opt38 A / token_in_dispatch: 32-rank, 16-per-host, 56-AIV Dispatch kernel.
//
// This is a dedicated, fixed-shape implementation of the reproduction spec.
// It is intentionally independent from the general LL dispatch kernel: the
// GM layout, UB offsets, per-core roles and the 658080-byte six-table buffer
// are the ones frozen by the spec, so changing them is a contract change.
//
// Correctness-first choices (spec 25.2): every asynchronous producer that is
// consumed by a different pipe is waited explicitly at its real dependency.
// The per-core role map, addresses and table semantics are still the fixed A
// ones; later optimisation may only move these waits, not the layout.
#pragma once

#include <cstdint>

#include <kernel_operator.h>
#ifdef DEEPEP_LL_RDMA
#include <shmem.h>
#endif

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/comm/transport.hpp>
#include <deep_ep/comm/comm_args.hpp>

namespace deep_ep {
namespace opt38a {

// ---------------------------------------------------------------------------
// Fixed geometry and layouts (spec sections 2, 8, 9, 17, 22)
// ---------------------------------------------------------------------------
constexpr uint32_t kRanks = 32U;
constexpr uint32_t kRanksPerHost = 16U;
constexpr uint32_t kTokens = 32U;
constexpr uint32_t kHidden = 3584U;
constexpr uint32_t kTopk = 8U;
constexpr uint32_t kExperts = 384U;
constexpr uint32_t kLocalExperts = 12U;
constexpr uint32_t kCores = 56U;

constexpr uint32_t kScaleGroups = (kHidden + 127U) / 128U;       // 28
constexpr uint32_t kScaleBytes = kScaleGroups * 4U;              // 112
constexpr uint32_t kXBytes = kTokens * kHidden;                  // 114688
constexpr uint32_t kScalesBytes = kTokens * kScaleBytes;         // 3584
constexpr uint32_t kDenseBytes = kXBytes + kScalesBytes;         // 118272
constexpr uint32_t kTopkBytes = kTokens * kTopk * 4U * 2U;       // 2048
constexpr uint32_t kIdsBytes = kTokens * kTopk * 4U;             // 1024
constexpr uint32_t kWeightsBytes = kTokens * kTopk * 4U;         // 1024

constexpr uint32_t kPacketStride = 4096U;
constexpr uint32_t kPacketSend = kHidden + kScaleBytes + 16U;    // 3712
constexpr uint32_t kPacketPadOffset = kHidden + kScaleBytes;     // 3696
constexpr uint32_t kPacketBlocks = 8U;

constexpr uint32_t kMirrorSlotBytes = 2048U;
constexpr uint32_t kMirrorBytes = kRanks * kMirrorSlotBytes;     // 65536
constexpr uint32_t kInboxBytes = 2048U;
constexpr uint32_t kTopkRegionBytes = kMirrorBytes + kInboxBytes; // 67584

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
constexpr uint32_t kPacketArenaBytes = kRanks * kTokens * kPacketStride; // 4194304
constexpr uint32_t kPacketArenaReserve = 32U << 20;
// Only this prefix of the reserved arena is addressed: sender cache, counts
// and the 1024 real packet slots. The remaining reservation is never read.
constexpr uint32_t kFUsedBytes = kPacketArenaOffset + kPacketArenaBytes;

constexpr uint32_t kSentinel = 0x7FFF7FFFU;
constexpr uint32_t kScaleWord = 0x7F7F7F7FU;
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

// UB map, sender / output cores (spec 22.1)
constexpr uint32_t kUbIds = 0U;            // [0,1024)
constexpr uint32_t kUbWeightHalf = 1024U;  // [1024,2048)
constexpr uint32_t kUbFrames = 2048U;      // 3 x 4096
constexpr uint32_t kUbSenderIds = 16384U;  // [16384,17408)
constexpr uint32_t kUbWitness = 32768U;    // [32768,36864)
constexpr uint32_t kUbSelfCounts = 36864U; // 12 words
constexpr uint32_t kUbPending = 36928U;    // 32B
constexpr uint32_t kUbIdentity = 36960U;   // 16B scratch
constexpr uint32_t kUbCounts = 40960U;     // 32 x 64B packed
constexpr uint32_t kUbTotal = 45056U;      // 16 words
constexpr uint32_t kUbBefore = 45120U;     // 16 words
constexpr uint32_t kUbBase = 49152U;       // 16 words
constexpr uint32_t kUbPacked = 49280U;     // 16 words (also seen/q)
constexpr uint32_t kUbTotals64 = 49408U;   // 12 int64
constexpr uint32_t kUbCountRecord = 51456U;// 64B
constexpr uint32_t kUbJobs = 51840U;       // 256 x 8B
constexpr uint32_t kUbJobIdentities = 54016U;
constexpr uint32_t kUbPackets = 65536U;    // 32 x 4096
constexpr uint32_t kUbLocalType = 196608U;
constexpr uint32_t kUbLocalDest = 204800U;
constexpr uint32_t kUbLocalRelay = 212992U;
constexpr uint32_t kUbLocalHist = 237568U;
constexpr uint32_t kUbLocalPacked = 237632U;
constexpr uint32_t kUbLocalRows = 237696U;

// UB map, remote metadata cores (spec 22.2)
constexpr uint32_t kUbMetaSeen = 6144U;
constexpr uint32_t kUbMetaCompact = 8192U;
constexpr uint32_t kUbMetaLengths = 9216U;
constexpr uint32_t kUbMetaMemberQ = 9472U;
constexpr uint32_t kUbMetaRows = 12288U;
constexpr uint32_t kUbMetaTotal = 12288U;
constexpr uint32_t kUbMetaBefore = 12352U;
constexpr uint32_t kUbMetaBase = 12416U;
constexpr uint32_t kUbMetaMasks = 16384U;
constexpr uint32_t kUbMetaFirstK = 17408U;
constexpr uint32_t kUbMetaMembers = 18432U;
constexpr uint32_t kUbMetaOrdinals = 19456U;
constexpr uint32_t kUbQuiet = 24576U;
constexpr uint32_t kUbMetaPacked = 32768U;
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

// UB written by MTE2 and then read by MTE3 needs its own ordering edge.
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

// GM pitch is the distance between burst starts (copied bytes included).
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
        if (uint32_t(words[i]) == kSentinel) return false;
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
// Arrival waits
// ---------------------------------------------------------------------------
// A slot may be written by this device (local MTE3, visible through the shared
// L2) or by a peer card/remote RDMA (visible only through HBM). Probe both
// cache views so neither writer can strand the reader on a stale line.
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
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    PollCopy(ub, c.Mirror(peer, source) + halfOffset, kIdsBytes, kIdsBytes / 4U, start);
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

__aicore__ __forceinline__ void WaitAllCounts(const Context& c, __ubuf__ uint32_t* ub)
{
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    for (;;) {
        LoadUbStrided(ub, c.Local(c.fOff + kCountOffset), kRanks, kCountRecordBytes, kCountStride, true);
        Sync2S();
        if (AllWordsNotSentinel(reinterpret_cast<__ubuf__ uint32_t*>(ub),
                                kRanks * kCountRecordWords)) return;
        LoadUbStrided(ub, c.Local(c.fOff + kCountOffset), kRanks, kCountRecordBytes, kCountStride, false);
        Sync2S();
        if (AllWordsNotSentinel(reinterpret_cast<__ubuf__ uint32_t*>(ub),
                                kRanks * kCountRecordWords)) return;
        if (Expired(start)) Fail();
    }
}

// Eight dense shard witnesses are the last 512B block of each shard.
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
            if (!AllWordsNotSentinel(reinterpret_cast<__ubuf__ uint32_t*>(scratch + i * 32U), 8U)) ready = false;
        }
        if (ready) return;
        if (Expired(start)) Fail();
    }
}

__aicore__ __forceinline__ void WaitSenderCache(const Context& c, __ubuf__ uint8_t* ub)
{
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    PollCopy(ub, c.Local(c.fOff + kSenderCacheOffset), kIdsBytes, kIdsBytes / 4U, start);
}

// Verify the complete 32-source mirror (core 54).
__aicore__ __forceinline__ void WaitFullMirror(const Context& c)
{
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    __ubuf__ uint8_t* ub = Ub<uint8_t>(0U);
    PollCopy(ub, c.Local(c.tOff), kMirrorBytes, kMirrorBytes / 4U, start);
}

// ---------------------------------------------------------------------------
// RDMA staging (paired-card PUT) and intra-host MTE3 stores
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void StageAndPut(const Context& c, uint32_t peer, uint64_t offset,
                                            __ubuf__ uint8_t* source, uint32_t bytes)
{
    if (bytes % 512U != 0U) Fail();
    __gm__ uint8_t* stage = c.Stage();
    Sync23();
    StoreUb(stage, source, bytes, true);
    Sync3S();
    aclshmemx_roce_qp_put_nbi(comm::Address(c.view, peer, offset), stage,
                              Ub<uint8_t>(kUbQuiet), bytes, peer, c.core, 7U);
}

__aicore__ __forceinline__ void QuietPeer(const Context& c, uint32_t peer)
{
    aclshmemx_roce_qp_quiet(peer, c.core, Ub<uint8_t>(kUbQuiet), 7U);
}

// ---------------------------------------------------------------------------
// Routing helpers (all inputs are the verified IDs of one source)
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ bool IsLocalExpert(uint32_t expert, uint32_t rank)
{
    return expert >= kLocalExperts * rank && expert < kLocalExperts * (rank + 1U);
}

__aicore__ __forceinline__ bool IsRemoteHost(uint32_t expert, uint32_t source)
{
    return (expert / kLocalExperts) / kRanksPerHost != source / kRanksPerHost;
}

// Occurrence index of `expert` in this source before (token, k).
__aicore__ __forceinline__ uint32_t OccurrenceBefore(__ubuf__ uint32_t* ids, uint32_t token, uint32_t k,
                                                     uint32_t expert)
{
    uint32_t count = 0U;
    for (uint32_t t = 0; t < token; ++t)
        for (uint32_t kk = 0; kk < kTopk; ++kk)
            if (ids[t * kTopk + kk] == expert) ++count;
    for (uint32_t kk = 0; kk < k; ++kk)
        if (ids[token * kTopk + kk] == expert) ++count;
    return count;
}

struct TokenRemote {
    uint32_t mask;
    uint32_t count;
    uint32_t ownerK;
};

__aicore__ __forceinline__ TokenRemote ClassifyToken(__ubuf__ uint32_t* ids, uint32_t token, uint32_t source)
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

// Count routes of one source that land on this rank.
__aicore__ __forceinline__ void BuildCounts(__ubuf__ uint32_t* ids, uint32_t rank,
                                            __ubuf__ uint32_t* counts)
{
    for (uint32_t a = 0; a < kLocalExperts; ++a) counts[a] = 0U;
    for (uint32_t i = 0; i < kTokens * kTopk; ++i) {
        const uint32_t expert = ids[i];
        if (IsLocalExpert(expert, rank)) ++counts[expert - kLocalExperts * rank];
    }
}

__aicore__ __forceinline__ void PackedOffsets(__ubuf__ uint32_t* counts, __ubuf__ uint32_t* packed,
                                              uint32_t& total)
{
    uint32_t running = 0U;
    for (uint32_t a = 0; a < kLocalExperts; ++a) {
        packed[a] = running;
        running += counts[a];
    }
    total = running;
}

__aicore__ __forceinline__ void PublishCount(const Context& c, uint32_t source,
                                             __ubuf__ uint32_t* counts, __ubuf__ uint32_t* record)
{
    for (uint32_t a = 0; a < kLocalExperts; ++a) record[a] = counts[a];
    record[12] = record[13] = record[14] = record[15] = 0U;
    SyncS3();
    StoreUb(c.CountSlot(source), reinterpret_cast<__ubuf__ uint8_t*>(record), kCountRecordBytes);
    Sync3S();
}

// Compact jobs in packed order: two words per job (physical route, local expert
// until the final row is known).
__aicore__ __forceinline__ uint32_t BuildJobs(__ubuf__ uint32_t* ids, uint32_t source, uint32_t rank,
                                              __ubuf__ uint32_t* counts, __ubuf__ uint32_t* packed,
                                              __ubuf__ uint32_t* jobs)
{
    uint32_t total = 0U;
    PackedOffsets(counts, packed, total);
    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t k = 0; k < kTopk; ++k) {
            const uint32_t expert = ids[t * kTopk + k];
            if (!IsLocalExpert(expert, rank)) continue;
            const uint32_t a = expert - kLocalExperts * rank;
            const uint32_t q = OccurrenceBefore(ids, t, k, expert);
            const uint32_t pos = packed[a] + q;
            // Physical route fits 13 bits; the local expert rides in the high half.
            jobs[pos * 2U] = (kRanks * kTopk * source + kTopk * t + k) | (a << 16U);
            jobs[pos * 2U + 1U] = 0U;
        }
    }
    return total;
}

// ---------------------------------------------------------------------------
// Metadata table staging and publication
// ---------------------------------------------------------------------------
struct TableBuffers {
    __ubuf__ uint8_t* ids;
    __ubuf__ uint8_t* weights;
    __ubuf__ uint32_t* counts;
    __ubuf__ uint32_t* packed;
    __ubuf__ uint8_t* type;
    __ubuf__ uint8_t* dest;
    __ubuf__ uint8_t* relay;
};

// Build one source's packed type/destination/relay rows. `remote` selects the
// FIRST_HOP/TERMINAL classification; local sources are always LOCAL.
__aicore__ __forceinline__ uint32_t BuildTableContent(const Context& c, uint32_t source, bool remote,
                                                      const TableBuffers& tb, uint32_t rank)
{
    __ubuf__ uint32_t* ids = reinterpret_cast<__ubuf__ uint32_t*>(tb.ids);
    uint32_t total = 0U;
    BuildCounts(ids, rank, tb.counts);
    PackedOffsets(tb.counts, tb.packed, total);
    if (total > kTokens * kTopk) Fail();

    __ubuf__ uint32_t* relayWords = reinterpret_cast<__ubuf__ uint32_t*>(tb.relay);
    for (uint32_t i = 0; i < total * 16U; ++i) relayWords[i] = 0U;
    SyncS3();

    for (uint32_t t = 0; t < kTokens; ++t) {
        TokenRemote token{0U, 0U, 0U};
        if (remote) token = ClassifyToken(ids, t, source);
        for (uint32_t k = 0; k < kTopk; ++k) {
            const uint32_t expert = ids[t * kTopk + k];
            if (!IsLocalExpert(expert, rank)) continue;
            const uint32_t a = expert - kLocalExperts * rank;
            const uint32_t q = OccurrenceBefore(ids, t, k, expert);
            const uint32_t pos = tb.packed[a] + q;
            __ubuf__ uint32_t* type = reinterpret_cast<__ubuf__ uint32_t*>(tb.type + pos * 32U);
            __ubuf__ uint32_t* dest = reinterpret_cast<__ubuf__ uint32_t*>(tb.dest + pos * 32U);
            __ubuf__ uint32_t* relay = reinterpret_cast<__ubuf__ uint32_t*>(tb.relay + pos * 64U);

            uint32_t kind = kTypeLocal;
            if (remote) {
                if (!IsRemoteHost(expert, source) || token.count <= 1U) {
                    kind = kTypeLocal;
                } else if (k == token.ownerK) {
                    kind = kTypeFirstHop;
                } else {
                    kind = kTypeTerminal;
                }
            }

            if (kind == kTypeTerminal) {
                uint32_t ordinal = 0U;
                for (uint32_t kk = 0; kk <= k; ++kk) {
                    const uint32_t other = ids[t * kTopk + kk];
                    if (IsRemoteHost(other, source) && kk != token.ownerK) ++ordinal;
                }
                const uint32_t ownerExpert = ids[t * kTopk + token.ownerK];
                dest[0] = (((source + rank) % kRanks) * kLocalExperts + a) * kTokens + q;
                dest[1] = ownerExpert / kLocalExperts;
                dest[2] = (kRanks * source + t) * kTopk + ordinal;
            } else {
                dest[0] = source;
                dest[1] = t;
                dest[2] = k;
            }

            if (kind == kTypeFirstHop) {
                __ubuf__ uint32_t* weights = reinterpret_cast<__ubuf__ uint32_t*>(tb.weights);
                relay[0] = token.count - 1U;
                relay[1] = weights[t * kTopk + k];
                uint32_t pair = 1U;
                for (uint32_t kk = 0; kk < kTopk && pair <= token.count - 1U; ++kk) {
                    if (kk == token.ownerK || !IsRemoteHost(ids[t * kTopk + kk], source)) continue;
                    const uint32_t memberExpert = ids[t * kTopk + kk];
                    const uint32_t memberQ = OccurrenceBefore(ids, t, kk, memberExpert);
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

__aicore__ __forceinline__ void PrefixForSource(__ubuf__ uint32_t* countsAll, uint32_t source,
                                                __ubuf__ uint32_t* total, __ubuf__ uint32_t* before,
                                                __ubuf__ uint32_t* base)
{
    for (uint32_t a = 0; a < kLocalExperts; ++a) {
        uint32_t sum = 0U, early = 0U;
        for (uint32_t s = 0; s < kRanks; ++s) {
            const uint32_t value = countsAll[s * kCountRecordWords + a];
            sum += value;
            if (s < source) early += value;
        }
        total[a] = sum;
        before[a] = early;
    }
    uint32_t running = 0U;
    for (uint32_t a = 0; a < kLocalExperts; ++a) {
        base[a] = running;
        running += total[a];
    }
}

// `scratch` provides 4096 B: 1024 B compact type rows, then 3072 B compact
// destination rows. Packing turns each expert interval into one contiguous
// DMA instead of issuing per-row 4B/12B copies (spec 12.13 / 20.5).
__aicore__ __forceinline__ void PublishTable(const Context& c, uint32_t source, const TableBuffers& tb,
                                             __ubuf__ uint32_t* countsAll,
                                             __ubuf__ uint32_t* total, __ubuf__ uint32_t* before,
                                             __ubuf__ uint32_t* base, __ubuf__ uint8_t* scratch)
{
    PrefixForSource(countsAll, source, total, before, base);
    SyncS3();
    __ubuf__ uint32_t* compactType = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
    __ubuf__ uint32_t* compactDest = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 1024U);
    for (uint32_t a = 0; a < kLocalExperts; ++a) {
        const uint32_t rows = tb.counts[a];
        if (!rows) continue;
        const uint32_t rowStart = base[a] + before[a];
        const uint32_t packed = tb.packed[a];
        for (uint32_t i = 0; i < rows; ++i) {
            compactType[i] = reinterpret_cast<__ubuf__ uint32_t*>(tb.type + (packed + i) * 32U)[0];
            __ubuf__ uint32_t* dest = reinterpret_cast<__ubuf__ uint32_t*>(tb.dest + (packed + i) * 32U);
            compactDest[i * 3U] = dest[0];
            compactDest[i * 3U + 1U] = dest[1];
            compactDest[i * 3U + 2U] = dest[2];
        }
        SyncS3();
        StoreUb(c.meta + kMetaTokenType + uint64_t(rowStart) * 4U,
                reinterpret_cast<__ubuf__ uint8_t*>(compactType), rows * 4U);
        StoreUb(c.meta + kMetaDestination + uint64_t(rowStart) * 12U,
                reinterpret_cast<__ubuf__ uint8_t*>(compactDest), rows * 12U);
        StoreUb(c.meta + kMetaRelay + uint64_t(rowStart) * 64U, tb.relay + packed * 64U, rows * 64U);
        Sync3S();
    }
}

// ---------------------------------------------------------------------------
// Output worker (spec 12.12)
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ uint32_t NeededTokenMask(__ubuf__ uint32_t* jobs, uint32_t count)
{
    uint32_t mask = 0U;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t route = jobs[i * 2U] & 0xFFFFU;
        mask |= 1U << ((route >> 3U) & (kTokens - 1U));
    }
    return mask;
}

__aicore__ __forceinline__ bool PacketReady(__ubuf__ uint32_t* packet)
{
    for (uint32_t block = 0; block < kPacketBlocks; ++block) {
        if (!AllWordsNotSentinel(packet + block * 128U, 8U)) return false;
    }
    return true;
}

__aicore__ __forceinline__ void WaitPackets(const Context& c, uint32_t source, uint32_t needMask)
{
    const uint64_t start = uint64_t(AscendC::GetSystemCycle());
    uint32_t missing = needMask;
    for (;;) {
        for (uint32_t t = 0; t < kTokens; ++t) {
            if (!(missing & (1U << t))) continue;
            __ubuf__ uint8_t* slot = Ub<uint8_t>(kUbPackets + t * kPacketStride);
            LoadUb(slot, c.PacketSlot(source, t), kPacketStride, true);
            Sync2S();
            if (!PacketReady(reinterpret_cast<__ubuf__ uint32_t*>(slot))) {
                LoadUb(slot, c.PacketSlot(source, t), kPacketStride, false);
                Sync2S();
            }
            if (PacketReady(reinterpret_cast<__ubuf__ uint32_t*>(slot))) missing &= ~(1U << t);
        }
        if (!missing) return;
        if (Expired(start)) Fail();
    }
}

__aicore__ __forceinline__ void OutputSource(const Context& c, uint32_t source, __ubuf__ uint32_t* jobs,
                                             uint32_t jobCount, __ubuf__ uint32_t* packed,
                                             bool writeTotals)
{
    WaitAllCounts(c, Ub<uint32_t>(kUbCounts));
    __ubuf__ uint32_t* total = Ub<uint32_t>(kUbTotal);
    __ubuf__ uint32_t* before = Ub<uint32_t>(kUbBefore);
    __ubuf__ uint32_t* base = Ub<uint32_t>(kUbBase);
    PrefixForSource(Ub<uint32_t>(kUbCounts), source, total, before, base);

    if (writeTotals) {
        __ubuf__ uint32_t* packedTotals = Ub<uint32_t>(kUbTotals64);
        for (uint32_t a = 0; a < kLocalExperts; ++a) {
            packedTotals[a * 2U] = total[a];
            packedTotals[a * 2U + 1U] = 0U;
        }
        SyncS3();
        StoreUb(c.totals, reinterpret_cast<__ubuf__ uint8_t*>(packedTotals), 96U);
    }

    for (uint32_t i = 0; i < jobCount; ++i) {
        const uint32_t a = jobs[i * 2U] >> 16U;
        const uint32_t q = i - packed[a];
        jobs[i * 2U + 1U] = base[a] + before[a] + q;
    }

    WaitPackets(c, source, NeededTokenMask(jobs, jobCount));
    Sync23();

    __ubuf__ uint32_t* identity = Ub<uint32_t>(kUbIdentity);
    for (uint32_t i = 0; i < jobCount; ++i) {
        const uint32_t route = jobs[i * 2U] & 0xFFFFU;
        const uint32_t a = jobs[i * 2U] >> 16U;
        const uint32_t row = jobs[i * 2U + 1U];
        const uint32_t token = (route >> 3U) & (kTokens - 1U);
        const uint32_t k = route & (kTopk - 1U);
        __ubuf__ uint8_t* packet = Ub<uint8_t>(kUbPackets + token * kPacketStride);
        StoreUb(c.expand_x + uint64_t(row) * kHidden, packet, kHidden);
        StoreUb(c.out_scales + uint64_t(row) * kScaleBytes, packet + kHidden, kScaleBytes);
        identity[0] = source;
        identity[1] = token;
        identity[2] = k;
        identity[3] = kLocalExperts * c.rank + a;
        SyncS3();
        StoreUb(c.identities + uint64_t(row) * 16U, identity, 16U);
        Sync3S();
    }
}

// ---------------------------------------------------------------------------
// Sender (spec 14): assembly, intra-host dedup, two rounds
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void SendRound(const Context& c, uint32_t source, const uint32_t* tokens,
                                          uint32_t count, __gm__ uint8_t* denseX, __gm__ uint8_t* denseS,
                                          __ubuf__ uint32_t* ids)
{
    for (uint32_t idx = 0; idx < count; ++idx) {
        const uint32_t token = tokens[idx];
        __ubuf__ uint8_t* frame = Ub<uint8_t>(kUbFrames + idx * kPacketStride);
        LoadUb(frame, denseX + uint64_t(token) * kHidden, kHidden, false);
        LoadUb(frame + kHidden, denseS + uint64_t(token) * kScaleBytes, kScaleBytes, false);
        __ubuf__ uint8_t* pad = frame + kPacketPadOffset;
        for (uint32_t i = 0; i < 16U; ++i) pad[i] = 0U;
        Sync2S();
        Sync23();
        SyncS3();

        uint32_t mask = 0U;
        for (uint32_t k = 0; k < kTopk; ++k) {
            const uint32_t dest = ids[token * kTopk + k] / kLocalExperts;
            if (dest / kRanksPerHost == c.rank / kRanksPerHost) mask |= 1U << (dest % kRanksPerHost);
        }
        for (uint32_t d = 0; d < kRanksPerHost; ++d) {
            if (!(mask & (1U << d))) continue;
            StoreUb(c.Peer(c.host + d, c.fOff + uint64_t(kPacketArenaOffset) +
                           uint64_t(kRanks * source + token) * kPacketStride), frame, kPacketSend);
        }
        Sync3S();
    }
}

// ---------------------------------------------------------------------------
// Control diffusion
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
    __ubuf__ uint8_t* weights = Ub<uint8_t>(kUbWeightHalf);
    WaitWeights(c, c.rank, src, weights);
    Sync23();
    for (uint32_t j = 1U; j <= 3U; ++j) {
        const uint32_t target = c.host + 4U * c.group + (c.lane + j) % 4U;
        const uint64_t slot = c.tOff + uint64_t(kMirrorSlotBytes) * src;
        StoreUb(c.Peer(target, slot), ids, kIdsBytes);
        StoreUb(c.Peer(target, slot + kIdsBytes), weights, kWeightsBytes);
    }
    Sync3S();
}

// ---------------------------------------------------------------------------
// Remote metadata worker (spec 12.13)
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void RemoteTables(const Context& c, uint32_t source, const TableBuffers& tb,
                                             bool quietAfterContent)
{
    WaitWeights(c, c.rank, source, tb.weights);
    BuildTableContent(c, source, true, tb, c.rank);
    if (quietAfterContent) QuietPeer(c, c.other);
    WaitAllCounts(c, Ub<uint32_t>(kUbMetaCounts));
    PublishTable(c, source, tb, Ub<uint32_t>(kUbMetaCounts),
                 Ub<uint32_t>(kUbMetaTotal), Ub<uint32_t>(kUbMetaBefore), Ub<uint32_t>(kUbMetaBase),
                 Ub<uint8_t>(kUbSelfCounts));
}

// ---------------------------------------------------------------------------
// Per-core roles (spec 12.2)
// ---------------------------------------------------------------------------
__aicore__ __forceinline__ void CoreZero(const Context& c)
{
    LoadUb(Ub<uint8_t>(0U), c.topk_in, kTopkBytes, false);
    Sync2S();
    StageAndPut(c, c.other, c.tOff + kMirrorBytes, Ub<uint8_t>(0U), kTopkBytes);
    QuietPeer(c, c.other);

    WaitAllCounts(c, Ub<uint32_t>(kUbCounts));
    __ubuf__ uint32_t* counts = Ub<uint32_t>(kUbCounts);
    __ubuf__ uint32_t* out = Ub<uint32_t>(kUbMetaRows);
    uint32_t flat = 0U;
    for (uint32_t a = 0; a < kLocalExperts; ++a)
        for (uint32_t s = 0; s < kRanks; ++s) {
            flat += counts[s * kCountRecordWords + a];
            out[a * kRanks + s] = flat;
        }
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
    StoreUb(c.meta + kMetaSendCounts, reinterpret_cast<__ubuf__ uint8_t*>(out), kLocalExperts * kRanks * 4U);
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
    StageAndPut(c, c.other, c.vOff + start, Ub<uint8_t>(0U), bytes);

    const uint32_t source = c.other + index;
    WaitIds(c, c.rank, source, Ub<uint8_t>(0U));
    TableBuffers tb{Ub<uint8_t>(0U), Ub<uint8_t>(kUbWeightHalf), Ub<uint32_t>(kUbMetaSeen),
                    Ub<uint32_t>(kUbMetaPacked), Ub<uint8_t>(kUbMetaType), Ub<uint8_t>(kUbMetaDest),
                    Ub<uint8_t>(kUbMetaRelay)};
    RemoteTables(c, source, tb, true);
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
        RemoteTables(c, source, tb, false);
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
        RemoteTables(c, source, tb, false);
    }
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
              Ub<uint32_t>(kUbSenderIds));

    WaitIds(c, outputSource, outputSource, Ub<uint8_t>(kUbIds));
    BuildCounts(Ub<uint32_t>(kUbIds), c.rank, Ub<uint32_t>(kUbSelfCounts));
    PublishCount(c, outputSource, Ub<uint32_t>(kUbSelfCounts), Ub<uint32_t>(kUbCountRecord));
    const uint32_t jobCount = BuildJobs(Ub<uint32_t>(kUbIds), outputSource, c.rank,
                                        Ub<uint32_t>(kUbSelfCounts), Ub<uint32_t>(kUbPacked),
                                        Ub<uint32_t>(kUbJobs));

    WaitSenderCache(c, Ub<uint8_t>(kUbSenderIds));
    WaitPairedDense(c);
    SendRound(c, c.pairedSource, pairedTokens, pairedCount, c.Local(c.vOff),
              c.Local(c.vOff + kXBytes), Ub<uint32_t>(kUbSenderIds));

    OutputSource(c, outputSource, Ub<uint32_t>(kUbJobs), jobCount, Ub<uint32_t>(kUbPacked), false);
}

__aicore__ __forceinline__ void CoreOutputOnly(const Context& c)
{
    const uint32_t outputSource = c.host + 15U;
    WaitIds(c, outputSource, outputSource, Ub<uint8_t>(kUbIds));
    BuildCounts(Ub<uint32_t>(kUbIds), c.rank, Ub<uint32_t>(kUbSelfCounts));
    PublishCount(c, outputSource, Ub<uint32_t>(kUbSelfCounts), Ub<uint32_t>(kUbCountRecord));
    const uint32_t jobCount = BuildJobs(Ub<uint32_t>(kUbIds), outputSource, c.rank,
                                        Ub<uint32_t>(kUbSelfCounts), Ub<uint32_t>(kUbPacked),
                                        Ub<uint32_t>(kUbJobs));
    OutputSource(c, outputSource, Ub<uint32_t>(kUbJobs), jobCount, Ub<uint32_t>(kUbPacked), true);
}

__aicore__ __forceinline__ void CoreLocalAndRemote(const Context& c)
{
    const uint32_t index = c.core - 38U;
    if (c.core >= 49U) PublishLocalSource(c, c.core - 49U);
    const uint32_t localSource = c.host + index;
    const uint32_t remoteSource = c.other + index;

    // Shifted LOCAL tables for the same-host source, staged in high UB.
    WaitIds(c, localSource, localSource, Ub<uint8_t>(kUbIds));
    TableBuffers local{Ub<uint8_t>(kUbIds), Ub<uint8_t>(kUbWeightHalf), Ub<uint32_t>(kUbLocalHist),
                       Ub<uint32_t>(kUbLocalPacked), Ub<uint8_t>(kUbLocalType), Ub<uint8_t>(kUbLocalDest),
                       Ub<uint8_t>(kUbLocalRelay)};
    BuildTableContent(c, localSource, false, local, c.rank);

    // Switch to the remote output source.
    WaitIds(c, c.rank, remoteSource, Ub<uint8_t>(kUbIds));
    BuildCounts(Ub<uint32_t>(kUbIds), c.rank, Ub<uint32_t>(kUbSelfCounts));
    PublishCount(c, remoteSource, Ub<uint32_t>(kUbSelfCounts), Ub<uint32_t>(kUbCountRecord));
    const uint32_t jobCount = BuildJobs(Ub<uint32_t>(kUbIds), remoteSource, c.rank,
                                        Ub<uint32_t>(kUbSelfCounts), Ub<uint32_t>(kUbPacked),
                                        Ub<uint32_t>(kUbJobs));

    WaitAllCounts(c, Ub<uint32_t>(kUbCounts));
    // Publish LOCAL metadata first; the DMA overlaps remote row planning.
    PublishTable(c, localSource, local, Ub<uint32_t>(kUbCounts),
                 Ub<uint32_t>(kUbTotal), Ub<uint32_t>(kUbBefore), Ub<uint32_t>(kUbBase),
                 Ub<uint8_t>(kUbWitness));
    OutputSource(c, remoteSource, Ub<uint32_t>(kUbJobs), jobCount, Ub<uint32_t>(kUbPacked), false);
}

__aicore__ __forceinline__ void CoreSourceAndRemote(const Context& c)
{
    PublishLocalSource(c, 6U);

    // source_mask / source_weights from this rank's own input.
    LoadUb(Ub<uint8_t>(0U), c.topk_in, kTopkBytes, false);
    Sync2S();
    __ubuf__ uint32_t* ids = Ub<uint32_t>(0U);
    __ubuf__ uint32_t* weights = Ub<uint32_t>(kWeightsBytes);
    __ubuf__ uint32_t* masks = Ub<uint32_t>(kUbMetaMasks);
    __ubuf__ uint32_t* outWeights = Ub<uint32_t>(kUbMetaFirstK);
    for (uint32_t t = 0; t < kTokens; ++t) masks[t] = 0U;
    for (uint32_t t = 0; t < kTokens; ++t) {
        const TokenRemote token = ClassifyToken(ids, t, c.rank);
        for (uint32_t k = 0; k < kTopk; ++k) {
            // No group: every route, including a single remote route, is direct.
            const bool keep = token.count <= 1U || !IsRemoteHost(ids[t * kTopk + k], c.rank) ||
                              k == token.ownerK;
            if (keep) masks[t] |= 1U << k;
            outWeights[t * kTopk + k] = weights[t * kTopk + k];
        }
        if (token.count > 1U) outWeights[t * kTopk + token.ownerK] = kOneBits;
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
    RemoteTables(c, source, tb, false);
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
    return CoreSourceAndRemote(c);  // core 55
}

// ---------------------------------------------------------------------------
// Sentinel prefill (runs on the same stream before the timed Dispatch)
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

// Fill every fresh sample slot before the batch starts. Doing this per call
// would race with a peer PUT that already landed in this rank's slot.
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

// ---------------------------------------------------------------------------
// Timed entry
// ---------------------------------------------------------------------------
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
    c.tOff = kTBase + uint64_t(c.sample) * kTStride;
    c.vOff = kVBase + uint64_t(c.sample) * kVStride;
    c.fOff = kFBase + uint64_t(c.sample) * kFStride;
    c.self = c.view.local_ptr();
    DispatchCore(c);
    Drain();
}

}  // namespace opt38a
}  // namespace deep_ep
