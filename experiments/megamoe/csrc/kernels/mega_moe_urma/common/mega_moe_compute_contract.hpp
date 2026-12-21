// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_specialization.hpp"

namespace MegaMoeUrma {

// Pure host/device scheduling arithmetic. Compute groups contain at most M256
// rows of one expert, independently of the peer/CV communication boundaries.
constexpr uint32_t kComputeCores = kAic;
// Minimum reducer count, used only to size UB for the largest per-core quota.
constexpr uint32_t kReduceWorkers = kLocalWorkers - kCommunicationWorkers;
constexpr uint32_t kComputeTileM = 256U;
constexpr uint32_t kComputeTileN = 256U;
// Routed GMM1 logical columns are paired gate128/up128 in one physical N256
// result. Shared experts keep their separate planar N256 gate/up projections.
constexpr uint32_t kGmm1LogicalTileN = 128U;
// Keep matrix scheduling at M256; only the AIV1 epilogue works in M128
// slices. The W4 AIV0 prologue defines its input/output banks independently.
constexpr uint32_t kActivationTileM = 128U;
// The H3584 specialization has 112 E8M0 bytes per input row. GM stays
// compact while DMA uses 32-byte-aligned rows in phase-private activation UB.
constexpr uint32_t kInputScaleBytes = 3584U / 32U;
constexpr uint32_t kInputScaleUbStride = ((kInputScaleBytes + 31U) / 32U) * 32U;
constexpr uint32_t kInputScaleUbBytes = kComputeTileM * kInputScaleUbStride;
// The platform exposes 248KiB of usable UB on a nominal 256KiB device.
// Reserve the highest usable 8KiB for persistent peer counters, not scratch.
constexpr uint32_t kRequiredUbBytes = 248U * 1024U;
constexpr uint32_t kAiv1PersistentUbBase = 240U * 1024U;
static_assert(kAiv1PersistentUbBase + 2U * kMaxPeerChunks * sizeof(uint32_t) == kRequiredUbBytes);
struct ActivationUbContract {
    static constexpr uint32_t elements = kActivationTileM * kComputeTileN;
    static constexpr uint32_t gateOffset = 0U;
    static constexpr uint32_t upOffset = elements * sizeof(uint16_t);
    static constexpr uint32_t inputEnd = upOffset + elements * sizeof(uint16_t);
    // Gate/up are dead before quantization reuses their storage.
    static constexpr uint32_t activationOffset = 0U;
    static constexpr uint32_t quantOffset = elements * sizeof(uint16_t);
    static constexpr uint32_t scaleElements = elements / 32U;
    static constexpr uint32_t scaleOffset = quantOffset + elements;
    static constexpr uint32_t maxExpOffset = scaleOffset + scaleElements;
    static constexpr uint32_t reciprocalOffset = maxExpOffset + scaleElements * sizeof(uint16_t);
    static constexpr uint32_t scratchEnd = reciprocalOffset + scaleElements * sizeof(uint16_t);
};
static_assert(ActivationUbContract::inputEnd == 128U * 1024U);
static_assert(ActivationUbContract::scratchEnd == 101U * 1024U);
static_assert(ActivationUbContract::inputEnd <= kRequiredUbBytes &&
              ActivationUbContract::scratchEnd <= kRequiredUbBytes);
static_assert(kInputScaleUbBytes == 32768U && kInputScaleUbBytes <= ActivationUbContract::inputEnd);

struct ActivationRowSlice {
    uint32_t rowBegin;
    uint32_t rows;
};

struct ComputeBatchRange {
    uint32_t begin;
    uint32_t end;
};

#if defined(__NPU_DEVICE__)
#define MEGAMOE_URMA_COMPUTE_INLINE __aicore__ inline
#else
#define MEGAMOE_URMA_COMPUTE_INLINE inline
#endif

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t CommunicationWorkers()
{
    return S::kEp - 1U;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t ActivationWorkers()
{
    return S::kCubeCores - CommunicationWorkers<S>();
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t ReduceWorkers()
{
    return S::kVectorCores - CommunicationWorkers<S>();
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t LocalWorkerIndex(uint32_t block, uint32_t subblock)
{
    return 2U * block + subblock;
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr uint64_t LocalOwnedRows(uint64_t rows, uint32_t worker,
                                                              uint32_t workers = kLocalWorkers)
{
    return worker < rows ? (rows - 1U - worker) / workers + 1U : 0U;
}

// Contiguous partitions preserve the old strided schedule's per-worker count,
// including empty workers and remainder rows. Pack can therefore DMA
// their route metadata in batches without changing timer payload accounting.
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint64_t LocalRowBegin(uint64_t rows, uint32_t worker,
                                                             uint32_t workers = kLocalWorkers)
{
    const uint64_t remainder = rows % workers;
    return static_cast<uint64_t>(worker) * (rows / workers) + (worker < remainder ? worker : remainder);
}

// Peer owners never reduce. All AIV0 and all noncommunication AIV1 workers
// enter Reduce independently after releasing their compute resources.
// Return ReduceWorkers as the sentinel for a communication worker.
template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t ReduceWorkerIndex(uint32_t block, uint32_t subblock)
{
    const uint32_t communicationWorkers = CommunicationWorkers<S>();
    return subblock == 0U
               ? block
               : (block >= communicationWorkers ? S::kCubeCores + block - communicationWorkers : ReduceWorkers<S>());
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr bool UseLegacyReduce(const Config& config)
{
    return S::kHidden == 3584U && S::kTopK == 8U && config.bs <= 8192U && config.maxPeerChunks <= 512U &&
           ReduceWorkers<S>() >= kReduceWorkers;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint64_t ReduceOwnedRows(uint64_t rows, uint32_t worker)
{
    const uint32_t workers = ReduceWorkers<S>();
    return worker < workers && worker < rows ? (rows - 1U - worker) / workers + 1U : 0U;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint64_t ReduceRowBegin(uint64_t rows, uint32_t worker)
{
    const uint32_t workers = ReduceWorkers<S>();
    const uint64_t remainder = rows % workers;
    return static_cast<uint64_t>(worker) * (rows / workers) + (worker < remainder ? worker : remainder);
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr bool IsSelfExpandedRow(uint64_t row, const Config& config)
{
    return row >= config.selfSendRow && row - config.selfSendRow < config.selfRows;
}

// Call only for a row in the self interval. Stable expert ordering is identical
// on both sides, so the inverse transform also maps self GMM2 rows to Reduce.
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint64_t SelfReceiveRow(uint64_t expandedRow, const Config& config)
{
    return config.selfRecvRow + (expandedRow - config.selfSendRow);
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr uint64_t SelfReturnRow(uint64_t receivedRow, const Config& config)
{
    return config.selfSendRow + (receivedRow - config.selfRecvRow);
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr uint64_t ComputeBatchTaskCount(uint32_t batchCount)
{
    return static_cast<uint64_t>(batchCount) * 2U;
}

// Legacy schedule, retained as the host-testable zero-lookahead reference.
// The device consumes the explicit host-planned task array instead. A batch
// contains all M256 groups of one expert, including empty experts.
MEGAMOE_URMA_COMPUTE_INLINE constexpr ComputeBatchTask ComputeBatchTaskAt(uint64_t step, uint32_t batchCount)
{
    const uint64_t taskCount = ComputeBatchTaskCount(batchCount);
    if (step >= taskCount) return {ComputeBatchStage::None, 0U};
    if (step == 0U) return {ComputeBatchStage::Gmm1, 0U};
    if (step == taskCount - 1U) return {ComputeBatchStage::Gmm2, batchCount - 1U};
    if ((step & 1U) != 0U) return {ComputeBatchStage::Gmm1, static_cast<uint32_t>((step + 1U) / 2U)};
    return {ComputeBatchStage::Gmm2, static_cast<uint32_t>(step / 2U - 1U)};
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr ComputeBatchRange ComputeBatchFragments(const ComputeBatch& batch)
{
    return {batch.fragmentBegin, batch.fragmentBegin + batch.fragmentCount};
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr ActivationRowSlice ActivationSlice(uint32_t tileRowBegin, uint32_t tileRows,
                                                                         uint32_t offset)
{
    const uint32_t remaining = offset < tileRows ? tileRows - offset : 0U;
    return {tileRowBegin + offset, remaining < kActivationTileM ? remaining : kActivationTileM};
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t ComputeTileCount(uint32_t rows, uint32_t columns)
{
    return ((rows + kComputeTileM - 1U) / kComputeTileM) * ((columns + kComputeTileN - 1U) / kComputeTileN);
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t Gmm1ComputeTileCount(uint32_t rows)
{
    return ((rows + kComputeTileM - 1U) / kComputeTileM) *
           ((S::kIntermediate + kGmm1LogicalTileN - 1U) / kGmm1LogicalTileN);
}

// All stage task IDs are global prefix sums. Sparse experts cannot repeatedly
// give the same physical core their first tile. AIC and its AIV0 call this with
// identical inputs; the AIV1 activation team uses ActivationWorkers(world).
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t FirstOwnedComputeTile(uint64_t tileBegin, uint32_t worker,
                                                                     uint32_t workerCount)
{
    const uint32_t startOwner = tileBegin % workerCount;
    return worker >= startOwner ? worker - startOwner : worker + workerCount - startOwner;
}

// Physical core -> forward tile-owner residue. GMM1 balances the opposite
// end of the core array; GMM2 retains its ascending owner assignment.
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t RoutedOwnerResidue(bool gmm1, uint32_t core, uint32_t cubeCores = kAic)
{
    return gmm1 ? cubeCores - 1U - core : core;
}

// Break exact divisor resonance (e.g. tilesPerGroup=16 on 32 AICs) at full-cycle
// boundaries while preserving exact global tile-count balance across all CubeCores
// (spread == 0 whenever totalTiles is divisible by cubeCores).
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t FirstOwnedGroupTile(uint64_t groupTileBegin, uint32_t group, bool gmm1,
                                                                   uint32_t core, uint32_t cubeCores = kAic,
                                                                   uint32_t commCores = 0U, uint32_t tilesPerGroup = 0U)
{
    (void)commCores;
    uint64_t shifted = groupTileBegin;
    if (tilesPerGroup != 0U && tilesPerGroup < cubeCores && (cubeCores % tilesPerGroup) == 0U) {
        const uint32_t groupsPerCycle = cubeCores / tilesPerGroup;
        if (groupsPerCycle == 2U) {
            shifted += static_cast<uint64_t>((group >> 1U) & 1U) * tilesPerGroup;
        } else {
            shifted += group;
        }
    }
    return FirstOwnedComputeTile(shifted, RoutedOwnerResidue(gmm1, core, cubeCores), cubeCores);
}

// Per-wave contiguous tile partitioning for small-BS & Streaming Helper Dual-AIV:
// partitions each wave's W = (range.end - range.begin) * tilesPerGroup tiles into
// 32 disjoint contiguous ranges [outBegin, outEnd) with zero per-tile modulos.
// Alternating forward/reverse core order across steps cancels rounding remainders.
struct TileOwnerPlan {
    uint32_t core = 0U;
    uint32_t cubeCores = kAic;
    uint32_t activeComm = 0U;
    uint32_t wComm = 1U;
    uint32_t wHelper = 1U;
    uint32_t totalWeight = kAic;
    uint32_t prefixBegin = 0U;
    uint32_t prefixEnd = 1U;
    bool contiguousWave = false;

    MEGAMOE_URMA_COMPUTE_INLINE bool IsUniform() const
    {
        return !contiguousWave && (wComm == wHelper || activeComm == 0U || activeComm >= cubeCores);
    }

    MEGAMOE_URMA_COMPUTE_INLINE bool IsContiguousWave() const
    {
        return contiguousWave;
    }

    MEGAMOE_URMA_COMPUTE_INLINE void SliceWave(uint32_t waveTiles, uint32_t batchIndex, uint64_t& stageCumTiles,
                                               uint32_t& outBegin, uint32_t& outEnd) const
    {
        if (waveTiles == 0U || totalWeight == 0U) {
            outBegin = 0U;
            outEnd = 0U;
            return;
        }
        const uint32_t minW = wComm < wHelper ? wComm : wHelper;
        if (static_cast<uint64_t>(waveTiles) * minW >= totalWeight) {
            // Exact telescoping cumulative partition: guarantees disjoint complete coverage
            // of [0, waveTiles) AND global per-core spread <= 1 tile across all waves.
            const uint64_t s0 = stageCumTiles;
            const uint64_t s1 = s0 + waveTiles;
            stageCumTiles = s1;
            outBegin = static_cast<uint32_t>((s1 * prefixBegin) / totalWeight - (s0 * prefixBegin) / totalWeight);
            outEnd = static_cast<uint32_t>((s1 * prefixEnd) / totalWeight - (s0 * prefixEnd) / totalWeight);
            return;
        }
        const bool rev = (batchIndex & 1U) != 0U;
        const uint32_t p0 = rev ? (totalWeight - prefixEnd) : prefixBegin;
        const uint32_t p1 = rev ? (totalWeight - prefixBegin) : prefixEnd;
        outBegin = static_cast<uint32_t>((static_cast<uint64_t>(waveTiles) * p0) / totalWeight);
        outEnd = static_cast<uint32_t>((static_cast<uint64_t>(waveTiles) * p1) / totalWeight);
    }
};

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE TileOwnerPlan MakeTileOwnerPlan(const Arguments& a, uint32_t core, uint32_t activeComm)
{
    TileOwnerPlan p{};
    p.core = core;
    p.cubeCores = S::kCubeCores;
    p.activeComm = activeComm;
    const uint32_t helpers = activeComm < S::kCubeCores ? (S::kCubeCores - activeComm) : 0U;
    const bool streamingDual = StreamingDualAivActive<S>(a) && activeComm > 0U && helpers > 0U;
    p.contiguousWave = ContiguousWaveActive<S>(a) || streamingDual;
    if (streamingDual) {
        const uint32_t mode = (a.zeroPackFlags >> 5U) & 7U;
        if (mode == 1U) {
            p.wComm = 1U;
            p.wHelper = 1U;
        } else if (mode == 2U) {
            p.wComm = 3U;
            p.wHelper = 4U;
        } else if (mode == 3U) {
            p.wComm = 4U;
            p.wHelper = 5U;
        } else if (mode == 4U) {
            p.wComm = 5U;
            p.wHelper = 6U;
        } else if (mode == 5U) {
            p.wComm = 2U;
            p.wHelper = 3U;
        } else if (mode == 6U) {
            p.wComm = 1U;
            p.wHelper = 2U;
        } else {
            // Closed-form Roofline Comm:Helper tile-weight formula (base wHelper = 20):
            //   - Pure weight-BW limit gives Helper Dual-AIV ~1.33x throughput over Single-AIV Comm (15/20 = 3/4).
            //   - Growing M_e adds Cube + mid-K UbRoutedActivation(M_e) work on Helper AIV1 (+ (M_e+8)/16).
            //   - Growing GatherInputScale share per Comm core (L_e / activeComm) shifts tiles off Comm (- L_e/(16*activeComm)).
            const uint32_t avgRows = AvgRowsPerLocalExpert<S>(a);
            const uint32_t mTerm = (avgRows + 8U) / 16U;
            const uint32_t gatherPenalty = S::kLocalExperts / (activeComm * 16U);
            const uint32_t rawW = (15U + mTerm > gatherPenalty) ? (15U + mTerm - gatherPenalty) : 14U;
            p.wComm = rawW < 14U ? 14U : (rawW > 20U ? 20U : rawW);
            p.wHelper = 20U;
        }
    } else {
        p.wComm = 1U;
        p.wHelper = 1U;
    }
    const uint32_t commSlots = activeComm * p.wComm;
    p.totalWeight = commSlots + helpers * p.wHelper;
    if (core < activeComm) {
        p.prefixBegin = core * p.wComm;
        p.prefixEnd = p.prefixBegin + p.wComm;
    } else {
        p.prefixBegin = commSlots + (core - activeComm) * p.wHelper;
        p.prefixEnd = p.prefixBegin + p.wHelper;
    }
    return p;
}

struct OwnedComputeGroup {
    uint32_t group;
    uint32_t firstTile;
    uint32_t tileCount;
};

// ownedTile is a batch-relative tile offset, starting at FirstOwnedComputeTile.
// All nonempty M256 groups have the same N tile count, even with a short M tail.
// Advance by tileCount * workerCount to visit only this worker's next group;
// consuming all owned tiles at once also supports groups wider than workerCount.
// Call only with nonzero tilesPerGroup/workerCount and an in-range ownedTile.
MEGAMOE_URMA_COMPUTE_INLINE constexpr OwnedComputeGroup OwnedComputeGroupAt(uint64_t ownedTile, uint32_t tilesPerGroup,
                                                                            uint32_t workerCount)
{
    const uint32_t group = static_cast<uint32_t>(ownedTile / tilesPerGroup);
    const uint32_t firstTile = ownedTile % tilesPerGroup;
    return {group, firstTile, (tilesPerGroup - 1U - firstTile) / workerCount + 1U};
}

// Each nonempty fragment is at most M256, so all groups of an expert have the
// same N tile count, including its short final M group. Return groupCount when
// this worker has no tile; no hardware context may be opened in that case.
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t LastOwnedComputeGroup(uint64_t tileBegin, uint32_t groupCount,
                                                                     uint32_t tilesPerGroup, uint32_t worker,
                                                                     uint32_t workerCount)
{
    if (groupCount == 0U || tilesPerGroup == 0U) return groupCount;
    const uint64_t tileCount = static_cast<uint64_t>(groupCount) * tilesPerGroup;
    const uint64_t first = FirstOwnedComputeTile(tileBegin, worker, workerCount);
    if (first >= tileCount) return groupCount;
    const uint64_t last = first + ((tileCount - 1U - first) / workerCount) * workerCount;
    return static_cast<uint32_t>(last / tilesPerGroup);
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t SharedTileM(uint32_t bs)
{
    return bs <= 256U ? 128U : 256U;
}

MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t SharedGroupCount(uint32_t bs)
{
    const uint32_t stm = SharedTileM(bs);
    return (bs + stm - 1U) / stm;
}

// Closed-form balanced Shared N-tiling for FP8-NZ:
// Pick N=160 for SharedGmm2 only when it strictly lowers peak column work without increasing tile waves.
// Pick N=192 for SharedGmm1 only when it lowers the JOINT SharedGmm1+SharedGmm2 LPT peak FLOP work
// across S::kCubeCores (e.g. BS=512 picks 192+160; BS=1024 keeps 256+256 so 24 light cores run 2+3
// and 8 heavy cores run 3+1, finishing all 4 SharedGmm2 groups before final-wave Combine!).
template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t SharedGmm2TileN(uint32_t bs)
{
    if constexpr (S::kSharedFp8Nz && !S::kSharedBf16) {
        if ((S::kHidden % 160U) == 0U) {
            const uint32_t groups = SharedGroupCount(bs);
            const uint32_t tot256 = groups * (S::kHidden / 256U);
            const uint32_t tot160 = groups * (S::kHidden / 160U);
            const uint32_t waves256 = (tot256 + S::kCubeCores - 1U) / S::kCubeCores;
            const uint32_t waves160 = (tot160 + S::kCubeCores - 1U) / S::kCubeCores;
            // Pick N=160 when it lowers peak column work without adding tile waves
            // (BS=128/256/512 -> 160; BS=1024/2048/4096 -> 256 for full-width Cube efficiency).
            if (waves160 <= waves256 && waves160 * 160U < waves256 * 256U) return 160U;
        }
    }
    return 256U;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t SharedGmm1TileN(uint32_t bs, uint32_t sharedIntermediate)
{
    if constexpr (S::kSharedFp8Nz && !S::kSharedBf16) {
        if (SharedTileM(bs) == 256U && (sharedIntermediate % 192U) == 0U) {
            const uint32_t groups = SharedGroupCount(bs);
            const uint32_t tot256 = groups * 2U * (sharedIntermediate / 256U);
            const uint32_t tot192 = groups * 2U * (sharedIntermediate / 192U);
            const uint32_t w256 = (tot256 + S::kCubeCores - 1U) / S::kCubeCores;
            const uint32_t w192 = (tot192 + S::kCubeCores - 1U) / S::kCubeCores;
            if (w192 <= w256 && w192 * 192U < w256 * 256U) return 192U;
        }
    }
    return 256U;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr uint32_t SharedGmm2BalanceG1Total(uint32_t bs, uint32_t sharedIntermediate)
{
    const uint32_t stm = SharedTileM(bs);
    const uint32_t groups = SharedGroupCount(bs);
    const uint32_t tn1 = SharedGmm1TileN<S>(bs, sharedIntermediate);
    const uint32_t g1Total = groups * 2U * (sharedIntermediate / tn1);
    const uint32_t maxG1TilesPerCore = (g1Total + S::kCubeCores - 1U) / S::kCubeCores;
    return (maxG1TilesPerCore * tn1 * stm <= kComputeTileM * 512U) ? 0U : g1Total;
}

// Tail-wave M-split for SharedGmm2: when stm==256 leaves a partial final wave using <=50%
// of CubeCores (0 < rem <= C/2, e.g. BS=1024: 80 tiles = 2*32 full + 16 tail), split ONLY the
// rem remainder tiles in half along M (128+128) across 2*rem cores. Both halves share the exact
// same W2 column simultaneously (2x L2 multicast hit -> zero extra HBM weight traffic), early
// M256 groups keep full-M speed & early Reduce unlock, and the tail wave runs ~2x faster!
template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr bool SharedGmm2TailSplitActive(uint32_t bs, uint32_t sharedIntermediate)
{
    if constexpr (S::kSharedFp8Nz && !S::kSharedBf16) {
        if (SharedTileM(bs) != 256U) return false;
        const uint32_t g1ForBalance = SharedGmm2BalanceG1Total<S>(bs, sharedIntermediate);
        if ((g1ForBalance % S::kCubeCores) != 0U) return false;
        const uint32_t tn2 = SharedGmm2TileN<S>(bs);
        const uint32_t g2Total = SharedGroupCount(bs) * (S::kHidden / tn2);
        const uint32_t rem = g2Total % S::kCubeCores;
        return rem > 0U && (2U * rem) <= S::kCubeCores;
    }
    return false;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr int32_t SharedGmm2ExpectedFlags(uint32_t bs, uint32_t sharedIntermediate,
                                                                      uint32_t m256Group)
{
    const uint32_t tn2 = SharedGmm2TileN<S>(bs);
    const uint32_t g2PerGroup = S::kHidden / tn2;
    const uint32_t rowBegin = m256Group * 256U;
    const uint32_t groupRows = (bs - rowBegin < 256U) ? (bs - rowBegin) : 256U;
    if (SharedTileM(bs) == 128U) {
        return static_cast<int32_t>(g2PerGroup * ((groupRows + 127U) / 128U));
    }
    uint32_t extra = 0U;
    if (SharedGmm2TailSplitActive<S>(bs, sharedIntermediate) && groupRows > 128U) {
        const uint32_t g2Total = SharedGroupCount(bs) * g2PerGroup;
        const uint32_t splitStart = (g2Total / S::kCubeCores) * S::kCubeCores;
        const uint32_t gBegin = m256Group * g2PerGroup;
        const uint32_t gEnd = gBegin + g2PerGroup;
        if (gEnd > splitStart) {
            const uint32_t lo = (gBegin > splitStart) ? gBegin : splitStart;
            extra = gEnd - lo;
        }
    }
    return static_cast<int32_t>(g2PerGroup + extra);
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE constexpr bool SharedGmm2UsesLowL1(uint32_t, uint32_t)
{
    // SharedGmm2 runs after CompleteComputeContext releases AIV0's L1B ring,
    // so full 512 KiB L1 (2x40KiB DB Full-K ScaleA + 2x40KiB DB Full-K ScaleB) is always available.
    return false;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE bool WideGmm2Active(const Arguments& a)
{
    // Wide N=512 Zero-Reorder GMM2 (kb=128, L0_K=64): halves GMM2 A reads and halves GMM2 tiles.
    // Outlier fragments with rows > 128 cleanly split into two N=256 calls inside RunComputeFragment.
    return ZeroReorderActive(a) && !StreamingDualAivActive<S>(a) &&
           ((a.zeroPackFlags & kZeroPackFlagWideGmm2) != 0U) && (S::kHidden % 512U == 0U) &&
           (S::kIntermediate <= 2560U) && (S::kIntermediate % 128U == 0U) && AvgRowsPerLocalExpert<S>(a) <= 128U &&
           a.config.bs * S::kTopK <= 6144U;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE uint32_t RoutedGmm2TileN(const Arguments& a)
{
    return WideGmm2Active<S>(a) ? 512U : kComputeTileN;
}

template <class S>
MEGAMOE_URMA_COMPUTE_INLINE uint32_t RoutedGmm2TilesPerGroup(const Arguments& a)
{
    return S::kHidden / RoutedGmm2TileN<S>(a);
}

#undef MEGAMOE_URMA_COMPUTE_INLINE
}  // namespace MegaMoeUrma
