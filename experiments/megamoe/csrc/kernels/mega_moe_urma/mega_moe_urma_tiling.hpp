// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cstdint>

namespace MegaMoeUrma {
// Fixed descriptor/cache capacity. The active communicator is Config::world.
constexpr uint32_t kWorld = 16;
constexpr uint32_t kMinWorld = 4;
constexpr uint32_t kExperts = 2048;  // capacity only; active E = world * localExperts
constexpr uint32_t kMaxLocalExperts = 128;
constexpr uint32_t kAic = 28;
constexpr uint32_t kMinAic = 16;
constexpr uint32_t kMaxAic = 64;
constexpr uint32_t kLocalWorkers = 2U * kAic;
// EP16 bounds/defaults; active work partitions are derived from Config::world.
constexpr uint32_t kCommunicationWorkers = kWorld - 1U;
constexpr uint32_t kActivationWorkers = kAic - kCommunicationWorkers;
// Host planner limit and per-peer Combine scan metadata capacity.
constexpr uint32_t kMaxTokensPerRank = 16384U;
constexpr uint32_t kMaxPeerChunks = kMaxTokensPerRank * 8U / 128U;
// One source contributes at most BS16384 * TopK8 rows; every reorder span
// contains at least one row. Each peer therefore needs at most 16KiB of bits.
constexpr uint32_t kMaxPeerReorderSpans = kMaxTokensPerRank * 8U;
constexpr uint64_t kFlagBytes = 128;
// Per-invocation counters in localFlags, cleared before the start handshake.
constexpr uint32_t kLocalFlagDispatchDone = 0U;
constexpr uint32_t kLocalFlagAicDone = 1U;
constexpr uint32_t kLocalFlagIncomingDone = 2U;
constexpr uint32_t kLocalFlagPackDone = 3U;
constexpr uint32_t kLocalFlagReorderDone = 4U;
constexpr uint32_t kLocalFlagSharedGmm1Done = 5U;
constexpr uint32_t kLocalFlagRouteSummaryDone = 6U;
constexpr uint32_t kLocalFlagRouteSourcesDone = 7U;  // committed AIV0 source snapshots
#if defined(__NPU_DEVICE__)
#define MEGAMOE_URMA_TILING_INLINE __aicore__ inline
#else
#define MEGAMOE_URMA_TILING_INLINE inline
#endif

// Separate cache lines: per-core L1 ownership handoff shared W8 -> routed W4 -> shared W8.
// Slots 16..31 are reserved for per-peer multi-QP Combine secondary completion counters.
constexpr uint32_t kLocalFlagCombineSecondaryDone = 16U;  // slots 16..31 (up to kWorld peers)
constexpr uint32_t kLocalFlagSharedL1Released = 32U;
MEGAMOE_URMA_TILING_INLINE constexpr uint32_t LocalFlagRoutedPrologueReleased(uint32_t cubeCores)
{
    return kLocalFlagSharedL1Released + cubeCores;
}
MEGAMOE_URMA_TILING_INLINE constexpr uint32_t SharedLocalFlagCount(uint32_t cubeCores)
{
    return kLocalFlagSharedL1Released + 2U * cubeCores;
}
constexpr uint32_t kLocalFlagRoutedPrologueReleased = LocalFlagRoutedPrologueReleased(kAic);
constexpr uint32_t kSharedLocalFlagCount = SharedLocalFlagCount(kAic);
constexpr uint32_t kLocalFlagRouteExpertsDone = 8U;  // committed AIV0 expert shards
constexpr uint32_t kLocalFlagAivRouteSync1 = 9U;     // AIV-only barrier after Reset/Quant/RouteOwnedExperts
constexpr uint32_t kLocalFlagAivRouteSync2 = 10U;    // AIV-only barrier after RouteExpertPrefix
// Reduce dependency values are uint64 bit patterns stored in an int64 tensor.
// Low values address a producer/CV completion flag; tagged values address a
// local GMM2 group that writes its self return rows directly.
constexpr uint64_t kReduceSelfDependency = uint64_t{1} << 63U;
constexpr uint32_t kProtocol = 1;
constexpr uint32_t kDeviceRoutingProtocol = 8;
#define MEGAMOE_URMA_ROUTE_REORDER 1
MEGAMOE_URMA_TILING_INLINE constexpr uint32_t TimerCores(uint32_t cubeCores)
{
    return cubeCores * 3U;
}
constexpr uint32_t kTimerCores = TimerCores(kAic);
constexpr uint32_t kTimerPhases = 8U;
constexpr uint32_t kTimerRecordElements = 16U;
MEGAMOE_URMA_TILING_INLINE constexpr uint64_t TimerElements(uint32_t cubeCores)
{
    return static_cast<uint64_t>(TimerCores(cubeCores)) * kTimerPhases * kTimerRecordElements;
}
constexpr uint64_t kTimerElements = TimerElements(kAic);
#undef MEGAMOE_URMA_TILING_INLINE

// Detailed traces have independent, bounded single-writer slices per engine.
// A slice contains a 128B header followed by capacity 128B event records.
constexpr uint32_t kTraceSchema = 1U;
constexpr uint32_t kTraceRecordElements = 16U;
constexpr uint32_t kTraceHeaderElements = 16U;
constexpr uint32_t kTraceMaxCapacity = 65536U;
constexpr uint64_t kTraceUnknown = UINT64_MAX;

enum class TraceEvent : uint32_t {
    Pack = 0,
    DispatchPutX,
    DispatchPutScale,
    DispatchQuiet,
    DispatchPublish,
    SelfDispatch,  // Reserved: Pack now writes self input directly.
    WaitStartPeer,
    PublishStart,
    WaitLocalDispatch,
    WaitCombineReady,
    CombinePut,
    CombineQuiet,
    SelfCombine,  // Reserved: GMM2 now writes self return rows directly.
    FinalPeerHandshake,
    WaitDispatch,
    Gmm1Tile,
    Gmm1TileDrain,
    Gmm1Dequant,
    WaitActivation,
    Gmm2Tile,
    Gmm2Dequant,
    Gmm2Drain,
    WaitGmm1,
    ActivationSlice,
    RankBarrier,
    Reduce,
    LocalSync,
    Gmm1Drain,
    InputScaleGather,
    WaitInputScale,
    CombinePublish,
    WaitReduceReady,  // Reserved for historical per-token Reduce traces.
    ReduceDrain,      // Reserved: the Reduce envelope now includes its drain.
    // IDs 33..39 are reserved for historical JSON-only GMM envelopes.
    Gmm2Reorder = 40U,
    WaitGmm2Reorder,
    CombineSendComplete,
    DispatchSendComplete,  // Reserved here, shared coarse event IDs start at 44.
    CoarsePack,
    CoarseLocalSyncStart,
    CoarseGMM,
    CoarseDequant,
    CoarseDispatch,
    CoarseCombine,
    CoarseActivation,
    CoarseReduce,
    CoarseLocalSyncEnd,
    CoarseDispatchSubmit,
    PackRetire,
    SharedGmm1Tile,
    SharedGmm1Drain,
    SharedActivation,
    SharedGmm2Tile,
    SharedGmm2Drain,
    SharedAdd,
    CoarseSharedCombineSubmit,
    RoutePrepare,
    RouteSummary,
    WaitRouteSummary,
    DispatchReceiveComplete
};

struct TraceMeta {
    uint64_t peer = kTraceUnknown;
    uint64_t cv = kTraceUnknown;
    uint64_t fragment = kTraceUnknown;
    uint64_t expert = kTraceUnknown;
    uint64_t row = kTraceUnknown;
    uint64_t rows = kTraceUnknown;
    uint64_t tileM = kTraceUnknown;
    uint64_t tileN = kTraceUnknown;
    uint64_t columns = kTraceUnknown;
    uint64_t bytes = 0U;
};

// One expert-major M<=256 group, gathering rows across source/CV boundaries.
struct Fragment {
    uint32_t expert;
    uint32_t segmentBegin;
    uint64_t rowBegin;
    uint32_t rows;
    uint32_t segmentCount;
    uint64_t gmm1TileBegin;
    uint64_t gmm2TileBegin;
};

// One contiguous input/output run inside a compute group and a transport CV.
// receiveRow addresses source-major input/GMM2 output. returnRow is the source's
// expanded-row offset, including direct self output in the local return window.
struct RowSegment {
    uint32_t sourceRank;
    uint32_t cv;
    uint64_t receiveRow;
    uint64_t returnRow;
    uint32_t tileRow;
    uint32_t rows;
    uint32_t inputReadyIndex;
    uint32_t reserved;
};

// Full-width row copies owned by the communication core for this peer/CV.
struct PeerReorderSpan {
    uint64_t sourceRow;
    uint64_t destinationRow;
    uint32_t fragmentIndex;
    uint32_t rows;
};
struct PeerReorderRange {
    uint32_t spanBegin;
    uint32_t spanCount;
};

// One batch per local expert, including an empty range for an empty expert.
struct ComputeBatch {
    uint32_t fragmentBegin;
    uint32_t fragmentCount;
};

enum class ComputeBatchStage : uint32_t { None = 0U, Gmm1 = 1U, Gmm2 = 2U };

// Host-planned order shared by each AIC and its paired AIV0. Whole expert
// batches retain their existing context and global tile ownership boundaries.
struct ComputeBatchTask {
    ComputeBatchStage stage;
    uint32_t batchIndex;
};

// Send chunks use local expanded-row offsets. Receive chunks describe the
// corresponding source-major input and full-width GMM2 output interval.
// A receive chunk's fragmentBegin/Count index chunkGroupIndices, not fragments:
// all referenced compute groups must finish before the contiguous return PUT.
struct Chunk {
    uint32_t peer;
    uint32_t cv;
    uint64_t localRow;
    uint64_t remoteRow;
    uint32_t rows;
    uint32_t fragmentBegin;
    uint32_t fragmentCount;
    uint32_t reserved;
};

// A fixed Pack round contains CV r for every destination, including self.
// Empty peer streams retain their fixed peer slot with rows=0. The device
// divides the concatenated virtual row interval equally among Pack workers.
struct PackRound {
    Chunk chunks[kWorld];
    uint64_t rows;
};

struct Config {
    uint32_t topkWeightsType, dispatchScaleStride;
    uint32_t bs;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t topk;
    uint32_t localExperts;
    uint32_t cvRows;
    uint32_t rank;
    uint32_t world = kWorld;
    uint32_t maxPeerChunks;
    uint32_t fragmentCount;
    uint32_t sendChunkCount;
    uint32_t recvChunkCount;
    uint32_t gmm1AheadMGroups = 12U;
    uint32_t computeTaskCount;
    uint32_t packRoundCount;
    uint64_t receiveRows;
    uint64_t gmm1Tiles;
    uint64_t gmm2Tiles;
    uint64_t epoch;
    uint64_t receiveXOffset;
    uint64_t receiveScaleOffset;
    uint64_t returnYOffset;
    uint64_t dispatchReadyOffset;
    uint64_t combineReadyOffset;
    uint64_t barrierOffset;
    uint64_t symmetricBytes;
    // One rank's self routes form a contiguous interval in each row layout.
    // They need no intermediate expanded/GMM2-output copy.
    uint64_t selfSendRow;
    uint64_t selfRecvRow;
    uint64_t selfRows;
    uint64_t sourceRowCapacity;  // fixed pitch; no receiver offset reply
    uint64_t routeInboxOffset, routeEntryOffset, routeReadyOffset, epochOffset;
    uint32_t routeSegmentCount, routeLinkCount;
    uint32_t cubeCores = kAic;
    uint32_t vectorCores = 2U * kAic;
    uint32_t inputIsBf16 = 0U;
    uint32_t sharedMode = 0U;  // 0: FP8 ND, 1: BF16 ND, 2: FP8 NZ
    uint32_t isPerExpertWeightTensor = 0U;
    uint32_t sharedWeightList = 0U;
};

// This POD is copied as kernel launch arguments; every address is device GM.
struct Arguments {
    Config config;
    uint64_t symmetric;
    uint64_t x;
    uint64_t xScale;
    uint64_t order;
    uint64_t reduceIndex;
    uint64_t reduceDependencies;  // Cached token-major [BS,K] ready descriptors.
    uint64_t weights;
    uint64_t weight1;
    uint64_t weight2;
    uint64_t weightScale1;
    uint64_t weightScale2;
    uint64_t output;
    uint64_t expandedX;
    uint64_t expandedScale;
    uint64_t gatheredInputScale;
    uint64_t gatheredRouteWeights;
    uint64_t gmm1Output;
    uint64_t activation;
    uint64_t activationScale;
    uint64_t gmm2Output;
    uint64_t gmm2Contiguous;  // Expert-major BF16 scratch; not visible to Combine.
    uint64_t fragments;
    uint64_t segments;
    uint64_t computeBatches;
    uint64_t computeTasks;
    uint64_t chunkGroupIndices;
    uint64_t peerReorderRanges;
    uint64_t peerReorderSpans;
    uint64_t sendChunks;
    uint64_t recvChunks;
    uint64_t packRounds;
    uint64_t packReady;  // Local int32 completed rows per peer/CV, 128B slots.
    uint64_t gmm1Done;
    uint64_t inputScaleDone;
    uint64_t activationDone;
    uint64_t gmm2Done;        // Completed N tiles per M-group, BEFORE peer row reorder.
    uint64_t gmm2MatmulDone;  // Reserved, zero: paired direct Reorder needs no intermediate GM flag.
    uint64_t localFlags;
    uint64_t timer;
    uint64_t trace;
    uint64_t traceCapacity;
    uint64_t coarseTrace;
    uint64_t systemWorkspace;
    uint64_t ffts;
    uint32_t sharedExperts, sharedIntermediate;
    float activationClamp;
    uint64_t sharedWeight1, sharedWeight2, sharedScale1, sharedScale2;
    uint64_t sharedGmm1, sharedActivation, sharedActivationScale, sharedOutput;
    uint64_t sharedGmm1Done, sharedActivationDone;
    uint64_t topkIds, routeHistogram, routeInfo, routeConfig, routeCounts, routeOffsets;
    uint64_t expertCountsOutput;
    uint32_t topkIdBytes;
    uint64_t sharedRoutedOutput;    // S1 FP32 routed sum; round only after adding shared result.
    uint64_t gmmIssued;             // per-AIC monotonic routed output submission count
    uint64_t expertRoutes;          // int32 [384, sourceRowCapacity], one owner per expert
    uint64_t rawBf16X;              // BF16 [BS, H] input (original x when inputIsBf16, or dequantized for BF16 shared)
    uint64_t quantX;                // workspace FP8 E4M3 [maxTokens, H] for on-the-fly quantization
    uint64_t quantXScale;           // workspace E8M0 [maxTokens, H/32] for on-the-fly quantization
    uint64_t directUrmaChannels;    // device ChannelHandle table[world] for widest UBC_CTP plane
    uint64_t directUrmaEpoch;       // per-worker contiguous 8*128B epoch template for multi-CV publish
    uint64_t gmm2SlotFree;          // per-(remotePeer, ringSlot) CQE-retired CV counter (128B slots)
    uint32_t activationRingGroups;  // 0=linear, 64=M-group ring window for activation & gathered scales
    uint32_t gmm2RingCvs;           // 0=linear, 16=per-peer CQE-recycled CV ring for gmm2Output
    uint32_t zeroPackMode;          // 0=mainline Pack, 1=Zero-Pack + scale mini-pack, 2=Zero-Pack + 13-SGE scale
    uint32_t zeroReorderMode;       // 0=mainline Reorder, 1=Zero-Reorder when receiveRows <= gmm2CapacityRows
    uint32_t gmm2CapacityRows;      // Linear row capacity of gmm2Output for runtime Zero-Reorder guard
    uint32_t zeroPackFlags;         // bit0=relaxHead,1=dualQP,2=wave12,3=dualAiv,4=contigWave,5..7=wMode,8=w16,9=w8,10=dualSmallOnly
};
#if defined(__NPU_DEVICE__)
#define MEGAMOE_URMA_MODE_INLINE __aicore__ inline
#else
#define MEGAMOE_URMA_MODE_INLINE inline
#endif
constexpr uint32_t kZeroPackFlagRelaxSharedHead = 1U << 0;
constexpr uint32_t kZeroPackFlagSmallBsDualQp = 1U << 1;
constexpr uint32_t kZeroPackFlagWave12 = 1U << 2;
constexpr uint32_t kZeroPackFlagDualAiv = 1U << 3;
constexpr uint32_t kZeroPackFlagContiguousWave = 1U << 4;
constexpr uint32_t kZeroPackFlagWave16 = 1U << 8;
constexpr uint32_t kZeroPackFlagWave8 = 1U << 9;
constexpr uint32_t kZeroPackFlagDualAivSmallOnly = 1U << 10;
constexpr uint32_t kZeroPackFlagMultiSgeToken = 1U << 11;
constexpr uint32_t kZeroPackFlagMteScale = 1U << 12;
constexpr uint32_t kZeroPackFlagMteMeshQp = 1U << 13;
constexpr uint32_t kZeroPackFlagWideGmm2 = 1U << 14;
constexpr uint32_t kZeroPackFlagNoLatePreReduce = 1U << 15;
constexpr uint32_t kZeroPackMteMaxShift = 16U;
constexpr uint32_t kZeroPackMteMaxMask = 0xFFU;
constexpr uint32_t kZeroPackWaveShift = 24U;
constexpr uint32_t kZeroPackWaveMask = 0x1FU;
constexpr uint32_t kZeroPackFlagDeferSharedFix = 1U << 29;
constexpr uint32_t kZeroPackFlagDispatch2CvDb = 1U << 30;
constexpr uint32_t kZeroPackFlagCombine128 = 1U << 31;

MEGAMOE_URMA_MODE_INLINE bool ZeroPackActive(const Arguments& a)
{
    return a.zeroPackMode != 0U && a.directUrmaChannels != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool MultiSgeTokenActive(const Arguments& a)
{
    return (a.zeroPackFlags & kZeroPackFlagMultiSgeToken) != 0U && a.directUrmaChannels != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool MteScaleActive(const Arguments& a)
{
    return (a.zeroPackFlags & kZeroPackFlagMteScale) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool MteMeshQpActive(const Arguments& a)
{
    return (a.zeroPackFlags & kZeroPackFlagMteMeshQp) != 0U;
}

MEGAMOE_URMA_MODE_INLINE uint64_t MteSmallPayloadMaxBytes(const Arguments& a)
{
    const uint32_t units64k = (a.zeroPackFlags >> kZeroPackMteMaxShift) & kZeroPackMteMaxMask;
    return static_cast<uint64_t>(units64k) * 65536ULL;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE bool ZeroPackUseMultiSge(const Arguments& a)
{
    return ZeroPackActive(a) && a.zeroPackMode == 2U && S::kWeightsType == 0U;
}

MEGAMOE_URMA_MODE_INLINE bool ZeroReorderActive(const Arguments& a)
{
    return a.zeroReorderMode != 0U && a.directUrmaChannels != 0U && a.config.receiveRows <= a.gmm2CapacityRows;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t AvgRowsPerLocalExpert(const Arguments& a)
{
    return (a.config.bs * S::kTopK + S::kLocalExperts - 1U) / S::kLocalExperts;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE bool WaveScheduleActive(const Arguments& a)
{
    // Wave batching activates when each local expert has at most half a compute M256 tile
    // (M_e <= kComputeTileM/2 = 128), so single-group experts benefit from cross-expert waves.
    return ((a.zeroPackFlags & kZeroPackFlagWave12) != 0U && AvgRowsPerLocalExpert<S>(a) <= 128U &&
            a.config.bs * S::kTopK <= 6144U);
}

template <class S>
MEGAMOE_URMA_MODE_INLINE bool StreamingDualAivActive(const Arguments& a)
{
    // Permanently disabled: 3-Op Single-AIV0 dequant + UB 5+5 beats Dual-AIV at all m_e >= 32
    // while freeing all 32 AIV1 cores for multi-QP Multi-SGE communication and epilogue.
    (void)a;
    return false;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE bool ContiguousWaveActive(const Arguments& a)
{
    return (a.zeroPackFlags & kZeroPackFlagContiguousWave) != 0U && ZeroReorderActive(a) &&
           AvgRowsPerLocalExpert<S>(a) <= 128U && a.config.bs * S::kTopK <= 6144U;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t ResolveWaveGroups(const Arguments& a)
{
    const uint32_t explicitWg = (a.zeroPackFlags >> kZeroPackWaveShift) & kZeroPackWaveMask;
    if (explicitWg != 0U) return explicitWg;
    if ((a.zeroPackFlags & kZeroPackFlagWave16) != 0U) return 16U;
    if ((a.zeroPackFlags & kZeroPackFlagWave8) != 0U) return 8U;
    // Closed-form wave sizing: partition local experts into ~6 balanced waves,
    // aligned to a multiple of 4 in [4, 16] (e.g. L_e=48 -> 8, L_e=96 -> 16, L_e=64 -> 12).
    constexpr uint32_t kTargetWaves = 6U;
    constexpr uint32_t raw = (S::kLocalExperts + kTargetWaves - 1U) / kTargetWaves;
    constexpr uint32_t aligned = ((raw + 3U) / 4U) * 4U;
    return aligned < 4U ? 4U : (aligned > 16U ? 16U : aligned);
}
#undef MEGAMOE_URMA_MODE_INLINE
static_assert(sizeof(Fragment) == 40);
static_assert(sizeof(RowSegment) == 40);
static_assert(sizeof(PeerReorderSpan) == 24);
static_assert(sizeof(PeerReorderRange) == 8);
static_assert(sizeof(ComputeBatch) == 8);
static_assert(sizeof(ComputeBatchTask) == 8);
static_assert(sizeof(Chunk) == 40);
static_assert(sizeof(PackRound) == kWorld * sizeof(Chunk) + sizeof(uint64_t));
}  // namespace MegaMoeUrma
