// EP16 MTE Combine layout, data-first wire format, and pure host/device helpers.
#pragma once
#include <cstdint>
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_COMBINE_EP16_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_COMBINE_EP16_INLINE inline
#endif

namespace deep_ep::ubx_combine_ep16 {

// Independent C1/C2/C3/C4 ablations; mask 0 is the stage-one implementation.
#ifndef DEEPEP_UBX_EP16_COMBINE_OPT_MASK
#define DEEPEP_UBX_EP16_COMBINE_OPT_MASK 15
#endif
constexpr uint32_t kOptMask = DEEPEP_UBX_EP16_COMBINE_OPT_MASK;
static_assert(kOptMask <= 15U, "Invalid Combine optimization mask");
constexpr bool kDeferredCredit = (kOptMask & 1U) != 0U;
constexpr bool kBatchProbe = (kOptMask & 2U) != 0U;
constexpr bool kPipelined = (kOptMask & 4U) != 0U;
constexpr bool kScatterPack = (kOptMask & 8U) != 0U;

enum CombineMode : uint32_t {
    kModeRaw = 0U,        // V0: 24+32 raw BF16 relay without pair reduction
    kModePairFp32 = 1U,   // V1: pair FP32 incremental reduction when popcount(pair) >= 3
    kModePairBf16 = 2U,   // V2: pair BF16 partial reduction when popcount(pair) >= 2
};

constexpr uint32_t kRanks = 16U;
constexpr uint32_t kTopK = 8U;
constexpr uint32_t kHidden = 3584U;
constexpr uint32_t kExperts = 384U;
constexpr uint32_t kExpertsPerRank = 24U;
constexpr uint32_t kMaxBs = 128U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kEndpointCores = 24U;
constexpr uint32_t kTransitCores = 32U;
static_assert(kEndpointCores + kTransitCores == kCores, "EP16 Combine 24+32 core partition");

constexpr uint32_t kPairFp32Threshold = 3U;
constexpr uint32_t kPairBf16Threshold = 2U;

constexpr uint32_t kWireVersion = 1U;
constexpr uint32_t kKindRawBf16 = 1U;
constexpr uint32_t kKindPartialFp32 = 2U;
constexpr uint32_t kKindPartialBf16 = 3U;

// Fragmented wire format (512 B = 480 B payload + 32 B epoch flags).
// Data-first layout places payload.x at logical offset 0 (256 B aligned in UB)
// and the 32 B WireHeader in the final fragment immediately before its flags.
constexpr uint32_t kFragmentBytes = 512U;
constexpr uint32_t kFragmentPayloadBytes = 480U;
constexpr uint32_t kFlagBytes = 32U;
constexpr uint32_t kFlagWordsPerFragment = 8U;
constexpr uint32_t kHeaderBytes = 32U;

// Raw BF16 packet (also reused for V2 BF16 partial):
//   logical [0, 7168):    3584 x BF16 data
//   logical [7168, 7200): 32 B WireHeader
//   15 fragments x 480 B = 7200 B exact (0 B padding), 15 x 512 B = 7680 B on wire.
constexpr uint32_t kRawDataBytes = kHidden * 2U;
constexpr uint32_t kRawPayloadBytes = kRawDataBytes + kHeaderBytes;
constexpr uint32_t kRawFragments = (kRawPayloadBytes + kFragmentPayloadBytes - 1U) / kFragmentPayloadBytes;
constexpr uint32_t kRawWireBytes = kRawFragments * kFragmentBytes;
constexpr uint32_t kRawFullFragments = kRawDataBytes / kFragmentPayloadBytes;
constexpr uint32_t kRawTailDataBytes = kRawDataBytes % kFragmentPayloadBytes;
constexpr uint32_t kRawHeaderUbOffset = kRawDataBytes;
constexpr uint32_t kRawHeaderPhysical = kRawFullFragments * kFragmentBytes + kRawTailDataBytes;
constexpr uint32_t kRawFlagWords = kRawFragments * kFlagWordsPerFragment;            // 120
constexpr uint32_t kRawFlagPaddedWords = ((kRawFlagWords + 63U) / 64U) * 64U;        // 128

static_assert(kRawFragments == 15U && kRawWireBytes == 7680U, "raw BF16 wire size");
static_assert(kRawFullFragments == 14U && kRawTailDataBytes == 448U, "raw BF16 fragment split");
static_assert(kRawHeaderPhysical == 7616U && kRawHeaderPhysical % 32U == 0U, "raw header alignment");
static_assert(kRawHeaderPhysical + kHeaderBytes + kFlagBytes == kRawWireBytes, "raw trailer bounds");
static_assert(kRawFlagWords == 120U && kRawFlagPaddedWords == 128U, "raw flag vector width");

// FP32 partial packet:
//   logical [0, 14336):     3584 x FP32 weighted sum
//   logical [14336, 14368): 32 B WireHeader
//   logical [14368, 14400): 32 B zero padding
//   30 fragments x 480 B = 14400 B, 30 x 512 B = 15360 B on wire.
constexpr uint32_t kPartialFp32DataBytes = kHidden * 4U;
constexpr uint32_t kPartialFp32PayloadBytes = 30U * kFragmentPayloadBytes;
constexpr uint32_t kPartialFp32Fragments = 30U;
constexpr uint32_t kPartialFp32WireBytes = kPartialFp32Fragments * kFragmentBytes;
constexpr uint32_t kPartialFp32FullFragments = kPartialFp32DataBytes / kFragmentPayloadBytes;
constexpr uint32_t kPartialFp32TailDataBytes = kPartialFp32DataBytes % kFragmentPayloadBytes;
constexpr uint32_t kPartialFp32HeaderUbOffset = kPartialFp32DataBytes;
constexpr uint32_t kPartialFp32HeaderPhysical = kPartialFp32FullFragments * kFragmentBytes + kPartialFp32TailDataBytes;
constexpr uint32_t kPartialFp32PadPhysical = kPartialFp32HeaderPhysical + kHeaderBytes;
constexpr uint32_t kPartialFp32PadBytes = 32U;
constexpr uint32_t kPartialFp32FlagWords = kPartialFp32Fragments * kFlagWordsPerFragment;        // 240
constexpr uint32_t kPartialFp32FlagPaddedWords = ((kPartialFp32FlagWords + 63U) / 64U) * 64U;    // 256

static_assert(kPartialFp32WireBytes == 15360U, "FP32 partial wire size");
static_assert(kPartialFp32FullFragments == 29U && kPartialFp32TailDataBytes == 416U, "FP32 partial fragment split");
static_assert(kPartialFp32HeaderPhysical == 15264U && kPartialFp32HeaderPhysical % 32U == 0U, "partial header alignment");
static_assert(kPartialFp32PadPhysical + kPartialFp32PadBytes + kFlagBytes == kPartialFp32WireBytes, "partial trailer bounds");
static_assert(kPartialFp32FlagWords == 240U && kPartialFp32FlagPaddedWords == 256U, "partial flag vector width");

struct alignas(32) WireHeader {
    uint32_t version;
    uint32_t source;
    uint32_t token;
    uint32_t covered_mask;
    uint32_t kind;
    uint32_t weight_bits;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(WireHeader) == kHeaderBytes, "WireHeader must be 32 bytes");

// Dedicated Combine regions in the existing 8 GiB symmetric workspace (two 4 GiB windows).
// Strictly disjoint from Dispatch [0, 32 KiB) control state, EP16 ZeroBankLayout, and EP32 BankLayout.
constexpr uint64_t kCombineStateBase = 511ULL << 20U;  // 511 MiB in bank 0 (56 x 512 B = 28 KiB)
constexpr uint64_t kCombineBankBase = 512ULL << 20U;   // 512 MiB offset inside each 4 GiB window

static_assert(ubx_ep16::ZeroBankLayout(kMaxBs, 0U).end <= kCombineStateBase,
    "EP16 Dispatch bank 0 must not overlap Combine persistent state");
static_assert(ubx::BankLayout(kMaxBs, 0U).end <= kCombineStateBase,
    "EP32 Dispatch bank 0 must not overlap Combine persistent state");
static_assert(ubx_ep16::ZeroBankLayout(kMaxBs, 1U).end <= ubx::kWindowBytes + kCombineBankBase,
    "EP16 Dispatch bank 1 must not overlap Combine bank 1");

struct CombineBankLayout {
    uint32_t bank;
    uint64_t finalRaw;
    uint64_t relayRaw;
    uint64_t finalPartial;
    uint64_t doneFlags;
    uint64_t end;

    DEEPEP_UBX_COMBINE_EP16_INLINE constexpr explicit CombineBankLayout(uint32_t selectedBank = 0U)
        : bank(selectedBank & 1U),
          finalRaw(uint64_t(selectedBank & 1U) * ubx::kWindowBytes + kCombineBankBase),
          relayRaw(ubx::Align(finalRaw + uint64_t(kMaxBs) * kTopK * kRawWireBytes, 4096U)),
          finalPartial(ubx::Align(relayRaw + uint64_t(kMaxBs) * kTopK * kRawWireBytes, 4096U)),
          doneFlags(ubx::Align(finalPartial + uint64_t(kMaxBs) * kPartialFp32WireBytes, 4096U)),
          end(ubx::Align(doneFlags + uint64_t(kRanks) * 512U, 4096U)) {}

    DEEPEP_UBX_COMBINE_EP16_INLINE constexpr uint64_t FinalRawOffset(uint32_t token, uint32_t k) const {
        return finalRaw + uint64_t(token * kTopK + k) * kRawWireBytes;
    }
    DEEPEP_UBX_COMBINE_EP16_INLINE constexpr uint64_t RelayRawOffset(uint32_t token, uint32_t k) const {
        return relayRaw + uint64_t(token * kTopK + k) * kRawWireBytes;
    }
    DEEPEP_UBX_COMBINE_EP16_INLINE constexpr uint64_t FinalPartialOffset(uint32_t token) const {
        return finalPartial + uint64_t(token) * kPartialFp32WireBytes;
    }
    DEEPEP_UBX_COMBINE_EP16_INLINE constexpr uint64_t DoneFlagOffset(uint32_t peer) const {
        return doneFlags + uint64_t(peer) * 512U;
    }
};

static_assert(CombineBankLayout(0U).end < ubx::kWindowBytes, "Combine bank 0 fits in window 0");
static_assert(CombineBankLayout(1U).end < 2U * ubx::kWindowBytes, "Combine bank 1 fits in window 1");
static_assert(CombineBankLayout(0U).end <= CombineBankLayout(1U).finalRaw, "Combine banks disjoint");

DEEPEP_UBX_COMBINE_EP16_INLINE constexpr uint64_t CoreStateOffset(uint32_t core) {
    return kCombineStateBase + uint64_t(core) * 512U;
}

DEEPEP_UBX_COMBINE_EP16_INLINE constexpr bool Supported(
    uint32_t ranks, uint32_t cores, uint32_t tokens, uint32_t hidden, uint32_t topk, uint32_t experts) {
    return ranks == kRanks && cores == kCores &&
           (tokens == 32U || tokens == 64U || tokens == 128U) &&
           hidden == kHidden && topk == kTopK && experts == kExperts;
}

DEEPEP_UBX_COMBINE_EP16_INLINE constexpr uint32_t Popcount8(uint32_t mask) {
    uint32_t v = mask & 0xFFU;
    uint32_t c = 0U;
    for (uint32_t i = 0U; i < 8U; ++i) c += (v >> i) & 1U;
    return c;
}

DEEPEP_UBX_COMBINE_EP16_INLINE constexpr bool ShouldReducePair(uint32_t mode, uint32_t pairMask) {
    const uint32_t m = Popcount8(pairMask);
    if (mode == kModePairFp32) return m >= kPairFp32Threshold;
    if (mode == kModePairBf16) return m >= kPairBf16Threshold;
    return false;
}

struct WorkRange {
    uint32_t begin;
    uint32_t count;
};

DEEPEP_UBX_COMBINE_EP16_INLINE constexpr WorkRange SplitRange(uint32_t total, uint32_t worker, uint32_t workers) {
    const uint32_t begin = total * worker / workers;
    const uint32_t end = total * (worker + 1U) / workers;
    return {begin, end - begin};
}

DEEPEP_UBX_COMBINE_EP16_INLINE constexpr bool ValidRowMeta(
    const ubx_ep16::zero::RowMeta& meta, uint32_t bs, uint32_t localRank) {
    return meta.source_rank < kRanks &&
           meta.token_id < bs &&
           meta.topk_slot < kTopK &&
           meta.expert_id >= localRank * kExpertsPerRank &&
           meta.expert_id < (localRank + 1U) * kExpertsPerRank &&
           meta.reserved[0] == 0U && meta.reserved[1] == 0U && meta.reserved[2] == 0U;
}

DEEPEP_UBX_COMBINE_EP16_INLINE constexpr bool ValidWireHeader(
    const WireHeader& h, uint32_t expectedSource, uint32_t expectedToken,
    uint32_t expectedMask, uint32_t expectedKind) {
    if (h.version != kWireVersion || h.source != expectedSource || h.token != expectedToken ||
        h.covered_mask != expectedMask || h.kind != expectedKind ||
        h.reserved0 != 0U || h.reserved1 != 0U) {
        return false;
    }
    if (expectedKind != kKindRawBf16 && h.weight_bits != 0U) return false;
    return true;
}

// Tail-masked exact flag match on MatchEpoch bitmask words:
//   15 fragments -> 120 bits: word0 == UINT64_MAX && (word1 & ((1ULL << 56) - 1)) == ((1ULL << 56) - 1)
//   30 fragments -> 240 bits: word0..2 == UINT64_MAX && (word3 & ((1ULL << 48) - 1)) == ((1ULL << 48) - 1)
DEEPEP_UBX_COMBINE_EP16_INLINE constexpr bool RawFlagMaskAllReady(uint64_t w0, uint64_t w1) {
    constexpr uint64_t kTail56 = (1ULL << 56U) - 1ULL;
    return w0 == UINT64_MAX && (w1 & kTail56) == kTail56;
}

DEEPEP_UBX_COMBINE_EP16_INLINE constexpr bool PartialFp32FlagMaskAllReady(
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3) {
    constexpr uint64_t kTail48 = (1ULL << 48U) - 1ULL;
    return w0 == UINT64_MAX && w1 == UINT64_MAX && w2 == UINT64_MAX && (w3 & kTail48) == kTail48;
}

// UB layouts for Endpoint (cores 0..23) and Transit (cores 24..55).
// All regions are 32 B aligned and stay far below the ~192 KiB usable UB budget.
constexpr uint32_t kBatchFlagWords = kTopK * kRawFlagPaddedWords + kPartialFp32FlagPaddedWords;
constexpr uint32_t kBatchSampleBytes = kBatchFlagWords * sizeof(uint32_t);
constexpr uint32_t kBatchMaskBytes = kBatchFlagWords / 8U;

struct EndpointUbLayout {
    static constexpr uint32_t sendSlot0 = 0U;
    static constexpr uint32_t sendSlot1 = sendSlot0 + kRawWireBytes;                  // 7680
    static constexpr uint32_t rowMetaBatch = sendSlot1 + kRawWireBytes;               // 15360 (32 rows x 32 B = 1024 B)
    static constexpr uint32_t rowMetaBatchRows = 32U;
    static constexpr uint32_t recvRaw = rowMetaBatch + rowMetaBatchRows * 32U;        // 16384 (7680 B)
    static constexpr uint32_t recvPartial = recvRaw + kRawWireBytes;                  // 24064 (15360 B)
    static constexpr uint32_t accFp32 = recvPartial + kPartialFp32WireBytes;          // 39424 (14336 B)
    static constexpr uint32_t convFp32 = accFp32 + kPartialFp32DataBytes;             // 53760 (14336 B)
    static constexpr uint32_t outBf16 = convFp32 + kPartialFp32DataBytes;             // 68096 (7168 B)
    static constexpr uint32_t flagSample = outBf16 + kRawDataBytes;                   // 75264 (1024 B: up to 256 u32)
    static constexpr uint32_t flagMask = flagSample + 1024U;                          // 76288 (64 B)
    static constexpr uint32_t planBuf = flagMask + 64U;                               // 76352 (512 B: 128 x int32)
    static constexpr uint32_t scalarScratch = planBuf + 512U;                         // 76864 (512 B)
    static constexpr uint32_t sendExtra = scalarScratch + 512U;
    static constexpr uint32_t recvRaw1 = sendExtra + 2U * kRawWireBytes;
    static constexpr uint32_t outBf161 = recvRaw1 + kRawWireBytes;
    static constexpr uint32_t batchFlagSample = outBf161 + kRawDataBytes;
    static constexpr uint32_t batchFlagMask = batchFlagSample + kBatchSampleBytes;
    static constexpr uint32_t bytes = (kPipelined || kBatchProbe) ? batchFlagMask + kBatchMaskBytes : scalarScratch + 512U;
    __aicore__ static constexpr uint32_t SendSlot(uint32_t slot) {
        return slot < 2U ? slot * kRawWireBytes : sendExtra + (slot - 2U) * kRawWireBytes;
    }
};

struct TransitUbLayout {
    static constexpr uint32_t recvRaw = 0U;                                           // 0 (7680 B)
    static constexpr uint32_t partialWire = recvRaw + kRawWireBytes;                  // 7680 (15360 B)
    static constexpr uint32_t accFp32 = partialWire + kPartialFp32WireBytes;          // 23040 (14336 B)
    static constexpr uint32_t convFp32 = accFp32 + kPartialFp32DataBytes;             // 37376 (14336 B)
    static constexpr uint32_t flagSample = convFp32 + kPartialFp32DataBytes;          // 51712 (1024 B)
    static constexpr uint32_t flagMask = flagSample + 1024U;                          // 52736 (64 B)
    static constexpr uint32_t planBuf = flagMask + 64U;                               // 52800 (128 B: 128 x uint8)
    static constexpr uint32_t scalarScratch = planBuf + 128U;                         // 52928 (512 B)
    static constexpr uint32_t recvRaw1 = scalarScratch + 512U;
    static constexpr uint32_t partialWire1 = recvRaw1 + kRawWireBytes;
    static constexpr uint32_t batchFlagSample = partialWire1 + kPartialFp32WireBytes;
    static constexpr uint32_t batchFlagMask = batchFlagSample + kBatchSampleBytes;
    static constexpr uint32_t bytes = (kPipelined || kBatchProbe) ? batchFlagMask + kBatchMaskBytes : scalarScratch + 512U;
};

constexpr uint32_t kCombineVectorEpochBytes = 32U + 256U;
static_assert(EndpointUbLayout::bytes + kCombineVectorEpochBytes < 192U * 1024U, "Endpoint UB budget");
static_assert(TransitUbLayout::bytes + kCombineVectorEpochBytes < 192U * 1024U, "Transit UB budget");
static_assert(EndpointUbLayout::accFp32 % 32U == 0U && EndpointUbLayout::convFp32 % 32U == 0U &&
              EndpointUbLayout::outBf16 % 32U == 0U && EndpointUbLayout::flagSample % 32U == 0U,
              "Endpoint UB alignment");
static_assert(TransitUbLayout::accFp32 % 32U == 0U && TransitUbLayout::convFp32 % 32U == 0U &&
              TransitUbLayout::partialWire % 32U == 0U && TransitUbLayout::flagSample % 32U == 0U,
              "Transit UB alignment");

}  // namespace deep_ep::ubx_combine_ep16

#undef DEEPEP_UBX_COMBINE_EP16_INLINE
