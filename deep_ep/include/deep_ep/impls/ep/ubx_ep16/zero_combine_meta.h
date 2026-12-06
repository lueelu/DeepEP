// EP16 S2b-Zero Combine metadata structures and pure host/device helpers.
#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_EP16_META_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_EP16_META_INLINE inline
#endif

namespace deep_ep::ubx_ep16::zero {

constexpr uint32_t kCombineMetaVersion = 1U;
constexpr uint16_t kInvalidExpertId = 0xFFFFU;
constexpr uint32_t kNumExpertsTotal = 384U;
constexpr uint32_t kExpertsPerRankEp16 = 24U;
constexpr uint32_t kTopKEp16 = 8U;

// Fragment 7 physical layout inside the 4096 B Dispatch packet:
//   [3584, 3808): hidden tail (224 B)
//   [3808, 3920): scales (112 B)
//   [3920, 3936): scale zero padding (16 B)
//   [3936, 3968): router weights[8] (32 B)
//   [3968, 4004): RelayHeader (36 B)
//   [4004, 4032): reserved zero padding (28 B)
//   [4032, 4064): IdentityTrailer (32 B, 32 B aligned)
//   [4064, 4096): Fragment 7 epoch flags (32 B)
constexpr uint32_t kIdentityTrailerPhysical = 4032U;
constexpr uint32_t kIdentityTrailerBytes = 32U;
constexpr uint32_t kRelayHeaderZeroEndWords = (kIdentityTrailerPhysical - 3968U) / 4U;  // 16 words -> [3968, 4032)

// Stripped UB layout after ReceiverDeviceIo::Load removes 8x32 B flags (3840 B contiguous):
constexpr uint32_t kWeightsUbOffset = 3712U;
constexpr uint32_t kIdentityTrailerUbOffset = 3808U;

// Count frame (512 B) extension for target == (source ^ 2):
//   [0, 96):    24 x u32 counts
//   [96, 112):  128-bit TwoHop mirror bitmap
//   [128, 256): uint8_t pair_mask[BS] (BS <= 128)
//   [480, 512): epoch flags
constexpr uint32_t kCountFramePairMaskOffset = 128U;
constexpr uint32_t kCountFramePairMaskBytes = 128U;

struct alignas(32) IdentityTrailer {
    uint32_t token_id;
    uint16_t expert_id[8];  // kInvalidExpertId (0xFFFF) when invalid
    uint32_t source_rank;
    uint32_t version;
    uint32_t reserved;
};
static_assert(sizeof(IdentityTrailer) == 32U, "IdentityTrailer must be 32 bytes");

struct alignas(32) RowMeta {
    uint32_t source_rank;
    uint32_t token_id;
    uint32_t topk_slot;
    uint32_t weight_bits;
    uint32_t expert_id;
    uint32_t reserved[3];
};
static_assert(sizeof(RowMeta) == 32U, "RowMeta must be 32 bytes");

DEEPEP_UBX_EP16_META_INLINE constexpr bool TwoHopEp16(uint32_t source, uint32_t target) {
    return ((source ^ target) & 2U) != 0U && source / 4U != target / 4U;
}

// Combine pair path: paired rank itself (source ^ 2) plus all 6 TwoHop ranks = 7/16 ranks.
DEEPEP_UBX_EP16_META_INLINE constexpr bool UsesPairPath(uint32_t source, uint32_t target) {
    return target == (source ^ 2U) || TwoHopEp16(source, target);
}

template <class Routes>
DEEPEP_UBX_EP16_META_INLINE void PackIdentityTrailer(
    const Routes& routes, uint32_t source, uint32_t token, IdentityTrailer& out) {
    out.token_id = token;
    for (uint32_t k = 0U; k < kTopKEp16; ++k) {
        const uint32_t expert = routes.GetValue(token * kTopKEp16 + k);
        out.expert_id[k] = expert < kNumExpertsTotal ? static_cast<uint16_t>(expert) : kInvalidExpertId;
    }
    out.source_rank = source;
    out.version = kCombineMetaVersion;
    out.reserved = 0U;
}

template <class Routes, class SourcePlanOut, class PairMaskOut>
DEEPEP_UBX_EP16_META_INLINE void BuildCombinePlans(
    const Routes& routes, uint32_t bs, uint32_t source,
    SourcePlanOut& sourcePlan, PairMaskOut& pairMask) {
    for (uint32_t token = 0U; token < bs; ++token) {
        uint32_t valid = 0U;
        uint32_t pair = 0U;
        for (uint32_t k = 0U; k < kTopKEp16; ++k) {
            const uint32_t expert = routes.GetValue(token * kTopKEp16 + k);
            if (expert >= kNumExpertsTotal) continue;
            valid |= (1U << k);
            const uint32_t dst = expert / kExpertsPerRankEp16;
            if (UsesPairPath(source, dst)) {
                pair |= (1U << k);
            }
        }
        sourcePlan.SetValue(token, valid | (pair << 8U));
        pairMask.SetValue(token, static_cast<uint8_t>(pair));
    }
}

// Decode RowMeta from a stripped 3840 B UB token slot.
// Returns false on any identity/version/unique-expert mismatch.
DEEPEP_UBX_EP16_META_INLINE bool DecodeRowMeta(
    uint32_t localRank, uint32_t bs, uint32_t taskSlot,
    const IdentityTrailer& trailer, const uint32_t* weightBits, RowMeta& out) {
    if (bs == 0U || localRank >= 16U) return false;
    const uint32_t bucket = taskSlot / bs;
    const uint32_t localExpert = bucket / 16U;
    const uint32_t source = bucket % 16U;
    if (localExpert >= kExpertsPerRankEp16) return false;
    const uint32_t expert = localRank * kExpertsPerRankEp16 + localExpert;
    if (trailer.version != kCombineMetaVersion) return false;
    if (trailer.source_rank != source) return false;
    if (trailer.token_id >= bs) return false;
    if (trailer.reserved != 0U) return false;
    uint32_t matchedK = kTopKEp16;
    uint32_t matchCount = 0U;
    for (uint32_t k = 0U; k < kTopKEp16; ++k) {
        if (uint32_t(trailer.expert_id[k]) == expert) {
            matchedK = k;
            ++matchCount;
        }
    }
    if (matchCount != 1U || matchedK >= kTopKEp16) return false;
    out.source_rank = source;
    out.token_id = trailer.token_id;
    out.topk_slot = matchedK;
    out.weight_bits = weightBits[matchedK];
    out.expert_id = expert;
    out.reserved[0] = 0U;
    out.reserved[1] = 0U;
    out.reserved[2] = 0U;
    return true;
}

}  // namespace deep_ep::ubx_ep16::zero

#undef DEEPEP_UBX_EP16_META_INLINE
