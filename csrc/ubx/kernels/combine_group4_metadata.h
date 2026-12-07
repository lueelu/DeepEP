// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace UbxCombine {
#if defined(__CCE__) || defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
#define UBX_GROUP4_INLINE __aicore__ inline
#else
#define UBX_GROUP4_INLINE inline
#endif

// RowMeta v1 word 5 encodes the contributing TopK mask, first-hit slot,
// owner rank and a bit identifying the owner *row* (not all rows on its card).
// Delivery Dispatch places expert packets at +32 KiB in either 4 GiB bank.
// Keep Combine packets independent of those epoch-tagged slots. Its per-core
// bank selector lives once in window zero, outside the producer workspace.
constexpr uint64_t kGroup4DataOffset = 2ULL << 30;
constexpr uint64_t kGroup4StateOffset = kGroup4DataOffset - (1ULL << 20);

// The caller already validates EP16, BF16/K8, B and H. Packet arithmetic uses
// 64 bits and includes both the final inbox and every peer's member slots.
constexpr uint64_t Group4BankEnd(uint32_t bs, uint32_t hidden)
{
    const uint64_t packet = ((uint64_t(hidden) * 2U + 479U) / 480U) * 512U;
    return kGroup4DataOffset + 17ULL * bs * 8U * packet;
}

struct Group4Route {
    uint32_t kind, destination, tokenOrOwner, slot, members;
};

UBX_GROUP4_INLINE constexpr uint32_t Group4Count(uint32_t bits)
{
    bits -= (bits >> 1U) & 0x55U;
    bits = (bits & 0x33U) + ((bits >> 2U) & 0x33U);
    return (bits + (bits >> 4U)) & 15U;
}

UBX_GROUP4_INLINE constexpr Group4Route Group4Row(uint32_t rank, uint32_t bs, uint32_t source, uint32_t token,
                                                   uint32_t k, uint32_t word)
{
    const uint32_t mask = word & 255U, ownerK = (word >> 8U) & 7U, owner = (word >> 11U) & 15U;
    if (source >= 16U || token >= bs || k >= 8U || !(mask & (1U << k))) return {};
    if (source / 4U == rank / 4U || !(mask & (mask - 1U)))
        return {1U, source, token, k, 0U};
    if (owner / 4U != rank / 4U || !(mask & (1U << ownerK)) || (mask & ((1U << ownerK) - 1U)) ||
        bool(word & 0x8000U) != (k == ownerK)) return {};
    if (k == ownerK)
        return owner == rank ? Group4Route{2U, source, token, k, Group4Count(mask) - 1U} : Group4Route{};
    const uint32_t ordinal = Group4Count(mask & ((1U << k) - 1U));
    return {3U, 0U, owner, (source * bs + token) * 8U + ordinal, 0U};
}
#undef UBX_GROUP4_INLINE
}  // namespace UbxCombine
