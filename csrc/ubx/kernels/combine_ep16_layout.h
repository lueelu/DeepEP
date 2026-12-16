// Copyright (c) 2026, Lu Lu
#pragma once
#include <deep_ep/layout/ep/dispatch_ep16.hpp>

namespace UbxCombine::Ep16Layout {
constexpr uint32_t packedArenaBytes = 128U * 1024U;
constexpr uint32_t batchedArenaBytes = 192U * 1024U;
constexpr uint32_t maxTile = 4096, slots = 8, contexts = 4;
constexpr uint32_t txLanes = 4U;
constexpr uint32_t waveTokens = 64U;

__aicore__ inline constexpr uint32_t WaveCount(uint32_t tokens)
{
    return (tokens + waveTokens - 1U) / waveTokens;
}

// All ranks must agree on the wire format, even when a rank owns no tokens.
__aicore__ inline constexpr bool UsePacked(uint32_t low, uint32_t high)
{
    return low != high || high >= 32U;
}

__aicore__ inline constexpr bool ShareReducers(uint32_t high)
{
    return high <= 128U;
}

constexpr uint32_t blockBytes = 512, markerBytes = 32, tileRows = 128;
constexpr uint32_t mailboxBlocks = maxTile * 2 / blockBytes + 1;
constexpr uint32_t mailboxBytes = mailboxBlocks * blockBytes;
constexpr uint32_t rowsPerStripe = (2 * slots + 1) * deep_ep::kEp16MaxTokens;
static_assert(uint64_t(rowsPerStripe) * mailboxBytes <= deep_ep::kPair8ShapeStripe);
static_assert(deep_ep::kEpServerDedupControlBytes + 4 * deep_ep::kPair8ShapeStripe +
              deep_ep::kEp16MaxPeerBiasBytes <= deep_ep::kEp16CombineMemBankBytes);

__aicore__ inline constexpr uint64_t CounterOffset(uint32_t core)
{
    // Two independent counters share one line, with a single writer per core.
    return deep_ep::kEp16CombineMemBase + uint64_t(core) * 512U;
}
__aicore__ inline constexpr uint64_t BankOffset(uint32_t bank)
{
    return deep_ep::kEp16CombineMemBase + uint64_t(bank) * deep_ep::kEp16CombineMemBankBytes +
        deep_ep::kEpServerDedupControlBytes;
}

// Each format has space for both hidden tiles. Fixed strides prevent a
// replay switching shape or format from reusing another layout's markers.
__aicore__ inline constexpr uint64_t PackedOffset(uint32_t bank, uint32_t tile)
{
    return BankOffset(bank) + (2U + tile) * deep_ep::kPair8ShapeStripe;
}

__aicore__ inline constexpr uint32_t Tiles(uint32_t h) { return (h + maxTile - 1) / maxTile; }
__aicore__ inline constexpr uint32_t TileWidth(uint32_t h)
{
    // One complete 512-byte fragment per 256 FP16/BF16 elements.
    return ((h + Tiles(h) * 256U - 1) / (Tiles(h) * 256U)) * 256U;
}
__aicore__ inline constexpr uint32_t PacketBytes(uint32_t width) { return width * 2 + blockBytes; }
__aicore__ inline constexpr uint32_t CompactBytes(uint32_t width, uint32_t topk)
{
    const uint32_t send = txLanes * PacketBytes(width) + tileRows * 12U + tileRows * 2U;
    const uint32_t recv = (contexts * 4 + 2 * 2 + 2) * width + PacketBytes(width) + contexts * 512 +
                          topk * mailboxBlocks * markerBytes + 256 + mailboxBlocks * markerBytes;
    return send > recv ? send : recv;
}
}  // namespace UbxCombine::Ep16Layout
