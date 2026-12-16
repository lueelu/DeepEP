// Copyright (c) 2026, Lu Lu
#pragma once
#include <deep_ep/layout/ep/dispatch_ep16.hpp>

namespace UbxCombine::Pair8Layout {
constexpr uint32_t udmaScratchBytes = 256U;  // Up to three 64 B WQEs in the data-as-flag batch.
// Subtotal staging follows the wave mailbox control and scan areas.
constexpr uint64_t dafStageOffset = deep_ep::kEp16CombineUrmaBytes - (16ULL << 20U);
constexpr uint32_t maxTile = 4096, slots = 8, contexts = 4;
constexpr uint32_t txLanes = 4U;
constexpr uint32_t compactTokenLimit = 13U * 32U;
constexpr uint32_t waveTokens = 64U;

__aicore__ inline constexpr uint32_t WaveCount(uint32_t tokens)
{
    return (tokens + waveTokens - 1U) / waveTokens;
}

struct Schedule {
    uint32_t waves, relays;
    bool waveMailbox, prefetch, stripe;
};

// Only group-wide inputs may select the mailbox. Each rank may tune the
// division of its 32 receive workers independently within the compact layout.
__aicore__ inline constexpr Schedule MakeSchedule(uint32_t bs, uint32_t peer, uint32_t low, uint32_t high,
                                                  bool fullArena)
{
    // Keep near-balanced large-BS distributions (even across 64-token wave
    // boundaries) on the wave mailbox whenever every rank exceeds half of high.
    const bool wave = fullArena && high > compactTokenLimit && low * 2U > high;
    const bool prefetch = !wave && low != high && high > 256U;
    const bool skew = prefetch && low * 2U <= high;
    uint32_t relays = 16U;
    if (skew) {
        if (peer > bs && peer >= 2U * bs) relays = 24U;
        else if (bs > peer && bs >= 2U * peer) relays = 8U;
        // Twelve final workers can cache at most 384 plans. Above that
        // keep the even split rather than fetching records on every retry.
        else if (bs >= 256U && bs <= 12U * 32U && peer >= 256U) relays = 20U;
    }
    return {high <= 1U ? 0U : (high + 31U) / 32U, relays, wave, prefetch, skew && bs > 256U && fullArena};
}

constexpr uint32_t blockBytes = 512, markerBytes = 32, tileRows = 128;
constexpr uint32_t mailboxBlocks = maxTile * 2 / blockBytes + 1;
constexpr uint32_t mailboxBytes = mailboxBlocks * blockBytes;
constexpr uint32_t rowsPerStripe = (2 * slots + 1) * deep_ep::kEp16MaxTokens;
static_assert(uint64_t(rowsPerStripe) * mailboxBytes <= deep_ep::kPair8ShapeStripe);
static_assert(deep_ep::kEpServerDedupControlBytes + 2 * deep_ep::kPair8ShapeStripe +
              deep_ep::kEp16MaxPeerBiasBytes <= deep_ep::kEp16CombineMemBankBytes);

__aicore__ inline constexpr uint64_t CounterOffset(uint32_t core)
{
    // Persistent MEM bank state belongs only to C0's control prefix.
    return deep_ep::kEp16CombineMemBase + uint64_t(core) * 512U;
}
__aicore__ inline constexpr uint64_t BankOffset(uint32_t bank)
{
    return deep_ep::kEp16CombineMemBase + uint64_t(bank) * deep_ep::kEp16CombineMemBankBytes +
        deep_ep::kEpServerDedupControlBytes;
}

__aicore__ inline constexpr uint32_t Tiles(uint32_t h) { return (h + maxTile - 1) / maxTile; }
__aicore__ inline constexpr uint32_t TileWidth(uint32_t h)
{
    // One complete 512-byte fragment per 256 FP16/BF16 elements.
    return ((h + Tiles(h) * 256U - 1) / (Tiles(h) * 256U)) * 256U;
}
__aicore__ inline constexpr uint32_t PacketBytes(uint32_t width) { return width * 2 + blockBytes; }
// A larger tile keeps long sender slices in one pass. Skewed inputs
// continue through the tile loop regardless of the total row count.
__aicore__ inline constexpr uint32_t SendTileRows(uint32_t waves)
{
    return waves > 8U ? 2U * tileRows : tileRows;
}
__aicore__ inline constexpr uint32_t ArenaBytes(uint32_t width, uint32_t waves)
{
    const uint32_t rows = SendTileRows(waves);
    const uint32_t send = txLanes * PacketBytes(width) + rows * 12 + rows / 32 * (waves + 1) * markerBytes;
    const uint32_t recv = (contexts * 4 + 2 * 2 + 2) * width + PacketBytes(width) + contexts * 512 +
                          slots * mailboxBlocks * markerBytes + 256 + mailboxBlocks * markerBytes;
    return send > recv ? send : recv;
}
}  // namespace UbxCombine::Pair8Layout
