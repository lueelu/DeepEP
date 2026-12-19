#pragma once

#include <cstdint>
#include "common/dispatch_output.h"

#ifdef ASCEND_DEEPEP_DEVICE_SCHEDULE
#define ASCEND_DEEPEP_SCHEDULE_FN __aicore__ inline
#else
#define ASCEND_DEEPEP_SCHEDULE_FN inline constexpr
#endif

namespace ascend_deepep::udma {
inline constexpr uint32_t kQpCount = 32;
inline constexpr uint32_t kMaxSharedJettyRanks = 512;
inline constexpr uint32_t kMaxPeers = 8;
// Keep separate sender windows so smaller plans retain their UB footprint.
inline constexpr uint32_t kMidRankPeers = 16;
inline constexpr uint32_t kLargeRankPeers = 32;
inline constexpr uint32_t kMaxRankPeers = 64;
inline constexpr uint32_t kTileTokens = 256;
inline constexpr uint32_t kBatchWqes = 32;
inline constexpr uint32_t kWqeBytes = 64;
inline constexpr uint32_t kDispatchSavedIndexBytes = kBatchWqes * sizeof(int32_t);
inline constexpr uint32_t kSignalBytes = 512;
static_assert(kSignalBytes % 256 == 0, "completion slots must be 256-byte aligned");
inline constexpr uint32_t kRankOrder = 0;
// Internal tiling value. The public launch plan continues to request rank scheduling.
inline constexpr uint32_t kXorRankOrder = 1;

// Live dispatch WQE/descriptor/header/output-record region plus index windows.
// Shared output-record size keeps Host gating and device layout identical.
#ifdef ASCEND_DEEPEP_DEVICE_SCHEDULE
__aicore__
#endif
inline constexpr uint32_t DispatchLiveSendUbBytes(uint32_t capacity, uint32_t qps)
{
    return kBatchWqes * (kWqeBytes + 4U * sizeof(uint64_t)) +
        capacity * qps * (2U * kWqeBytes + kOutputRecordBytes) + 32U + kDispatchSavedIndexBytes +
        capacity * kTileTokens * sizeof(int32_t);
}

// Prefixes live after the sender/index windows until remote metadata drains.
// Every DMA destination row is 32-byte aligned, including non-multiple-of-eight
// channel counts. Rank bases need only one source-rank row, not the EP x EP matrix.
ASCEND_DEEPEP_SCHEDULE_FN uint32_t DispatchPrefixRowStride(uint32_t count)
{
    return (count + 7U) / 8U * 8U;
}
ASCEND_DEEPEP_SCHEDULE_FN uint32_t DispatchPrefixUbBytes(uint32_t capacity, uint32_t world, uint32_t channels)
{
    return (DispatchPrefixRowStride(world) + capacity * DispatchPrefixRowStride(channels)) * sizeof(int32_t);
}
ASCEND_DEEPEP_SCHEDULE_FN uint32_t DispatchMetadataScratchOffset(
    uint32_t capacity, uint32_t qps, uint32_t world, uint32_t channels)
{
    return DispatchLiveSendUbBytes(capacity, qps) + DispatchPrefixUbBytes(capacity, world, channels);
}

ASCEND_DEEPEP_SCHEDULE_FN bool ValidPeers(uint32_t peers)
{
    return peers != 0 && peers <= kMaxRankPeers && (peers & (peers - 1U)) == 0;
}
// P64 is a single-lane sender for large EP. Do not widen existing peer QP
// masks, or admit a P64/Q2 launch into the P32/Q2 specialization.
ASCEND_DEEPEP_SCHEDULE_FN uint32_t MaxRankPeers(uint32_t world, uint32_t lanes)
{
    return world > 256 && lanes == 1 ? kMaxRankPeers : kLargeRankPeers;
}
ASCEND_DEEPEP_SCHEDULE_FN uint32_t RankPeerCapacity(uint32_t peers)
{
    if (peers > kLargeRankPeers) return kMaxRankPeers;
    return peers > kMidRankPeers ? kLargeRankPeers : peers > kMaxPeers ? kMidRankPeers : kMaxPeers;
}
ASCEND_DEEPEP_SCHEDULE_FN bool ValidVisit(uint32_t wqes)
{
    // A peer visit can span several fixed-size WQE submissions. It does not
    // resize the sender's kBatchWqes scratch or change SQ admission granularity.
    return wqes == 4 || wqes == 8 || wqes == 16 || wqes == 32 || wqes == 64 || wqes == 128;
}
ASCEND_DEEPEP_SCHEDULE_FN uint32_t Workers(uint32_t world, uint32_t peers,
    uint32_t order = kRankOrder, uint32_t ranks_per_group = 0)
{
    return (world - 1 + peers - 1) / peers;
}
// Token mode partitions channels/return rows across half the AIVs. The other
// half retains SIMT metadata/self-copy parallelism. QP ownership never depends
// on whether a worker's assigned token range is empty.
ASCEND_DEEPEP_SCHEDULE_FN uint32_t TokenWorkers(uint32_t cores)
{
    return cores / 2U < kQpCount ? cores / 2U : kQpCount;
}
ASCEND_DEEPEP_SCHEDULE_FN uint64_t TokenPeerMask(uint32_t rank, uint32_t peer)
{
    return rank == peer ? 0 : (uint64_t{1} << kQpCount) - 1U;
}
// First spare AIV, or zero if every AIV owns a QP. Scale producers always
// use this partition, independently of the local channel copy schedule.
ASCEND_DEEPEP_SCHEDULE_FN uint32_t MetadataFirst(uint32_t world, uint32_t peers, uint32_t cores,
    uint32_t order = kRankOrder, uint32_t ranks_per_group = 0, uint32_t workers_per_peer = 1)
{
    const uint32_t payload = workers_per_peer * Workers(world, peers, order, ranks_per_group);
    return payload < cores ? payload : 0U;
}

ASCEND_DEEPEP_SCHEDULE_FN bool DispatchSelfAfterSubmit(uint32_t first, uint32_t cores, bool automatic)
{
    // With too few helpers, share the channels after submission instead of
    // changing payload ownership. Manual plans keep their chosen partition.
    return first == 0 || (automatic && cores - first <= 2U);
}

// Every traversal keeps the short group on the last owner. Spare AIVs own no peers.
ASCEND_DEEPEP_SCHEDULE_FN uint32_t WorkerCount(
    uint32_t rank, uint32_t world, uint32_t owner, uint32_t peers,
    uint32_t order = kRankOrder, uint32_t ranks_per_group = 0)
{
    const uint32_t workers = Workers(world, peers);
    if (owner >= workers) return 0;
    const uint32_t remaining = world - 1 - owner * peers;
    return remaining < peers ? remaining : peers;
}
// Cyclic traversal starts after self. Topology fields remain in the launch ABI only.
ASCEND_DEEPEP_SCHEDULE_FN uint32_t Peer(
    uint32_t rank, uint32_t world, uint32_t index, uint32_t order = kRankOrder, uint32_t ranks_per_group = 0)
{
    return (rank + 1 + index) % world;
}
// XOR is a permutation only for power-of-two worlds. Keep the original
// traversal for every other world, including EP120, and for untested P.
ASCEND_DEEPEP_SCHEDULE_FN bool UseXorOrder(uint32_t world, uint32_t peers, uint32_t order)
{
    return order == kXorRankOrder &&
           ((world == 16 && (peers == 2 || peers == 4)) || (world == 32 && peers == 4) ||
            (world == 64 && (peers == 4 || peers == 8)) || (world == 128 && (peers == 8 || peers == 16)) ||
            (world == 256 && (peers == 16 || peers == 32)) || (world == 512 && (peers == 16 || peers == 64)));
}

// Number of old owner groups retained when a group splits in two. At EP16
// only P2/W2 splits the P4/W2 groups. P2/W1 keeps its contiguous pairs.
ASCEND_DEEPEP_SCHEDULE_FN uint32_t SplitGroups(uint32_t world, uint32_t peers, uint32_t lanes)
{
    if (world == 16 && peers == 2 && lanes == 2) return 4;
    if ((world == 64 && peers == 4) || (world == 128 && peers == 8) || (world == 256 && peers == 16)) return 8;
    return 0;
}

ASCEND_DEEPEP_SCHEDULE_FN uint32_t Owner(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t peers,
    uint32_t order = kRankOrder, uint32_t ranks_per_group = 0, uint32_t lanes = 1)
{
    if (rank != peer && UseXorOrder(world, peers, order)) {
        // Both endpoints get the same delta. Visit 16..world-1, then 1..15
        // so the only short group stays last, as required by WorkerCount.
        const uint32_t delta = rank ^ peer;
        const uint32_t slot = delta >= 16 ? delta - 16 : world - 16 + delta - 1;
        const uint32_t block = slot / peers;
        // EP512 goes directly from 8 to 32 senders. The four quarters of
        // P64 group g belong to g, g+8, g+16, g+24. The short tail stays last.
        if (world == 512 && peers == 16) return block / 4 + (block % 4) * 8;
        const uint32_t split = SplitGroups(world, peers, lanes);
        return split ? block / 2 + (block & 1U) * split : block;
    }
    return ((peer + world - rank - 1) % world) / peers;
}
// Invert Owner once per peer during sender setup. QP and visit ownership stay fixed.
ASCEND_DEEPEP_SCHEDULE_FN uint32_t WorkerPeer(
    uint32_t rank, uint32_t world, uint32_t owner, uint32_t peers, uint32_t index,
    uint32_t order = kRankOrder, uint32_t ranks_per_group = 0, uint32_t lanes = 1)
{
    if (UseXorOrder(world, peers, order)) {
        const uint32_t split = SplitGroups(world, peers, lanes);
        if (world == 512 && peers == 16) owner = (owner % 8) * 4 + owner / 8;
        else if (split) owner = owner < split ? owner * 2 : (owner - split) * 2 + 1;
        const uint32_t slot = owner * peers + index;
        const uint32_t delta = slot < world - 16 ? slot + 16 : slot - (world - 16) + 1;
        return rank ^ delta;
    }
    return Peer(rank, world, owner * peers + index);
}
// Both endpoints must create the same channel/QP set. Include every supported
// rank mapping, so switching visit after a drained call needs no reinit.
ASCEND_DEEPEP_SCHEDULE_FN uint64_t PeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t dispatch_order = kRankOrder,
    uint32_t combine_order = kRankOrder, uint32_t ranks_per_group = 0, uint32_t peers_per_group = 0, uint32_t workers_per_peer = 1)
{
    if (rank == peer) return 0;
    uint64_t mask = 1; // SDK control QP, symmetric endpoint ownership.
    for (uint32_t peers = 1; peers <= MaxRankPeers(world, workers_per_peer); peers *= 2) {
        if (Workers(world, peers) * workers_per_peer > kQpCount) continue;
        for (uint32_t lane = 0; lane < workers_per_peer; ++lane) {
            mask |= uint64_t{1} << (Owner(rank, peer, world, peers) * workers_per_peer + lane);
            mask |= uint64_t{1} << (Owner(peer, rank, world, peers) * workers_per_peer + lane);
        }
    }
    return mask;
}
// Tuning sessions and callers without an exact plan use the cyclic union.
ASCEND_DEEPEP_SCHEDULE_FN uint64_t TuningPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranks_per_group)
{
    return PeerMask(rank, peer, world, kRankOrder, kRankOrder, ranks_per_group, 0, 1) |
        PeerMask(rank, peer, world, kRankOrder, kRankOrder, ranks_per_group, 0, 2);
}
} // namespace ascend_deepep::udma

#undef ASCEND_DEEPEP_SCHEDULE_FN
