// Copyright (c) 2026, Lu Lu
// EP16 persistent RDMA queue state & runtime control layout inside Session::ll_rdma_stage_.
// EP16 Combine does not use ll_rdma_stage_, so the 2 MiB tail holds the 32 cross-zone
// RDMA queues (4 token groups x 8 cross-zone peers) and their runtime configuration.
#pragma once

#include <cstdint>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/comm/rdma_wire.hpp>

namespace deep_ep {
namespace ep16_rdma {

constexpr uint32_t kGroups = 4U;
constexpr uint32_t kCrossZonePeers = 8U;
constexpr uint32_t kQueues = kGroups * kCrossZonePeers;  // 32 queues (16 RDMA cores x 2 peers)
constexpr uint32_t kRoceQpsPerPeer = kGroups + 1U;     // QP 0 reserved by SHMEM; QPs 1..4 for groups 0..3
constexpr uint32_t kDefaultOffloadPercent = 13U;
constexpr uint32_t kPendingCapacity = 64U;
constexpr uint32_t kQueueStrideBytes = 1024U;  // 64B QueueState + 64 * 8B Pending = 576B <= 1024B
static_assert(sizeof(rdma::QueueState) + kPendingCapacity * sizeof(rdma::Pending) <= kQueueStrideBytes);

struct alignas(64) ControlHeader {
    uint32_t gid_index = 0U;
    uint32_t offload_percent = kDefaultOffloadPercent;
    uint32_t max_send_sge = 4U;
    uint32_t enabled = 0U;
    uint32_t reserved[12]{};
};
static_assert(sizeof(ControlHeader) == 64U);

constexpr uint64_t kControlOffset = 0U;
constexpr uint64_t kQueuesOffset = 1024U;
constexpr uint64_t kTotalBytes = kQueuesOffset + uint64_t(kQueues) * kQueueStrideBytes;

__aicore__ inline constexpr uint32_t QueueIndex(uint32_t group, uint32_t cross_peer_lane)
{
    return group * kCrossZonePeers + cross_peer_lane;
}

__aicore__ inline constexpr uint64_t QueueStateOffset(uint32_t queue_idx)
{
    return kQueuesOffset + uint64_t(queue_idx) * kQueueStrideBytes;
}

__aicore__ inline constexpr uint64_t QueuePendingOffset(uint32_t queue_idx)
{
    return QueueStateOffset(queue_idx) + sizeof(rdma::QueueState);
}

// Deterministic 13% (or configured `percent`) cross-zone candidate token selection,
// identical to TileXR `codex/ep16-full-clock-sync` (`floor((n+1)*p/100) != floor(n*p/100)`).
__aicore__ inline constexpr bool SelectCandidate(uint32_t candidate_index, uint32_t percent)
{
    return ((candidate_index + 1U) * percent) / 100U != (candidate_index * percent) / 100U;
}

// EP16 2x8P topology helpers (matching TileXR operator_head.h):
// Zone 0: ranks 0..7; Zone 1: ranks 8..15; Paired rank: rank ^ 8.
// Within own 8P zone: 3 same-4P peers (slots 0..2, Mesh) + 4 other-4P peers (slots 3..6, CLOS).
// Slot 7: paired cross-zone rank ^ 8 (CLOS).
__aicore__ inline constexpr bool SameZone(uint32_t a, uint32_t b)
{
    return (a >> 3U) == (b >> 3U);
}

__aicore__ inline constexpr uint32_t PairedRank(uint32_t rank)
{
    return rank ^ 8U;
}

__aicore__ inline constexpr uint32_t UrmaPeer(uint32_t rank, uint32_t slot)
{
    const uint32_t zone = rank & 8U;
    const uint32_t quad = rank & 4U;
    const uint32_t in_quad = rank & 3U;
    if (slot < 3U) {
        const uint32_t peer_in_quad = slot + uint32_t(slot >= in_quad);
        return zone | quad | peer_in_quad;
    }
    if (slot < 7U) {
        return zone | (quad ^ 4U) | (slot - 3U);
    }
    return rank ^ 8U;
}

// SHMEM UDMA QP index per (group, slot) for 28 total Jetties (< 32/UDIE):
// - Same-4P Mesh peers (slots 0..2): qp = group (0..3) -> 3 peers * 4 = 12 Mesh Jetties.
// - Cross-4P CLOS peers (slots 3..7): shared CLOS Jetties qp = 4*group + lane_clos:
//     slot 3 (lane 1) -> 4*group + 0
//     slot 4,5 (lane 2, same core sequential) -> 4*group + 1
//     slot 6 (lane 3) -> 4*group + 2
//     slot 7 (lane 3, dedicated mirror+bitmap) -> 4*group + 3
// Total = 12 Mesh + 16 CLOS = 28 Jetties < 32/UDIE; Combine uses qp 0 (Mesh) and qp 0..5 (CLOS).
__aicore__ inline constexpr uint32_t UrmaQpIndex(uint32_t group, uint32_t slot)
{
    if (slot < 3U) return group;
    if (slot == 3U) return group * 4U + 0U;
    if (slot == 4U || slot == 5U) return group * 4U + 1U;
    if (slot == 6U) return group * 4U + 2U;
    return group * 4U + 3U;
}

__aicore__ inline constexpr uint32_t RdmaPeer(uint32_t rank, uint32_t cross_lane)
{
    return ((rank & 8U) ^ 8U) | (cross_lane & 7U);
}

__aicore__ inline constexpr uint32_t RdmaQpIndex(uint32_t group)
{
    return group + 1U;  // QP 0 reserved by SHMEM
}

}  // namespace ep16_rdma
}  // namespace deep_ep
