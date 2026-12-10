// Copyright (c) 2026, Lu Lu
// EP16 hybrid MEM + native RoCE RDMA offload layout for 12 Sender + 12 Relay + 32 Receiver.
// Two 6-worker sender groups map 1-to-1 to the 6 two-hop peers (12 directed QPs).
#pragma once
#include <cstdint>
#include <deep_ep/comm/rdma_wire.hpp>
#include <deep_ep/common/compiled.hpp>

namespace deep_ep::ep16_hybrid {
constexpr uint32_t kGroups = 2U, kPeers = 6U, kWorkers = kGroups * kPeers;
constexpr uint32_t kMaxBs = 512U, kMaxSelected = 128U, kMaxPacketBytes = 9216U;
constexpr uint32_t kQueueStride = 1024U, kPendingCapacity = 64U;
static_assert(64U + kPendingCapacity * 8U <= kQueueStride);
constexpr uint32_t kStageFlagBytes = 32U;

struct Segment {
    uint32_t first, count;
};

__aicore__ inline constexpr uint64_t Align(uint64_t n, uint64_t a)
{
    return (n + a - 1U) / a * a;
}

__aicore__ inline constexpr Segment Owned(uint32_t bs, uint32_t worker)
{
    const uint32_t each = bs / kWorkers;
    const uint32_t extra = bs % kWorkers;
    const uint32_t first = worker * each + (worker < extra ? worker : extra);
    return {first, each + uint32_t(worker < extra)};
}

__aicore__ inline constexpr Segment Group(uint32_t bs, uint32_t worker)
{
    const uint32_t group = worker / kPeers;
    const uint32_t first = Owned(bs, group * kPeers).first;
    const uint32_t end = group + 1U < kGroups ? Owned(bs, (group + 1U) * kPeers).first : bs;
    return {first, end - first};
}

__aicore__ inline constexpr uint32_t Peer(uint32_t rank, uint32_t worker)
{
    const uint32_t lane = worker % kPeers;
    const uint32_t group = rank / 4U, g = lane / 2U;
    return ((g + uint32_t(g >= group)) << 2U) | ((rank ^ 2U) & 2U) | (lane & 1U);
}

__aicore__ inline constexpr bool TwoHop(uint32_t rank, uint32_t peer)
{
    return ((rank ^ peer) & 2U) != 0U && rank / 4U != peer / 4U;
}

// RDMA offload ratio in half-percent units, balanced for 12/12/32 MEM+Relay vs shared-NIC RoCE.
__aicore__ inline constexpr uint32_t PercentX2(uint32_t bs)
{
    return bs < 256U ? 0U : (bs < 512U ? 28U : 36U);
}

__aicore__ inline constexpr uint32_t Select(uint32_t candidatePrefix, uint32_t percentX2)
{
    return (candidatePrefix * percentX2) / 200U;
}

// Private EP16 RDMA staging sits after Combine's per-QP prefix in ll_rdma_stage_.
__aicore__ inline constexpr uint64_t BaseOffset(uint32_t qps)
{
    return uint64_t(qps) * rdma::kCoreBytes;
}

__aicore__ inline constexpr uint64_t ControlOffset(uint32_t qps)
{
    return BaseOffset(qps);
}

__aicore__ inline constexpr uint64_t QueueOffset(uint32_t qps, uint32_t worker)
{
    return ControlOffset(qps) + 1024U + uint64_t(worker) * kQueueStride;
}

__aicore__ inline constexpr uint64_t PayloadOffset(uint32_t qps)
{
    return Align(QueueOffset(qps, kWorkers), 4096U);
}

__aicore__ inline constexpr uint64_t PayloadSlot(uint32_t qps, uint32_t worker, uint32_t selection)
{
    return PayloadOffset(qps) + (uint64_t(worker / kPeers) * kMaxSelected + selection - 1U) * kMaxPacketBytes;
}

__aicore__ inline constexpr uint64_t StageFlagsOffset(uint32_t qps)
{
    return Align(PayloadOffset(qps) + uint64_t(kGroups) * kMaxSelected * kMaxPacketBytes, 4096U);
}

__aicore__ inline constexpr uint64_t StageFlagSlot(uint32_t qps, uint32_t worker, uint32_t selection)
{
    return StageFlagsOffset(qps) + (uint64_t(worker / kPeers) * kMaxSelected + selection - 1U) * kStageFlagBytes;
}

__aicore__ inline constexpr uint64_t AllocationBytes(uint32_t qps)
{
    return StageFlagsOffset(qps) + uint64_t(kGroups) * kMaxSelected * kStageFlagBytes;
}
}  // namespace deep_ep::ep16_hybrid
