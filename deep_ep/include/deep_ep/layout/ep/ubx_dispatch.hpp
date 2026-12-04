// Copyright (c) 2026, Lu Lu
// UBX EP32 layout from TileXR 443c0696, with LL double-bank selection.
#pragma once
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/impls/ep/ubx_native/receiver_plan.h>
#include <deep_ep/impls/ep/ubx_native/route_sync.h>
namespace deep_ep::ubx {
constexpr uint32_t kCores = 56U;
constexpr uint64_t kAlignment = 2ULL * 1024U * 1024U;
constexpr uint64_t kOriginalBytes = 8ULL << 30U;
constexpr uint64_t kWindowBytes = 4ULL << 30U;
constexpr uint64_t kEpochOffset = 32U;
// Session-owned persistent RDMA state follows the existing registered staging.
constexpr uint64_t kQueueControlBytes = kAlignment;
constexpr uint32_t kQueueStateStride = 1024U;
__aicore__ constexpr uint64_t Align(uint64_t n, uint64_t alignment = 32U) {
    return (n + alignment - 1U) / alignment * alignment;
}
__aicore__ constexpr uint64_t QueueControlOffset(uint32_t cores) {
    return Align(uint64_t(cores) * rdma::kCoreBytes, kAlignment);
}
// Source bands are independent of packet length; SGL gathers only valid bytes.
struct SglPacketLayout {
    static constexpr uint32_t scales = 2U * ubx_native::kHiddenBytes;
    static constexpr uint32_t weights = scales + 2U * ubx_native::kPaddedScaleBytes;
    static constexpr uint32_t flag = weights + 2U * ubx_native::kWeightBytes;
    static constexpr uint32_t stride = flag + 32U;
};
__aicore__ constexpr uint32_t NextEpoch(uint32_t previous) {
    return previous == UINT32_MAX ? 1U : previous + 1U;
}
__aicore__ constexpr bool Supported(uint32_t ranks, uint32_t cores, uint32_t tokens,
                                    uint32_t hidden, uint32_t topk, uint32_t experts, bool fp8) {
    return (ranks == 16U || ranks == 32U) && cores == kCores && (tokens == 32U || tokens == 64U || tokens == 128U) &&
           hidden == 3584U && topk == 8U && experts == 384U && fp8;
}
// Preserve UBX slot/index rules within each bank. The LL control prefix is
// excluded. Two original payload MRs become two regions of the SHMEM heap;
// each still has both host slices and a bs*3776-byte stride per host.
struct BankLayout {
    uint32_t bs;
    uint64_t landing, recv, localRoutes, routes, plan, descriptor, end;
    __aicore__ constexpr explicit BankLayout(uint32_t tokens, uint32_t bank = 0U)
        : bs(tokens), landing(uint64_t(bank) * kWindowBytes + 32U * 1024U),
          recv(Align(landing + uint64_t(4U) * tokens * ubx_native::kRelaySlotBytes)),
          localRoutes(Align(recv + uint64_t(12U) * 32U * tokens * ubx_native::kLocalSlotBytes)),
          routes(Align(localRoutes + uint64_t(16U) * ((tokens * 32U + 479U) / 480U) * 512U)),
          plan(Align(routes + uint64_t(4U) * 2U * (tokens * 16U + 32U))),
          descriptor(Align(plan + ubx_native::kDispatchPlanBytes)),
          end(Align(descriptor + sizeof(ubx_native::DispatchOutputSegment))) {}
    __aicore__ constexpr uint64_t RouteTx(uint32_t group) const {
        return routes + uint64_t(group) * 2U * (bs * 16U + 32U);
    }
    __aicore__ constexpr uint64_t RouteRx(uint32_t sourceLane) const {
        return RouteTx(sourceLane / 4U) + bs * 16U + 32U;
    }
    __aicore__ constexpr uint64_t LocalRoute(uint32_t sourceLane) const {
        return localRoutes + uint64_t(sourceLane) * ((bs * 32U + 479U) / 480U) * 512U;
    }
    __aicore__ constexpr uint64_t Landing(uint32_t source, uint32_t token = 0U) const {
        return landing + ((uint64_t(source % 16U / 8U) * 2U + source / 16U) * bs + token) *
            ubx_native::kRelaySlotBytes;
    }
};
static_assert(BankLayout(128U).end < kWindowBytes, "UBX bank fits the existing LL window");
// The original two windows and staging suffice; no extra sparse receive banks.
struct Workspace {
    uint64_t bytes;
    __aicore__ constexpr Workspace(uint32_t ranks, uint32_t cores)
        : bytes(kOriginalBytes + kAlignment +
                (ranks > 16U ? QueueControlOffset(cores) + kQueueControlBytes : 0U)) {}
};
} // namespace deep_ep::ubx
