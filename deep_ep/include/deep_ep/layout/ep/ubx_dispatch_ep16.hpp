// EP16-only layout; EP32 keeps ubx::BankLayout.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <deep_ep/impls/ep/ubx_ep16/receiver_plan.h>
#include <deep_ep/impls/ep/ubx_ep16/route_sync.h>
namespace deep_ep::ubx_ep16 {
constexpr uint32_t kSenderBegin=0U, kSenderCount=24U, kSenderEnd=24U;
constexpr uint32_t kUpperReceiverBegin=40U, kCores=56U;
__aicore__ constexpr bool IsSender(uint32_t core) { return core>=kSenderBegin && core<kSenderEnd; }
__aicore__ constexpr bool IsReceiver(uint32_t core) { return core>=24U && core<kCores; }
__aicore__ constexpr uint32_t ReceiverSource(uint32_t core) {
    return (core-24U)%16U;
}
__aicore__ constexpr uint32_t ExpertBegin(uint32_t core) { return core<kUpperReceiverBegin?0U:12U; }
constexpr uint32_t kRelayPairedRankBit=2U;
struct Ep16Segment { uint32_t first,count; };
__aicore__ constexpr Ep16Segment Ep16TokenSegment(uint32_t bs,uint32_t worker) {
    const uint32_t each=bs/kSenderCount,extra=bs%kSenderCount;
    return {worker*each+(worker<extra?worker:extra),each+uint32_t(worker<extra)};
}
// Same AB region reads the source; the other region reads its paired rank.
__aicore__ constexpr uint32_t RouteOwner(uint32_t rank,uint32_t source) {
    return ((rank^source)&kRelayPairedRankBit)?source^kRelayPairedRankBit:source;
}
struct BankLayout {
    uint32_t bs;
    uint64_t recv,localRoutes,mirror,plan,descriptor,end;
    __aicore__ constexpr explicit BankLayout(uint32_t tokens,uint32_t bank=0U)
        : bs(tokens),recv(uint64_t(bank)*ubx::kWindowBytes+32768U),
          localRoutes(ubx::Align(recv+uint64_t(24U)*16U*tokens*kLocalSlotBytes)),
          mirror(ubx::Align(localRoutes+16ULL*((tokens*32U+479U)/480U)*512U)),
          plan(ubx::Align(mirror+uint64_t(tokens)*kLocalSlotBytes)),
          descriptor(ubx::Align(plan+kDispatchPlanBytes)),
          end(ubx::Align(descriptor+sizeof(DispatchOutputSegment))) {}
    __aicore__ constexpr uint64_t LocalRoute(uint32_t source) const {
        return localRoutes+uint64_t(source)*((bs*32U+479U)/480U)*512U;
    }
};
static_assert(BankLayout(128U).end<ubx::kWindowBytes,"EP16 bank capacity");
static_assert(kSenderCount+32U==kCores,"EP16 sender/receiver partition");
}
