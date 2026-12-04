// EP16-only layout; EP32 keeps ubx::BankLayout.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <deep_ep/impls/ep/ubx_ep16/receiver_plan.h>
#include <deep_ep/impls/ep/ubx_ep16/route_sync.h>
namespace deep_ep::ubx_ep16 {
constexpr uint32_t kSenderBegin=16U, kSenderCount=12U, kSenderEnd=28U;
constexpr uint32_t kUpperReceiverBegin=40U, kCores=56U;
__aicore__ constexpr bool IsSender(uint32_t core) { return core>=kSenderBegin && core<kSenderEnd; }
__aicore__ constexpr bool IsReceiver(uint32_t core) { return core<16U || core>=kUpperReceiverBegin; }
__aicore__ constexpr uint32_t ReceiverSource(uint32_t core) {
    return core<16U?core:core-kUpperReceiverBegin;
}
__aicore__ constexpr uint32_t ExpertBegin(uint32_t core) { return core<16U?0U:12U; }
struct BankLayout {
    uint32_t bs;
    uint64_t recv,localRoutes,plan,descriptor,end;
    __aicore__ constexpr explicit BankLayout(uint32_t tokens,uint32_t bank=0U)
        : bs(tokens),recv(uint64_t(bank)*ubx::kWindowBytes+32768U),
          localRoutes(ubx::Align(recv+uint64_t(24U)*16U*tokens*kLocalSlotBytes)),
          plan(ubx::Align(localRoutes+16ULL*((tokens*32U+479U)/480U)*512U)),
          descriptor(ubx::Align(plan+kDispatchPlanBytes)),
          end(ubx::Align(descriptor+sizeof(DispatchOutputSegment))) {}
    __aicore__ constexpr uint64_t LocalRoute(uint32_t source) const {
        return localRoutes+uint64_t(source)*((bs*32U+479U)/480U)*512U;
    }
};
static_assert(BankLayout(128U).end<ubx::kWindowBytes,"EP16 bank capacity");
static_assert(kSenderCount+32U+12U==kCores,"EP16 sender/receiver/idle partition");
}
