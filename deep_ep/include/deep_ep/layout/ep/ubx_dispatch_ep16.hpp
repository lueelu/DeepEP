// EP16-only layout; EP32 keeps ubx::BankLayout.
#pragma once
#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <deep_ep/impls/ep/ubx_ep16/receiver_plan.h>
#include <deep_ep/impls/ep/ubx_ep16/route_sync.h>
#include <deep_ep/impls/ep/ubx_ep16/zero_combine_meta.h>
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
// Independent S2b-Zero candidate; unique valid experts within each token.
struct ZeroBankLayout : BankLayout {
    uint32_t bank,capacity;
    uint64_t countRecv,countRelay;
    __aicore__ constexpr explicit ZeroBankLayout(uint32_t tokens,uint32_t selectedBank=0U)
        : BankLayout(tokens,selectedBank),bank(selectedBank),capacity(tokens),
          countRecv(recv+uint64_t(24U)*16U*tokens*kLocalSlotBytes+uint64_t(tokens)*kLocalSlotBytes),
          countRelay(countRecv+16U*512U) {
        mirror=recv+uint64_t(24U)*16U*tokens*kLocalSlotBytes;
        end=countRelay+6U*512U;
        localRoutes=plan=descriptor=0U;
    }
};
namespace zero {
__aicore__ constexpr bool TwoHop(uint32_t source,uint32_t target) {
    return ((source^target)&2U)!=0U && source/4U!=target/4U;
}
__aicore__ constexpr uint32_t TwoHopTargetRank(uint32_t source,uint32_t index) {
    const uint32_t group=source/4U,g=index/2U;
    return ((g+uint32_t(g>=group))<<2U)|((source^2U)&2U)|(index&1U);
}
__aicore__ constexpr uint32_t RelayIndex(uint32_t source,uint32_t target) {
    const uint32_t sourceGroup=source/4U,targetGroup=target/4U;
    return (targetGroup-uint32_t(targetGroup>sourceGroup))*2U+(target&1U);
}
__aicore__ constexpr uint32_t Slot(uint32_t bs,uint32_t expert,uint32_t source,uint32_t q) {
    return (expert*16U+source)*bs+q;
}
__aicore__ constexpr uint32_t Descriptor(uint32_t bs,uint32_t target,uint32_t expert,uint32_t source,uint32_t q) {
    return (Slot(bs,expert,source,q)<<4U)|target;
}
struct RelayHeader {uint32_t count,targets[8];};
static_assert(sizeof(RelayHeader)==36U,"zero relay header wire bytes");
constexpr uint32_t kHeaderPhysical=3968U;
static_assert(kHeaderPhysical+sizeof(RelayHeader)<=kIdentityTrailerPhysical,"relay header and identity trailer disjoint");
static_assert(kIdentityTrailerPhysical%32U==0U && kIdentityTrailerPhysical+kIdentityTrailerBytes==kFlagOffset,
    "identity trailer sits cleanly before fragment 7 epoch flag");
static_assert((kWeightOffset/kLocalFragmentPayloadBytes)*kLocalFragmentBytes+
    (kWeightOffset%kLocalFragmentPayloadBytes)==3936U && kWeightsUbOffset==kWeightOffset,"router weights UB offset");
static_assert((kIdentityTrailerPhysical/kLocalFragmentBytes)*kLocalFragmentPayloadBytes+
    (kIdentityTrailerPhysical%kLocalFragmentBytes)==kIdentityTrailerUbOffset,"identity trailer stripped UB offset");
static_assert(kCountFramePairMaskOffset>=112U && kCountFramePairMaskOffset+kCountFramePairMaskBytes<=480U,
    "count frame pair mask bounds");
}
static_assert(ZeroBankLayout(128U,1U).end<2U*ubx::kWindowBytes,"S2b zero bank bounds");

}
