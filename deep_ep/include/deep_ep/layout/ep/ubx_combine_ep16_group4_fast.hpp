// Isolated group4_fast state and packet banks; Pair/Direct ranges remain disjoint.
#pragma once
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define UBX_GROUP4_LAYOUT_INLINE __aicore__ inline
#else
#define UBX_GROUP4_LAYOUT_INLINE inline
#endif
#ifndef DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK
#define DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK 0
#endif
namespace deep_ep::ubx_combine_ep16::group4_fast {
constexpr uint32_t kPlanMask=DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK;
static_assert(kPlanMask<=3U,"Group4Fast planning mask must be0..3");
namespace plan=deep_ep::ubx_ep16::group4_fast;
constexpr uint32_t kSendCores=28U,kRecvCores=28U,kTaskSlots=56U,kMetadataBatch=1024U;
constexpr uint32_t kPacketBytes=direct::kPacketBytes,kInputStride=direct::kInputStride,kLanes=6U;
constexpr uint32_t kFlagBlocks=8U*15U,kFlagWords=kFlagBlocks*8U,kNoRow=UINT32_MAX;
constexpr uint64_t kStateBase=720ULL<<20U,kDataBase=768ULL<<20U;
struct Bank {
    uint64_t raw,member,credit;uint32_t localRank;
    UBX_GROUP4_LAYOUT_INLINE constexpr explicit Bank(uint32_t generation,uint32_t rank=0U)
        :raw(uint64_t(generation&1U)*ubx::kWindowBytes+kDataBase),
         member(raw+uint64_t(kMaxBs)*kTopK*kPacketBytes),
         credit(member+uint64_t(12U)*kMaxBs*kTopK*kPacketBytes),localRank(rank){}
    UBX_GROUP4_LAYOUT_INLINE constexpr uint64_t Raw(uint32_t t,uint32_t k)const {
        return raw+(uint64_t(t)*8U+k)*kPacketBytes;
    }
    UBX_GROUP4_LAYOUT_INLINE constexpr uint64_t Member(uint32_t s,uint32_t t,uint32_t k)const {
        return member+((uint64_t(plan::RemoteIndex(s,localRank))*kMaxBs+t)*8U+k)*kPacketBytes;
    }
    UBX_GROUP4_LAYOUT_INLINE constexpr uint64_t BankReady(uint32_t rank)const {return credit+uint64_t(rank)*32U;}
};
struct RecvLayout {
    static constexpr uint32_t rows=0U,owners=1792U,words=2048U,metadata=2304U;
    static constexpr uint32_t plans=35072U,weights=35584U,ownerWeights=39680U,pending=41472U;
    static constexpr uint32_t flags=41728U,sum=45568U,work=45824U,zero=47872U;
    static constexpr uint32_t acc=51968U,cast=66304U,product=80640U,input=94976U;
    static constexpr uint32_t output=input+kLanes*kInputStride;
    static constexpr uint32_t bf16=output+2U*kPacketBytes,scratch=bf16+kInputStride,bytes=scratch+512U;
};
constexpr uint32_t kBankStamp=direct::SendLayout::bytes>RecvLayout::bytes?direct::SendLayout::bytes:RecvLayout::bytes;
constexpr uint32_t kUbBytes=kBankStamp+32U;
static_assert((12U*kMaxBs+kRecvCores-1U)/kRecvCores<=kTaskSlots);
static_assert(kTaskSlots*32U<=RecvLayout::owners);
static_assert(RecvLayout::metadata+kMetadataBatch*32U<=RecvLayout::plans);
static_assert(RecvLayout::weights+kMaxBs*32U<=RecvLayout::ownerWeights);
static_assert(RecvLayout::zero+kFlagWords*4U<=RecvLayout::acc);
static_assert(kUbBytes<=192U*1024U);
static_assert(direct::Bank(0U).credit+512U<=kStateBase);
static_assert(640ULL*1024U*1024U+9ULL*kMaxBs*kTopK*kPacketBytes+512U<=kStateBase,"plane8 disjoint");
static_assert(kStateBase+56U*512U<=kDataBase);
static_assert(Bank(0U).credit+512U<ubx::kWindowBytes);
UBX_GROUP4_LAYOUT_INLINE constexpr uint64_t State(uint32_t core){return kStateBase+uint64_t(core)*512U;}
UBX_GROUP4_LAYOUT_INLINE constexpr uint32_t SourceRank(uint32_t index,uint32_t local) {
    return plan::RemoteSource(index,local);
}
} // namespace deep_ep::ubx_combine_ep16::group4_fast
#undef UBX_GROUP4_LAYOUT_INLINE
