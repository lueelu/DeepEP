// Isolated plane8 state and packet banks; Pair/Direct ranges remain disjoint.
#pragma once
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <deep_ep/impls/ep/ubx_ep16/plane8_plan.h>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define UBX_PLANE8_INLINE __aicore__ inline
#else
#define UBX_PLANE8_INLINE inline
#endif
namespace deep_ep::ubx_combine_ep16::plane8 {
namespace plan=deep_ep::ubx_ep16::plane8;
constexpr uint32_t kSendCores=28U,kRecvCores=28U,kTaskSlots=40U,kMetadataBatch=1024U;
constexpr uint32_t kPacketBytes=direct::kPacketBytes,kInputStride=direct::kInputStride,kLanes=6U;
constexpr uint32_t kFlagBlocks=8U*15U,kFlagWords=kFlagBlocks*8U,kNoRow=UINT32_MAX;
constexpr uint64_t kStateBase=608ULL<<20U,kDataBase=640ULL<<20U;
struct Bank {
    uint64_t raw,member,credit;
    UBX_PLANE8_INLINE constexpr explicit Bank(uint32_t generation)
        :raw(uint64_t(generation&1U)*ubx::kWindowBytes+kDataBase),
         member(raw+uint64_t(kMaxBs)*kTopK*kPacketBytes),
         credit(member+uint64_t(8U)*kMaxBs*kTopK*kPacketBytes){}
    UBX_PLANE8_INLINE constexpr uint64_t Raw(uint32_t t,uint32_t k)const {
        return raw+(uint64_t(t)*8U+k)*kPacketBytes;
    }
    UBX_PLANE8_INLINE constexpr uint64_t Member(uint32_t s,uint32_t t,uint32_t k)const {
        return member+((uint64_t(plan::PlaneIndex(s))*kMaxBs+t)*8U+k)*kPacketBytes;
    }
    UBX_PLANE8_INLINE constexpr uint64_t BankReady(uint32_t rank)const {return credit+uint64_t(rank)*32U;}
};
struct RecvLayout {
    static constexpr uint32_t rows=0U,owners=1280U,words=1536U,metadata=1792U;
    static constexpr uint32_t plans=34560U,weights=35072U,ownerWeights=39168U,pending=39424U;
    static constexpr uint32_t flags=39936U,sum=43776U,work=44032U,zero=46080U;
    static constexpr uint32_t acc=50176U,cast=64512U,product=78848U,input=93184U;
    static constexpr uint32_t output=input+kLanes*kInputStride;
    static constexpr uint32_t bf16=output+2U*kPacketBytes,scratch=bf16+kInputStride,bytes=scratch+512U;
};
constexpr uint32_t kBankStamp=direct::SendLayout::bytes>RecvLayout::bytes?direct::SendLayout::bytes:RecvLayout::bytes;
constexpr uint32_t kUbBytes=kBankStamp+32U;
static_assert((8U*kMaxBs+kRecvCores-1U)/kRecvCores<=kTaskSlots);
static_assert(kTaskSlots*32U<=RecvLayout::owners);
static_assert(RecvLayout::metadata+kMetadataBatch*32U<=RecvLayout::plans);
static_assert(RecvLayout::weights+kMaxBs*32U<=RecvLayout::ownerWeights);
static_assert(RecvLayout::zero+kFlagWords*4U<=RecvLayout::acc);
static_assert(kUbBytes<=192U*1024U);
static_assert(direct::Bank(0U).credit+512U<=kStateBase);
static_assert(kStateBase+56U*512U<=kDataBase);
static_assert(Bank(0U).credit+512U<ubx::kWindowBytes);
UBX_PLANE8_INLINE constexpr uint64_t State(uint32_t core){return kStateBase+uint64_t(core)*512U;}
UBX_PLANE8_INLINE constexpr uint32_t SourceRank(uint32_t index,uint32_t local) {
    return ((index&6U)<<1U)|(index&1U)|((local^2U)&2U);
}
} // namespace deep_ep::ubx_combine_ep16::plane8
#undef UBX_PLANE8_INLINE
