// Direct Combine owns separate state, token credits and packet banks.
#pragma once
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define UBX_DIRECT_INLINE __aicore__ inline
#else
#define UBX_DIRECT_INLINE inline
#endif
#ifndef DEEPEP_UBX_EP16_DIRECT_SEND_WIRES
#define DEEPEP_UBX_EP16_DIRECT_SEND_WIRES 0
#endif
#ifndef DEEPEP_UBX_EP16_DIRECT_FLAT_SEND
#define DEEPEP_UBX_EP16_DIRECT_FLAT_SEND 0
#endif
#ifndef DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT
#define DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT 0
#endif
#ifndef DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST
#define DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST 0
#endif
#ifndef DEEPEP_UBX_EP16_DIRECT_ENTRY_READ
#define DEEPEP_UBX_EP16_DIRECT_ENTRY_READ 0
#endif
namespace deep_ep::ubx_combine_ep16::direct {
static_assert(DEEPEP_UBX_EP16_DIRECT_ENTRY_READ==0 || DEEPEP_UBX_EP16_DIRECT_ENTRY_READ==1);
constexpr bool kBatchEntry=DEEPEP_UBX_EP16_DIRECT_ENTRY_READ!=0;
static_assert(DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT==0 || DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT==1);
static_assert(DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST==0 || DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST==1);
constexpr bool kEarlyCredit=DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT!=0;
constexpr bool kRemoteFirst=DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST!=0;
constexpr uint32_t kLanes=6U;
static_assert(DEEPEP_UBX_EP16_DIRECT_FLAT_SEND<=1);
constexpr bool kFlatSend=DEEPEP_UBX_EP16_DIRECT_FLAT_SEND!=0;
constexpr uint32_t kSendWireOption=DEEPEP_UBX_EP16_DIRECT_SEND_WIRES;
static_assert(kSendWireOption==0U || kSendWireOption==6U || kSendWireOption==8U || kSendWireOption==12U || kSendWireOption==16U);
constexpr uint32_t kSendInputs=kSendWireOption?2U:kLanes;
constexpr uint32_t kSendWires=kSendWireOption?kSendWireOption:kLanes;
// Deep rings retire two consecutive packets with one MTE3 completion event.
constexpr uint32_t kWireRetireWidth=kSendWires>8U?2U:1U;
constexpr uint32_t kWireRetireGroups=kSendWires/kWireRetireWidth;
constexpr uint32_t kPackedEvents=kWireRetireGroups;
static_assert(kWireRetireGroups<=8U && kSendWires%kWireRetireWidth==0U);
constexpr uint32_t kPacketBytes=15U*512U, kPayloadBytes=7200U, kInputStride=7424U;
constexpr uint32_t kFlagBlocks=8U*15U, kFlagWords=kFlagBlocks*8U;
constexpr uint32_t kMaxLocalRows=16U*128U*8U;
constexpr uint32_t kMaxRowsPerSender=(kMaxLocalRows+23U)/24U;
constexpr uint32_t kNoToken=UINT32_MAX;
constexpr uint64_t kControlBase=510ULL<<20U;
constexpr uint64_t kDataBase=576ULL<<20U;
struct Bank {
    uint64_t raw,credit;
    UBX_DIRECT_INLINE constexpr explicit Bank(uint32_t generation)
        :raw(uint64_t(generation&1U)*ubx::kWindowBytes+kDataBase),
         credit(raw+uint64_t(kMaxBs)*kTopK*kPacketBytes){}
    UBX_DIRECT_INLINE constexpr uint64_t Raw(uint32_t t,uint32_t k)const{return raw+(uint64_t(t)*8U+k)*kPacketBytes;}
    UBX_DIRECT_INLINE constexpr uint64_t BankReady(uint32_t source)const{return credit+uint64_t(source)*32U;}
};
// Layout header needs its own annotation because the parent undefines its macro.
struct SendLayout {
    static constexpr uint32_t metadata=0U;
    static constexpr uint32_t input=22016U;
    static constexpr uint32_t wire=input+kSendInputs*kInputStride;
    static constexpr uint32_t creditFrame=wire+kSendWires*kPacketBytes;
    static constexpr uint32_t creditMask=creditFrame+4096U;
    static constexpr uint32_t scratch=creditMask+128U;
    static constexpr uint32_t bytes=scratch+512U;
};
struct RecvLayout {
    static constexpr uint32_t plans=0U, weights=512U,pending=4608U,flags=5120U;
    static constexpr uint32_t sum=9216U,work=9472U,zero=11520U;
    static constexpr uint32_t acc=15360U,cast=29696U,product=44032U,input=58368U;
    static constexpr uint32_t output=input+kLanes*kInputStride;
    static constexpr uint32_t readyFrame=output+2U*kRawDataBytes;
    static constexpr uint32_t scratch=readyFrame+4096U;
    static constexpr uint32_t bytes=scratch+512U;
};
constexpr uint32_t kBankStamp=RecvLayout::bytes>SendLayout::bytes?RecvLayout::bytes:SendLayout::bytes;
constexpr uint32_t kUbBytes=kBankStamp+32U;
static_assert(kUbBytes<=192U*1024U,"Direct six-lane buffers fit the conservative reported UB budget");
static_assert(kMaxRowsPerSender*32U<=SendLayout::input,"Local RowMeta allocation bound");
static_assert(ubx_ep16::ZeroBankLayout(kMaxBs,0U).end<=kControlBase,"Dispatch disjoint");
static_assert(ubx::BankLayout(kMaxBs,0U).end<=kControlBase,"EP32 disjoint");
static_assert(kControlBase+65536U<=kCombineStateBase,"Direct/Pair state disjoint");
static_assert(CombineBankLayout(0U).end<=kDataBase,"Direct/Pair banks disjoint");
static_assert(Bank(0U).credit+16U*32U<ubx::kWindowBytes,"Direct bank fits");
UBX_DIRECT_INLINE constexpr uint64_t State(uint32_t core){return kControlBase+uint64_t(core)*512U;}
UBX_DIRECT_INLINE constexpr uint64_t Request(uint32_t helper){return kControlBase+32768U+uint64_t(helper)*512U;}
UBX_DIRECT_INLINE constexpr uint64_t Response(uint32_t helper){return Request(helper)+32U;}
UBX_DIRECT_INLINE constexpr uint64_t Assignment(uint32_t helper){return Request(helper)+64U;}
UBX_DIRECT_INLINE constexpr uint32_t Target(uint32_t rank,uint32_t core,uint32_t step){
    if constexpr(kRemoteFirst){
        if(step<12U){
            const uint32_t group=((rank>>2U)+1U+(core+step/4U)%3U)&3U;
            return group*4U+((rank+core+step)&3U);
        }
        if(step<15U)return (rank&~3U)+((rank+1U+(core+step-12U)%3U)&3U);
        return rank;
    }
    return (rank+core+step)&15U;
}
} // namespace deep_ep::ubx_combine_ep16::direct

#undef UBX_DIRECT_INLINE
