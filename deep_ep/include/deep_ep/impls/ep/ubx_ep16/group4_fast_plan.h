#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define UBX_GROUP4_INLINE __aicore__ inline
#else
#define UBX_GROUP4_INLINE inline
#endif
#ifndef DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
#define DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE 0
#endif
static_assert(DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE==0 || DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE==1);
namespace deep_ep::ubx_ep16::group4_fast {
struct RowPlan {uint32_t mask=0U,owner=8U,reducer=16U;};
UBX_GROUP4_INLINE constexpr bool SameGroup(uint32_t a,uint32_t b){return (a>>2U)==(b>>2U);}
// Ascending k preserves the lowest occurrence among equally eligible rows.
UBX_GROUP4_INLINE bool PreferCandidate(uint32_t source,uint32_t current,uint32_t candidate){
#if DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
    return ((current^source)&2U)!=0U && ((candidate^source)&2U)==0U;
#else
    (void)source;(void)current;(void)candidate;return false;
#endif
}
UBX_GROUP4_INLINE void IncludeRow(RowPlan& p,uint32_t source,uint32_t k,uint32_t rank){
    p.mask|=1U<<k;
    if(p.owner==8U || PreferCandidate(source,p.reducer,rank)){p.owner=k;p.reducer=rank;}
}
UBX_GROUP4_INLINE RowPlan BuildRowPlan(uint32_t source,uint32_t local,const uint32_t* expert){
    RowPlan p;
    for(uint32_t k=0;k<8U;++k){
        if(expert[k]>=384U || (expert[k]/24U>>2U)!=(local>>2U))continue;
        IncludeRow(p,source,k,expert[k]/24U);
    }
    if(SameGroup(source,local) || !(p.mask&(p.mask-1U))){p.owner=8U;p.reducer=16U;}
    return p;
}
UBX_GROUP4_INLINE uint32_t RowWord(const RowPlan& p,uint32_t k){
    return p.owner==8U?p.mask:p.mask|(p.owner<<8U)|(p.reducer<<11U)|(uint32_t(k==p.owner)<<15U);
}
UBX_GROUP4_INLINE uint32_t SourceWord(uint32_t source,const uint32_t* expert){
    uint32_t masks[4]={},owners[4]={8U,8U,8U,8U},valid=0U;
#if DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
    uint32_t reducers[4]={16U,16U,16U,16U};
#endif
    for(uint32_t k=0;k<8U;++k){
        if(expert[k]>=384U)continue;
        const uint32_t group=expert[k]/24U>>2U;
        valid|=1U<<k;masks[group]|=1U<<k;
#if DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
        if(owners[group]==8U || PreferCandidate(source,reducers[group],expert[k]/24U)){
            owners[group]=k;reducers[group]=expert[k]/24U;
        }
#else
        if(owners[group]==8U)owners[group]=k;
#endif
    }
    uint32_t expected=valid,partial=0U;
    for(uint32_t group=0;group<4U;++group){
        if(group==(source>>2U) || !(masks[group]&(masks[group]-1U)))continue;
        const uint32_t owner=1U<<owners[group];
        expected=(expected&~masks[group])|owner;partial|=owner;
    }
    return expected|(partial<<8U);
}
UBX_GROUP4_INLINE constexpr uint32_t RemoteIndex(uint32_t source,uint32_t local){
    return (((source>>2U)<(local>>2U)?(source>>2U):(source>>2U)-1U)<<2U)|(source&3U);
}
UBX_GROUP4_INLINE constexpr uint32_t RemoteSource(uint32_t index,uint32_t local){
    const uint32_t group=index>>2U;
    return ((group<(local>>2U)?group:group+1U)<<2U)|(index&3U);
}
UBX_GROUP4_INLINE constexpr uint32_t ClosTarget(uint32_t rank,uint32_t groupStep,uint32_t laneStep){
    return ((((rank>>2U)+1U+groupStep)&3U)<<2U)|((rank+laneStep)&3U);
}
UBX_GROUP4_INLINE constexpr uint32_t FmTarget(uint32_t rank,uint32_t core,uint32_t step){
    return (rank&~3U)|((rank+1U+(core+step)%3U)&3U);
}
// Ordering key is exactly ClosTarget(groupStep,laneStep), then token ascending.
UBX_GROUP4_INLINE constexpr uint32_t PendingKey(uint32_t source,uint32_t token,uint32_t local){
    const uint32_t groupStep=((source>>2U)+4U-(local>>2U)-1U)&3U;
    return ((groupStep*4U+((source+16U-local)&3U))*128U)+token;
}
template<class Owners,class Pending>
UBX_GROUP4_INLINE uint32_t BuildPending(const Owners& owners,const Pending& pending,
    uint32_t ordinal,uint32_t bs,uint32_t local){
    uint32_t keys[56],left=0U;
    for(uint32_t slot=0;slot<56U;++slot){
        if(owners.GetValue(slot)==UINT32_MAX)continue;
        const uint32_t task=ordinal+slot*28U;
        const uint32_t source=RemoteSource(task/bs,local),token=task%bs;
        const uint32_t key=PendingKey(source,token,local);
        uint32_t i=left;
        while(i && keys[i-1U]>key){
            keys[i]=keys[i-1U];pending.SetValue(i,pending.GetValue(i-1U));--i;
        }
        keys[i]=key;pending.SetValue(i,slot);++left;
    }
    return left;
}

}
#undef UBX_GROUP4_INLINE
