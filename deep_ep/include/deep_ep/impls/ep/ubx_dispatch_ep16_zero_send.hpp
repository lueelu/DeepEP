// EP16 zero sender: immutable token packets and stable source ordinals.
#pragma once
#if defined(DEEPEP_UBX_EP16_PLANE8_META)
#include <deep_ep/impls/ep/ubx_ep16/plane8_plan.h>
#endif
#include <deep_ep/impls/ep/ubx_dispatch_ep16_zero_control.hpp>
namespace deep_ep::ubx_dispatch_ep16 {
constexpr uint32_t kZeroSenderUbBytes=u::kLocalWorkspaceBytes;
constexpr uint32_t kZeroSenderSeen=4096U;
constexpr uint32_t kZeroSenderBitmap=6144U;
static_assert(kZeroSenderSeen+384U*4U<=kZeroSenderBitmap);
static_assert(kZeroSenderBitmap+32U<=u::kLocalIndexOffset);
static_assert(u::kLocalIndexOffset+1024U<=u::kLocalTokenOffset);
static_assert(kZeroSenderUbBytes<96U*1024U);

// These value helpers are also compiled by the host contract test.
template<class Routes,class Counts>
__aicore__ inline void SeedZeroSender(const Routes& routes,const Counts& seen,uint32_t firstToken) {
    for(uint32_t expert=0U;expert<384U;++expert) seen.SetValue(expert,0U);
    // One prefix scan per worker, not a fresh prefix scan per top-k entry.
    for(uint32_t i=0U;i<firstToken*8U;++i) {
        const uint32_t expert=routes.GetValue(i);
        if(expert<384U) seen.SetValue(expert,seen.GetValue(expert)+1U);
    }
}
// Six independent 64-expert bins use the production CountSource histogram
// pattern. Inactive tail lanes and experts outside a bin map to ignored bin255.
__aicore__ inline void SeedZeroSenderVector(const AscendC::LocalTensor<uint32_t>& routes,
    const AscendC::LocalTensor<uint32_t>& seen,uint32_t firstToken) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(routes.GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(seen.GetPhyAddr());
    const uint32_t end=firstToken*8U;
    for(uint32_t block=0U;block<6U;++block) {
        const uint32_t lo=block*64U;
        __VEC_SCOPE__ {
            namespace R=AscendC::MicroAPI;
            auto all=R::CreateMask<uint32_t>();
            R::RegTensor<uint32_t> expert,local,invalid,counts;
            R::RegTensor<int32_t> indices;
            R::RegTensor<uint16_t> histogram,packed16;
            R::RegTensor<uint8_t> packed8;
            R::MaskReg active,lower,upper,match;
            R::Arange(indices,0);
            auto& lane=reinterpret_cast<R::RegTensor<uint32_t>&>(indices);
            uint32_t n=64U;auto packedMask=R::UpdateMask<uint8_t>(n);
            R::Duplicate(histogram,uint16_t(0));R::Duplicate(invalid,255U);
            for(uint16_t base=0U;base<end;base+=64U) {
                R::DataCopy(expert,input+base);
                R::Compares<uint32_t,AscendC::CMPMODE::LT>(active,lane,end-base,all);
                R::Compares<uint32_t,AscendC::CMPMODE::GE>(lower,expert,lo,active);
                R::Compares<uint32_t,AscendC::CMPMODE::LT>(upper,expert,lo+64U,active);
                R::And(match,lower,upper,all);
                R::Adds(local,expert,0U-lo,all);
                R::Select(local,local,invalid,match);
                R::Pack(packed16,local);R::Pack(packed8,packed16);
                R::Histograms<uint8_t,uint16_t,R::HistogramsBinType::BIN0,R::HistogramsType::FREQUENCY>(histogram,packed8,packedMask);
            }
            R::UnPack(counts,histogram);R::DataCopy(output+lo,counts,all);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
template<class Routes>
__aicore__ inline bool ValidZeroRoutes(const Routes& routes,uint32_t firstToken,uint32_t count) {
    for(uint32_t token=firstToken;token<firstToken+count;++token) for(uint32_t k=0U;k<8U;++k) {
        const uint32_t expert=routes.GetValue(token*8U+k);
        if(expert>=384U) continue;
        for(uint32_t j=0U;j<k;++j) if(routes.GetValue(token*8U+j)==expert) return false;
    }
    return true;
}
template<class Routes,class Counts>
__aicore__ inline bool BuildZeroTokenHeader(const Routes& routes,const Counts& seen,
    uint32_t bs,uint32_t source,uint32_t token,uint32_t* header,uint32_t* direct,uint32_t& directCount) {
    for(uint32_t i=0U;i<9U;++i) header[i]=0U;
    directCount=0U;
    for(uint32_t k=0U;k<8U;++k) {
        const uint32_t expert=routes.GetValue(token*8U+k);
        if(expert>=384U) continue;
        const uint32_t q=seen.GetValue(expert),dest=expert/24U;
        if(q>=bs) return false;
        seen.SetValue(expert,q+1U);
        const uint32_t descriptor=u::zero::Descriptor(bs,dest,expert%24U,source,q);
        if(u::zero::TwoHop(source,dest)) header[1U+header[0]++]=descriptor;
        else direct[directCount++]=descriptor;
    }
    return true;
}
// Keep address bounds on every production transfer; the quadratic duplicate
// and reserved-padding audit remains available to diagnostic builds and CPU tests.
__aicore__ inline bool ValidZeroRelayTarget(uint32_t descriptor,uint32_t bs,uint32_t source) {
    const uint32_t dest=descriptor&15U,slot=descriptor>>4U;
    return slot<24U*16U*bs && (slot/bs)%16U==source && u::zero::TwoHop(source,dest);
}
template<class Header>
__aicore__ inline bool ValidateZeroRelayHeader(const Header& h,uint32_t bs,uint32_t source,bool hasIdentityTrailer=false) {
    const uint32_t count=h.GetValue(0);
    if(!count || count>8U) return false;
    for(uint32_t k=0U;k<count;++k) {
        const uint32_t descriptor=h.GetValue(1U+k),dest=descriptor&15U,slot=descriptor>>4U;
        if(slot>=24U*16U*bs || (slot/bs)%16U!=source || !u::zero::TwoHop(source,dest)) return false;
        for(uint32_t earlier=0U;earlier<k;++earlier)
            if(h.GetValue(1U+earlier)==descriptor) return false;
    }
    const uint32_t zeroEnd=hasIdentityTrailer?u::zero::kRelayHeaderZeroEndWords:24U;
    for(uint32_t i=1U+count;i<zeroEnd;++i) if(h.GetValue(i)) return false;
    return true;
}

template<bool kEmitCombineMeta=false,class Trace>
__aicore__ inline void RunZeroSender(const u::LocalSenderLaunchArgs& args,uint32_t core,
    const u::ZeroBankLayout& mem,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace& trace) {
    EP_DEVICE_ASSERT((args.bs==32U || args.bs==64U || args.bs==128U) && core<24U);
    const auto segment=u::Ep16TokenSegment(args.bs,core);
    EP_DEVICE_ASSERT(segment.count<u::kLocalBatchTokens);
    const auto routes=w.ReinterpretCast<uint32_t>();
    const auto seen=w[kZeroSenderSeen].ReinterpretCast<uint32_t>();
    const auto* bases=reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    const uint32_t paired=args.rank^u::kRelayPairedRankBit;
    ReadGm(args.expertIds,w,args.bs*32U);
    EP_DEVICE_ASSERT(ValidZeroRoutes(routes,segment.first,segment.count));
    u::Sync<AscendC::HardEvent::S_V>();
    SeedZeroSenderVector(routes,seen,segment.first);
    u::Sync<AscendC::HardEvent::V_S>();
    LocalSenderIo io{w,w[u::kLocalTokenOffset],&mem,&epoch};
    io.BeginTokens();
    // All source slots are first-use: BS<=128 gives at most six tokens/core.
    // Retire one batch of Vector zero/epoch initialization before any Scalar
    // header store or MTE3 use. No per-token V_S or unaligned tail clearing.
    for(uint32_t slot=0U;slot<segment.count;++slot)
        io.InitializeToken(u::kLocalTokenOffset+slot*u::kLocalSlotBytes);
    u::Sync<AscendC::HardEvent::V_S>();
    const uint64_t local=bases[args.rank];
    const uint64_t countFrame=local+mem.countRecv+uint64_t(paired)*512U;
    bool bitmapAttempted=false,bitmapReady=false;
    uint32_t nextSlot=0U;
    trace.Mark(u::profile::LocalIssueBegin);
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        uint32_t header[9],direct[8],directCount=0U;
        uint32_t trailerExperts[8];
        bool fits=false;
        if constexpr (kEmitCombineMeta) {
            for(uint32_t i=0U;i<9U;++i) header[i]=0U;
            fits=true;
            for(uint32_t k=0U;k<8U;++k) {
                const uint32_t expert=routes.GetValue(token*8U+k);
                if(expert>=384U) {
                    trailerExperts[k]=u::zero::kInvalidExpertId;
                    continue;
                }
                trailerExperts[k]=expert;
                const uint32_t q=seen.GetValue(expert),dest=expert/24U;
                if(q>=args.bs) {fits=false;break;}
                seen.SetValue(expert,q+1U);
                const uint32_t descriptor=u::zero::Descriptor(args.bs,dest,expert%24U,args.rank,q);
                if(u::zero::TwoHop(args.rank,dest)) header[1U+header[0]++]=descriptor;
                else direct[directCount++]=descriptor;
            }
        } else {
            fits=BuildZeroTokenHeader(routes,seen,args.bs,args.rank,token,header,direct,directCount);
        }
        EP_DEVICE_ASSERT(fits);
        if(!header[0] && !directCount) continue;
        const uint32_t slot=nextSlot++,offset=u::kLocalTokenOffset+slot*u::kLocalSlotBytes;
        io.Acquire(slot);
        // The source initialization batch is complete; this slot is not reused.
        if(header[0]) {
            const auto tail=w[offset+u::zero::kHeaderPhysical].ReinterpretCast<uint32_t>();
            for(uint32_t word=0U;word<9U;++word) tail.SetValue(word,header[word]);
        }
        if constexpr (kEmitCombineMeta) {
            // Write all 8 IdentityTrailer u32 words directly without struct pointer type-punning (TBAA-safe).
            const auto trailerWords=w[offset+u::zero::kIdentityTrailerPhysical].ReinterpretCast<uint32_t>();
            trailerWords.SetValue(0U,token);
            trailerWords.SetValue(1U,trailerExperts[0]|(trailerExperts[1]<<16U));
            trailerWords.SetValue(2U,trailerExperts[2]|(trailerExperts[3]<<16U));
            trailerWords.SetValue(3U,trailerExperts[4]|(trailerExperts[5]<<16U));
            trailerWords.SetValue(4U,trailerExperts[6]|(trailerExperts[7]<<16U));
            trailerWords.SetValue(5U,args.rank);
            trailerWords.SetValue(6U,u::zero::kCombineMetaVersion);
#if defined(DEEPEP_UBX_EP16_PLANE8_META)
            const auto planePlan=u::plane8::BuildTokenPlan(args.rank,token,trailerExperts);
            trailerWords.SetValue(7U,u::plane8::RowWord(planePlan,u::plane8::kNoPartial));
#else
            trailerWords.SetValue(7U,0U);
#endif
        }
        io.TokenInitReady(slot);
        u::ReadLocalToken(io,args,token,offset);
        io.TokenLoaded(slot);io.WaitLoad(slot);
        if constexpr (kEmitCombineMeta) {
            // IdentityTrailer is written by Scalar for every emitted token, including direct-only tokens.
            u::Sync<AscendC::HardEvent::S_MTE3>();
        } else if(header[0]) {
            u::Sync<AscendC::HardEvent::S_MTE3>();
        }
        for(uint32_t k=0U;k<directCount;++k) {
            const uint32_t descriptor=direct[k];
            CopyOutGm(bases[descriptor&15U]+mem.recv+uint64_t(descriptor>>4U)*u::kLocalSlotBytes,
                w[offset],u::kLocalSlotBytes);
        }
        if(header[0]) CopyOutGm(bases[paired]+mem.mirror+uint64_t(token)*u::kLocalSlotBytes,
            w[offset],u::kLocalSlotBytes);
        io.Record(slot);
        // One nonblocking probe after the first submitted packet. A miss never
        // waits for count publication or delays later source packets on that wait.
        if(!bitmapAttempted) {
            bitmapAttempted=true;
            if(TryLocalRoute(countFrame,1U,w[u::kLocalIndexOffset],epoch)) {
                ReadGm(countFrame+96U,w[kZeroSenderBitmap],32U);
                bitmapReady=true;
            }
        }
    }
    trace.Mark(u::profile::LocalIssueEnd);
    if(!bitmapReady) {
        WaitLocalRoute(countFrame,1U,w[u::kLocalIndexOffset],epoch);
        ReadGm(countFrame+96U,w[kZeroSenderBitmap],32U);
    }
    const auto bitmap=w[kZeroSenderBitmap].ReinterpretCast<uint32_t>();
    for(uint32_t i=4U;i<8U;++i) EP_DEVICE_ASSERT(bitmap.GetValue(i)==0U);
    for(uint32_t token=args.bs;token<128U;++token)
        EP_DEVICE_ASSERT(!(bitmap.GetValue(token/32U)&(1U<<(token%32U))));
    for(uint32_t token=segment.first;token<segment.first+segment.count;++token) {
        if(!(bitmap.GetValue(token/32U)&(1U<<(token%32U)))) continue;
        const uint64_t mirror=local+mem.mirror+uint64_t(token)*u::kLocalSlotBytes;
        WaitLocalRoute(mirror,u::kLocalFragments,w[u::kLocalIndexOffset],epoch);
        const uint32_t slot=nextSlot++%u::kLocalBatchTokens,offset=u::kLocalTokenOffset+slot*u::kLocalSlotBytes;
        io.Acquire(slot);
        CopyInGm(mirror,w[offset],u::kLocalSlotBytes);
        io.TokenLoaded(slot);io.WaitLoad(slot);
        // Payload notification is consumed on MTE3; Scalar header reads require
        // this separate dependency. First candidate uses a ready batch of one.
        u::Sync<AscendC::HardEvent::MTE2_S>();
        const auto header=w[offset+u::zero::kHeaderPhysical].ReinterpretCast<uint32_t>();
#if defined(DEEPEP_EP16_ZERO_DEBUG_VALIDATE) && DEEPEP_EP16_ZERO_DEBUG_VALIDATE
        EP_DEVICE_ASSERT(ValidateZeroRelayHeader(header,args.bs,paired,kEmitCombineMeta));
#endif
        const uint32_t relay=header.GetValue(0);
        EP_DEVICE_ASSERT(relay>0U && relay<=8U);
        for(uint32_t k=0U;k<relay;++k) {
            const uint32_t descriptor=header.GetValue(1U+k);
            EP_DEVICE_ASSERT(ValidZeroRelayTarget(descriptor,args.bs,paired));
            CopyOutGm(bases[descriptor&15U]+mem.recv+uint64_t(descriptor>>4U)*u::kLocalSlotBytes,
                w[offset],u::kLocalSlotBytes);
        }
        io.Record(slot);
    }
    trace.Mark(u::profile::LocalSenderDrainBegin);
    io.FinishTokenLoads();io.FinishTokenWrites();
    trace.Mark(u::profile::LocalSenderDrainEnd);
}
}
