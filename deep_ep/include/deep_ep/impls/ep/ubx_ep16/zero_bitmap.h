// Build the paired count frame's 128-bit mirror-token bitmap entirely in Vector.
#pragma once
#include <deep_ep/impls/ep/ubx_ep16/vector_send_addresses.h>
namespace deep_ep::ubx_ep16 {
__aicore__ inline void BuildZeroBitmap(const AscendC::LocalTensor<uint8_t>& routes,
    uint32_t bs,uint32_t source,const AscendC::LocalTensor<uint8_t>& bitmap) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(routes.GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(bitmap.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;
        R::RegTensor<uint32_t> expert,rank,group,bit,two,zero,one,relay,index,offset,
            part,token,weights,doubled,weighted,sum,broadcast,word,destination,wrap;
        R::MaskReg valid,crossBit,crossGroup,match,tokens,first,weightMask;
        R::Arange(lane,0);R::Duplicate(zero,0U);R::Duplicate(one,1U);
        R::Duplicate(two,2U);R::Duplicate(wrap,7U);R::Duplicate(weights,1U);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(tokens,lane,8,all);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(first,lane,1,all);
        // Eight active lanes carry powers of two; no UB lookup table is needed.
        for(uint16_t b=1U;b<8U;++b) {
            R::Compares<int32_t,AscendC::CMPMODE::GE>(weightMask,lane,int32_t(b),tokens);
            R::Muls(doubled,weights,2U,all);
            R::Select(weights,doubled,weights,weightMask);
        }
        R::And(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),wrap,all);
        R::ShiftLefts(index,index,int16_t(3),all);
        for(uint16_t w=0U;w<4U;++w) {
            R::Duplicate(word,0U);
            for(uint16_t batch=0U;batch<4U;++batch) {
                if(uint32_t(w)*32U+uint32_t(batch)*8U<bs) {
                    R::DataCopy(expert,input+uint32_t(w)*256U+uint32_t(batch)*64U);
                    R::Compares<uint32_t,AscendC::CMPMODE::LT>(valid,expert,384U,all);
                    RelayExpertRank(rank,expert,all);
                    R::And(bit,rank,two,all);
                    R::ShiftRights(group,rank,int16_t(2),all);
                    R::Compares<uint32_t,AscendC::CMPMODE::NE>(crossBit,bit,source&2U,valid);
                    R::Compares<uint32_t,AscendC::CMPMODE::NE>(crossGroup,group,source/4U,valid);
                    R::And(match,crossBit,crossGroup,all);R::Select(relay,one,zero,match);
                    R::Duplicate(token,0U);
                    for(uint16_t k=0U;k<8U;++k) {
                        R::Adds(offset,index,uint32_t(k),all);R::Gather(part,relay,offset);
                        R::Or(token,token,part,all);
                    }
                    R::Compares<uint32_t,AscendC::CMPMODE::NE>(match,token,0U,tokens);
                    R::Select(weighted,weights,zero,match);
                    R::ReduceSum(sum,weighted,tokens);R::Duplicate(broadcast,sum,all);
                    R::ShiftLefts(broadcast,broadcast,int16_t(batch*8U),all);
                    R::Or(word,word,broadcast,all);
                }
            }
            R::Duplicate(destination,uint32_t(w));R::DataCopyScatter(output,word,destination,first);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Build ubx_source_plan[bs] (uint32: valid_mask | (pair_mask << 8)) and
// paired count-frame pair_mask[bs] (uint8) entirely in Vector without V_S stall.
// Uses exact identity UsesPairPath(s, d) == (((s ^ d) & 2) != 0 && d != (s ^ 3)).
__aicore__ inline void BuildCombinePlansVector(
    const AscendC::LocalTensor<uint8_t>& routes,
    uint32_t bs,
    uint32_t source,
    const AscendC::LocalTensor<uint8_t>& sourcePlan,
    const AscendC::LocalTensor<uint8_t>& pairMask) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(routes.GetPhyAddr());
    auto* sourcePlanPtr=reinterpret_cast<__ubuf__ uint32_t*>(sourcePlan.GetPhyAddr());
    auto* pairMaskWords=reinterpret_cast<__ubuf__ uint32_t*>(pairMask.GetPhyAddr());
    const uint32_t srcBit2=source&2U;
    const uint32_t excludedRank=source^3U;
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;
        R::RegTensor<uint32_t> expert,rank,bit2,two,zero,seven,sixtyThree,one;
        R::RegTensor<uint32_t> bitPos,slotBit,doubled,slotBitShift8;
        R::RegTensor<uint32_t> idxPlus4,idxPlus2,idxPlus1,baseIdx;
        R::RegTensor<uint32_t> pIdx0,pIdx1,pIdx2,pIdx3;
        R::RegTensor<uint32_t> vBits,pBits,combined,tmp,plan8,pair8,b0,b1,b2,b3,dstIdx,wordDst;
        R::MaskReg valid,crossBit,notExcluded,pairHit,m,tokenMask,twoWords;
        R::Arange(lane,0);
        auto& laneU32=reinterpret_cast<R::RegTensor<uint32_t>&>(lane);
        R::Duplicate(zero,0U);R::Duplicate(one,1U);R::Duplicate(two,2U);
        R::Duplicate(seven,7U);R::Duplicate(sixtyThree,63U);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(tokenMask,lane,8,all);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(twoWords,lane,2,all);
        // slotBit = 1 << (lane & 7), slotBitShift8 = slotBit << 8
        R::And(bitPos,laneU32,seven,all);
        R::Duplicate(slotBit,1U);
        for(uint16_t b=1U;b<8U;++b) {
            R::Compares<uint32_t,AscendC::CMPMODE::GE>(m,bitPos,uint32_t(b),all);
            R::Muls(doubled,slotBit,2U,all);
            R::Select(slotBit,doubled,slotBit,m);
        }
        R::ShiftLefts(slotBitShift8,slotBit,int16_t(8),all);
        // Precompute tree-reduction gather indices and byte-pack gather indices.
        R::Adds(idxPlus4,laneU32,4U,all);R::And(idxPlus4,idxPlus4,sixtyThree,all);
        R::Adds(idxPlus2,laneU32,2U,all);R::And(idxPlus2,idxPlus2,sixtyThree,all);
        R::Adds(idxPlus1,laneU32,1U,all);R::And(idxPlus1,idxPlus1,sixtyThree,all);
        R::ShiftLefts(baseIdx,bitPos,int16_t(3),all);
        R::And(pIdx0,laneU32,one,all);R::ShiftLefts(pIdx0,pIdx0,int16_t(2),all);
        R::Adds(pIdx1,pIdx0,1U,all);R::Adds(pIdx2,pIdx0,2U,all);R::Adds(pIdx3,pIdx0,3U,all);

        for(uint16_t batch=0U;batch<bs;batch+=8U) {
            R::DataCopy(expert,input+uint32_t(batch)*8U);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(valid,expert,384U,all);
            RelayExpertRank(rank,expert,all);
            R::And(bit2,rank,two,all);
            R::Compares<uint32_t,AscendC::CMPMODE::NE>(crossBit,bit2,srcBit2,valid);
            R::Compares<uint32_t,AscendC::CMPMODE::NE>(notExcluded,rank,excludedRank,valid);
            R::And(pairHit,crossBit,notExcluded,all);
            R::Select(vBits,slotBit,zero,valid);
            R::Select(pBits,slotBitShift8,zero,pairHit);
            R::Or(combined,vBits,pBits,all);
            // 3-step OR reduction within each 8-lane token group -> gather 8 token plans into lanes 0..7.
            R::Gather(tmp,combined,idxPlus4);R::Or(combined,combined,tmp,all);
            R::Gather(tmp,combined,idxPlus2);R::Or(combined,combined,tmp,all);
            R::Gather(tmp,combined,idxPlus1);R::Or(combined,combined,tmp,all);
            R::Gather(plan8,combined,baseIdx);
            R::Adds(dstIdx,laneU32,uint32_t(batch),tokenMask);
            R::DataCopyScatter(sourcePlanPtr,plan8,dstIdx,tokenMask);
            // Pack 8 pair_mask bytes (lanes 0..7) into 2 uint32 words (lanes 0..1).
            R::ShiftRights(pair8,plan8,int16_t(8),all);
            R::Gather(b0,pair8,pIdx0);
            R::Gather(b1,pair8,pIdx1);R::ShiftLefts(b1,b1,int16_t(8),all);R::Or(b0,b0,b1,all);
            R::Gather(b2,pair8,pIdx2);R::ShiftLefts(b2,b2,int16_t(16),all);R::Or(b0,b0,b2,all);
            R::Gather(b3,pair8,pIdx3);R::ShiftLefts(b3,b3,int16_t(24),all);R::Or(b0,b0,b3,all);
            R::Adds(wordDst,laneU32,uint32_t(batch)>>2U,twoWords);
            R::DataCopyScatter(pairMaskWords,b0,wordDst,twoWords);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
}
