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
}
