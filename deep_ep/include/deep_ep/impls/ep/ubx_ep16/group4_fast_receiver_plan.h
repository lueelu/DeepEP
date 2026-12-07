#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16 {
// Each metadata row is eight u32 words. The caller owns the input/output UB
// ranges, publishes Scalar table initialization with S_V, then acquires V_S and
// asserts error[0]==0. Error requires 32B; only its first word is written.
// Output rows[56][8], owners[56], words[56] must already be initialized. Valid
// Dispatch metadata gives each (source,token,k) a unique row, hence scatters do
// not collide. This helper owns no event IDs and performs no GM operation.
__aicore__ inline void BuildGroup4ReceiverRows(
    const AscendC::LocalTensor<uint8_t>& metadata,uint32_t count,uint32_t begin,
    uint32_t bs,uint32_t rank,uint32_t ordinal,
    const AscendC::LocalTensor<uint8_t>& rows,const AscendC::LocalTensor<uint8_t>& owners,
    const AscendC::LocalTensor<uint8_t>& words,const AscendC::LocalTensor<uint8_t>& error) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(metadata.GetPhyAddr());
    auto* rowTable=reinterpret_cast<__ubuf__ uint32_t*>(rows.GetPhyAddr());
    auto* ownerTable=reinterpret_cast<__ubuf__ uint32_t*>(owners.GetPhyAddr());
    auto* wordTable=reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr());
    auto* errorWord=reinterpret_cast<__ubuf__ uint32_t*>(error.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;R::Arange(lane,0);
        R::RegTensor<uint32_t> index,source,token,key,word,group,compressed,task,slot,remainder;
        R::RegTensor<uint32_t> mask,prior,pairs,reducer,row,tableIndex,zero,one,constant,bad,total,badTotal;
        R::MaskReg active,valid,bounds,afterLocal,selected,gate,owner,first;
        R::Duplicate(zero,0U);R::Duplicate(one,1U);R::Duplicate(badTotal,0U);
        R::Compares<int32_t,AscendC::CMPMODE::LT>(first,lane,1,all);
        for(uint16_t batch=0U;batch<(count+63U)/64U;++batch){
            const uint32_t left=count-uint32_t(batch)*64U,n=left<64U?left:64U;
            R::Compares<int32_t,AscendC::CMPMODE::LT>(active,lane,int32_t(n),all);
            R::Muls(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),8U,all);
            R::Adds(index,index,uint32_t(batch)*512U,all);
            R::DataCopyGather(source,input,index,active);
            R::Adds(index,index,1U,all);R::DataCopyGather(token,input,index,active);
            R::Adds(index,index,1U,all);R::DataCopyGather(key,input,index,active);
            R::Adds(index,index,3U,all);R::DataCopyGather(word,input,index,active);
            // Validate every logical row, even rows not assigned to this core.
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(bounds,source,16U,active);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(valid,token,bs,bounds);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(bounds,key,8U,valid);
            R::Select(bad,zero,one,bounds);R::ReduceSum(total,bad,active);
            R::Duplicate(bad,total,all);R::Add(badTotal,badTotal,bad,all);
            R::ShiftRights(group,source,int16_t(2),all);
            R::Compares<uint32_t,AscendC::CMPMODE::GE>(afterLocal,group,(rank>>2U)+1U,all);
            R::Adds(prior,group,UINT32_MAX,all);R::Select(compressed,prior,group,afterLocal);
            R::ShiftLefts(compressed,compressed,int16_t(2),all);
            R::Duplicate(constant,3U);R::And(prior,source,constant,all);
            R::Add(compressed,compressed,prior,all);R::Muls(task,compressed,bs,all);R::Add(task,task,token,all);
            // floor(task/28)==(task*2341)>>16 for all admitted task 0..1535.
            R::Muls(slot,task,2341U,all);R::ShiftRights(slot,slot,int16_t(16),all);
            R::Muls(remainder,slot,28U,all);R::Sub(remainder,task,remainder,all);
            R::Duplicate(constant,255U);R::And(mask,word,constant,all);
            R::Adds(prior,mask,UINT32_MAX,all);R::And(pairs,mask,prior,all);
            R::ShiftRights(reducer,word,int16_t(11),all);
            R::Duplicate(constant,15U);R::And(reducer,reducer,constant,all);
            R::Compares<uint32_t,AscendC::CMPMODE::NE>(selected,group,rank>>2U,bounds);
            R::Compares<uint32_t,AscendC::CMPMODE::NE>(gate,pairs,0U,selected);
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(selected,reducer,rank,gate);
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(gate,remainder,ordinal,selected);
            R::Adds(row,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),begin+uint32_t(batch)*64U,all);
            R::Muls(tableIndex,slot,8U,all);R::Add(tableIndex,tableIndex,key,all);
            R::DataCopyScatter(rowTable,row,tableIndex,gate);
            R::Duplicate(constant,0x8000U);R::And(prior,word,constant,all);
            R::Compares<uint32_t,AscendC::CMPMODE::NE>(owner,prior,0U,gate);
            R::DataCopyScatter(ownerTable,row,slot,owner);
            R::DataCopyScatter(wordTable,word,slot,owner);
        }
        R::DataCopyScatter(errorWord,badTotal,zero,first);
    }
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace deep_ep::ubx_ep16
