// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205.
/* 功能：Vector批量生成本地直发及relay的完整64位GM地址；Scalar只消费描述并调度搬运。 */
#ifndef DEEPEP_UBX_EP16_VECTOR_SEND_ADDRESSES_H
#define DEEPEP_UBX_EP16_VECTOR_SEND_ADDRESSES_H
#include <kernel_operator.h>
#include <deep_ep/impls/ep/ubx_ep16/local_sender_plan.h>
namespace deep_ep::ubx_ep16 {
// EP16/EP32 在 0–383 范围内用同一个乘数，右移位数分别对应除以 24 和 12。
__simd_callee__ inline void RelayExpertRank(AscendC::MicroAPI::RegTensor<uint32_t>& rank,
    AscendC::MicroAPI::RegTensor<uint32_t>& expert, AscendC::MicroAPI::MaskReg& valid) {
    namespace R=AscendC::MicroAPI;
    static_assert(kExpertsPerRank==12U || kExpertsPerRank==24U,"send expert quotient");
    R::Muls(rank,expert,683U,valid);
    R::ShiftRights(rank,rank,int16_t(kExpertsPerRank==24U?14:13),valid);
}
// recv偏移小于4 GiB；低字相加后显式进位，保留peer基址的全部64位。
__simd_callee__ inline void StoreSendAddress(__ubuf__ uint32_t* output,
    __ubuf__ uint32_t* peers, AscendC::MicroAPI::RegTensor<uint32_t>& expert,
    AscendC::MicroAPI::RegTensor<uint32_t>& source,
    AscendC::MicroAPI::RegTensor<uint32_t>& token,
    AscendC::MicroAPI::RegTensor<uint32_t>& index,
    AscendC::MicroAPI::MaskReg& valid,uint32_t bs) {
    namespace R=AscendC::MicroAPI;
    R::RegTensor<uint32_t> rank,local,offset,peer,low,high,sum,carry,zero,one,dst;
    R::MaskReg overflow;
    RelayExpertRank(rank,expert,valid);
    R::Muls(local,rank,kExpertsPerRank,valid);R::Sub(local,expert,local,valid);
    R::Muls(offset,local,kRanks,valid);R::Add(offset,offset,source,valid);
    R::Muls(offset,offset,bs,valid);R::Add(offset,offset,token,valid);
    R::ShiftLefts(offset,offset,int16_t(12),valid);
    R::Duplicate(peer,15U);R::And(peer,rank,peer,valid);R::ShiftLefts(peer,peer,int16_t(1),valid);
    R::DataCopyGather(low,peers,peer,valid);R::Adds(peer,peer,1U,valid);
    R::DataCopyGather(high,peers,peer,valid);R::Add(sum,low,offset,valid);
    R::Compare<uint32_t,AscendC::CMPMODE::LT>(overflow,sum,low,valid);
    R::Duplicate(zero,0U);R::Duplicate(one,1U);R::Select(carry,one,zero,overflow);
    R::Add(high,high,carry,valid);R::ShiftLefts(dst,index,int16_t(1),valid);
    R::DataCopyScatter(output,sum,dst,valid);R::Adds(dst,dst,1U,valid);
    R::DataCopyScatter(output,high,dst,valid);
}
// payload及包尾地址共用已经按来源选定的64位基址。
__simd_callee__ inline void StoreRelayAddress(__ubuf__ uint32_t* output,
    AscendC::MicroAPI::RegTensor<uint32_t>& low, AscendC::MicroAPI::RegTensor<uint32_t>& high,
    AscendC::MicroAPI::RegTensor<uint32_t>& offset,
    AscendC::MicroAPI::RegTensor<uint32_t>& index,AscendC::MicroAPI::MaskReg& valid) {
    namespace R=AscendC::MicroAPI;
    R::RegTensor<uint32_t> sum,carry,zero,one,dst;R::MaskReg overflow;
    R::Add(sum,low,offset,valid);R::Compare<uint32_t,AscendC::CMPMODE::LT>(overflow,sum,low,valid);
    R::Duplicate(zero,0U);R::Duplicate(one,1U);R::Select(carry,one,zero,overflow);
    R::Add(high,high,carry,valid);R::ShiftLefts(dst,index,int16_t(1),valid);
    R::DataCopyScatter(output,sum,dst,valid);R::Adds(dst,dst,1U,valid);
    R::DataCopyScatter(output,high,dst,valid);
}
// 规划完成后复用索引/分桶区存地址；源UB序号沿用原任务生成循环记录，不另做Scalar遍历。
__aicore__ inline void BuildLocalSendAddresses(const AscendC::LocalTensor<uint8_t>& w,
    uint32_t count,uint32_t rank,uint32_t bs) {
    auto* tasks=reinterpret_cast<__ubuf__ uint32_t*>(w[kLocalTaskOffset].GetPhyAddr());
    auto* routes=reinterpret_cast<__ubuf__ uint32_t*>(w[kLocalRouteOffset].GetPhyAddr());
    auto* ordinal=reinterpret_cast<__ubuf__ uint32_t*>(w[kLocalTaskTokenOrdinal].GetPhyAddr());
    auto* peers=reinterpret_cast<__ubuf__ uint32_t*>(w[kLocalPeerBases].GetPhyAddr());
    auto* targets=reinterpret_cast<__ubuf__ uint32_t*>(w[kLocalSendTargets].GetPhyAddr());
    auto* buffers=reinterpret_cast<__ubuf__ uint32_t*>(w[kLocalSendBuffers].GetPhyAddr());
    for(uint32_t base=0U;base<count;base+=64U) {
        __VEC_SCOPE__ {
            namespace R=AscendC::MicroAPI;
            R::RegTensor<int32_t> lanes;R::RegTensor<uint32_t> index,slot,expert,source,token,buffer,mask;
            auto all=R::CreateMask<uint32_t>();R::MaskReg valid;
            R::Arange(lanes,0);R::Adds(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lanes),base,all);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(valid,index,count,all);
            R::DataCopyGather(slot,tasks,index,valid);R::DataCopyGather(expert,routes,slot,valid);
            R::ShiftRights(token,slot,int16_t(3),valid);R::Duplicate(source,rank);
            StoreSendAddress(targets,peers,expert,source,token,index,valid,bs);
            R::DataCopyGather(buffer,ordinal,index,valid);R::Duplicate(mask,kLocalBatchTokens-1U);
            R::And(buffer,buffer,mask,valid);R::ShiftLefts(buffer,buffer,int16_t(12),valid);
            R::Adds(buffer,buffer,kLocalTokenOffset,valid);R::DataCopyScatter(buffers,buffer,index,valid);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
}
#endif
