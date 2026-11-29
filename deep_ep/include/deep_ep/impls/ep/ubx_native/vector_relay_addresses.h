// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：relay规划结束后预计算目录搬入、包尾Flag和专家目标地址，复用首次就绪检查的V_S。 */
#ifndef DEEPEP_UBX_NATIVE_VECTOR_RELAY_ADDRESSES_H
#define DEEPEP_UBX_NATIVE_VECTOR_RELAY_ADDRESSES_H
#include <deep_ep/impls/ep/ubx_native/relay_plan.h>
#include <deep_ep/impls/ep/ubx_native/vector_send_addresses.h>
namespace deep_ep { namespace ubx_native {
__simd_callee__ inline void StoreRelaySlotAddress(__ubuf__ uint32_t* output,
    uint64_t lowerBase,uint64_t upperBase,uint32_t bs,
    AscendC::Reg::RegTensor<uint32_t>& slot,AscendC::Reg::RegTensor<uint32_t>& slotOffset,
    AscendC::Reg::RegTensor<uint32_t>& index,
    AscendC::Reg::MaskReg& valid) {
    namespace R=AscendC::Reg;
    R::RegTensor<uint32_t> mask,token,offset,low,high,other;
    R::MaskReg upper;
    R::Compares<uint32_t,AscendC::CMPMODE::GE>(upper,slot,bs,valid);
    R::Duplicate(mask,bs);R::Duplicate(other,0U);
    R::Select(mask,mask,other,upper);
    R::Sub(token,slot,mask,valid);
    R::Muls(offset,token,kRelaySlotBytes,valid);
    R::Add(offset,offset,slotOffset,valid);
    R::Duplicate(low,uint32_t(lowerBase));R::Duplicate(other,uint32_t(upperBase));
    R::Select(low,other,low,upper);
    R::Duplicate(high,uint32_t(lowerBase>>32U));R::Duplicate(other,uint32_t(upperBase>>32U));
    R::Select(high,other,high,upper);
    StoreRelayAddress(output,low,high,offset,index,valid);
}

__aicore__ inline void BuildRelaySendAddresses(const AscendC::LocalTensor<uint8_t>& w,
    const RelayLaunchArgs& args,uint32_t directories,uint32_t owned) {
    auto* directory=reinterpret_cast<__ubuf__ uint32_t*>(w[kRelayDirectoryOffset].GetPhyAddr());
    auto* slots=reinterpret_cast<__ubuf__ uint32_t*>(w[kRelaySourceSlots].GetPhyAddr());
    auto* experts=reinterpret_cast<__ubuf__ uint32_t*>(w[kRelayTargetsOffset].GetPhyAddr());
    auto* peers=reinterpret_cast<__ubuf__ uint32_t*>(w[kRelayPeerOffset].GetPhyAddr());
    auto* targets=reinterpret_cast<__ubuf__ uint32_t*>(w[kRelaySendTargets].GetPhyAddr());
    auto* loads=reinterpret_cast<__ubuf__ uint32_t*>(w[kRelayLoadAddresses].GetPhyAddr());
    auto* flags=reinterpret_cast<__ubuf__ uint32_t*>(w[kRelayFlagAddresses].GetPhyAddr());
    static_assert(kPayloadGroupRanks == 8U, "relay source lane shift");
    const uint32_t firstSource = RemoteServer(args.rank,0U)*kRanksPerServer+args.rank%kPayloadGroupRanks;
    uint32_t shift=0U;for(uint32_t b=args.bs;b>1U;b/=2U) ++shift;
    for(uint32_t base=0U;base<owned;base+=64U) {
        __VEC_SCOPE__ {
            namespace R=AscendC::Reg;
            R::RegTensor<int32_t> lanes;R::RegTensor<uint32_t> index,slot,expert,source,token,mask;
            auto all=R::CreateMask<uint32_t>();R::MaskReg valid;
            R::Arange(lanes,0);R::Adds(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lanes),base,all);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(valid,index,owned,all);
            R::DataCopyGather(slot,slots,index,valid);R::DataCopyGather(expert,experts,index,valid);
            R::ShiftRights(source,slot,int16_t(shift),valid);
            R::ShiftLefts(source,source,int16_t(3),valid);
            R::Adds(source,source,firstSource,valid);
            R::Duplicate(mask,args.bs-1U);R::And(token,slot,mask,valid);
            StoreSendAddress(targets,peers,expert,source,token,index,valid,args.bs);
        }
    }
    for(uint32_t base=0U;base<directories;base+=64U) {
        __VEC_SCOPE__ {
            namespace R=AscendC::Reg;
            R::RegTensor<int32_t> lanes;R::RegTensor<uint32_t> index,record,slot,packed,kind,offset,constant;
            auto all=R::CreateMask<uint32_t>();R::MaskReg valid;
            R::Arange(lanes,0);R::Adds(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lanes),base,all);
            R::Compares<uint32_t,AscendC::CMPMODE::LT>(valid,index,directories,all);
            R::ShiftLefts(record,index,int16_t(2),valid);
            R::DataCopyGather(slot,directory,record,valid);
            R::Adds(record,record,1U,valid);
            R::DataCopyGather(packed,directory,record,valid);
            R::ShiftRights(kind,packed,int16_t(kRelayPacketKindShift),valid);
            // 只有双包第二个 token 的包头在上一槽。
            static_assert(kRelaySingle==0U && kRelayDoubleFirst==1U && kRelayDoubleSecond==2U,
                "packet kind encodes slot displacement");
            R::ShiftRights(offset,kind,int16_t(1),valid);
            R::Sub(slot,slot,offset,valid);
            R::Duplicate(offset,0U);
            StoreRelaySlotAddress(loads,args.relayBuffer,args.upperSourceBuffer,args.bs,slot,offset,index,valid);

            R::Duplicate(constant,kRelayTailMask);
            R::And(slot,packed,constant,valid);
            R::MaskReg single;
            R::Compares<uint32_t,AscendC::CMPMODE::EQ>(single,kind,kRelaySingle,valid);
            R::Duplicate(constant,kRelayFlagOffset);
            R::Duplicate(offset,kDoubleRelayFlagOffset-kRelaySlotBytes);
            R::Select(offset,constant,offset,single);
            StoreRelaySlotAddress(flags,args.relayBuffer,args.upperSourceBuffer,args.bs,slot,offset,index,valid);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
}}
#endif
