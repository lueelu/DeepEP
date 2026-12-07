#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16 {
struct ZeroReceiverUbLayout {
    static constexpr uint32_t prefix=32768U,taskSlots=34304U,pending=36352U,nextPending=38400U;
    static constexpr uint32_t flags=40448U,mask=42496U,flagWords=42560U,flagMask=42816U;
    static constexpr uint32_t ownerSnapshot=61440U;
    static constexpr uint32_t control=43520U,totals=44544U,rowMeta=45056U,bytes=65536U,maxTasks=512U;
};
static_assert(ZeroReceiverUbLayout::prefix+384U*4U==ZeroReceiverUbLayout::taskSlots);
static_assert(ZeroReceiverUbLayout::taskSlots+512U*4U==ZeroReceiverUbLayout::pending);
static_assert(ZeroReceiverUbLayout::pending+512U*4U==ZeroReceiverUbLayout::nextPending);
static_assert(ZeroReceiverUbLayout::nextPending+512U*4U==ZeroReceiverUbLayout::flags);
static_assert(ZeroReceiverUbLayout::flags+8U*256U==ZeroReceiverUbLayout::mask);
static_assert(ZeroReceiverUbLayout::totals+24U*8U<=ZeroReceiverUbLayout::rowMeta);
static_assert(ZeroReceiverUbLayout::rowMeta%32U==0U);
static_assert(ZeroReceiverUbLayout::rowMeta+ZeroReceiverUbLayout::maxTasks*32U<=ZeroReceiverUbLayout::bytes);
static_assert(ZeroReceiverUbLayout::rowMeta+ZeroReceiverUbLayout::maxTasks*32U<=ZeroReceiverUbLayout::ownerSnapshot);
static_assert(ZeroReceiverUbLayout::ownerSnapshot%32U==0U && ZeroReceiverUbLayout::ownerSnapshot+8U*32U<=ZeroReceiverUbLayout::bytes);
namespace zero_receiver {
template<uint16_t Step> struct InclusiveScan64 {
__simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>& value,
    AscendC::MicroAPI::RegTensor<int32_t>& lane,AscendC::MicroAPI::RegTensor<uint32_t>& wrap,
    AscendC::MicroAPI::RegTensor<uint32_t>& zero,AscendC::MicroAPI::MaskReg& all) {
    namespace R=AscendC::MicroAPI;
    R::RegTensor<uint32_t> index,shifted;R::MaskReg active;
    R::Adds(index,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),64U-Step,all);
    R::And(index,index,wrap,all);R::Gather(shifted,value,index);
    R::Compares<int32_t,AscendC::CMPMODE::GE>(active,lane,int32_t(Step),all);
    R::Select(shifted,shifted,zero,active);R::Add(value,value,shifted,all);
    InclusiveScan64<Step*2U>::Run(value,lane,wrap,zero,all);
}
};
template<> struct InclusiveScan64<64U> {
__simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>&,
    AscendC::MicroAPI::RegTensor<int32_t>&,AscendC::MicroAPI::RegTensor<uint32_t>&,
    AscendC::MicroAPI::RegTensor<uint32_t>&,AscendC::MicroAPI::MaskReg&) {}
};
}
// snapshot[source][128 words]: first24 are counts; padding/epoch are not counted.
__aicore__ inline void SmallCountPrefix384(const AscendC::LocalTensor<uint8_t>& snapshot,
    const AscendC::LocalTensor<uint8_t>& destination) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(destination.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;R::Arange(lane,0);
        R::RegTensor<uint32_t> position,source,expert,index,count,scan,sum,broadcast,carry,wrap,zero,sourceMask;
        R::Duplicate(carry,0U);R::Duplicate(wrap,63U);R::Duplicate(zero,0U);R::Duplicate(sourceMask,15U);
        for(uint16_t batch=0U;batch<6U;++batch) {
            R::Adds(position,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),batch*64U,all);
            R::And(source,position,sourceMask,all);R::ShiftRights(expert,position,int16_t(4),all);
            R::ShiftLefts(index,source,int16_t(7),all);R::Add(index,index,expert,all);
            R::DataCopyGather(count,input,index,all);
            scan=count;zero_receiver::InclusiveScan64<1U>::Run(scan,lane,wrap,zero,all);
            R::Add(scan,scan,carry,all);R::DataCopy(output+batch*64U,scan,all);
            R::ReduceSum(sum,count,all);R::Duplicate(broadcast,sum,all);R::Add(carry,carry,broadcast,all);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
// Nine upper-bound steps cover384 entries; valid rows are strictly below prefix[383].
// Empty experts/sources produce repeated prefix values and are skipped by >row.
__aicore__ inline void SmallReceiveTasks384(const AscendC::LocalTensor<uint8_t>& prefix,
    const AscendC::LocalTensor<uint8_t>& destination,uint32_t begin,uint32_t tasks,uint32_t bs) {
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(prefix.GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(destination.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::MicroAPI;
        auto all=R::CreateMask<uint32_t>();R::RegTensor<int32_t> lane;R::Arange(lane,0);
        R::RegTensor<uint32_t> row,lower,upper,middle,value,next,prior,index,zero,slot;
        R::MaskReg active,takeUpper,hasPrevious;R::Duplicate(zero,0U);
        for(uint16_t batch=0U;batch<(tasks+63U)/64U;++batch) {
            const uint32_t left=tasks-batch*64U,n=left<64U?left:64U;
            R::Compares<int32_t,AscendC::CMPMODE::LT>(active,lane,int32_t(n),all);
            R::Adds(row,reinterpret_cast<R::RegTensor<uint32_t>&>(lane),begin+batch*64U,all);
            R::Duplicate(lower,0U);R::Duplicate(upper,384U);
            for(uint16_t step=0U;step<9U;++step) {
                R::Add(middle,lower,upper,all);R::ShiftRights(middle,middle,int16_t(1),all);
                R::DataCopyGather(value,input,middle,active);
                R::Compare<uint32_t,AscendC::CMPMODE::LT>(takeUpper,row,value,active);
                R::Adds(next,middle,1U,all);
                R::Select(upper,middle,upper,takeUpper);R::Select(lower,lower,next,takeUpper);
            }
            R::Compares<uint32_t,AscendC::CMPMODE::GE>(hasPrevious,lower,1U,active);
            R::Adds(index,lower,UINT32_MAX,all);R::Select(index,index,zero,hasPrevious);
            R::DataCopyGather(prior,input,index,active);R::Select(prior,prior,zero,hasPrevious);
            R::Sub(slot,row,prior,active);R::Muls(index,lower,bs,active);R::Add(slot,slot,index,active);
            R::DataCopy(output+batch*64U,slot,active);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
struct ZeroReceiverRange {
    uint32_t begin,tasks;
    __aicore__ constexpr ZeroReceiverRange(uint32_t total,uint32_t receiver)
        :begin(total*receiver/32U),tasks(total*(receiver+1U)/32U-begin) {}
};
// Keep the baseline eight-task probe and serial per-slot payload schedule.
template<class IO>
__aicore__ inline void CopyZeroReceiverPayloads(IO& io,uint32_t begin,uint32_t tasks) {
    io.InitPending(tasks);uint32_t remaining=tasks,issued=0U;
    while(remaining) {
        uint32_t waiting=0U;
        for(uint32_t batch=0U;batch<remaining;batch+=8U) {
            const uint32_t count=remaining-batch<8U?remaining-batch:8U;
            uint32_t ids[8],slots[8];
            for(uint32_t i=0U;i<count;++i) {ids[i]=io.Pending(batch+i);slots[i]=io.TaskSlot(ids[i]);}
            const uint64_t flags=io.Check(slots,count);
            for(uint32_t i=0U;i<count;++i) {
                if(((flags>>(8U*i))&255U)!=255U) {io.Retain(waiting++,ids[i]);continue;}
                const uint32_t slot=issued%8U;
                io.Acquire(slot);io.LoadTask(slots[i],slot);io.WaitLoad(slot);
                io.OutputRow(slot,begin+ids[i]);io.Record(slot);++issued;
            }
        }
        io.SwapPending();remaining=waiting;
    }
}
}
