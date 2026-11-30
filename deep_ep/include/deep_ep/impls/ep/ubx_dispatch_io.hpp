// Copyright (c) 2026, Lu Lu
// MTE adapters ported from TileXR dispatch-release/kernel/dispatch.cpp@443c0696.
// Original slot/event pipelines; SHMEM addresses and LL Tensor writes adapted.
#pragma once
#include <deep_ep/impls/ep/ubx_native/sync.hpp>
#include <deep_ep/impls/ep/ubx_native/vector_sender_plan.h>
#include <deep_ep/impls/ep/ubx_native/vector_local_plan.h>
#include <deep_ep/impls/ep/ubx_native/vector_send_addresses.h>
#include <deep_ep/impls/ep/ubx_native/local_sender_engine.h>
#include <deep_ep/impls/ep/ubx_native/relay_engine.h>
#include <deep_ep/impls/ep/ubx_native/receiver_engine.h>
namespace deep_ep::ubx_dispatch {
namespace u = deep_ep::ubx_native;
__aicore__ inline void CopyInGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes, bool zeroPad=false) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
    AscendC::DataCopyPad(ub, gm, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U},
        AscendC::DataCopyPadExtParams<uint8_t>{zeroPad, 0U,
            static_cast<uint8_t>(zeroPad ? (32U-bytes%32U)%32U : 0U), 0U});
}
__aicore__ inline void ReadGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes, bool zeroPad=false) {
    u::Sync<AscendC::HardEvent::S_MTE2>();
    CopyInGm(address,ub,bytes,zeroPad);
    u::Sync<AscendC::HardEvent::MTE2_S>();
}
__aicore__ inline void ReadGmVector(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    // 目标UB的旧Vector使用由调用方V_MTE2保护；不存在Scalar写入待发布的数据。
    CopyInGm(address,ub,bytes);
    u::Sync<AscendC::HardEvent::MTE2_V>();
}
__aicore__ inline void CopyOutGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
    AscendC::DataCopyPad(gm, ub, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U});
}
__aicore__ inline void WriteGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes) {
    u::Sync<AscendC::HardEvent::S_MTE3>();
    CopyOutGm(address,ub,bytes);
    u::Sync<AscendC::HardEvent::MTE3_S>();
}
struct LocalSenderIo {
    AscendC::LocalTensor<uint8_t> workspace;
    AscendC::LocalTensor<uint8_t> tokens;
    const deep_ep::ubx::BankLayout* mem;
    u::VectorEpoch* epoch; // 每核用本轮 epoch 初始化发送槽。
    int32_t addressEvent=-1;
    int32_t reuse[u::kLocalBatchTokens]={},initReady[u::kLocalBatchTokens]={},loadReady[u::kLocalBatchTokens]={};
    uint32_t pending=0U;
    __aicore__ inline void BeginTokens() {
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot) {
            reuse[slot]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            initReady[slot]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
            loadReady[slot]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
        }
    }
    __aicore__ inline uint32_t PlanLocal(uint32_t bs, uint32_t rank, uint32_t core) {
        return u::BuildLocalTaskPlan(bs, rank, core, workspace);
    }
    __aicore__ inline void PlanAddresses(uint32_t count,uint32_t rank,uint32_t bs) {
        u::Sync<AscendC::HardEvent::S_V>();
        u::BuildLocalSendAddresses(workspace,count,rank,bs);
        // 地址计算后立即通知，不把后续token初始化纳入Scalar等待；空任务不发送事件。
        if(count!=0U) {
            addressEvent=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_S>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(addressEvent);
        }
    }
    __aicore__ inline void AddressesReady() {
        // 首次读取描述前消费通知，Scalar已确认完成后才归还独占编号。
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(addressEvent);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_S>(addressEvent);
    }
    __aicore__ inline void Acquire(uint32_t slot) {
        // 首次初始化后只由MTE2覆盖payload；本槽最后一份输出完成后才允许搬入。
        if(pending&(1U<<slot)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
            pending&=~(1U<<slot);
        }
    }
    __aicore__ inline void Record(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);pending|=1U<<slot;
    }
    __aicore__ inline void ReleaseTokenInitEvents() {
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot)
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(initReady[slot]);
    }
    __aicore__ inline void FinishTokenLoads() {
        // 确认MTE2已消费全部初始化通知，腾出V_MTE2编号供路由轮询。
        u::Sync<AscendC::HardEvent::MTE2_S>();
        ReleaseTokenInitEvents();
    }
    __aicore__ inline void FinishTokenWrites() {
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot)
            if(pending&(1U<<slot)) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
        // MTE2消费完回执后，复用已被MTE3消费的通知0接回MTE3，不申请第9个同方向编号。
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[0]);
        u::Sync<AscendC::HardEvent::MTE3_S>();
        for(uint32_t slot=0U;slot<u::kLocalBatchTokens;++slot) {
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
        }
    }
    __aicore__ inline uint32_t Load32(uint32_t offset) const {
        return workspace[offset].ReinterpretCast<uint32_t>().GetValue(0U);
    }
    __aicore__ inline uint64_t Load64(uint32_t offset) const {
        return workspace[offset].ReinterpretCast<uint64_t>().GetValue(0U);
    }
    __aicore__ inline void Store32(uint32_t offset, uint32_t value) {
        workspace[offset].ReinterpretCast<uint32_t>().SetValue(0U, value);
    }
    __aicore__ inline void Read(uint64_t address, uint32_t offset, uint32_t bytes) {
        ReadGm(address, workspace[offset], bytes);
    }
    __aicore__ inline void ReadVector(uint64_t address, uint32_t offset, uint32_t bytes) {
        ReadGmVector(address, workspace[offset], bytes);
        if (offset == u::kLocalPeerBases) {
            u::Sync<AscendC::HardEvent::V_S>();
            const auto peers = workspace[offset].ReinterpretCast<uint64_t>();
            for (uint32_t p = 0; p < 16U; ++p) peers.SetValue(p, peers.GetValue(p) + mem->recv);
            u::Sync<AscendC::HardEvent::S_V>();
        }
    }
    __aicore__ inline void InitializeToken(uint32_t offset) {
        const auto token=tokens[offset-u::kLocalTokenOffset];
        // 每轮每槽只初始化一次：尾部96 B保持零、Flag保持本轮epoch；有效数据全部由MTE2覆盖。
        AscendC::Duplicate(token[u::kFlagOffset - u::kZeroPaddingBytes].ReinterpretCast<uint32_t>(),
            0U, u::kZeroPaddingBytes / 4U);
        for (uint32_t fragment = 0U; fragment < u::kLocalFragments; ++fragment) {
            u::CopyEpoch(token[u::LocalFragmentFlagOffset(fragment)].ReinterpretCast<uint32_t>(),
                u::kFlagBytes / 4U,UINT32_MAX,epoch);
        }
    }
    __aicore__ inline void TokenInitReady(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(initReady[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(initReady[slot]);
    }
    __aicore__ inline void ReadTokenBlocks(uint64_t address, uint32_t offset,
        uint16_t blocks, uint32_t bytes, uint32_t dstStride, uint8_t rightPadding) {
        AscendC::GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), uint32_t(blocks) * bytes);
        // GM连续、UB步长单位32 B；padding仅写UB，不扩大GM读取范围，不在每条搬运后等待。
        AscendC::DataCopyPad(tokens[offset-u::kLocalTokenOffset], source,
            AscendC::DataCopyExtParams{blocks, bytes, 0U, dstStride, 0U},
            AscendC::DataCopyPadExtParams<uint8_t>{rightPadding != 0U, 0U, rightPadding, 0U});
    }
    __aicore__ inline void TokenLoaded(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
    __aicore__ inline void WaitLoad(uint32_t slot) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loadReady[slot]);
    }
    __aicore__ inline void Write(uint64_t address, uint32_t offset, uint32_t bytes) {
        WriteGm(address, workspace[offset], bytes);
    }
    template <class Trace>
    __aicore__ inline void Issue(uint64_t address, uint32_t offset, uint32_t bytes,
        Trace&, uint32_t, uint32_t, uint32_t) {
        AscendC::GlobalTensor<uint8_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
        // payload只由Vector/MTE2写入，逐槽MTE2_MTE3已保护源，不逐片重发S_MTE3。
        // 引擎统一记录地址计算及本次提交；不再为不存在的逐片同步产生空窗口。
        AscendC::DataCopyPad(target, tokens[offset-u::kLocalTokenOffset], AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U});
    }
};
__aicore__ inline void CopyRouteIn(uint64_t address,const AscendC::LocalTensor<uint8_t>& ub,uint32_t bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),bytes);
    AscendC::DataCopy(ub,gm,bytes);
}
// 每个寄存器读入 64 对 uint16 专家 ID，拆成规划使用的 uint32 路由。
__aicore__ inline void ReadRdmaRoute(uint64_t address, uint32_t bs,
    const AscendC::LocalTensor<uint8_t>& compact,const AscendC::LocalTensor<uint8_t>& expanded) {
    CopyRouteIn(address,compact,u::RdmaRouteBytes(bs));
    u::Sync<AscendC::HardEvent::MTE2_V>();
    constexpr uint32_t packedWords=64U;
    const uint16_t blocks=uint16_t(u::RdmaRouteBytes(bs)/(packedWords*sizeof(uint32_t)));
    auto* input=reinterpret_cast<__ubuf__ uint32_t*>(compact.GetPhyAddr());
    auto* output=reinterpret_cast<__ubuf__ uint32_t*>(expanded.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R=AscendC::Reg;
        R::RegTensor<int32_t> lanes;
        R::RegTensor<uint32_t> even,odd,packed,lower,upper,mask,invalid;
        auto all=R::CreateMask<uint32_t>();
        R::Arange(lanes,0);
        R::ShiftLefts(even,reinterpret_cast<R::RegTensor<uint32_t>&>(lanes),int16_t(1),all);
        R::Adds(odd,even,1U,all);
        R::Duplicate(mask,uint32_t(u::kInvalidRdmaExpert));
        R::Duplicate(invalid,uint32_t(UINT32_MAX));
        for(uint16_t block=0U;block<blocks;++block) {
            R::MaskReg lowerInvalid,upperInvalid;
            R::DataCopy(packed,input+block*packedWords);
            R::And(lower,packed,mask,all);
            R::ShiftRights(upper,packed,int16_t(16),all);
            R::Compare<uint32_t,AscendC::CMPMODE::EQ>(lowerInvalid,lower,mask,all);
            R::Compare<uint32_t,AscendC::CMPMODE::EQ>(upperInvalid,upper,mask,all);
            R::Select(lower,invalid,lower,lowerInvalid);
            R::Select(upper,invalid,upper,upperInvalid);
            R::DataCopyScatter(output+block*packedWords*2U,lower,even,all);
            R::DataCopyScatter(output+block*packedWords*2U,upper,odd,all);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}
// 仅写路由协议的32 B轮次槽；准备完成、排空及doorbell顺序由原调用方管理。
__aicore__ inline void CopyRouteOut(uint64_t address,const AscendC::LocalTensor<uint8_t>& ub,uint32_t bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),bytes);
    AscendC::DataCopy(gm,ub,bytes);
}
// 仅检测一个32 B入站尾Flag，不再保留512 B核间到达通知轮询。
// 每次失败都重走采样、Vector比较和V_S读回；首轮回读可确认前序本地路由预取已完成。
template<class Trace=u::NoSenderProfile>
__aicore__ inline void WaitRouteFlag(uint64_t address,
    const AscendC::LocalTensor<uint8_t>& scratch,u::VectorEpoch& epoch,
    Trace trace={},uint32_t firstSampleEvent=0U) {
    // 32 B含8个epoch字；补齐至一个256 B比较块，额外lane只初始化一次。
    constexpr uint32_t words=64U;
    const auto values=scratch.ReinterpretCast<uint32_t>();
    const auto expected=epoch.Values();
    epoch.Copy(values,words);
    for(;;) {
        // V_MTE2保护采样区复用，MTE2_V保护本次Vector读取；这些依赖在消费流水执行。
        // Flag搬入仍排在本核的一份本地路由预取之后。
        u::Sync<AscendC::HardEvent::V_MTE2>();
        CopyRouteIn(address,scratch,32U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        // 直接比较两个uint32张量，省去Sub及其后的PIPE_V；采样值保持不变。
        AscendC::Compare(scratch[512U],values,expected,AscendC::CMPMODE::EQ,words);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t ready=0U;
        AscendC::GatherMask(scratch[768U].ReinterpretCast<uint32_t>(),values,
            scratch[512U].ReinterpretCast<uint32_t>(),true,words,
            AscendC::GatherMaskParams{1U,1U,8U,0U},ready);
        // 这里Scalar等待Vector结果：前置MTE2和Vector链都完成后才能判断是否重试。
        u::Sync<AscendC::HardEvent::V_S>();
        // 不增加同步：首轮现有V_S还包含一次Flag采样/比较，只能作为本地预取完成上界。
        if(firstSampleEvent) {trace.Mark(firstSampleEvent);firstSampleEvent=0U;}
        if(ready==words) return;
    }
}
// 机内复制使用与token相同的512 B片内可见性协议。
__aicore__ inline void CopyLocalRouteBlocks(uint64_t address,const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t count,uint32_t bytes,uint32_t gmGap,uint32_t ubGap) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),(count-1U)*(bytes+gmGap)+bytes);
    AscendC::DataCopyPad(ub,gm,AscendC::DataCopyExtParams{uint16_t(count),bytes,gmGap,ubGap,0U},
        AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
}
template<class Trace>
__aicore__ inline void PublishLocalRoute(uint64_t input,uint64_t target,uint32_t bs,
    const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace trace) {
    trace.Mark(u::profile::LocalRoutePublishBegin);
    const uint32_t count=u::LocalRouteFragmentCount(bs),tail=u::LocalRouteTailBytes(bs);
    const uint32_t last=(count-1U)*u::kLocalRouteFragmentBytes;
    CopyLocalRouteBlocks(input,w,count-1U,u::kLocalRouteFragmentDataBytes,0U,1U);
    CopyRouteIn(input+(count-1U)*u::kLocalRouteFragmentDataBytes,w[last],tail);
    u::Sync<AscendC::HardEvent::MTE2_V>();
    AscendC::Duplicate(w[last+tail].ReinterpretCast<uint32_t>(),uint32_t(0),
        (u::kLocalRouteFragmentDataBytes-tail)/4U);
    AscendC::PipeBarrier<PIPE_V>();
    for(uint32_t fragment=0U;fragment<count;++fragment)
        epoch.Copy(w[fragment*u::kLocalRouteFragmentBytes+u::kLocalRouteFragmentDataBytes]
            .ReinterpretCast<uint32_t>(),8U);
    u::Sync<AscendC::HardEvent::V_MTE3>();
    CopyRouteOut(target,w,u::LocalRouteCopySlotBytes(bs));
    u::Sync<AscendC::HardEvent::MTE3_S>();
    trace.Mark(u::profile::LocalRoutePublishEnd);
}
__aicore__ inline void WaitLocalRoute(uint64_t slot,uint32_t count,
    const AscendC::LocalTensor<uint8_t>& scratch,u::VectorEpoch& epoch) {
    const uint32_t words=count*8U,lanes=(words+63U)&~63U;
    const auto flags=scratch.ReinterpretCast<uint32_t>();
    const auto mask=scratch[512U];
    AscendC::Duplicate(flags,uint32_t(0),lanes);
    for(;;) {
        u::Sync<AscendC::HardEvent::V_MTE2>();
        CopyLocalRouteBlocks(slot+u::kLocalRouteFragmentDataBytes,scratch,count,32U,
            u::kLocalRouteFragmentDataBytes,0U);
        u::Sync<AscendC::HardEvent::MTE2_V>();
        u::MatchEpoch(mask,flags,lanes,UINT32_MAX,&epoch);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t ready=0U;
        AscendC::GatherMask(scratch[768U].ReinterpretCast<uint32_t>(),flags,
            mask.ReinterpretCast<uint32_t>(),true,words,AscendC::GatherMaskParams{1U,1U,8U,0U},ready);
        u::Sync<AscendC::HardEvent::V_S>();
        if(ready==words) return;
    }
}
template<class Trace>
__aicore__ inline void ReadLocalRoute(uint64_t original,uint64_t incoming,uint32_t bs,uint32_t lane,
    uint32_t sourceLane,const AscendC::LocalTensor<uint8_t>& w,u::VectorEpoch& epoch,Trace trace) {
    trace.Mark(u::profile::LocalRouteReceiveBegin);
    epoch.Prepare();
    if(sourceLane==lane) {
        CopyRouteIn(original,w,u::LocalRouteBytes(bs));
    } else {
        const uint64_t slot=incoming+uint64_t(sourceLane)*u::LocalRouteCopySlotBytes(bs);
        const uint32_t count=u::LocalRouteFragmentCount(bs);
        WaitLocalRoute(slot,count,w,epoch);
        CopyLocalRouteBlocks(slot,w,count-1U,u::kLocalRouteFragmentDataBytes,32U,0U);
        CopyRouteIn(slot+uint64_t(count-1U)*u::kLocalRouteFragmentBytes,
            w[(count-1U)*u::kLocalRouteFragmentDataBytes],u::LocalRouteTailBytes(bs));
    }
    u::Sync<AscendC::HardEvent::MTE2_V>();
    u::Sync<AscendC::HardEvent::V_S>();
    trace.Mark(u::profile::LocalRouteReceiveEnd,sourceLane);
}
struct RelayDeviceIo {
    AscendC::LocalTensor<uint8_t> workspace;
    AscendC::TPipe* pipe;
    const deep_ep::ubx::BankLayout* mem;
    int32_t ids[u::kRelaySlots] = {},loadReady[u::kRelaySlots] = {};
    bool pending[u::kRelaySlots] = {};
    int32_t tailReady=-1,tailConsumed=-1;
    bool tokensBegun=false,tailPending=false;
    __aicore__ inline void Init() {
        for (uint32_t g = 0U; g < u::kRelaySlots; ++g) {
            ids[g] = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        }
        tailReady=pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        tailConsumed=pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
    }
    __aicore__ inline void BeginTokens() {
        for(uint32_t slot=0U;slot<u::kRelaySlots;++slot)
            loadReady[slot]=pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        tokensBegun=true;
    }
    __aicore__ inline void SampleToVector() {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loadReady[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loadReady[0]);
    }
    __aicore__ inline uint64_t Now() const { return AscendC::GetSystemCycle(); }
    __aicore__ inline void Read(uint64_t address, uint32_t offset, uint32_t bytes) {
        ReadGm(address, workspace[offset], bytes);
    }
    __aicore__ inline void ReadVector(uint64_t address, uint32_t offset, uint32_t bytes) {
        ReadGmVector(address, workspace[offset], bytes);
        if (offset == u::kRelayPeerOffset) {
            u::Sync<AscendC::HardEvent::V_S>();
            const auto peers = workspace[offset].ReinterpretCast<uint64_t>();
            for (uint32_t p = 0; p < 16U; ++p) peers.SetValue(p, peers.GetValue(p) + mem->recv);
            u::Sync<AscendC::HardEvent::S_V>();
        }
    }
    __aicore__ inline void ScalarToVector() { u::Sync<AscendC::HardEvent::S_V>(); }
    __aicore__ inline void VectorToScalar() { u::Sync<AscendC::HardEvent::V_S>(); }
    __aicore__ inline void VectorToMte2() { u::Sync<AscendC::HardEvent::V_MTE2>(); }
    __aicore__ inline void Mte2ToVector() { u::Sync<AscendC::HardEvent::MTE2_V>(); }
    __aicore__ inline void BeforeTail() {
        if(tailPending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(tailConsumed);tailPending=false;
        }
    }
    __aicore__ inline void VectorToMte3() {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tailReady);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tailReady);
        // 回执只确认ready已消费，放在搬运前；下一槽Vector无需等待当前MTE3完成。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(tailConsumed);tailPending=true;
    }
    __aicore__ inline void CopyIn(uint64_t address, uint32_t offset, uint32_t bytes) {
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
        AscendC::DataCopyPad(workspace[offset], gm, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    }
    __aicore__ inline void Acquire(uint32_t slot) {
        if(pending[slot]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ids[slot]);pending[slot]=false;
        }
    }
    template<uint32_t Token>
    __aicore__ inline void LoadDouble(uint64_t packet, uint32_t offset) {
        constexpr uint32_t hidden = Token * u::kHiddenBytes;
        constexpr uint32_t scales = 2U * u::kHiddenBytes + Token * u::kPaddedScaleBytes;
        constexpr uint32_t weights = 2U * (u::kHiddenBytes + u::kPaddedScaleBytes) + Token * u::kWeightBytes;
        constexpr uint32_t hiddenTail = u::kHiddenBytes - 7U * u::kFragmentPayloadBytes;
        constexpr uint32_t ubTail = 7U * u::kFragmentBytes;
        LoadFirstFragments(packet + hidden, offset);
        CopyInGm(packet + hidden + 7U * u::kFragmentPayloadBytes, workspace[offset + ubTail], hiddenTail);
        CopyInGm(packet + scales, workspace[offset + ubTail + hiddenTail], u::kPaddedScaleBytes);
        CopyInGm(packet + weights, workspace[offset + ubTail + hiddenTail + u::kPaddedScaleBytes], u::kWeightBytes);
    }
    __aicore__ inline void LoadFirstFragments(uint64_t address, uint32_t offset) {
        constexpr uint32_t bytes = 7U * u::kFragmentPayloadBytes;
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
        AscendC::DataCopyPad(workspace[offset], gm,
            AscendC::DataCopyExtParams{7U, u::kFragmentPayloadBytes, 0U, 1U, 0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    }
    __aicore__ inline void Load(uint64_t packet, uint32_t offset, uint32_t slot, uint32_t kind) {
        switch (kind) {
            case u::kRelayDoubleFirst: LoadDouble<0U>(packet, offset); break;
            case u::kRelayDoubleSecond: LoadDouble<1U>(packet, offset); break;
            default:
                constexpr uint32_t firstBytes = 7U * u::kFragmentPayloadBytes;
                LoadFirstFragments(packet, offset);
                CopyInGm(packet + firstBytes, workspace[offset + 7U * u::kFragmentBytes],
                    u::kPayloadBytes - firstBytes);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loadReady[slot]);
    }
    __aicore__ inline void WaitLoad(uint32_t slot) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loadReady[slot]);
    }
    __aicore__ inline void Issue(uint64_t address, uint32_t offset) {
        AscendC::GlobalTensor<uint8_t> gm;
        // Vector已补齐全部片Flag；一次提交连续4096 B，源槽仍由原MTE3复用事件保护。
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), u::kSlotBytes);
        AscendC::DataCopyPad(gm, workspace[offset], AscendC::DataCopyExtParams{1U, u::kSlotBytes, 0U, 0U, 0U});
    }
    __aicore__ inline void Record(uint32_t slot) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ids[slot]); pending[slot] = true;
    }
    __aicore__ inline void Armed(uint64_t address, uint32_t core, uint32_t value) {
        if (address == 0U) { return; }
        workspace[u::kRelaySummaryOffset].ReinterpretCast<uint32_t>().SetValue(0U, value);
        WriteGm(address + uint64_t(core) * 32U, workspace[u::kRelaySummaryOffset], 32U);
    }
    __aicore__ inline void Flush() { u::Sync<AscendC::HardEvent::MTE3_S>(); }
    __aicore__ inline void Finish() {
        BeforeTail();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tailReady);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tailReady);
        for(uint32_t slot=0U;slot<u::kRelaySlots;++slot)
            if(pending[slot]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ids[slot]);
        u::Sync<AscendC::HardEvent::MTE2_MTE3>();
        Flush(); // Scalar仅在轮末确认最终搬运完成，也覆盖不足8项的尾部。
        for(uint32_t slot=0U;slot<u::kRelaySlots;++slot) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(ids[slot]);
            if(tokensBegun) pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(loadReady[slot]);
        }
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(tailReady);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(tailConsumed);
    }
};
struct ReceiverDeviceIo {
    AscendC::LocalTensor<uint8_t> workspace;
    AscendC::TPipe* pipe;
    const DispatchContext* ctx;
    const deep_ep::ubx::BankLayout* mem;
    // 四组各自持有搬出完成事件；八个输入通知按实际token轮转，以旧token搬出完成保护复用。
    int32_t ids[u::kReceiverGroups]={};uint32_t pending=0U;
    int32_t tailReady=-1,tailConsumed=-1;bool tailPending=false;
    int32_t loadReady[u::kReceiverLoadChannels]={};
    uint32_t loadOwner[u::kReceiverLoadChannels]={};
    bool llCountsPending=false;
    __aicore__ inline void Init() {
        for(uint32_t group=0U;group<u::kReceiverGroups;++group)
            ids[group]=pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        tailReady=pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        tailConsumed=pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
    }
    __aicore__ inline void BeginTokens() {
        for(uint32_t channel=0U;channel<u::kReceiverLoadChannels;++channel) {
            loadReady[channel]=pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
            loadOwner[channel]=u::kReceiverGroups;
        }
    }
    __aicore__ inline void SampleToVector() {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loadReady[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loadReady[0]);
    }
    __aicore__ inline void ScalarToVector() { u::Sync<AscendC::HardEvent::S_V>(); }
    __aicore__ inline void VectorToScalar() { u::Sync<AscendC::HardEvent::V_S>(); }
    __aicore__ inline void VectorToMte2() { u::Sync<AscendC::HardEvent::V_MTE2>(); }
    __aicore__ inline void VectorToMte3() { u::Sync<AscendC::HardEvent::V_MTE3>(); }
    __aicore__ inline void Mte2ToVector() { u::Sync<AscendC::HardEvent::MTE2_V>(); }
    __aicore__ inline void Read(uint64_t address,uint32_t offset,uint32_t bytes) { ReadGm(address,workspace[offset],bytes); }
    __aicore__ inline void ReadVector(uint64_t address,uint32_t offset,uint32_t bytes) { ReadGmVector(address,workspace[offset],bytes); }
    __aicore__ inline void Write(uint64_t address,uint32_t offset,uint32_t bytes) {
        if (address == uint64_t(ctx->view.local_ptr()) + mem->descriptor) {
            // Product statistics are not consumed by the receiver pipeline.
            llCountsPending=true;
            return;
        }
        WriteGm(address,workspace[offset],bytes);
        if (llCountsPending && address == uint64_t(ctx->view.local_ptr()) +
                mem->plan + u::kDenseGlobalReady) {
            // WriteGm drains MTE3: all receiver bases and GlobalReady are visible
            // before the Scalar conversion. This core has not begun payload IO;
            // its conversion scratch remains disjoint from the live directory.
            llCountsPending=false;
            EmitLlCounts();
        }
    }
    // Convert the original vector planner's counts/exclusive prefixes to LL's
    // inclusive expert/source prefix. No independent Count exchange or plan.
    __aicore__ inline void EmitLlCounts() {
        constexpr uint32_t countsOffset=16384U, prefixOffset=17408U, basesOffset=18432U;
        constexpr uint32_t outputOffset=24576U, totalsOffset=26624U;
        const auto counts=workspace[countsOffset].ReinterpretCast<uint32_t>();
        const auto prefix=workspace[prefixOffset].ReinterpretCast<uint32_t>();
        const auto bases=workspace[basesOffset].ReinterpretCast<uint32_t>();
        const auto output=workspace[outputOffset].ReinterpretCast<uint32_t>();
        const auto totals=workspace[totalsOffset].ReinterpretCast<int64_t>();
        for(uint32_t e=0U;e<12U;++e) totals.SetValue(e,0);
        const uint64_t plan=uint64_t(ctx->view.local_ptr())+mem->plan;
        for(uint32_t group=0U;group<2U;++group) {
            const uint64_t part=plan+32U+group*u::kDenseGroupPlanBytes;
            ReadGm(part,workspace[countsOffset],u::kDenseCountBytes);
            ReadGm(part+u::kDensePrefixes,workspace[prefixOffset],u::kDensePrefixBytes);
            ReadGm(plan+u::kDenseGroupBases+group*u::kDenseGroupBasesBytes,
                workspace[basesOffset],u::kDenseGroupBasesBytes);
            for(uint32_t e=0U;e<12U;++e) for(uint32_t lane=0U;lane<16U;++lane) {
                const uint32_t n=counts.GetValue(lane*16U+e);
                output.SetValue(e*32U+group*16U+lane,bases.GetValue(e)+prefix.GetValue(lane*16U+e)+n);
                totals.SetValue(e,totals.GetValue(e)+n);
            }
        }
        WriteGm(uint64_t(ctx->send_counts),workspace[outputOffset],384U*4U);
        WriteGm(uint64_t(ctx->expert_token_nums),workspace[totalsOffset],12U*8U);
    }
    __aicore__ inline void Sample(uint64_t address,uint32_t offset) {
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address+480U),4096U-480U);
        AscendC::DataCopyPad(workspace[offset],gm,AscendC::DataCopyExtParams{8U,32U,480U,0U,0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
    }
    __aicore__ inline void Acquire(uint32_t group) {
        const uint32_t bit=1U<<group;
        // 覆盖UB组或复用其输入事件前等待本组搬出；其他组不排空，短批也按整组回收。
        if(pending&bit) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);pending&=~bit;
            // 同批最多四个通知一次释放；清除归属，避免后续token重复等待或误等新一代组。
            for(uint32_t channel=0U;channel<u::kReceiverLoadChannels;++channel)
                if(loadOwner[channel]==group) loadOwner[channel]=u::kReceiverGroups;
        }
    }
    __aicore__ inline void Load(uint64_t address,uint32_t offset,uint32_t channel) {
        // 第九条复用第一条通知前，MTE2等待其所属批搬出；短批同样按事件实际归属等待。
        if(loadOwner[channel]<u::kReceiverGroups) Acquire(loadOwner[channel]);
        loadOwner[channel]=offset/(u::kReceiverBatchRows*u::kSlotBytes);
        AscendC::GlobalTensor<uint8_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),4096U);
        // 固定TileXR的输入模式：每512 B读480 B，UB紧排3840 B并保留weights[8]。
        AscendC::DataCopyPad(workspace[offset],gm,AscendC::DataCopyExtParams{8U,480U,32U,0U,0U},
            AscendC::DataCopyPadExtParams<uint8_t>{false,0U,0U,0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loadReady[channel]);
    }
    __aicore__ inline void WaitLoad(uint32_t channel) {
        // 等待指令发往Vector流水；同一token的尾字段随后计算，不等凑齐四条搬入。
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loadReady[channel]);
    }
    __aicore__ inline void BeforeTail() {
        if(tailPending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(tailConsumed);tailPending=false;
        }
    }
    __aicore__ inline void BeginOutput() {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tailReady);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tailReady);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(tailConsumed);tailPending=true;
    }
    __aicore__ inline void CopyOutput(uint64_t address,uint32_t offset,uint32_t rows) {
        AscendC::GlobalTensor<uint8_t> gm;
        const uint32_t bytes=rows*u::kReceiverRowBytes;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address),bytes);
        AscendC::DataCopy(gm,workspace[offset],bytes);
    }
    __aicore__ inline void Output(uint64_t address,uint32_t offset,uint32_t rows) {
        BeginOutput();
        CopyOutput(address,offset,rows);
    }
    __aicore__ inline void OutputDense(uint64_t,uint32_t offset,uint32_t count,const uint32_t* rows) {
        BeginOutput();
        for(uint32_t i=0U;i<count;++i) {
            const auto token=workspace[offset+i*u::kSlotBytes];
            CopyOutGm(uint64_t(ctx->expand_x)+uint64_t(rows[i])*u::kHiddenBytes,token,u::kHiddenBytes);
            CopyOutGm(uint64_t(ctx->dynamic_scales)+uint64_t(rows[i])*u::kScaleBytes,
                token[u::kHiddenBytes],u::kScaleBytes);
        }
    }
    __aicore__ inline void Record(uint32_t group) {
        // 完成通知位于整组DMA之后，下一次覆盖组中任意槽前消费。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);pending|=1U<<group;
    }
    __aicore__ inline void Flush() { u::Sync<AscendC::HardEvent::MTE3_S>(); }
    __aicore__ inline void Finish() {
        if(tailPending) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(tailConsumed);tailPending=false;
            // 最后一条回执先由Vector消费，再连接到MTE3排空，随后才能归还编号。
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tailReady);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tailReady);
        }
        for(uint32_t group=0U;group<u::kReceiverGroups;++group)
            if(pending&(1U<<group)) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ids[group]);
        // 全部组完成经MTE2连接到MTE3_S；组DMA完成也保证其输入通知已被Vector消费。
        u::Sync<AscendC::HardEvent::MTE2_MTE3>();
        Flush();pending=0U;
        for(uint32_t group=0U;group<u::kReceiverGroups;++group)
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(ids[group]);
        for(uint32_t channel=0U;channel<u::kReceiverLoadChannels;++channel) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(loadReady[channel]);
        }
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(tailConsumed);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(tailReady);
    }
};

} // namespace deep_ep::ubx_dispatch
