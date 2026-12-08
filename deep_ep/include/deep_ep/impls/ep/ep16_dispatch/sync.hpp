// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// 本核数据搬运依赖和 epoch 生命周期；调用方持有 UB 与事件编号。
#pragma once
#include <kernel_operator.h>
namespace deep_ep::ep16_dispatch {
template <AscendC::HardEvent Event>
__aicore__ inline void Sync()
{
    const int32_t id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(Event));
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
}
constexpr uint32_t kVectorEpochBytes = 288U;
class VectorEpoch {
public:
    __aicore__ inline explicit VectorEpoch(const AscendC::LocalTensor<uint8_t>& storage) : w_(storage) {}
    __aicore__ inline void Begin(uint64_t address)
    {
        event_ = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        AscendC::GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), 32U);
        AscendC::DataCopyPad(w_, source, AscendC::DataCopyExtParams{1U, 32U, 0U, 0U, 0U},
                             AscendC::DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(event_);
    }
    __aicore__ inline void Prepare()
    {
        if (prepared_) return;
        // Wait位于Vector，不截断Scalar下发；MTE2事件与规划中的临时编号互不复用。
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(event_);
        auto* input = reinterpret_cast<__ubuf__ uint32_t*>(w_.GetPhyAddr());
        auto* output = reinterpret_cast<__ubuf__ uint32_t*>(Values().GetPhyAddr());
        __VEC_SCOPE__
        {
            namespace R = AscendC::Reg;
            R::RegTensor<uint32_t> zero, value, one;
            R::MaskReg wrapped;
            R::RegTensor<int32_t> indices;
            auto mask = R::CreateMask<uint32_t>();
            R::Duplicate(zero, 0U);
            R::DataCopyGather(value, input, zero, mask);
            R::Adds(value, value, 1U, mask);
            R::Compares<uint32_t, AscendC::CMPMODE::EQ>(wrapped, value, 0U, mask);
            R::Duplicate(one, 1U);
            R::Select(value, one, value, wrapped);
            R::Arange(indices, 0);
            R::DataCopyScatter(output, value, reinterpret_cast<R::RegTensor<uint32_t>&>(indices), mask);
        }
        AscendC::PipeBarrier<PIPE_V>();
        prepared_ = true;
    }
    __aicore__ inline void Copy(const AscendC::LocalTensor<uint32_t>& dst, uint32_t words)
    {
        Prepare();
        for (uint32_t i = 0U; i < words; i += 64U) {
            const uint32_t count = words - i < 64U ? words - i : 64U;
            AscendC::Adds(dst[i].ReinterpretCast<int32_t>(), Values().ReinterpretCast<int32_t>(), int32_t(0), count);
        }
    }
    __aicore__ inline void Match(const AscendC::LocalTensor<uint8_t>& mask, const AscendC::LocalTensor<uint32_t>& flags,
                                 uint32_t words)
    {
        Prepare();
        // 采样区只在本次比较内使用；向量差值为0等价于完整32位epoch相等，不读回标量。
        for (uint32_t i = 0U; i < words; i += 64U) {
            AscendC::Sub(flags[i].ReinterpretCast<int32_t>(), flags[i].ReinterpretCast<int32_t>(),
                         Values().ReinterpretCast<int32_t>(), 64U);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compares(mask, flags, uint32_t(0), AscendC::CMPMODE::EQ, words);
    }
    // This joins local Vector/MTE3 events only; it is not a core/rank barrier.
    __aicore__ inline void Join()
    {
        // 空任务也消费入口搬运；接到已有轮末MTE3_S，保证Vector完成后才释放编号/UB。
        Prepare();
        joinEvent_ = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(joinEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(joinEvent_);
    }
    __aicore__ inline AscendC::LocalTensor<uint32_t> Values() const
    {
        return w_[32U].ReinterpretCast<uint32_t>();
    }
    // 接收planning或中转首次扫描已V_S汇合，可提前归还入口通知；轮次模板仍留在UB。
    __aicore__ inline void ReleaseInput()
    {
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(event_);
    }
    __aicore__ inline void ReleaseJoin()
    {
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE3>(joinEvent_);
    }

private:
    AscendC::LocalTensor<uint8_t> w_;
    int32_t event_ = -1, joinEvent_ = -1;
    bool prepared_ = false;
};
__aicore__ inline void CopyInGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes,
                                bool zeroPad = false)
{
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
    AscendC::DataCopyPad(ub, gm, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U},
                         AscendC::DataCopyPadExtParams<uint8_t>{
                             zeroPad, 0U, static_cast<uint8_t>(zeroPad ? (32U - bytes % 32U) % 32U : 0U), 0U});
}

__aicore__ inline void ReadGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes,
                              bool zeroPad = false)
{
    Sync<AscendC::HardEvent::S_MTE2>();
    CopyInGm(address, ub, bytes, zeroPad);
    Sync<AscendC::HardEvent::MTE2_S>();
}

__aicore__ inline void CopyOutGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes)
{
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
    AscendC::DataCopyPad(gm, ub, AscendC::DataCopyExtParams{1U, bytes, 0U, 0U, 0U});
}

__aicore__ inline void WriteGm(uint64_t address, const AscendC::LocalTensor<uint8_t>& ub, uint32_t bytes)
{
    Sync<AscendC::HardEvent::S_MTE3>();
    CopyOutGm(address, ub, bytes);
    Sync<AscendC::HardEvent::MTE3_S>();
}

}  // namespace deep_ep::ep16_dispatch
