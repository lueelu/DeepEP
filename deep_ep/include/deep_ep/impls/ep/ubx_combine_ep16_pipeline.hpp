// Two-slot transfer ownership for EP16 Combine C3. Call Init/Finish once and
// consume every Begin item in order; header validation stays with the caller.
#pragma once
#include <deep_ep/impls/ep/ubx_combine_ep16_io.hpp>

namespace deep_ep::ubx_combine_ep16 {

class RawReducePipeline {
public:
    __aicore__ inline RawReducePipeline(const AscendC::LocalTensor<uint8_t>& w, uint32_t off0, uint32_t off1)
        : w_(w) {offset_[0] = off0; offset_[1] = off1;}
    __aicore__ inline void Init() {
        for (uint32_t s = 0U; s < 2U; ++s) {
            readyS_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();
            readyV_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
            freeS_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::S_MTE2>();
            freeV_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        }
    }
    __aicore__ inline void Begin(uint64_t rawBase, uint32_t readyMask) {
        base_ = rawBase; count_ = 0U;
        for (uint32_t k = 0U; k < kTopK; ++k) if (readyMask & (1U << k)) key_[count_++] = k;
        for (uint32_t i = 0U; i < count_ && i < 2U; ++i) Issue(i);
    }
    __aicore__ inline uint32_t Count() const {return count_;}
    __aicore__ inline uint32_t Key(uint32_t index) const {return key_[index];}
    __aicore__ inline AscendC::LocalTensor<uint8_t> Wait(uint32_t index) {
        const uint32_t s = index & 1U;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(readyS_[s]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(readyV_[s]);
        return w_[offset_[s]];
    }
    __aicore__ inline void Retire(uint32_t index) {
        const uint32_t s = index & 1U;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(freeS_[s]);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(freeV_[s]);
        retired_ |= 1U << s;
        if (index + 2U < count_) Issue(index + 2U);
    }
    __aicore__ inline void Drain() {
        for (uint32_t s = 0U; s < 2U; ++s) Reclaim(s);
    }
    __aicore__ inline void Finish() {
        Drain();
        for (uint32_t s = 0U; s < 2U; ++s) {
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(readyS_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(readyV_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_MTE2>(freeS_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE2>(freeV_[s]);
        }
    }
private:
    __aicore__ inline void Reclaim(uint32_t s) {
        if (retired_ & (1U << s)) {
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(freeS_[s]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(freeV_[s]);
            retired_ &= ~(1U << s);
        }
    }
    __aicore__ inline void Issue(uint32_t index) {
        const uint32_t s = index & 1U;
        Reclaim(s);
        LoadStrippedRawPayload(base_ + uint64_t(key_[index]) * kRawWireBytes, w_[offset_[s]]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(readyS_[s]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(readyV_[s]);
    }
    AscendC::LocalTensor<uint8_t> w_;
    uint32_t offset_[2], key_[kTopK], count_ = 0U, retired_ = 0U;
    uint64_t base_ = 0U;
    int32_t readyS_[2], readyV_[2], freeS_[2], freeV_[2];
};

class RawRelayPipeline {
public:
    __aicore__ inline RawRelayPipeline(const AscendC::LocalTensor<uint8_t>& w, uint32_t off0, uint32_t off1)
        : w_(w) {offset_[0] = off0; offset_[1] = off1;}
    __aicore__ inline void Init() {
        for (uint32_t s = 0U; s < 2U; ++s) {
            readyS_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();
            readySend_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
            freeSend_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            freeS_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::S_MTE2>();
        }
    }
    __aicore__ inline void Begin(uint64_t rawBase, uint32_t readyMask) {
        base_ = rawBase; count_ = 0U;
        for (uint32_t k = 0U; k < kTopK; ++k) if (readyMask & (1U << k)) key_[count_++] = k;
        for (uint32_t i = 0U; i < count_ && i < 2U; ++i) Issue(i);
    }
    __aicore__ inline uint32_t Count() const {return count_;}
    __aicore__ inline uint32_t Key(uint32_t index) const {return key_[index];}
    __aicore__ inline AscendC::LocalTensor<uint8_t> Wait(uint32_t index) {
        const uint32_t s = index & 1U;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(readyS_[s]);
        return w_[offset_[s]];
    }
    __aicore__ inline void Forward(uint32_t index, uint64_t destination) {
        const uint32_t s = index & 1U;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(readySend_[s]);
        CopyOutGm(destination, w_[offset_[s]], kRawWireBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(freeSend_[s]);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(freeS_[s]);
        retired_ |= 1U << s;
        if (index + 2U < count_) Issue(index + 2U);
    }
    __aicore__ inline void Drain() {
        for (uint32_t s = 0U; s < 2U; ++s) Reclaim(s);
    }
    __aicore__ inline void Finish() {
        Drain();
        for (uint32_t s = 0U; s < 2U; ++s) {
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(readyS_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(readySend_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(freeSend_[s]);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_MTE2>(freeS_[s]);
        }
    }
private:
    __aicore__ inline void Reclaim(uint32_t s) {
        if (retired_ & (1U << s)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(freeSend_[s]);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(freeS_[s]);
            retired_ &= ~(1U << s);
        }
    }
    __aicore__ inline void Issue(uint32_t index) {
        const uint32_t s = index & 1U;
        Reclaim(s);
        CopyInGm(base_ + uint64_t(key_[index]) * kRawWireBytes, w_[offset_[s]], kRawWireBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(readyS_[s]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(readySend_[s]);
    }
    AscendC::LocalTensor<uint8_t> w_;
    uint32_t offset_[2], key_[kTopK], count_ = 0U, retired_ = 0U;
    uint64_t base_ = 0U;
    int32_t readyS_[2], readySend_[2], freeSend_[2], freeS_[2];
};

// scalarHeader=true for partial packets; false for output tensors with no
// Scalar-written header. The caller may fill both slots before either send retires.
template <bool scalarHeader>
class VectorSendPipeline {
public:
    __aicore__ inline VectorSendPipeline(const AscendC::LocalTensor<uint8_t>& w, uint32_t off0, uint32_t off1)
        : w_(w) {offset_[0] = off0; offset_[1] = off1;}
    __aicore__ inline void Init() {
        for (uint32_t s = 0U; s < 2U; ++s) {
            freeV_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
            if constexpr (scalarHeader) freeS_[s] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_S>();
        }
    }
    __aicore__ inline AscendC::LocalTensor<uint8_t> Acquire(uint32_t index) {
        const uint32_t s = index & 1U;
        Reclaim(s);
        return w_[offset_[s]];
    }
    __aicore__ inline void Send(uint32_t index, uint64_t address, uint32_t bytes) {
        u16::Sync<AscendC::HardEvent::V_MTE3>();
        if constexpr (scalarHeader) u16::Sync<AscendC::HardEvent::S_MTE3>();
        const uint32_t s = index & 1U;
        CopyOutGm(address, w_[offset_[s]], bytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(freeV_[s]);
        if constexpr (scalarHeader) AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(freeS_[s]);
        pending_ |= 1U << s;
    }
    __aicore__ inline void Finish() {
        for (uint32_t s = 0U; s < 2U; ++s) {
            Reclaim(s);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_V>(freeV_[s]);
            if constexpr (scalarHeader) GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_S>(freeS_[s]);
        }
    }
private:
    __aicore__ inline void Reclaim(uint32_t s) {
        if (pending_ & (1U << s)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(freeV_[s]);
            if constexpr (scalarHeader) AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(freeS_[s]);
            pending_ &= ~(1U << s);
        }
    }
    AscendC::LocalTensor<uint8_t> w_;
    uint32_t offset_[2], pending_ = 0U;
    int32_t freeV_[2], freeS_[2];
};

}  // namespace deep_ep::ubx_combine_ep16
