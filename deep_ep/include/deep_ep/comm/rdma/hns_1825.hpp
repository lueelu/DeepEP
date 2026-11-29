// Copyright (c) 2026, DeepEP contributors
#pragma once
#include "kernel_operator.h"
#include <deep_ep/comm/rdma/queue.hpp>

namespace deep_ep::rdma {
// HNS_1825 device memory operations. No SHMEM send/poll/quiet helper is used.
class Hns1825IO {
    __gm__ Storage* storage_;
    AscendC::LocalTensor<uint32_t> scratch_;
    uint32_t event_;
    bool valid_;

    template <AscendC::HardEvent event>
    __aicore__ inline void Sync() {
        AscendC::SetFlag<event>(event_);
        AscendC::WaitFlag<event>(event_);
    }
    __aicore__ inline void Flush(uint64_t address, uint32_t bytes) {
        const uint64_t end = address + bytes;
        for (uint64_t line = address & ~uint64_t(63U); line < end; line += 64U) {
            AscendC::GlobalTensor<uint8_t> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(line));
            AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                AscendC::DcciDst::CACHELINE_OUT>(gm);
        }
    }
    __aicore__ inline void CopyOut(uint64_t address, uint32_t offset, uint32_t bytes) {
        AscendC::GlobalTensor<uint32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(address));
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyExtParams copy{1U, bytes, 0U, 0U, 0U};
        AscendC::DataCopyPad(gm, scratch_[offset / 4U], copy);
        AscendC::PipeBarrier<PIPE_MTE3>();
        Sync<AscendC::HardEvent::MTE3_S>();
        Flush(address, bytes);
    }
    template <class T>
    __aicore__ inline T Load(uint64_t address) {
        Flush(address, sizeof(T));
        T value{};
        auto* words = reinterpret_cast<uint32_t*>(&value);
        auto* gm = reinterpret_cast<__gm__ uint32_t*>(address);
        for (uint32_t i = 0; i < sizeof(T) / 4U; ++i) words[i] = gm[i];
        return value;
    }
    template <class T>
    __aicore__ inline void Store(uint64_t address, const T& value) {
        auto* words = reinterpret_cast<const uint32_t*>(&value);
        auto* gm = reinterpret_cast<__gm__ uint32_t*>(address);
        for (uint32_t i = 0; i < sizeof(T) / 4U; ++i) gm[i] = words[i];
        Flush(address, sizeof(T));
    }

public:
    // scratch is private to this core/queue operation, 32B aligned, >=
    // kScratchBytes. Caller must retire any earlier use of the same event ID.
    __aicore__ inline Hns1825IO(__gm__ Storage* storage,
            AscendC::LocalTensor<uint8_t> scratch, uint32_t event = 7U)
        : storage_(storage), scratch_(scratch.ReinterpretCast<uint32_t>()), event_(event),
          valid_(storage && !(reinterpret_cast<uint64_t>(storage) & 63U) &&
                 scratch.GetSize() >= kScratchBytes &&
                 !(reinterpret_cast<uint64_t>(scratch.GetPhyAddr()) & 31U) && event < 8U) {}
    __aicore__ inline bool Valid() const { return valid_; }
    __aicore__ inline uint32_t Read32(uint64_t address) { return Load<uint32_t>(address); }
    __aicore__ inline State LoadState() { return Load<State>(reinterpret_cast<uint64_t>(&storage_->state)); }
    __aicore__ inline void SaveState(const State& value) {
        Store(reinterpret_cast<uint64_t>(&storage_->state), value);
    }
    __aicore__ inline PendingWrite LoadPending(uint64_t slot) {
        return Load<PendingWrite>(reinterpret_cast<uint64_t>(&storage_->pending[slot]));
    }
    __aicore__ inline void SavePending(uint64_t slot, const PendingWrite& value) {
        Store(reinterpret_cast<uint64_t>(&storage_->pending[slot]), value);
    }
    __aicore__ inline void SetWord(uint32_t offset, uint32_t value) { scratch_.SetValue(offset / 4U, value); }
    __aicore__ inline uint64_t Cycles() { return AscendC::GetSystemCycle(); }

    __aicore__ inline void PublishWqe(const QueueView& q, uint64_t first, uint32_t blocks) {
        const uint64_t next = first + blocks;
        const uint64_t stop = q.sq + (next & (q.sqDepth - 1U)) * 64U;
        *reinterpret_cast<__gm__ uint8_t*>(stop) = (next & q.sqDepth) ? 0x7fU : 0xffU;
        Flush(stop, 1U);
        // Publish continuation BBs first, including ring wrap. The leading
        // owner must not become valid while any continuation is incomplete.
        for (uint32_t n = blocks; n > 0U; --n) {
            const uint32_t b = n - 1U;
            CopyOut(q.sq + ((first + b) & (q.sqDepth - 1U)) * 64U, b * 64U, 64U);
        }
    }
    __aicore__ inline void Ring(const QueueView& q, uint64_t producer) {
        const uint32_t pi = uint32_t(producer);
        uint64_t address = q.sqDoorbell;
        if (q.piOnChip) address += uint64_t(pi & 255U) * 8U;
        else {
            SetWord(0U, BigEndian(pi));
            CopyOut(q.sqRecord, 0U, 4U);
        }
        Store(q.sqHead, pi);
        const uint64_t value = uint64_t(q.qpn) | (1ULL << 20U) |
            (uint64_t(q.cos) << 24U) | (21ULL << 27U) |
            (uint64_t((pi >> 8U) & 255U) << 32U) |
            (uint64_t(q.mtuShift) << 50U) | (uint64_t(q.sgidIndex) << 53U);
        Sync<AscendC::HardEvent::MTE3_S>();
        st_dev(value, reinterpret_cast<__gm__ uint64_t*>(address), 0);
    }
    __aicore__ inline Completion ReadCompletion(const QueueView& q, uint64_t consumer) {
        const uint64_t address = q.cq + (consumer & (q.cqDepth - 1U)) * q.cqeBytes;
        Flush(address, q.cqeBytes);
        AscendC::GlobalTensor<uint32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(address));
        AscendC::DataCopyExtParams copy{1U, q.cqeBytes, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<uint32_t> padding{false, 0U, 0U, 0U};
        auto cqe = scratch_[kMaxWqeBytes / 4U];
        AscendC::DataCopyPad(cqe, gm, copy, padding);
        Sync<AscendC::HardEvent::MTE2_S>();
        const uint32_t ownerQpn = cqe.GetValue(0U), op = (cqe.GetValue(1U) >> 27U) & 31U;
        const uint32_t last = cqe.GetValue(7U);
        const bool owner = (ownerQpn >> 31U) != 0U;
        return {op != 31U && owner == bool(consumer & q.cqDepth), op,
                last & 255U, ownerQpn & 0xfffffU, uint16_t(last >> 16U)};
    }
    __aicore__ inline void Acknowledge(const QueueView& q, const State& state) {
        SetWord(0U, BigEndian(uint32_t(state.cqConsumer) & 0xffffffU));
        CopyOut(q.cqRecord, 0U, 4U);
        Store(q.cqTail, uint32_t(state.cqConsumer));
        Store(q.sqTail, uint32_t(state.sqCompleted));
    }
};
} // namespace deep_ep::rdma
