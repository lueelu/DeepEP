// Copyright (c) 2026, DeepEP contributors
#pragma once
#include <deep_ep/comm/rdma/types.hpp>

namespace deep_ep::rdma {
// IO owns only memory/cache/event operations. Queue implements the same wire
// encoder and accounting on device and in the CPU protocol tests.
template <class IO>
class Queue {
    QueueView view_;
    IO& io_;
    State state_{};
    bool opened_ = false;

    __aicore__ inline Status Fail(Status error, uint32_t syndrome = 0U) {
        state_.error = uint32_t(error);
        state_.syndrome = syndrome;
        io_.SaveState(state_);
        return error;
    }
    __aicore__ inline Status CheckOwner() {
        if (!opened_) return Status::InvalidArgument;
        if (state_.error) return Status::Poisoned;
        if (io_.Read32(view_.sqHead) != uint32_t(state_.sqProducer) ||
            io_.Read32(view_.sqTail) != uint32_t(state_.sqCompleted) ||
            io_.Read32(view_.cqTail) != uint32_t(state_.cqConsumer))
            return Fail(Status::OwnershipError);
        return Status::Success;
    }
    __aicore__ inline Status PollOne() {
        if (state_.wrCompleted == state_.wrProducer) return Status::Success;
        const auto cqe = io_.ReadCompletion(view_, state_.cqConsumer);
        if (!cqe.ready) return Status::Pending;
        if (cqe.opcode == 0x1eU) return Fail(Status::CompletionError, cqe.syndrome);
        // Every write is signaled. CQE sequence is a WR sequence, NOT the SQ PI.
        if (cqe.opcode != 4U || cqe.qpn != view_.qpn ||
            cqe.sequence != uint16_t(state_.wrCompleted))
            return Fail(Status::SequenceError);
        const auto pending = io_.LoadPending(state_.wrCompleted % kPendingCapacity);
        if (pending.wrEnd != state_.wrCompleted + 1U ||
            pending.sqEnd <= state_.sqCompleted || pending.sqEnd > state_.sqProducer)
            return Fail(Status::SequenceError);
        state_.sqCompleted = pending.sqEnd;
        ++state_.wrCompleted;
        ++state_.cqConsumer;
        io_.Acknowledge(view_, state_);
        io_.SaveState(state_);
        return Status::Success;
    }
    __aicore__ inline void Word(uint32_t offset, uint32_t n) { io_.SetWord(offset, BigEndian(n)); }
    __aicore__ inline void Address(uint32_t offset, uint64_t n) {
        Word(offset, uint32_t(n >> 32U)); Word(offset + 4U, uint32_t(n));
    }
    __aicore__ inline void Encode(uint64_t remoteOffset, const Sge* sges, uint32_t count,
                                 uint32_t bytes, uint32_t blocks) {
        for (uint32_t i = 0; i < blocks * 16U; ++i) io_.SetWord(i * 4U, 0U);
        const uint32_t owner = 0x40U | ((state_.sqProducer & view_.sqDepth) ? 0x80U : 0U);
        const uint32_t ssn = count * 2U | (uint32_t(state_.wrProducer & 3U) << 12U);
        Word(0, (owner << 24U) | (0xa4U << 16U) | ssn);
        Word(4, 0x10000000U);
        Word(16, 0x24000000U); // RDMA WRITE, signaled
        Word(20, bytes);
        Address(32, view_.remote.address + remoteOffset);
        Word(40, view_.remote.key);
        Word(44, view_.local.key & 0xffffff00U);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t offset = 48U + i * 16U;
            Address(offset, view_.local.address + sges[i].offset);
            Word(offset + 8U, sges[i].bytes);
            Word(offset + 12U, (view_.local.key & 0x3fffffffU) |
                 (i + 1U == count ? 0x80000000U : 0U));
        }
    }

public:
    __aicore__ inline Queue(const QueueView& view, IO& io) : view_(view), io_(io) {}

    // Only a pristine QP can be claimed. Reopen uses the SAME persistent Storage.
    // A caller must serialize all kernels/cores using this queue.
    __aicore__ inline Status Open() {
        if (!io_.Valid() || !PowerOfTwo(view_.sqDepth) || !PowerOfTwo(view_.cqDepth) ||
            view_.sqDepth <= WqeBlocks(view_.maxSendSge < kMaxSge ? view_.maxSendSge : kMaxSge) ||
            view_.cqDepth < 2U ||
            view_.sqDepth > 0x10000U || view_.cqDepth > 0x1000000U ||
            !view_.sq || !view_.cq || !view_.sqHead || !view_.sqTail || !view_.cqTail ||
            !view_.sqDoorbell || !view_.cqRecord || (!view_.piOnChip && !view_.sqRecord) ||
            (view_.cqeBytes != 32U && view_.cqeBytes != 64U) ||
            !view_.maxSendWr || !view_.maxSendSge ||
            view_.qpn > 0xfffffU || view_.mtuShift > 7U || view_.cos > 7U || view_.sgidIndex > 127U ||
            !view_.local.bytes || !view_.remote.bytes ||
            view_.local.address > UINT64_MAX - view_.local.bytes ||
            view_.remote.address > UINT64_MAX - view_.remote.bytes)
            return Status::InvalidArgument;
        state_ = io_.LoadState();
        if (!state_.magic) {
            if (io_.Read32(view_.sqHead) || io_.Read32(view_.sqTail) || io_.Read32(view_.cqTail))
                return Status::OwnershipError;
            state_ = {};
            state_.magic = kQueueMagic;
            state_.queue = view_.sq;
            state_.cq = view_.cq;
            io_.SaveState(state_);
        }
        if (state_.magic != kQueueMagic || state_.queue != view_.sq || state_.cq != view_.cq ||
            state_.sqCompleted > state_.sqProducer || state_.wrCompleted > state_.wrProducer ||
            state_.sqProducer - state_.sqCompleted >= view_.sqDepth ||
            state_.wrProducer - state_.wrCompleted >= view_.cqDepth ||
            state_.wrProducer - state_.wrCompleted > view_.maxSendWr ||
            state_.wrProducer - state_.wrCompleted > kPendingCapacity ||
            state_.cqConsumer != state_.wrCompleted)
            return Status::OwnershipError;
        opened_ = true;
        return CheckOwner();
    }
    __aicore__ inline Status RdmaWriteWithMultiSge(uint64_t remoteOffset, const Sge* sges,
            uint32_t count, Ticket& ticket) {
        ticket = {};
        auto status = CheckOwner();
        if (status != Status::Success) return status;
        if (!sges || !count || count > kMaxSge) return Status::InvalidArgument;
        if (count > view_.maxSendSge) return Status::Unsupported;
        uint64_t bytes = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (!sges[i].bytes || sges[i].offset > view_.local.bytes ||
                sges[i].bytes > view_.local.bytes - sges[i].offset)
                return Status::InvalidArgument;
            bytes += sges[i].bytes;
        }
        if (bytes >= 0x80000000ULL || remoteOffset > view_.remote.bytes ||
            bytes > view_.remote.bytes - remoteOffset) return Status::InvalidArgument;
        const uint32_t blocks = WqeBlocks(count);
        if (state_.sqProducer > UINT64_MAX - blocks || state_.wrProducer == UINT64_MAX)
            return Fail(Status::SequenceError);
        // Keep one stop BB and one CQ slot free. Busy submits nothing; the
        // caller may PollCompletion/Quiet and retry with the source unchanged.
        if (state_.sqProducer - state_.sqCompleted + blocks >= view_.sqDepth ||
            state_.wrProducer - state_.wrCompleted >= view_.cqDepth - 1U ||
            state_.wrProducer - state_.wrCompleted >= view_.maxSendWr ||
            state_.wrProducer - state_.wrCompleted >= kPendingCapacity)
            return Status::Busy;
        Encode(remoteOffset, sges, count, uint32_t(bytes), blocks);
        const uint64_t nextSq = state_.sqProducer + blocks;
        io_.SavePending(state_.wrProducer % kPendingCapacity, {state_.wrProducer + 1U, nextSq});
        io_.PublishWqe(view_, state_.sqProducer, blocks);
        state_.sqProducer = nextSq;
        ++state_.wrProducer;
        io_.Ring(view_, state_.sqProducer);
        io_.SaveState(state_);
        ticket = {view_.sq, state_.wrProducer, nextSq};
        return Status::Success;
    }
    __aicore__ inline Status RdmaWrite(uint64_t remoteOffset, uint64_t localOffset,
                                      uint32_t bytes, Ticket& ticket) {
        const Sge sge{localOffset, bytes};
        return RdmaWriteWithMultiSge(remoteOffset, &sge, 1U, ticket);
    }
    // Nonblocking: consumes at most one CQE per call. Success also guarantees
    // completion of writes preceding ticket on this queue.
    __aicore__ inline Status PollCompletion(const Ticket& ticket) {
        auto status = CheckOwner();
        if (status != Status::Success) return status;
        if (ticket.queue != view_.sq || !ticket.wrEnd || ticket.wrEnd > state_.wrProducer ||
            !ticket.sqEnd || ticket.sqEnd > state_.sqProducer) return Status::InvalidArgument;
        if (state_.wrCompleted >= ticket.wrEnd) return Status::Success;
        status = PollOne();
        if (status != Status::Success) return status;
        return state_.wrCompleted >= ticket.wrEnd ? Status::Success : Status::Pending;
    }
    __aicore__ inline Status Quiet(uint64_t timeoutCycles) {
        auto status = CheckOwner();
        if (status != Status::Success) return status;
        if (!timeoutCycles) return Status::InvalidArgument;
        const uint64_t target = state_.wrProducer, begin = io_.Cycles();
        while (state_.wrCompleted < target) {
            status = PollOne();
            if (status != Status::Success && status != Status::Pending) return status;
            if (state_.wrCompleted == target) break;
            if (io_.Cycles() - begin >= timeoutCycles) return Fail(Status::Timeout);
        }
        return Status::Success;
    }
    __aicore__ inline const State& GetState() const { return state_; }
};
} // namespace deep_ep::rdma
