// Copyright (c) 2026, DeepEP contributors
#include <deep_ep/comm/rdma/queue.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <map>
#include <vector>
using namespace deep_ep::rdma;

struct Model {
    Storage storage{};
    QueueView view{};
    std::map<uint64_t, uint32_t> mirrors;
    std::array<uint8_t, kScratchBytes> scratch{};
    std::vector<uint8_t> sq, local, remote;
    std::vector<Completion> completions;
    uint64_t clock = 0;
    bool delay = false;
    bool valid = true;
    Model() : sq(8U * 64U), local(8192U), remote(8192U) {
        view = {0x1000, 0x2000, 0x3000, 0x3040, 0x3080, 0x4000, 0x5000, 0x6000,
                8, 8, 64, 17, 7, 16, 4, 7, 2, true,
                {0x100000, local.size(), 0x12345678}, {0x200000, remote.size(), 0x1234}};
        for (size_t i = 0; i < local.size(); ++i) local[i] = uint8_t(i * 17U + i / 256U);
        std::fill(remote.begin(), remote.end(), 0xa5);
    }
    uint32_t Read32(uint64_t address) { return mirrors[address]; }
    bool Valid() const { return valid; }
    State LoadState() { return storage.state; }
    void SaveState(const State& s) { storage.state = s; }
    PendingWrite LoadPending(uint64_t slot) { return storage.pending[slot]; }
    void SavePending(uint64_t slot, const PendingWrite& p) { storage.pending[slot] = p; }
    void SetWord(uint32_t offset, uint32_t value) { std::memcpy(scratch.data() + offset, &value, 4); }
    uint64_t Cycles() { return clock++; }
    uint32_t Be(uint32_t offset) {
        return uint32_t(scratch[offset]) << 24 | uint32_t(scratch[offset+1]) << 16 |
               uint32_t(scratch[offset+2]) << 8 | scratch[offset+3];
    }
    uint64_t Address(uint32_t offset) { return uint64_t(Be(offset)) << 32 | Be(offset + 4); }
    void PublishWqe(const QueueView& q, uint64_t first, uint32_t blocks) {
        for (uint32_t i = 0; i < blocks; ++i)
            std::copy_n(scratch.data() + i * 64U, 64U, sq.data() + ((first+i) % q.sqDepth) * 64U);
    }
    void Ring(const QueueView& q, uint64_t producer) {
        // Independent NIC model parses the encoded byte stream rather than
        // receiving the original SGE list from Queue.
        assert(scratch[0] == (0x40U | ((storage.state.sqProducer & q.sqDepth) ? 0x80U : 0U)));
        assert(scratch[1] == 0xa4U && Be(16) == 0x24000000U);
        const uint32_t bdsl = Be(0) & 255U, count = bdsl / 2U;
        assert(count && count <= kMaxSge);
        assert(((Be(0) >> 12) & 3U) == (storage.state.wrProducer & 3U));
        uint64_t dst = Address(32) - q.remote.address;
        uint32_t total = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t off = 48U + i * 16U, bytes = Be(off + 8U);
            const uint64_t src = Address(off) - q.local.address;
            assert(bool(Be(off + 12U) & 0x80000000U) == (i + 1U == count));
            assert((Be(off + 12U) & 0x3fffffffU) == (q.local.key & 0x3fffffffU));
            std::copy_n(local.data() + src, bytes, remote.data() + dst);
            dst += bytes; total += bytes;
        }
        assert(total == Be(20));
        completions.push_back({true, 4, 0, q.qpn, uint16_t(completions.size())});
        mirrors[q.sqHead] = uint32_t(producer);
    }
    Completion ReadCompletion(const QueueView&, uint64_t consumer) {
        if (delay || consumer >= completions.size()) return {};
        return completions.at(consumer);
    }
    void Acknowledge(const QueueView& q, const State& s) {
        mirrors[q.sqTail] = uint32_t(s.sqCompleted);
        mirrors[q.cqTail] = uint32_t(s.cqConsumer);
    }
};

void transfers() {
    Model m;
    Queue<Model> q(m.view, m);
    assert(q.Open() == Status::Success);
    Ticket t{};
    const uint32_t counts[] = {1, kMaxSge > 1U ? 2U : 1U, kMaxSge};
    for (uint32_t request = 0; request < 70000; ++request) {
        const uint32_t count = counts[request % 3U];
        Sge sges[kMaxSge];
        std::vector<uint8_t> expected;
        for (uint32_t i = 0; i < count; ++i) {
            sges[i] = {uint64_t(kMaxSge - i) * 32U + 1U, 3U + i};
            expected.insert(expected.end(), m.local.begin()+sges[i].offset,
                            m.local.begin()+sges[i].offset+sges[i].bytes);
        }
        auto status = count == 1U ? q.RdmaWrite(2048, sges[0].offset, sges[0].bytes, t) :
                                   q.RdmaWriteWithMultiSge(2048, sges, count, t);
        if (status == Status::Busy) {
            assert(q.Quiet(1000) == Status::Success);
            status = q.RdmaWriteWithMultiSge(2048, sges, count, t);
        }
        assert(status == Status::Success);
        assert(std::equal(expected.begin(), expected.end(), m.remote.begin()+2048));
        assert(m.remote[2047] == 0xa5 && m.remote[2048+1024] == 0xa5);
        if (request % 13U == 0U) {
            while ((status = q.PollCompletion(t)) == Status::Pending) {}
            assert(status == Status::Success);
        }
    }
    assert(q.Quiet(1000) == Status::Success);
    assert(q.GetState().wrCompleted == 70000U);
    assert(q.GetState().sqCompleted >= 70000U);
    if (kMaxSge > 1U) assert(q.GetState().sqCompleted > 70000U); // WR != BB
    Queue<Model> reopened(m.view, m);
    assert(reopened.Open() == Status::Success);
    assert(reopened.RdmaWrite(0, 0, 1, t) == Status::Success);
    assert(reopened.Quiet(100) == Status::Success);
    Storage saved = m.storage;
    m.storage = {}; // cannot reset software accounting while retaining a QP
    Queue<Model> wrong(m.view, m);
    assert(wrong.Open() == Status::OwnershipError);
    m.storage = saved;
}

void failures() {
    Model invalid;
    invalid.valid = false;
    Queue<Model> invalidQueue(invalid.view, invalid);
    assert(invalidQueue.Open() == Status::InvalidArgument);
    Model m;
    Queue<Model> q(m.view, m);
    assert(q.Open() == Status::Success);
    Ticket t{};
    Sge good{1, 17}, bad{8190, 3};
    assert(q.RdmaWriteWithMultiSge(0, &good, 0, t) == Status::InvalidArgument);
    assert(q.RdmaWriteWithMultiSge(0, &good, kMaxSge+1, t) == Status::InvalidArgument);
    assert(q.RdmaWriteWithMultiSge(0, &bad, 1, t) == Status::InvalidArgument);
    assert(q.RdmaWrite(8191, 0, 2, t) == Status::InvalidArgument);
    assert(q.GetState().wrProducer == 0);
    assert(q.Quiet(0) == Status::InvalidArgument);
    assert(q.RdmaWrite(0, 0, 3, t) == Status::Success);
    m.delay = true;
    assert(q.PollCompletion(t) == Status::Pending);
    assert(q.Quiet(5) == Status::Timeout);
    assert(q.GetState().wrCompleted == 0);
    assert(q.RdmaWrite(0, 0, 3, t) == Status::Poisoned);
    for (auto error : {Status::SequenceError, Status::CompletionError, Status::OwnershipError}) {
        Model n;
        Queue<Model> other(n.view, n);
        assert(other.Open() == Status::Success);
        assert(other.RdmaWrite(0, 0, 1, t) == Status::Success);
        if (error == Status::SequenceError) n.completions[0].sequence = 100;
        if (error == Status::CompletionError) {
            n.completions[0].opcode = 0x1e;
            n.completions[0].syndrome = 5;
        }
        if (error == Status::OwnershipError) ++n.mirrors[n.view.sqHead];
        assert(other.PollCompletion(t) == error);
        assert(other.GetState().sqCompleted == 0);
    }
    Model narrow;
    narrow.view.maxSendSge = 1;
    Queue<Model> limited(narrow.view, narrow);
    assert(limited.Open() == Status::Success);
    Sge pair[2]{{0, 1}, {32, 2}};
    assert(limited.RdmaWriteWithMultiSge(0, pair, 2, t) ==
           (kMaxSge > 1U ? Status::Unsupported : Status::InvalidArgument));
}

int main() {
    static_assert(WqeBlocks(1) == 1 && WqeBlocks(2) == 2 && WqeBlocks(16) == 5);
    transfers(); failures();
    std::cout << "RDMA queue tests passed: gather, mixed writes, wrap, 16-bit WR rollover, "
                 "persistent reopen, bounds, CQ failures, timeout, ownership\n";
}
