// Model the NIC's SGL gather and CQE generation independently of the device publisher.
#include <deep_ep/comm/rdma_wire.hpp>
#include <array>
#include <cassert>
#include <cstring>
#include <map>
#include <vector>

using namespace deep_ep::rdma;

struct Nic {
    Queue queue{0x1000,   0x2000,   0x3000,   0x3040, 0x3080, 0x4000, 0x5000, 0x5040, 0x6000,
                0x100000, 4096,     0x200000, 4096,   8,      8,      64,     8,      37,
                0x123456, 0x654321, 4,        4,      7,      1,      0};
    std::array<uint8_t, 1024> scratch{};
    std::array<uint8_t, 512> sq{};
    std::array<std::array<uint32_t, 16>, 8> cq{};
    std::array<uint32_t, 16> current_cqe{};
    std::map<uint64_t, Pending> pending;
    std::array<uint8_t, 4096> local{}, remote{};
    std::vector<int> order;
    std::vector<uint64_t> published_addresses;
    uint32_t nic_sq = 0, nic_wr = 0, nic_cq = 0, published_head = 0, sq_tail = 0, cq_tail = 0;

    Nic()
    {
        for (auto& entry : cq) entry[1] = 31U << 27;
        for (uint32_t i = 0; i < local.size(); ++i) local[i] = uint8_t(i * 17 + 3);
        assert(validate_queue(queue) == Status::success);
    }
    void write_word(uint32_t offset, uint32_t value)
    {
        std::memcpy(scratch.data() + offset, &value, 4);
    }
    void invalidate_next(uint64_t address, uint8_t owner)
    {
        order.push_back(1);
        sq.at(address - queue.sq) = owner;
    }
    void copy_sq(uint64_t address, uint32_t offset, uint32_t bytes)
    {
        order.push_back(2);
        published_addresses.push_back(address);
        assert(address >= queue.sq && address - queue.sq + bytes <= sq.size());
        std::memcpy(sq.data() + address - queue.sq, scratch.data() + offset, bytes);
    }
    void store_pending(uint64_t address, Pending value)
    {
        pending[address] = value;
    }
    Pending load_pending(uint64_t address)
    {
        return pending.at(address);
    }
    void publish_sq(const Queue&, uint32_t head)
    {
        order.push_back(3);
        published_head = head;
    }
    void read_cqe(uint64_t address)
    {
        current_cqe = cq.at((address - queue.cq) / 64);
    }
    uint32_t cqe_word(uint32_t index)
    {
        return current_cqe.at(index);
    }
    void publish_completion(const Queue&, uint32_t sq_done, uint32_t cq_done)
    {
        sq_tail = sq_done;
        cq_tail = cq_done;
    }
    uint32_t network_word(uint32_t offset) const
    {
        uint32_t value = 0;
        for (uint32_t byte = 0; byte < 4; ++byte) value = value * 256 + sq[(offset + byte) % sq.size()];
        return value;
    }
    uint64_t network_address(uint32_t offset) const
    {
        return uint64_t(network_word(offset)) << 32 | network_word(offset + 4);
    }
    void execute()
    {
        while (nic_sq != published_head) {
            const uint32_t start = (nic_sq % queue.sq_depth) * 64;
            const uint8_t owner = sq[start];
            assert(owner == (0x40U | ((nic_sq & queue.sq_depth) ? 0x80U : 0U)));
            const uint32_t control = network_word(start);
            const uint32_t sges = (control & 255U) / 2;
            assert(sges && sges <= 4 && ((control >> 12) & 3U) == (nic_wr & 3U));
            const uint32_t task = network_word(start + 16);
            assert(((task >> 24) & 31U) == 4U);
            const uint64_t target = network_address(start + 32) - queue.remote_address;
            assert(network_word(start + 40) == queue.remote_key);
            uint32_t copied = 0;
            for (uint32_t segment = 0; segment < sges; ++segment) {
                const uint32_t position = start + 48 + segment * 16;
                const uint64_t source = network_address(position) - queue.local_address;
                const uint32_t bytes = network_word(position + 8);
                const uint32_t key = network_word(position + 12);
                assert((key & 0x3fffffffU) == queue.local_key);
                assert(bool(key & 0x80000000U) == (segment + 1 == sges));
                assert(source + bytes <= local.size() && target + copied + bytes <= remote.size());
                std::memcpy(remote.data() + target + copied, local.data() + source, bytes);
                copied += bytes;
            }
            assert(copied == network_word(start + 20));
            if (task & (1U << 29)) {
                assert(sq[(start + 1) % sq.size()] & 0x80U);
                auto& entry = cq[nic_cq % queue.cq_depth];
                entry = {};
                entry[0] = queue.qpn | ((nic_cq & queue.cq_depth) ? 0x80000000U : 0);
                entry[1] = 4U << 27;
                entry[7] = (nic_wr & 0xffffU) << 16;
                ++nic_cq;
            }
            nic_sq += (48 + 16 * sges + 63) / 64;
            ++nic_wr;
        }
    }
};

int main()
{
    {
        Nic nic;
        QueueState state;
        assert(post_send(nic.queue, state, nic, 128, 64, 96) == Status::success);
        assert((nic.order == std::vector<int>{1, 2, 3}));
        assert(poll_completion(nic.queue, state, nic) == Status::pending);
        assert(state.sq_completed == 0 && nic.sq_tail == 0 && nic.cq_tail == 0);
        nic.execute();
        assert(quiet(nic.queue, state, nic, 10) == Status::success);
        assert(state.sq_completed == 1 && state.wr_completed == 1 && state.cq_completed == 1);
        assert(!std::memcmp(nic.remote.data() + 128, nic.local.data() + 64, 96));
    }
    {
        Nic nic;
        QueueState state;
        const Sge sges[]{{32, 32, 0}, {256, 64, 0}, {512, 32, 0}, {2048, 32, 0}};
        for (uint32_t iteration = 0; iteration < 48; ++iteration) {
            assert(post_send_sgl(nic.queue, state, nic, 128, sges, 4) == Status::success);
            if (!iteration) assert((nic.published_addresses == std::vector<uint64_t>{nic.queue.sq + 64, nic.queue.sq}));
            nic.execute();
            // A fresh launch restores the same queue state and pending boundaries.
            QueueState restored = state;
            assert(quiet(nic.queue, restored, nic, 10) == Status::success);
            state = restored;
            assert(state.sq_completed == (iteration + 1) * 2);
            assert(state.wr_completed == iteration + 1 && state.cq_completed == iteration + 1);
        }
        uint32_t offset = 128;
        for (const Sge& sge : sges) {
            assert(!std::memcmp(nic.remote.data() + offset, nic.local.data() + sge.local_offset, sge.bytes));
            offset += sge.bytes;
        }
    }
    {
        Nic nic;
        QueueState state;
        // Start an SGL at the last physical SQ block, and cross the 16-bit WR
        // completion counter boundary independently of the SQ/CQ ring laps.
        state.sq_head = state.sq_completed = nic.nic_sq = 7;
        state.wr_head = state.wr_completed = nic.nic_wr = 65535;
        state.cq_head = state.cq_completed = nic.nic_cq = 7;
        const Sge sges[]{{32, 32, 0}, {128, 32, 0}, {256, 32, 0}, {512, 32, 0}};
        for (uint32_t i = 0; i < 3; ++i) {
            assert(post_send_sgl(nic.queue, state, nic, 0, sges, 4) == Status::success);
            if (!i) {
                assert((nic.order == std::vector<int>{1, 2, 2, 3}));
                assert((nic.published_addresses == std::vector<uint64_t>{nic.queue.sq, nic.queue.sq + 7 * 64}));
            }
            nic.execute();
            assert(quiet(nic.queue, state, nic, 10) == Status::success);
            assert(state.sq_completed == 9 + 2 * i && state.wr_completed == 65536 + i);
        }
    }
    {
        Nic nic;
        QueueState state;
        const Sge first{0, 32, 0}, last[]{{64, 32, 0}, {128, 32, 0}, {256, 32, 0}, {512, 32, 0}};
        encode_write(nic.queue, nic, 0, 0, 0, 0, &first, 1, 32, false);
        encode_write(nic.queue, nic, 64, 1, 1, 32, last, 4, 128, true);
        assert(post_send_batch(nic.queue, state, nic, 0, 2, 3) == Status::success);
        nic.execute();
        assert(quiet(nic.queue, state, nic, 10) == Status::success);
        assert(state.sq_completed == 3 && state.wr_completed == 2 && state.cq_completed == 1);
    }
    {
        Nic nic;
        QueueState state;
        assert(post_send(nic.queue, state, nic, 0, 0, 32) == Status::success);
        nic.execute();
        // A successful opcode does not make the error-layout syndrome valid.
        nic.cq[0][7] |= 4U;
        assert(quiet(nic.queue, state, nic, 3) == Status::success);
        assert(state.syndrome == 0 && state.sq_completed == 1 && state.cq_completed == 1);
    }
    {
        Nic nic;
        QueueState state;
        assert(quiet(nic.queue, state, nic, 0) == Status::success);
        // Exercise real monotonically advancing counters, not just a seeded
        // boundary. Change payload every WRITE to detect stale ring contents.
        for (uint32_t request = 0; request < 65568; ++request) {
            std::memcpy(nic.local.data(), &request, sizeof(request));
            assert(post_send(nic.queue, state, nic, 0, 0, 32) == Status::success);
            nic.execute();
            QueueState restored = state;
            assert(quiet(nic.queue, restored, nic, 10) == Status::success);
            state = restored;
            assert(state.sq_head == request + 1 && state.sq_completed == request + 1);
            assert(state.wr_head == request + 1 && state.wr_completed == request + 1);
            assert(state.cq_head == request + 1 && state.cq_completed == request + 1);
            assert(!std::memcmp(nic.remote.data(), nic.local.data(), 32));
            nic.order.clear();
            nic.published_addresses.clear();
        }
        assert(quiet(nic.queue, state, nic, 0) == Status::success);
    }
    {
        // The P6 minimal packet: two 4-SGE WRs, one Doorbell and only the tail CQE.
        Nic nic;
        QueueState state;
        for (uint32_t batch = 0; batch < 32784; ++batch) {
            for (uint32_t w = 0; w < 2; ++w) {
                const uint32_t value = batch * 2 + w;
                const uint32_t base = w * 1024;
                for (uint32_t offset : {0U, 256U, 512U, 768U})
                    std::memcpy(nic.local.data() + base + offset, &value, sizeof(value));
                const Sge sges[]{{base, 32, 0}, {base + 256, 64, 0},
                                {base + 512, 32, 0}, {base + 768, 128, 0}};
                encode_write(nic.queue, nic, w * 128, state.sq_head + w * 2,
                             state.wr_head + w, w * 256, sges, 4, 256, w == 1);
            }
            assert(post_send_batch(nic.queue, state, nic, 0, 2, 4) == Status::success);
            nic.execute();
            assert(quiet(nic.queue, state, nic, 10) == Status::success);
            assert(state.sq_completed == (batch + 1) * 4);
            assert(state.wr_completed == (batch + 1) * 2 && state.cq_completed == batch + 1);
            assert(nic.order.back() == 3); // one publish_sq per prepared batch
            for (uint32_t w = 0; w < 2; ++w) {
                uint32_t target = w * 256;
                const uint32_t offsets[]{0, 256, 512, 768}, bytes[]{32, 64, 32, 128};
                for (uint32_t j = 0; j < 4; ++j) {
                    assert(!std::memcmp(nic.remote.data() + target, nic.local.data() + w * 1024 + offsets[j], bytes[j]));
                    target += bytes[j];
                }
            }
            nic.order.clear(); nic.published_addresses.clear();
        }
    }
    {
        Nic nic;
        QueueState state;
        const Sge sges[]{{0, 32, 0}, {256, 64, 0}, {512, 32, 0}, {768, 128, 0}};
        encode_write(nic.queue, nic, 0, 0, 0, 0, sges, 4, 256, false);
        encode_write(nic.queue, nic, 128, 2, 1, 256, sges, 4, 256, true);
        assert(post_send_batch(nic.queue, state, nic, 0, 2, 4) == Status::success);
        nic.execute();
        nic.cq[0][1] = 30U << 27;
        nic.cq[0][7] |= 5U;
        assert(quiet(nic.queue, state, nic, 10) == Status::completion_error);
        assert(state.syndrome == 5 && state.sq_completed == 0 && state.wr_completed == 0);
    }
    for (uint32_t failure = 0; failure < 4; ++failure) {
        Nic nic;
        QueueState state;
        assert(post_send(nic.queue, state, nic, 0, 0, 32) == Status::success);
        if (failure) nic.execute();
        if (failure == 1) {
            nic.cq[0][1] = 30U << 27;
            nic.cq[0][7] |= 5;
        }
        if (failure == 2) nic.cq[0][0] ^= 1;
        if (failure == 3) nic.cq[0][7] += 1U << 16;
        const Status expected = failure == 0   ? Status::timeout
                                : failure == 1 ? Status::completion_error
                                               : Status::protocol_error;
        assert(quiet(nic.queue, state, nic, 3) == expected);
        assert(state.sq_completed == 0 && state.cq_completed == 0 && nic.sq_tail == 0 && nic.cq_tail == 0);
        assert(post_send(nic.queue, state, nic, 64, 0, 32) == expected);
    }
    {
        Nic nic;
        QueueState state;
        const Sge invalid{4090, 32, 0};
        assert(post_send_sgl(nic.queue, state, nic, 0, &invalid, 1) == Status::invalid);
        for (uint32_t request = 0; request < 7; ++request)
            assert(post_send(nic.queue, state, nic, request * 32, 0, 32) == Status::success);
        const auto count = nic.order.size();
        assert(post_send(nic.queue, state, nic, 512, 0, 32) == Status::no_space);
        assert(nic.order.size() == count);
        nic.execute();
        assert(quiet(nic.queue, state, nic, 10) == Status::success);
    }
}
