// Copyright (c) 2026, Lu Lu

#include "kernel_operator.h"
#include "shmem.h"
#include "clock_alignment.h"

namespace {
using namespace AscendC;
using namespace deepep::clock_alignment;
using Args = DispatchDedup::CommArgs;

__aicore__ inline uint64_t Clock()
{
    return static_cast<uint64_t>(AscendC::GetSystemCycle());
}

__aicore__ inline uint64_t Midpoint(uint64_t first, uint64_t last)
{
    return first + (last - first) / 2U;
}

__aicore__ inline bool Difference(uint64_t lhs, uint64_t rhs, int64_t* result)
{
    constexpr uint64_t kMax = uint64_t(0x7fffffffffffffffULL);
    if (lhs >= rhs) {
        const uint64_t amount = lhs - rhs;
        if (amount > kMax) return false;
        *result = static_cast<int64_t>(amount);
        return true;
    }
    const uint64_t amount = rhs - lhs;
    if (amount > kMax) return false;
    *result = -static_cast<int64_t>(amount);
    return true;
}

__aicore__ inline uint64_t Slot(uint64_t base, uint32_t rank)
{
    return base + uint64_t(rank) * deepep::clock_alignment::kSlotBytes;
}

template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

// One AIV reuses a single UB buffer. Each message fits in one aligned
// 32-byte transfer: window nonce, (sequence,state), timestamp and check.
// The check rejects a partial update during a concurrent poll.
struct Exchange {
    const __gm__ Args* args;
    LocalTensor<uint64_t> words;
    uint64_t magic;
    uint64_t timeout;
    uint32_t sequence;

    __aicore__ inline uint64_t Tag(ClockState state) const
    {
        return (uint64_t(sequence) << 32U) | uint64_t(state);
    }

    __aicore__ inline uint64_t Publish(uint32_t peer, uint64_t offset, ClockState state, uint64_t stamp = 0U)
    {
        GlobalTensor<uint64_t> target;
        // low_latency_comm_args already applied the destination rank bias.
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args->peerMems[peer] + offset));
        target.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        const uint64_t tag = Tag(state);
        words.SetValue(0U, magic);
        words.SetValue(1U, tag);
        words.SetValue(2U, stamp);
        words.SetValue(3U, magic ^ tag ^ stamp);
        const uint64_t begin = Clock();
        Fence<HardEvent::S_MTE3>();
        DataCopy(target, words, 4U);
        Fence<HardEvent::MTE3_S>();
        return Midpoint(begin, Clock());
    }

    __aicore__ inline bool Poll(uint64_t offset, ClockState state, uint64_t* matched, uint64_t* stamp)
    {
        GlobalTensor<uint64_t> local;
        local.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args->peerMems[args->rank] + offset));
        local.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        const uint64_t tag = Tag(state);
        const uint64_t begin = Clock();
        do {
            const uint64_t readBegin = Clock();
            Fence<HardEvent::S_MTE2>();
            DataCopy(words, local, 4U);
            Fence<HardEvent::MTE2_S>();
            const uint64_t readEnd = Clock();
            const uint64_t value = words.GetValue(2U);
            if (words.GetValue(0U) == magic && words.GetValue(1U) == tag &&
                words.GetValue(3U) == (magic ^ tag ^ value)) {
                if (matched) *matched = Midpoint(readBegin, readEnd);
                if (stamp) *stamp = value;
                return true;
            }
        } while (Clock() - begin < timeout);
        return false;
    }

    __aicore__ inline bool Reference(uint32_t world)
    {
        for (uint32_t peer = 1U; peer < world; ++peer) {
            Publish(peer, Slot(kResponseBase, peer), ClockState::Ready);
            uint64_t t1 = 0U;
            if (!Poll(Slot(kRequestBase, peer), ClockState::Request, &t1, nullptr)) return false;
            // t2 is known only after the reply retires. Use a separate slot
            // and wait for Ack before allowing either slot to be overwritten.
            const uint64_t t2 = Publish(peer, Slot(kResponseBase, peer), ClockState::Response, t1);
            Publish(peer, Slot(kTimestampBase, peer), ClockState::Timestamp, t2);
            if (!Poll(Slot(kRequestBase, peer), ClockState::Ack, nullptr, nullptr)) return false;
        }
        return true;
    }

    __aicore__ inline bool Peer(uint32_t rank, uint64_t& t0, uint64_t& t1, uint64_t& t2, uint64_t& t3)
    {
        if (!Poll(Slot(kResponseBase, rank), ClockState::Ready, nullptr, nullptr)) return false;
        t0 = Publish(0U, Slot(kRequestBase, rank), ClockState::Request);
        if (!Poll(Slot(kResponseBase, rank), ClockState::Response, &t3, &t1) ||
            !Poll(Slot(kTimestampBase, rank), ClockState::Timestamp, nullptr, &t2)) {
            return false;
        }
        Publish(0U, Slot(kRequestBase, rank), ClockState::Ack);
        return true;
    }
};

__aicore__ inline void WriteSample(GM_ADDR samples, uint32_t index, LocalTensor<uint64_t> words, SampleStatus status,
                                   uint64_t t0 = 0U, uint64_t t1 = 0U, uint64_t t2 = 0U, uint64_t t3 = 0U)
{
    auto* sample = reinterpret_cast<__ubuf__ Sample*>(words.GetPhyAddr());
    sample->t0 = t0;
    sample->t1 = t1;
    sample->t2 = t2;
    sample->t3 = t3;
    sample->sequence = index;
    sample->reserved = 0U;
    sample->roundTripCycles = 0U;
    sample->offsetCycles = 0;
    if (status == SampleStatus::Success) {
        int64_t first = 0, second = 0;
        if (t3 >= t0 && t2 >= t1 && t3 - t0 >= t2 - t1 && Difference(t1, t0, &first) && Difference(t2, t3, &second)) {
            sample->roundTripCycles = (t3 - t0) - (t2 - t1);
            // Truncate towards zero, avoiding overflow even for large offsets.
            sample->offsetCycles = (first < 0) != (second < 0) ? (first + second) / 2
                                                               : first / 2 + second / 2 + (first % 2 + second % 2) / 2;
        } else {
            status = SampleStatus::InvalidTiming;
        }
    }
    sample->status = uint32_t(status);
    GlobalTensor<uint64_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(samples) + uint64_t(index) * kSampleWords);
    Fence<HardEvent::S_MTE3>();
    DataCopy(output, words, kSampleWords);
    Fence<HardEvent::MTE3_S>();
}

__aicore__ inline bool ValidArgs(const __gm__ Args* args, int rank, int world)
{
    if (!args || rank < 0 || rank >= world || world < 2 || world > DispatchDedup::DISPATCH_DEDUP_MAX_RANK_SIZE ||
        args->rank != rank || args->rankSize != world || args->peerMemBytes != DispatchDedup::kEpServerDedupPeerBytes) {
        return false;
    }
    for (int peer = 0; peer < world; ++peer) {
        if (!args->peerMems[peer] || reinterpret_cast<uintptr_t>(args->peerMems[peer]) % 32U) return false;
    }
    return true;
}
}  // namespace

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void deepep_clock_sync_kernel(
    GM_ADDR comm_args, GM_ADDR samples, uint32_t sample_count, uint32_t warmup_count, uint64_t magic,
    uint64_t timeout_cycles, uint32_t instance_id, int rank, int world)
{
    if ASCEND_IS_AIV {
    } else {
        return;
    }
    if (AscendC::GetBlockIdx() != 0U || !samples || !sample_count || sample_count > kMaxSamples) return;
    aclshmemx_instance_ctx_set(instance_id);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, sizeof(Sample));
    auto words = buffer.Get<uint64_t>();
    const auto* args = reinterpret_cast<const __gm__ Args*>(comm_args);
    if (!ValidArgs(args, rank, world) || !magic || !timeout_cycles || warmup_count > kMaxWarmupSamples) {
        for (uint32_t i = 0U; i < sample_count; ++i) {
            WriteSample(samples, i, words, SampleStatus::InvalidConfiguration);
        }
        return;
    }
    util_set_ffts_config(args->fftsVal);
    Exchange exchange{args, words, magic, timeout_cycles, 0U};
    for (uint32_t sequence = 0U; sequence < warmup_count + sample_count; ++sequence) {
        exchange.sequence = sequence;
        uint64_t t0 = 0U, t1 = 0U, t2 = 0U, t3 = 0U;
        bool ok;
        if (rank == 0) {
            ok = exchange.Reference(uint32_t(world));
            t0 = t1 = t2 = t3 = Clock();
        } else {
            ok = exchange.Peer(uint32_t(rank), t0, t1, t2, t3);
        }
        if (!ok) {
            for (uint32_t i = sequence < warmup_count ? 0U : sequence - warmup_count; i < sample_count; ++i) {
                WriteSample(samples, i, words, SampleStatus::Timeout);
            }
            return;
        }
        if (sequence >= warmup_count) {
            WriteSample(samples, sequence - warmup_count, words, SampleStatus::Success, t0, t1, t2, t3);
        }
    }
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void deepep_clock_sleep_at_kernel(
    uint64_t local_deadline, GM_ADDR release_cycles)
{
    if ASCEND_IS_AIV {
    } else {
        return;
    }
    if (AscendC::GetBlockIdx() != 0U) return;
    uint64_t now = Clock();
    while (now < local_deadline) now = Clock();
    if (release_cycles) reinterpret_cast<__gm__ uint64_t*>(release_cycles)[0] = now;
}

extern "C" DEEPEP_EXPORT void deepep_clock_sync_kernel_do(void* stream, uint8_t* comm_args, uint8_t* samples,
                                                          uint32_t sample_count, uint32_t warmup_sample_count,
                                                          uint64_t magic, uint64_t timeout_cycles, uint32_t instance_id,
                                                          int rank, int world)
{
    deepep_clock_sync_kernel<<<1, DEEPEP_KERNEL_LAUNCH_UB(0), stream>>>(
        comm_args, samples, sample_count, warmup_sample_count, magic, timeout_cycles, instance_id, rank, world);
}

extern "C" DEEPEP_EXPORT void deepep_clock_sleep_at_kernel_do(void* stream, uint64_t local_deadline,
                                                              uint8_t* release_cycles)
{
    deepep_clock_sleep_at_kernel<<<1, DEEPEP_KERNEL_LAUNCH_UB(0), stream>>>(local_deadline, release_cycles);
}
