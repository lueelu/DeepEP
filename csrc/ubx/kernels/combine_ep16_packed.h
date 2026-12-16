// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/combine_ep16_compact.h>
#include <ubx/kernels/combine_ep16_codec.h>

namespace UbxCombine::Ep16Packed {
using namespace AscendC;

// Rank r receives its local-half experts in the first region. The second
// holds the other half's inputs for owner r^8. The last holds one subtotal
// per local token. The wire length never changes the destination address.
constexpr uint32_t slotBytes = Ep16Layout::mailboxBytes, cap = deep_ep::kEp16MaxTokens;
constexpr uint32_t memberBase = cap * Ep16Layout::slots, subtotalBase = 2U * memberBase;
constexpr uint32_t txCores = Ep16::senders, reducers = Ep16::receivers / 2U;
#ifdef DEEPEP_EP16_BATCHED
constexpr uint32_t batchDepth = Ep16::topK < 4U ? Ep16::topK : 4U;
constexpr uint32_t ubBytes = Ep16Layout::batchedArenaBytes, rxSlots = 2U * batchDepth;
#else
constexpr uint32_t ubBytes = Ep16Layout::packedArenaBytes, rxSlots = 2U;
#endif
constexpr uint32_t localState = ubBytes - 32U;

// A sender rotates two input tiles and six independent packet buffers.
// DataCopyPad expands each 12-byte destination record to one UB line.
constexpr uint32_t stages = 6U, tileRows = 256U, routeWords = 8U;
constexpr uint32_t classes = 2U * Ep16Layout::WaveCount(cap);
constexpr uint32_t txBase = 2U * width * 2U, tableBase = txBase + stages * txStride;
constexpr uint32_t maskBase = tableBase + tileRows * routeWords * 4U;
static_assert(maskBase + tileRows * classes <= localState);
static_assert(Ep16Layout::waveTokens == 64U);

// A reducer keeps four live FP32 sums, two decode buffers and two write slots.
// The relay cast can reuse the marker snapshot after its vector comparison.
constexpr uint32_t rxStride = 9216U, rxBase = 4U * width * 4U, outBase = rxBase + rxSlots * rxStride;
constexpr uint32_t flagsBase = outBase + 2U * txStride;
constexpr uint32_t probeStride = Ep16Layout::mailboxBlocks * 32U;
constexpr uint32_t probeBytes = Ep16Layout::contexts * (Ep16::topK + 1U) * probeStride;
constexpr uint32_t readyBase = flagsBase + (probeBytes < 2U * width ? 2U * width : probeBytes);
constexpr uint32_t planBase = readyBase + 256U;
static_assert(planBase + (cap / reducers) * 64U <= localState);
static_assert(slotBytes <= rxStride && flagsBase + 2U * width <= readyBase);

// One bit per descriptor. In each consecutive 64-source-token wave, issue
// relay members first, then DIRECT. The tile is a scratch limit, never a cap.
__simd_vf__ inline void BucketRoutes(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes,
                                     uint32_t n, uint32_t halfRank, uint32_t bands)
{
    vector_int32_t lane = asc_arange(0);
    uint32_t one = 1;
    const auto first = asc_update_mask_b32(one);
    for (uint16_t b = 0; b < (n + 31U) / 32U; ++b) {
        uint32_t count = n - b * 32U;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t offsets, half, wave, ones, bits, zeros, key, direct, choice, sum;
        asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), routeWords, live);
        auto owner = asc_gather(routes + b * 32U * routeWords, offsets, live);
        asc_shiftright_scalar(half, owner, int16_t(3), live);
        asc_add_scalar(offsets, offsets, 1U, live);
        auto token = asc_gather(routes + b * 32U * routeWords, offsets, live);
        asc_shiftright_scalar(wave, token, int16_t(6), live);
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        asc_select(direct, ones, zeros, asc_eq_scalar(half, halfRank, live));
        asc_mul_scalar(key, wave, 2U, live);
        asc_add(key, key, direct, live);
        for (uint16_t band = 0; band < bands; ++band) {
            asc_select(choice, bits, zeros, asc_eq_scalar(key, uint32_t(band), live));
            asc_reduce_sum(sum, choice, live);
            asc_storealign(out + (b * classes + band) * 8U, sum, first);
        }
    }
}

// One lane per slot. A previous longer packet may leave a suffix in this
// bank. Only the declared prefix must match, including its first frame.
__simd_vf__ inline void CollectFrames(__ubuf__ uint32_t* out, __ubuf__ uint32_t* words,
                                    uint32_t count, uint32_t epoch, uint32_t generation)
{
    const auto live = asc_update_mask_b32(count);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t offsets, stampIndex, countIndex, lengths, zero;
    asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), Ep16Layout::mailboxBlocks * 8U, live);
    asc_add_scalar(stampIndex, offsets, 6U, live);
    asc_add_scalar(countIndex, offsets, 7U, live);
    auto wire = asc_gather(words, countIndex, live);
    const auto n = asc_and(wire, asc_duplicate_scalar(31U), live);
    asc_duplicate_scalar(zero, 0U, live);
    auto bad = asc_or(asc_lt_scalar(n, minFrames, live), asc_gt_scalar(n, maxFrames, live), live);
    // One writer per slot. Frame 0 supplies the length. Check the epoch in
    // each required 512-byte frame, ignoring any suffix left by an older row.
    for (uint16_t i = 0; i < minFrames; ++i) {
        auto stamp = asc_gather(words + i * 8U, stampIndex, live);
        bad = asc_or(bad, asc_ne_scalar(stamp, epoch, live), live);
    }
    for (uint16_t i = minFrames; i < maxFrames; ++i) {
        auto stamp = asc_gather(words + i * 8U, stampIndex, live);
        auto stale = asc_ne_scalar(stamp, epoch, live);
        bad = asc_or(bad, asc_and(stale, asc_gt_scalar(n, uint32_t(i), live), live), live);
    }
    // A slot may be idle across a 32-bit epoch wrap. Only after the first
    // wrap do we need to compare the upper bits of each marker as well.
    if (generation) {
        for (uint16_t i = 0; i < maxFrames; ++i) {
            const auto tag = asc_gather(words + i * 8U, countIndex, live);
            vector_uint32_t upper;
            asc_shiftright_scalar(upper, tag, int16_t(5), live);
            const auto stale = asc_ne_scalar(upper, generation, live);
            bad = asc_or(bad, asc_and(stale, asc_gt_scalar(n, uint32_t(i), live), live), live);
        }
    }
    asc_select(lengths, zero, n, bad);
    asc_storealign(out, lengths, live);
}

class PackedExchange {
    const __gm__ UbxDispatch::CommArgs* comm_;
    LocalTensor<uint8_t> mem_;
    uint32_t rank_, core_, column_, valid_;
    uint64_t epoch_, bank_;
    Ep16Reduce::RowQueue inputs_;
    __aicore__ inline GM_ADDR Slot(uint32_t peer, uint32_t row) const
    {
        return comm_->peerMems[peer] + bank_ + uint64_t(row) * slotBytes;
    }

    __aicore__ inline void Put(uint32_t peer, uint32_t row, LocalTensor<uint8_t> packet, uint32_t frames)
    {
        DataCopy(UbxTransport::Tensor(Slot(peer, row), true), packet, frames * 512U);
    }

    struct Transfer { uint32_t peer, row; };
    struct Sender {
        Transfer loaded, encoded;
        uint32_t loadedCount, slot, total;
    };
    __aicore__ inline void Submit(Sender& q, uint32_t index)
    {
        const uint32_t p = q.slot;
        auto packet = mem_[txBase + p * txStride];
        WaitFlag<HardEvent::V_S>(p);
        const uint32_t n = PackedSize(packet);
        // S only reads the length. V produced the packet, so let it release MTE3 directly.
        WaitFlag<HardEvent::V_MTE3>(p);
        Put(q.encoded.peer, q.encoded.row, packet, n);
        if (index + stages < q.total) SetFlag<HardEvent::MTE3_V>(p);
    }
    __aicore__ inline void Pack(Sender& q)
    {
        const uint32_t index = q.loadedCount - 1U;
        const uint32_t raw = index & 1U, p = index % stages;
        WaitFlag<HardEvent::MTE2_V>(raw);
        if (index >= stages) WaitFlag<HardEvent::MTE3_V>(p);
        auto input = mem_[raw * width * 2U];
        PayloadProbe::PadTile(input, valid_);
        BeginPacking(input, mem_[txBase + p * txStride], epoch_);
        if (index + 2U < q.total) SetFlag<HardEvent::V_MTE2>(raw);
        SetFlag<HardEvent::V_S>(p);
        SetFlag<HardEvent::V_MTE3>(p);
        if (index) Submit(q, index - 1U);
        q.encoded = q.loaded;
        q.slot = p;
    }
    // Stripe numbers are absolute, including across tiles. Only the first
    // tail cores participate in the final short stripe, rotating modulo tail.
    __aicore__ inline uint32_t ExpertIndex(uint32_t s, uint32_t full, uint32_t tailLane) const
    {
        return s * txCores + (s < full ? (s + core_) % txCores : tailLane);
    }
    __aicore__ inline void LoadRoutes(LocalTensor<uint32_t> table, GlobalTensor<uint32_t> routes,
                                        uint32_t tile, uint32_t n, uint32_t full, uint32_t tailLane)
    {
        // Successive source rows differ by 25 until the rotating lane wraps.
        // The last partial stripe has its own modulus and always starts a copy.
        for (uint32_t i = 0; i < n;) {
            const uint32_t s = tile + i, row = ExpertIndex(s, full, tailLane);
            uint32_t run = 1U;
            if (s < full) {
                run = txCores - (row - s * txCores);
                if (run > full - s) run = full - s;
                if (run > n - i) run = n - i;
            }
            DataCopyPad(table[i * routeWords], routes[3U * row],
                        {uint16_t(run), 12U, txCores * 12U, 0U, 0U}, {false, 0U, 0U, 0});
            i += run;
        }
    }
    __aicore__ inline void Send(GM_ADDR expert, GM_ADDR dest, uint32_t rows, uint32_t high)
    {
        const uint32_t full = rows / txCores, tail = rows % txCores;
        const uint32_t end = full + uint32_t(core_ < tail);
        const uint32_t tailLane = core_ < tail ? (full + core_) % tail : 0U;
        if (!end) return;
        GlobalTensor<uint16_t> src;
        GlobalTensor<uint32_t> routes;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expert));
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dest));
        auto table = mem_[tableBase].ReinterpretCast<uint32_t>();
        Sender q{};
        q.total = end;
        auto masks = mem_[maskBase].ReinterpretCast<uint32_t>();
        const uint32_t bands = 2U * Ep16Layout::WaveCount(high);
        for (uint32_t tile = 0U; tile < end; tile += tileRows) {
            const uint32_t n = end - tile < tileRows ? end - tile : tileRows;
            if (tile) UbxTransport::Sync<HardEvent::S_MTE2>(7);
            LoadRoutes(table, routes, tile, n, full, tailLane);
            UbxTransport::Sync<HardEvent::MTE2_V>(7);
            BucketRoutes(reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, rank_ / 8U, bands);
            UbxTransport::Sync<HardEvent::V_S>(7);
            const uint32_t groups = (n + 31U) / 32U;
            for (uint32_t b = 0; b < bands; ++b) {
                const bool relay = (b & 1U) == 0U;
                const uint32_t peerMask = relay ? 8U : 0U;
                const uint32_t base = relay ? memberBase : 0U;
                for (uint32_t g = 0; g < groups; ++g) {
                    uint32_t bits = masks.GetValue((g * classes + b) * 8U);
                    while (bits) {
                        const uint32_t i = 32U * g + __builtin_ctz(bits);
                        bits &= bits - 1U;
                        const uint32_t owner = table.GetValue(routeWords * i);
                        const uint32_t t = table.GetValue(routeWords * i + 1U), k = table.GetValue(routeWords * i + 2U);
                        const uint32_t row = ExpertIndex(tile + i, full, tailLane);
                        const uint32_t r = q.loadedCount & 1U;
                        if (q.loadedCount >= 2U) WaitFlag<HardEvent::V_MTE2>(r);
                        DataCopy(mem_[r * width * 2U].ReinterpretCast<uint16_t>(),
                                 src[uint64_t(row) * Ep16::rowHidden + column_], valid_);
                        SetFlag<HardEvent::MTE2_V>(r);
                        if (q.loadedCount) Pack(q);
                        q.loaded = {owner ^ peerMask, base + t * 8U + k};
                        ++q.loadedCount;
                    }
                }
            }
        }
        Pack(q);
        Submit(q, q.loadedCount - 1U);
    }

    struct Token {
        uint32_t index, remaining;
        uint32_t subtotalLength;
        bool subtotal, active;
        uint32_t probe, subtotalProbe;
        bool first;
    };
    struct Input { uint32_t lane, frames; float weight; };

    __aicore__ inline void StartToken(Token& x, uint32_t c, bool relay)
    {
        const uint32_t masks = mem_[planBase + x.index * 64U].ReinterpretCast<uint32_t>().GetValue(0U);
        x.subtotalLength = 0U;
        x.remaining = relay ? ((masks >> 8U) & 255U) : masks & 255U;
        x.subtotal = !relay && (masks & 0xff00U);
        if (relay && !x.remaining) return;
        // Accumulate uses a positive zero addend on the first actual load.
        // A completely empty owner still owes an all-zero output.
        x.first = true;
        if (!x.remaining && !x.subtotal) {
            Duplicate(mem_[c * width * 4U].ReinterpretCast<float>(), 0.0f, width);
            PipeBarrier<PIPE_V>();
        }
        x.active = true;
    }

    __aicore__ inline void ReadMarkers(uint32_t offset, GM_ADDR addr, uint32_t rows)
    {
        DataCopy(mem_[flagsBase + offset * probeStride], UbxTransport::Tensor(addr + 480U, true),
                 {uint16_t(rows * Ep16Layout::mailboxBlocks), 1U, 15U, 0U});
    }

    // Probe up to four independently advancing spans and their subtotal markers
    // into <=36 lanes. Only the current mask's contiguous ready prefix is used.
    template <bool relay>
    __aicore__ inline void PollWindow(Token* tok, uint32_t count, uint32_t worker)
    {
        uint32_t rows = 0U;
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        for (uint32_t c = 0; c < 4U; ++c) {
            auto& x = tok[c];
            if (x.index >= count) continue;
            if (!x.active) StartToken(x, c, relay);
            const uint32_t t = worker + x.index * reducers;
            if (x.remaining) {
                const uint32_t first = __builtin_ctz(x.remaining);
                const uint32_t span = 32U - __builtin_clz(x.remaining) - first;
                x.probe = rows;
                ReadMarkers(rows, Slot(rank_, (relay ? memberBase : 0U) + t * 8U + first), span);
                rows += span;
            }
            if (!relay && x.subtotal && !x.subtotalLength) {
                x.subtotalProbe = rows;
                ReadMarkers(rows++, Slot(rank_, subtotalBase + t), 1U);
            }
        }
        CheckMarkers(rows);
    }

    __aicore__ inline void CheckMarkers(uint32_t rows)
    {
        if (!rows) return;
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        CollectFrames(reinterpret_cast<__ubuf__ uint32_t*>(mem_[readyBase].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t*>(mem_[flagsBase].GetPhyAddr()), rows,
                      uint32_t(epoch_), uint32_t(epoch_ >> 32U) & 0x07ffffffU);
        UbxTransport::Sync<HardEvent::V_S>(7);
    }

    __aicore__ inline Input Load(GM_ADDR addr, uint32_t n, float w)
    {
        const uint32_t lane = inputs_.Acquire();
        DataCopy(mem_[rxBase + lane * rxStride], UbxTransport::Tensor(addr, true), n * 512U);
        inputs_.Loaded(lane);
        return {lane, n, w};
    }

    template <bool unit = false>
    __aicore__ inline void Add(Input row, LocalTensor<float> accum, Token& x)
    {
        inputs_.WaitLoaded(row.lane);
        Decode<unit>(row, accum, x);
        inputs_.Release(row.lane);
    }
    template <bool unit>
    __aicore__ inline void Decode(Input row, LocalTensor<float> accum, Token& x)
    {
        auto packet = mem_[rxBase + row.lane * rxStride];
        if (x.first) Accumulate<true, unit>(packet, accum, row.weight, row.frames);
        else Accumulate<false, unit>(packet, accum, row.weight, row.frames);
        x.first = false;
        PipeBarrier<PIPE_V>();
    }

    uint32_t writes_ = 0U;
    // Defer the length read until the next subtotal or the next poll.
    // MTE3 may still be sending the other output slot.
    uint32_t pendingToken_ = cap;
    __aicore__ inline void SubmitSubtotal()
    {
        if (pendingToken_ == cap) return;
        const uint32_t slot = (writes_ - 1U) & 1U;
        auto packet = mem_[outBase + slot * txStride];
        WaitFlag<HardEvent::V_S>(6);
        const uint32_t frames = PackedSize(packet);
        WaitFlag<HardEvent::V_MTE3>(6);
        Put(rank_ ^ 8U, subtotalBase + pendingToken_, packet, frames);
        SetFlag<HardEvent::MTE3_V>(slot);
        pendingToken_ = cap;
    }

    template <bool shared>
    __aicore__ inline void Finish(LocalTensor<float> accum, uint32_t t, GM_ADDR dest, bool relay)
    {
        // A shared worker can switch roles here. Flush the pending subtotal
        // before either role advances the output ring.
        if (shared || relay) SubmitSubtotal();
        const uint32_t slot = writes_ & 1U;
        if (writes_ >= 2U) WaitFlag<HardEvent::MTE3_V>(slot);
        auto packet = mem_[outBase + slot * txStride];
        if (relay) {
            auto local = mem_[flagsBase];
            Cast(local.ReinterpretCast<Ep16Reduce::Element>(), accum, RoundMode::CAST_RINT, width);
            PipeBarrier<PIPE_V>();
            BeginPacking(local, packet, epoch_);
            SetFlag<HardEvent::V_S>(6);
            SetFlag<HardEvent::V_MTE3>(6);
            pendingToken_ = t;
        } else {
            Cast(packet.ReinterpretCast<Ep16Reduce::Element>(), accum, RoundMode::CAST_RINT, width);
            UbxTransport::Sync<HardEvent::V_MTE3>(7);
            const uint64_t offset = uint64_t(t) * Ep16::rowHidden + column_;
            DataCopy(UbxTransport::Tensor(dest + 2U * offset), packet, valid_ * 2U);
            SetFlag<HardEvent::MTE3_V>(slot);
        }
        ++writes_;
    }

    // An unavailable prefix only stalls that context. No later K may pass
    // a missing K of the same token. Consume the rounded subtotal last.
    template <bool relay>
    __aicore__ inline bool Advance(Token& x, uint32_t c, uint32_t t, GM_ADDR output)
    {
        auto accum = mem_[c * width * 4U].ReinterpretCast<float>();
        auto record = mem_[planBase + x.index * 64U];
        if (relay && !x.active) return true;  // Empty relay has no subtotal to send.
        auto ready = mem_[readyBase].ReinterpretCast<uint32_t>();
        // Once all frames of this token's subtotal match, the immutable
        // packet stays valid until this invocation returns. Still consume it last.
        if (!relay && x.subtotal && !x.subtotalLength) x.subtotalLength = ready.GetValue(x.subtotalProbe);
        if (x.remaining) {
            const uint32_t first = __builtin_ctz(x.remaining);
            auto start = Slot(rank_, (relay ? memberBase : 0U) + t * 8U);
            const uint32_t base = x.probe;
            auto weights = record[32U].ReinterpretCast<float>();
            const uint32_t firstLength = ready.GetValue(base);
            if (!firstLength) return false;
            Input pending = Load(start + first * slotBytes, firstLength, weights.GetValue(first));
            x.remaining &= x.remaining - 1U;
            while (x.remaining) {
                const uint32_t k = __builtin_ctz(x.remaining);
                const uint32_t n = ready.GetValue(base + k - first);
                if (!n) break;
                const Input next = Load(start + k * slotBytes, n, weights.GetValue(k));
                Add(pending, accum, x);
                pending = next;
                x.remaining &= x.remaining - 1U;
            }
            Add(pending, accum, x);
            if (x.remaining) return false;
        }
        if (!relay && x.subtotal) {
            auto addr = Slot(rank_, subtotalBase + t);
            const uint32_t n = x.subtotalLength;
            if (!n) return false;
            Add<true>(Load(addr, n, 1.0f), accum, x);
        }
        Finish<false>(accum, t, output, relay);
        return true;
    }

    template <bool relay>
    __aicore__ inline void ReduceWindow(Token* tok, uint32_t count, uint32_t worker, GM_ADDR output)
    {
        bool again;
        do {
            again = false;
            PollWindow<relay>(tok, count, worker);
            for (uint32_t c = 0; c < 4U; ++c) {
                auto& x = tok[c];
                if (x.index >= count) continue;
                const uint32_t t = worker + x.index * reducers;
                if (Advance<relay>(x, c, t, output)) {
                    x.index += 4U;
                    x.active = false;
                }
                again |= x.index < count;
            }
            // Submit even on a short batch, no progress, or the last pass.
            if constexpr (relay) SubmitSubtotal();
        } while (again);
    }

    __aicore__ inline void ReceiveSplit(GM_ADDR plan, GM_ADDR output, uint32_t own, uint32_t peer, uint32_t pitch)
    {
        const bool relay = core_ < txCores + reducers;
        const uint32_t worker = (core_ - txCores) % reducers;
        const uint32_t bs = relay ? peer : own;
        if (worker >= bs) return;
        const uint32_t count = 1U + (bs - 1U - worker) / reducers;
        DataCopy(mem_[planBase], UbxTransport::Tensor(plan + ((relay ? pitch : 0U) + worker) * 64U),
                 {uint16_t(count), 2U, uint16_t((reducers - 1U) * 2U), 0U});
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
        Token tok[4]{};
        for (uint32_t i = 0; i < 4U; ++i) tok[i].index = i;
        if (relay) ReduceWindow<true>(tok, count, worker, output);
        else ReduceWindow<false>(tok, count, worker, output);
        inputs_.Drain();
    }

#ifdef DEEPEP_EP16_BATCHED
    // With few tokens, share the 32 workers between both roles. Each worker
    // keeps two owner and two relay contexts and reads up to four rows at once.
    struct SharedToken : Token {
        uint32_t seen;
        uint64_t lengths;
    };
    uint32_t batches_ = 0U;
    __aicore__ inline uint32_t StartBatch()
    {
        const uint32_t id = batches_ & 1U;
        if (batches_ >= 2U) WaitFlag<HardEvent::V_MTE2>(id);
        ++batches_;
        return id;
    }

    // Two contiguous 16-record plan slices in the same 2 KiB UB budget.
    // Adjacent workers exchange lanes on odd groups, including a partial tail.
    static constexpr uint32_t rxWorkers = Ep16::receivers, rxSlice = cap / rxWorkers;
    __aicore__ inline uint32_t WorkerToken(uint32_t worker, uint32_t index) const
    {
        return (index % rxSlice) * rxWorkers + (worker ^ (index & 1U));
    }

    __aicore__ inline uint32_t FetchPlan(GM_ADDR plan, uint32_t worker, uint32_t bs, uint32_t base)
    {
        const uint32_t full = bs / rxWorkers;
        const uint32_t n = full + uint32_t((worker ^ (full & 1U)) < bs % rxWorkers);
        for (uint32_t p = 0; p < 2U && p < n; ++p) {
            const uint32_t t = WorkerToken(worker, p);
            DataCopy(mem_[planBase + (base + p) * 64U], UbxTransport::Tensor(plan + t * 64U),
                     {uint16_t((n + 1U - p) / 2U), 2U, uint16_t((2U * rxWorkers - 1U) * 2U), 2U});
        }
        return base + n;
    }

    __aicore__ inline void PollShared(SharedToken* tok, uint32_t worker)
    {
        uint32_t rows = 0U;
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        // Two owner spans, their subtotal packets, then two relay spans.
        for (uint32_t phase = 0; phase < 3U; ++phase) {
            const uint32_t start = phase == 2U ? 2U : 0U;
            for (uint32_t c = start; c < start + 2U; ++c) {
                auto& x = tok[c];
                if (!x.active) continue;
                const uint32_t t = WorkerToken(worker, x.index);
                if (phase == 1U) {
                    if (x.subtotal && !x.subtotalLength) {
                        x.subtotalProbe = rows;
                        ReadMarkers(rows++, Slot(rank_, subtotalBase + t), 1U);
                    }
                } else if (x.remaining) {
                    x.probe = rows;
                    uint32_t missing = x.remaining & ~x.seen;
                    while (missing) {
                        const uint32_t first = __builtin_ctz(missing);
                        const uint32_t span = __builtin_ctz(~(missing >> first));
                        ReadMarkers(rows, Slot(rank_, (phase ? memberBase : 0U) + t * 8U + first), span);
                        rows += span;
                        missing &= missing + (1U << first);
                    }
                }
            }
        }
        CheckMarkers(rows);
        auto ready = mem_[readyBase].ReinterpretCast<uint32_t>();
        for (uint32_t c = 0; c < 4U; ++c) {
            auto& x = tok[c];
            if (!x.active) continue;
            uint32_t missing = x.remaining & ~x.seen;
            uint32_t slot = x.probe;
            while (missing) {
                const uint32_t k = __builtin_ctz(missing);
                const uint32_t n = ready.GetValue(slot++);
                x.lengths |= uint64_t(n) << (k * 8U);
                x.seen |= uint32_t(n != 0U) << k;
                missing &= missing - 1U;
            }
            if (x.subtotal && !x.subtotalLength) x.subtotalLength = ready.GetValue(x.subtotalProbe);
        }
    }

    __aicore__ inline bool AdvanceShared(SharedToken& x, uint32_t c, uint32_t t, bool relay, GM_ADDR output)
    {
        auto accum = mem_[c * width * 4U].ReinterpretCast<float>();
        auto record = mem_[planBase + x.index * 64U];
        if (x.remaining) {
            auto start = Slot(rank_, (relay ? memberBase : 0U) + t * 8U);
            auto weights = record[32U].ReinterpretCast<float>();
            Input batch[batchDepth];
            uint32_t k = __builtin_ctz(x.remaining);
            uint32_t n = (x.lengths >> (k * 8U)) & 255U;
            if (!n) return false;
            const uint32_t id = StartBatch();
            uint32_t count = 0U;
            do {
                const uint32_t lane = id * batchDepth + count;
                DataCopy(mem_[rxBase + lane * rxStride], UbxTransport::Tensor(start + k * slotBytes, true),
                         n * 512U);
                batch[count++] = {lane, n, weights.GetValue(k)};
                x.remaining &= x.remaining - 1U;
                if (count == batchDepth || !x.remaining) break;
                k = __builtin_ctz(x.remaining);
                n = (x.lengths >> (k * 8U)) & 255U;
            } while (n);
            UbxTransport::Sync<HardEvent::MTE2_V>(id);
            for (uint32_t i = 0U; i < count; ++i) Decode<false>(batch[i], accum, x);
            SetFlag<HardEvent::V_MTE2>(id);
            if (x.remaining) return false;
        }
        if (x.subtotal) {
            auto addr = Slot(rank_, subtotalBase + t);
            const uint32_t n = x.subtotalLength;
            if (!n) return false;
            const uint32_t id = StartBatch(), lane = id * batchDepth;
            DataCopy(mem_[rxBase + lane * rxStride], UbxTransport::Tensor(addr, true), n * 512U);
            UbxTransport::Sync<HardEvent::MTE2_V>(id);
            Decode<true>({lane, n, 1.0f}, accum, x);
            SetFlag<HardEvent::V_MTE2>(id);
        }
        Finish<true>(accum, t, output, relay);
        return true;
    }

    __aicore__ inline void ReceiveShared(GM_ADDR plan, GM_ADDR output, uint32_t own, uint32_t peer, uint32_t pitch)
    {
        batches_ = 0U;
        const uint32_t worker = core_ - txCores;
        const uint32_t ownerEnd = FetchPlan(plan, worker, own, 0U);
        const uint32_t relayEnd = FetchPlan(plan + pitch * 64U, worker, peer, rxSlice);
        if (!ownerEnd && relayEnd == rxSlice) return;
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
        SharedToken tok[4]{};
        uint32_t next[2]{0U, rxSlice};
        bool again;
        do {
            for (uint32_t c = 0; c < 4U; ++c) {
                auto& x = tok[c];
                const bool relay = c >= 2U;
                auto& cur = next[c / 2U];
                while (!x.active && cur < (relay ? relayEnd : ownerEnd)) {
                    x.index = cur++;
                    x.seen = 0U;
                    x.lengths = 0U;
                    StartToken(x, c, relay);
                }
            }
            PollShared(tok, worker);
            again = next[0] < ownerEnd || next[1] < relayEnd;
            // Always advance relay and owner independently, including when
            // both owners are waiting for the peer's subtotal.
            for (uint32_t step = 0; step < 4U; ++step) {
                const bool relay = !(step & 1U);
                const uint32_t c = (step >> 1U) + (relay ? 2U : 0U);
                auto& x = tok[c];
                if (!x.active) continue;
                const uint32_t t = WorkerToken(worker, x.index);
                if (AdvanceShared(x, c, t, relay, output)) {
                    x.active = false;
                } else {
                    again = true;
                }
            }
            // Also publish on the last turn and before the next probe reuses the cast buffer.
            SubmitSubtotal();
        } while (again);
        for (uint32_t i = 0U; i < 2U && i < batches_; ++i) WaitFlag<HardEvent::V_MTE2>(i);
    }
#endif

public:
    __aicore__ inline void Run(const __gm__ UbxDispatch::CommArgs* args, GM_ADDR expert, GM_ADDR destinations,
                               GM_ADDR plan, GM_ADDR output, uint32_t own, uint32_t peer, uint32_t high,
                               uint32_t rows, uint32_t pitch, uint64_t epoch)
    {
        comm_ = args;
        rank_ = args->rank;
        core_ = GetBlockIdx();
        mem_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, ubBytes);
        epoch_ = epoch;
        for (uint32_t tile = 0; tile < Ep16Layout::Tiles(Ep16::rowHidden); ++tile) {
            column_ = tile * width;
            const uint32_t left = Ep16::rowHidden - column_;
            valid_ = left < width ? left : width;
            bank_ = Ep16Layout::PackedOffset(epoch_ & 1U, tile);
            if (core_ < txCores) {
                Send(expert, destinations, rows, high);
            } else {
                writes_ = 0U;
#ifdef DEEPEP_EP16_BATCHED
                if (Ep16Layout::ShareReducers(high)) {
                    ReceiveShared(plan, output, own, peer, pitch);
                } else
#endif
                {
                    ReceiveSplit(plan, output, own, peer, pitch);
                }
                for (uint32_t i = 0U; i < 2U && i < writes_; ++i) WaitFlag<HardEvent::MTE3_V>(i);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
};
}  // namespace UbxCombine::Ep16Packed
