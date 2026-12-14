// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <ubx/kernels/combine_payload_probe.h>
#include <ubx/kernels/combine_pair8_reduce.h>
#ifdef DEEPEP_PAIR8_URMA_STRIPE
#include <ubx/kernels/combine_urma_payload.h>
#endif
#include <ubx/kernels/dispatch_server_dedup_magic.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>

namespace UbxCombine::Pair8 {
using namespace AscendC;
constexpr uint32_t rowHidden = DEEPEP_PAIR8_ROW_HIDDEN, hidden = PayloadProbe::tileWidth;
constexpr uint32_t slots = Pair8Layout::slots, packetBytes = Pair8Layout::PacketBytes(hidden);
static_assert(rowHidden > 0 && rowHidden <= 8192 && rowHidden % 32U == 0);
#ifdef DEEPEP_PAIR8_RELAY_COUNT
constexpr uint32_t senders = 24, relays = DEEPEP_PAIR8_RELAY_COUNT, finals = 32 - relays;
static_assert(relays >= 8 && relays <= 24 && relays % 4U == 0);
#else
constexpr uint32_t senders = 24, relays = 16, finals = 16;
#endif
static_assert(senders + relays + finals == 56);

constexpr uint32_t maxTokens = deep_ep::kEp16MaxTokens, fragments = PayloadProbe::blocksPerSlot, wire = PayloadProbe::stride;
constexpr uint32_t relayRow = maxTokens * slots, partialRow = 2 * relayRow;
// A fixed GM row pitch and recovery-word position survive successive shape changes.
static_assert(DEEPEP_PAIR8_WAVES <= (maxTokens + 31U) / 32U);

// Two input slots alternate while the prior row is consumed by the vector pipe.
__simd_vf__ inline void WeightedAdd(__ubuf__ float* dst, __ubuf__ Pair8Reduce::Element* src, float weight)
{
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < hidden / 64; ++i) {
        Pair8Reduce::VectorElement packed;
        vector_float x, sum, product, result;
        asc_loadalign_unpack(packed, src + 64U*i);
        Pair8Reduce::ToFloat(x, packed, mask);
        asc_loadalign(sum, dst + 64U*i);
        asc_mul_scalar(product, x, weight, mask);
        asc_add(result, sum, product, mask);
        asc_storealign(dst + 64U*i, result, mask);
    }
}

constexpr uint32_t kWaves = DEEPEP_PAIR8_WAVES == 0 ? 1U : DEEPEP_PAIR8_WAVES;
constexpr uint32_t maskClasses = kWaves + 1U;
// Each 32 resident descriptors contributes one stable bitmap per class.
__simd_vf__ inline void SendRowMasks(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes, uint32_t n,
                                     uint32_t groupKey, uint32_t plainClasses)
{
    vector_int32_t lane = asc_arange(0);
    for (uint16_t half = 0; half < (n + 31U) / 32U; ++half) {
        uint32_t count = n - 32U * half;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t indices, ones, bits, zeros, selected, sum;
        asc_mul_scalar(indices, reinterpret_cast<vector_uint32_t&>(lane), 3U, live);
        auto owner = asc_gather(routes + 96U * half, indices, live);
        vector_uint32_t ownerHalf;
        asc_shiftright_scalar(ownerHalf, owner, int16_t(3), live);
        vector_uint32_t group;
        if constexpr (kWaves > 1U) {
            asc_add_scalar(indices, indices, 1U, live);
            auto token = asc_gather(routes + 96U * half, indices, live);
            asc_shiftright_scalar(group, token, int16_t(5), live);
        }
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        if constexpr (kWaves > 1U) {
            for (uint16_t p = 0; p < plainClasses; ++p) {
                asc_select(selected, bits, zeros, asc_eq_scalar(group, p, live));
                asc_reduce_sum(sum, selected, live);
                uint32_t one = 1;
                asc_storealign(out + (maskClasses * half + p) * 8U, sum, asc_update_mask_b32(one));
            }
        }
        // Only the final source-token wave has distinct member and DIRECT masks.
        vector_uint32_t tailBits;
        if constexpr (kWaves == 1U) tailBits = bits;
        else asc_select(tailBits, bits, zeros, asc_eq_scalar(group, plainClasses, live));
        auto direct = asc_eq_scalar(ownerHalf, groupKey, live);
        uint32_t one = 1U;
        const auto firstLane = asc_update_mask_b32(one);
        auto* tail = out + (maskClasses * half + plainClasses) * 8U;
        asc_select(selected, zeros, tailBits, direct);
        asc_reduce_sum(sum, selected, live);
        asc_storealign(tail, sum, firstLane);
        asc_select(selected, tailBits, zeros, direct);
        asc_reduce_sum(sum, selected, live);
        asc_storealign(tail + 8U, sum, firstLane);
    }
}

class Kernel {
    // Senders reuse the receiver arena. Four outstanding stores may
    // target different peers without changing row or notification order.
    static constexpr uint32_t txLanes = Pair8Layout::txLanes;
    static constexpr uint32_t txMask = txLanes - 1U;
    static_assert(txLanes >= 2U && (txLanes & txMask) == 0U && txLanes <= 4U);
    // Four independent accumulators, two payloads, one TX frame, four private
    // metadata frames, and one shared probe. All offsets are 32-byte aligned.
    static constexpr uint32_t inputs = 4 * hidden * 4;
    static constexpr uint32_t frame = inputs + 2 * hidden * 2;
    static constexpr uint32_t outputScratch = frame + packetBytes;
    static constexpr uint32_t meta = outputScratch + hidden * 2;
    static constexpr uint32_t flags = meta + 4 * 512;
    static constexpr uint32_t compare = flags + slots * fragments * 32;
    static constexpr uint32_t zeros = compare + 256;
    // ReadyRows writes one word at compare. Reserve a separate aligned
    // line in its padding until the final PIPE_ALL drains the bank update.
    static constexpr uint32_t bankScratch = zeros - 32U;
    static_assert(bankScratch >= compare + 32U);
    static constexpr uint32_t bytes = Pair8Layout::ArenaBytes(hidden, kWaves);
    static_assert(zeros + fragments * 32 <= bytes);
#ifdef DEEPEP_PAIR8_URMA_STRIPE
    static constexpr uint32_t arena = bytes + UrmaPayload::scratchBytes;
#else
    static constexpr uint32_t arena = bytes;
#endif
    static_assert(arena <= 128 * 1024);
    struct Context {
        uint32_t token, remaining, planIndex;
        bool needPartial, done;
    };
#ifdef DEEPEP_PAIR8_DEVICE_LENGTHS
    Pair8Layout::Schedule schedule_;
#else
    static constexpr Pair8Layout::Schedule schedule_{
        DEEPEP_PAIR8_WAVES, relays, false,
#ifdef DEEPEP_PAIR8_PREFETCH
        true,
#else
        false,
#endif
#ifdef DEEPEP_PAIR8_URMA_STRIPE
        true
#else
        false
#endif
    };
#endif
public:
#ifdef DEEPEP_PAIR8_DEVICE_LENGTHS
    __aicore__ explicit Kernel(Pair8Layout::Schedule schedule) : schedule_(schedule) {}
#endif
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR counts,
                               GM_ADDR plan, GM_ADDR output, uint32_t experts, uint32_t bs, uint32_t rowLimit,
                               uint32_t peerBs, uint32_t planPitch)
    {
        const auto* args = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = args->rank;
        util_set_ffts_config(args->fftsVal);
        const uint32_t core = GetBlockIdx();
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, arena);
        // Each core owns its counter. Only the next invocation reads it.
        auto state = ub_[bankScratch].ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> counter;
        counter.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->peerMems[rank_] +
                                Pair8Layout::CounterOffset(core)));
        DataCopy(state, counter, 8U);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID7);
        const uint32_t bank = state.GetValue(0U) == 0U ? 1U : 0U;
        state.SetValue(0U, bank);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID7);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID7);
        DataCopy(counter, state, 8U);
        base_ = Pair8Layout::BankOffset(bank);
        args_ = args;
#ifdef DEEPEP_PAIR8_URMA_STRIPE
        const uint32_t relayWorker = core - senders;
        constexpr uint32_t qpStride = 4U;
        static_assert(24U / qpStride <= 8U);
        if (schedule_.stripe && relayWorker < schedule_.relays && relayWorker % qpStride == 0U) {
            const uint64_t symmetric = reinterpret_cast<uint64_t>(args->peerMems[rank_]) - uint64_t(rank_) * 1024U;
            writer_.Init(symmetric, core, rank_ ^ 8U, relayWorker / qpStride, ub_[bytes]);
        }
#endif
        if (core < senders) {
            GlobalTensor<int32_t> count;
            count.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
            auto value = ub_.ReinterpretCast<int32_t>();
            DataCopyPad(value, count[experts - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
            const uint32_t rows = uint32_t(value.GetValue(0));
            if (rows > rowLimit) { Trap(); return; }  // Protect the expert allocation on a malformed handle.
            for (uint32_t i = 0; i < Pair8Layout::Tiles(rowHidden); ++i) {
                column_ = i * hidden;
                if (schedule_.prefetch) Send<true>(core, expert, destinations, rows);
                else Send<false>(core, expert, destinations, rows);
                base_ += deep_ep::kPair8ShapeStripe;
            }
        } else {
            plans_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
            if (bs) output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
            for (uint32_t i = 0; i < Pair8Layout::Tiles(rowHidden); ++i) {
                column_ = i * hidden;
                Receive(core - senders, bs, peerBs, planPitch);
                if (i + 1U < Pair8Layout::Tiles(rowHidden)) PipeBarrier<PIPE_ALL>();
                base_ += deep_ep::kPair8ShapeStripe;
            }
        }
#ifdef DEEPEP_PAIR8_URMA_STRIPE
        writer_.Drain();
#endif
        PipeBarrier<PIPE_ALL>();
    }
private:
    __aicore__ inline uint32_t ValidWidth() const
    {
        if constexpr (rowHidden % hidden == 0) return hidden;
        return rowHidden - column_ < hidden ? rowHidden - column_ : hidden;
    }
    __aicore__ inline GM_ADDR Address(uint32_t rank, uint32_t offset) const
    {
        return args_->peerMems[rank] + base_ + offset;
    }
    struct PendingRow {
        uint32_t peer, row, lane;
    };
    PendingRow pending_;
    bool hasPending_ = false;
    uint32_t nextLane_ = 0;

    __aicore__ inline void PutPending()
    {
        const auto p = pending_;
        WaitFlag<HardEvent::MTE2_V>(p.lane);
        auto packet = ub_[p.lane * packetBytes];
        PayloadProbe::PadTile(packet, ValidWidth());
        PayloadProbe::Put(args_, p.peer, CompactOffset(p.row), packet);
        SetFlag<HardEvent::MTE3_MTE2>(p.lane);
    }
    template <bool prefetch, bool classKnown = false>
    __aicore__ inline void IssueExpertRow(LocalTensor<int32_t>& table, GlobalTensor<uint16_t>& expert,
                                          uint32_t index, uint32_t expertRow, uint32_t lane, bool classIsMember = false)
    {
        const uint32_t owner = table.GetValue(3*index), t = table.GetValue(3*index+1), k = table.GetValue(3*index+2);
        const bool relay = classKnown ? classIsMember : (owner / 8 != rank_ / 8);
        const uint32_t peer = relay ? owner ^ 8U : owner;
        const uint32_t row = (relay ? relayRow : 0) + t * slots + k;
        if constexpr (prefetch) {
            // Issue the next GM read before encoding/storing the previous row. Keep emission
            // order across class, route-tile and tail boundaries; drain also handles a single row.
            lane = nextLane_;
            nextLane_ = (lane + 1U) & txMask;
            WaitFlag<HardEvent::MTE3_MTE2>(lane);
            DataCopy(ub_[lane * packetBytes].ReinterpretCast<uint16_t>(),
                     expert[uint64_t(expertRow) * rowHidden + column_], ValidWidth());
            SetFlag<HardEvent::MTE2_V>(lane);
            if (hasPending_) PutPending();
            pending_ = {peer, row, lane};
            hasPending_ = true;
        } else {
            auto packet = ub_[lane * packetBytes];
            WaitFlag<HardEvent::MTE3_MTE2>(lane);
            PayloadProbe::CopyAndPut(args_, peer, CompactOffset(row), packet,
                                     expert[uint64_t(expertRow) * rowHidden + column_], lane, ValidWidth());
            SetFlag<HardEvent::MTE3_MTE2>(lane);
        }
    }
    template <bool prefetch, bool classKnown = false>
    __aicore__ inline void IssueBandPart(LocalTensor<uint32_t>& bandMasks, LocalTensor<int32_t>& table,
                                         GlobalTensor<uint16_t>& expert, uint32_t band, uint32_t part,
                                         uint32_t tile, uint32_t pivot, uint32_t& sent, bool isMember = false)
    {
        uint32_t rowsInBand = bandMasks.GetValue((maskClasses * part + band) * 8U);
        // Stagger simultaneous sends without changing the row or its destination.
        rowsInBand = (rowsInBand >> pivot) | (rowsInBand << ((0U - pivot) & 31U));
        while (rowsInBand) {
            const uint32_t index = part * 32U + ((__builtin_ctz(rowsInBand) + pivot) & 31U);
            rowsInBand &= rowsInBand - 1U;
            IssueExpertRow<prefetch, classKnown>(table, expert, index, tile + index, sent++ & txMask, isMember);
        }
    }

    template <bool prefetch>
    __aicore__ inline void Send(uint32_t core, GM_ADDR input, GM_ADDR route, uint32_t rows)
    {
        const uint32_t begin = core * rows / senders, end = (core + 1) * rows / senders;
        if (begin == end) return;
        GlobalTensor<uint16_t> expert;
        GlobalTensor<int32_t> destinations;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
        destinations.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route));
        auto table = ub_[txLanes * packetBytes].ReinterpretCast<int32_t>();
        for (uint32_t lane = 0; lane < txLanes; ++lane) SetFlag<HardEvent::MTE3_MTE2>(lane);
        constexpr uint32_t tileRows = prefetch ? Pair8Layout::tileRows : Pair8Layout::SendTileRows(kWaves);
        static_assert(txLanes * packetBytes + 12U * tileRows + (tileRows / 32U) * maskClasses * 32U <= bankScratch);
        const uint32_t activeClasses = schedule_.waves ? schedule_.waves - 1U : 0U;
        const uint32_t groupKey = rank_ / 8U;
        auto bandMasks = ub_[txLanes * packetBytes + 12U * tileRows].ReinterpretCast<uint32_t>();
        for (uint32_t tile = begin; tile < end; tile += tileRows) {
            const uint32_t n = end - tile < tileRows ? end - tile : tileRows;
            if (tile != begin) {
                UbxTransport::Sync<HardEvent::S_MTE2>(7);
            }
            DataCopyPad(table, destinations[3 * tile], {1U, n * 12, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            if (schedule_.waves && n > 1U) {
                const uint32_t pivot = activeClasses ? 0U : (((core + 3U * rank_) & 7U) * (n < 32U ? n : 32U)) >> 3U;
                UbxTransport::Sync<HardEvent::MTE2_V>(7);
                SendRowMasks(reinterpret_cast<__ubuf__ uint32_t*>(bandMasks.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, groupKey, activeClasses);
                UbxTransport::Sync<HardEvent::V_S>(7);
                uint32_t sent = tile - begin;
                const uint32_t parts = (n + 31U) / 32U;
                for (uint32_t band = 0; band < activeClasses; ++band) {
                    for (uint32_t part = 0; part < parts; ++part)
                        IssueBandPart<prefetch>(bandMasks, table, expert, band, part, tile, pivot, sent);
                }
                for (uint32_t part = 0; part < parts; ++part)
                    IssueBandPart<prefetch, true>(bandMasks, table, expert, activeClasses, part, tile, pivot, sent, true);
                for (uint32_t part = 0; part < parts; ++part)
                    IssueBandPart<prefetch, true>(bandMasks, table, expert, activeClasses + 1U, part, tile, pivot, sent, false);
                continue;
            }
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
            for (uint32_t i = 0; i < n; ++i) {
                IssueExpertRow<prefetch>(table, expert, i, tile + i, (tile + i - begin) & txMask);
            }
        }
        if constexpr (prefetch) {
            if (hasPending_) PutPending();
            hasPending_ = false;
        }
        for (uint32_t lane = 0; lane < txLanes; ++lane) WaitFlag<HardEvent::MTE3_MTE2>(lane);
    }

    __aicore__ inline uint64_t CompactOffset(uint32_t row) const
    {
        return base_ + uint64_t(row) * wire;
    }

    __aicore__ inline void Receive(uint32_t worker, uint32_t ownBs, uint32_t peerBs, uint32_t planPitch)
    {
        const bool relayOnly = worker < schedule_.relays;
        const uint32_t bs = relayOnly ? peerBs : ownBs;
        if (!relayOnly) worker -= schedule_.relays;
        if (worker >= bs) return;
        Duplicate(ub_[zeros].ReinterpretCast<float>(), 0.0f, fragments * 8);
        UbxTransport::Sync<HardEvent::V_MTE3>(7);
        UbxTransport::Sync<HardEvent::V_MTE2>(7);
#ifdef DEEPEP_PAIR8_URMA_STRIPE
        if (schedule_.stripe && relayOnly && worker % 4U == 0U) ReceiveIndependent<true, true>(worker, bs, planPitch);
        else
#endif
        if (relayOnly) ReceiveIndependent<true>(worker, bs, planPitch);
        else ReceiveIndependent<false>(worker, bs, planPitch);
        queue_.Drain();
    }

    // Four resident contexts share one worker; each token keeps its own accumulator for its lifetime.
    template <bool relayOnly, bool stripeWriter = false>
    __aicore__ inline void ReceiveIndependent(uint32_t worker, uint32_t bs, uint32_t planPitch)
    {
        // The split keeps both roles within 32 plans per worker, including
        // an eight-worker role paired with a much longer rank.
        static_assert(flags - meta >= 32U * 64U);
        const uint32_t workers = relayOnly ? schedule_.relays : 32U - schedule_.relays;
        const uint16_t count = uint16_t(1U + (bs - 1U - worker) / workers);
        const DataCopyParams stride{count, 2U, uint16_t((workers - 1U) * 2U), 0U};
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        DataCopy(ub_[meta].ReinterpretCast<int32_t>(), plans_[(worker + (relayOnly ? planPitch : 0U)) * 16U], stride);
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
        Context ctx[4];
        for (uint32_t c = 0; c < 4; ++c)
            ctx[c] = {worker + c * workers, 0U, c, false, true};
        bool pending;
        do {
            pending = false;
            for (uint32_t c = 0; c < 4; ++c) {
                constexpr bool relay = relayOnly;
                auto& x = ctx[c];
                if (x.token >= bs) continue;
                // Each context advances independently. Retrying an incomplete
                // token must keep the same cached plan even if its peers finish.
                const uint32_t offset = x.planIndex * 64U;
                if (x.done) {
                    auto record = ub_[meta + offset].ReinterpretCast<int32_t>();
                    Duplicate(ub_[c*hidden*4].ReinterpretCast<float>(), 0.0f, hidden);
                    PipeBarrier<PIPE_V>();
                    const uint32_t masks = record.ReinterpretCast<uint32_t>().GetValue(0);
                    x.remaining = relay ? masks >> 8U : masks & 255U;
                    x.needPartial = !relay && (masks >> 8U) != 0;
                    x.done = relay && !x.remaining;
                }
                if (!x.done) Advance<stripeWriter>(x, c, relay, offset);
                if (x.done) {
                    x.token += 4U * workers;
                    x.planIndex += 4U;
                }
                pending |= x.token < bs;
            }
        } while (pending);
    }

    // One strided transfer snapshots all marker words for the consecutive rows.
    __aicore__ inline void Probe(GM_ADDR start, uint32_t blocks)
    {
        // Scalar consumed the old escape bitmaps before the snapshot is reused.
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        DataCopy(ub_[flags], UbxTransport::Tensor(start + PayloadProbe::witness, true),
                 {uint16_t(blocks), 1U, 15U, 0U});
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        Pair8Reduce::ReadyRows(reinterpret_cast<__ubuf__ uint32_t*>(ub_[compare].GetPhyAddr()),
                               reinterpret_cast<__ubuf__ uint32_t*>(ub_[flags].GetPhyAddr()), blocks / fragments);
        UbxTransport::Sync<HardEvent::V_S>(7);
    }
    // Final workers have no outgoing relay packet. Use that space for a
    // second probe without overwriting the DIRECT recovery records.
    static constexpr uint32_t partialReady = compare + 32U;
    static_assert(frame + fragments * 32U <= outputScratch && partialReady + 32U <= bankScratch);

    __aicore__ inline void StartSubtotal(uint32_t token)
    {
        auto src = Address(rank_, (partialRow + token) * wire);
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        DataCopy(ub_[frame], UbxTransport::Tensor(src + PayloadProbe::witness, true),
                 {uint16_t(fragments), 1U, 15U, 0U});
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        Pair8Reduce::ReadyRows(reinterpret_cast<__ubuf__ uint32_t*>(ub_[partialReady].GetPhyAddr()),
                               reinterpret_cast<__ubuf__ uint32_t*>(ub_[frame].GetPhyAddr()), 1U);
        SetFlag<HardEvent::V_S>(6);
    }

    template <uint32_t snapshot = flags>
    __aicore__ inline uint32_t Load(GM_ADDR addr, uint32_t snapshotRow = 0)
    {
        const uint32_t lane = queue_.Acquire();
        auto input = ub_[inputs + lane*hidden*2].ReinterpretCast<uint16_t>();
        PayloadProbe::Load(input, UbxTransport::Tensor(addr, true), ub_[snapshot].ReinterpretCast<float>(),
                                snapshotRow, ub_[zeros].ReinterpretCast<float>());
        queue_.Loaded(lane);
        return lane;
    }
    __aicore__ inline void AddRow(uint32_t c, uint32_t lane, float w)
    {
        queue_.WaitLoaded(lane);
        WeightedAdd(reinterpret_cast<__ubuf__ float*>(ub_[c*hidden*4].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[inputs+lane*hidden*2].GetPhyAddr()), w);
        PipeBarrier<PIPE_V>();
        queue_.Release(lane);
    }

    template <bool stripeWriter>
    __aicore__ inline void Advance(Context& x, uint32_t c, bool relay, uint32_t offset)
    {
        auto info = ub_[meta + offset];
        GM_ADDR start = Address(rank_, ((relay ? relayRow : 0U)+x.token*slots)*wire);
        if (x.remaining) {
            // Only the first..last outstanding slots can participate. Escape
            // records use window-relative snapshot rows, weights use original k.
            const uint32_t firstRow = __builtin_ctz(x.remaining);
            const uint32_t window = x.remaining;
            const uint32_t rowCount = 32U - __builtin_clz(window) - firstRow;
            Probe(start + firstRow*wire, rowCount * fragments);
            const uint32_t ready = ub_[compare].ReinterpretCast<uint32_t>().GetValue(0) << firstRow;
            const uint32_t missing = x.remaining & ~ready;
            uint32_t prefix = missing ? x.remaining & ((missing & (0U - missing)) - 1U) : x.remaining;
            x.remaining ^= prefix;
            // Probe while consuming the last ready DIRECT prefix. Accumulate
            // the subtotal last to preserve the original FP32 addition order.
            if (!x.remaining && x.needPartial) StartSubtotal(x.token);
            auto weights = info[32].ReinterpretCast<float>();
            while (prefix) {
                const uint32_t a = __builtin_ctz(prefix);
                prefix &= prefix - 1U;
                const uint32_t al = Load(start + a*wire, a - firstRow);
                if (!prefix) {
                    AddRow(c, al, weights.GetValue(a));
                    break;
                }
                const uint32_t b = __builtin_ctz(prefix);
                prefix &= prefix - 1U;
                const uint32_t bl = Load(start + b*wire, b - firstRow);
                queue_.WaitLoaded(al);
                queue_.WaitLoaded(bl);
                Pair8Reduce::AddTwo(reinterpret_cast<__ubuf__ float*>(ub_[c*hidden*4].GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[inputs+al*hidden*2].GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[inputs+bl*hidden*2].GetPhyAddr()),
                                    weights.GetValue(a), weights.GetValue(b));
                PipeBarrier<PIPE_V>();
                queue_.Release(al);
                queue_.Release(bl);
            }
            if (x.remaining) return;
        } else if (x.needPartial) {
            StartSubtotal(x.token);
        }
        if (x.needPartial) {
            WaitFlag<HardEvent::V_S>(6);
            if (!(ub_[partialReady].ReinterpretCast<uint32_t>().GetValue(0) & 1U)) return;
            auto partial = Address(rank_, (partialRow + x.token) * wire);
            AddRow(c, Load<frame>(partial), 1.0f);
        }

        auto sum = ub_[c*hidden*4].ReinterpretCast<float>();
        auto out = ub_[frame].ReinterpretCast<Pair8Reduce::Element>();
        UbxTransport::Sync<HardEvent::MTE3_V>(7);
        if (relay) {
            Cast(out, sum, RoundMode::CAST_RINT, hidden);
            PipeBarrier<PIPE_V>();
#ifdef DEEPEP_PAIR8_URMA_STRIPE
            if constexpr (stripeWriter) writer_.Put(CompactOffset(partialRow + x.token), ub_[frame]);
            else
#endif
            PayloadProbe::Put(args_, rank_^8U, CompactOffset(partialRow+x.token), ub_[frame]);
        } else {
            out = ub_[outputScratch].ReinterpretCast<Pair8Reduce::Element>();
            Cast(out, sum, RoundMode::CAST_RINT, hidden);
            UbxTransport::Sync<HardEvent::V_MTE3>(7);
            DataCopy(output_[uint64_t(x.token) * rowHidden + column_], out.ReinterpretCast<uint16_t>(), ValidWidth());
        }
        x.done = true;
    }
#ifdef DEEPEP_PAIR8_URMA_STRIPE
    UrmaPayload::Writer writer_;
#endif
    const __gm__ UbxDispatch::CommArgs* args_;
    Pair8Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    GlobalTensor<int32_t> plans_;
    GlobalTensor<uint16_t> output_;
    uint64_t base_;
    uint32_t rank_, column_;
};
}
