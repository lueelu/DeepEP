// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <ubx/kernels/combine_payload_probe.h>
#include <ubx/kernels/combine_ep16_reduce.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>

namespace UbxCombine::Ep16 {
using namespace AscendC;
constexpr uint32_t rowHidden = DEEPEP_EP16_ROW_HIDDEN, hidden = PayloadProbe::tileWidth;
// The plan ABI always has eight physical slots. Only TopK can be live.
constexpr uint32_t slots = Ep16Layout::slots, topK = DEEPEP_EP16_TOPK;
constexpr uint32_t packetBytes = Ep16Layout::PacketBytes(hidden);
static_assert(topK >= 1U && topK <= slots);
static_assert(rowHidden > 0 && rowHidden <= 8192 && rowHidden % 32U == 0);
constexpr uint32_t senders = 24, receivers = 32;
static_assert(senders + receivers == 56);

constexpr uint32_t maxTokens = deep_ep::kEp16MaxTokens, fragments = PayloadProbe::blocksPerSlot, wire = PayloadProbe::stride;
constexpr uint32_t relayRow = maxTokens * slots, partialRow = 2 * relayRow;
// Two input slots alternate while the prior row is consumed by the vector pipe.
__simd_vf__ inline void WeightedAdd(__ubuf__ float* dst, __ubuf__ Ep16Reduce::Element* src, float weight)
{
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < hidden / 64; ++i) {
        Ep16Reduce::VectorElement packed;
        vector_float x, sum, product, result;
        asc_loadalign_unpack(packed, src + 64U*i);
        Ep16Reduce::ToFloat(x, packed, mask);
        asc_loadalign(sum, dst + 64U*i);
        asc_mul_scalar(product, x, weight, mask);
        asc_add(result, sum, product, mask);
        asc_storealign(dst + 64U*i, result, mask);
    }
}

// Compact rows need only two masks. Emit members before DIRECT rows.
__simd_vf__ inline void ClassifyRows(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes,
                                     uint32_t n, uint32_t group)
{
    vector_int32_t lane = asc_arange(0);
    uint32_t one = 1U;
    const auto first = asc_update_mask_b32(one);
    for (uint16_t block = 0; block < (n + 31U) / 32U; ++block) {
        uint32_t count = n - 32U * block;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t indices, ownerGroup, ones, bits, zeros, selected, sum;
        asc_mul_scalar(indices, reinterpret_cast<vector_uint32_t&>(lane), 3U, live);
        auto owner = asc_gather(routes + 96U * block, indices, live);
        asc_shiftright_scalar(ownerGroup, owner, int16_t(3), live);
        const auto direct = asc_eq_scalar(ownerGroup, group, live);
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        asc_select(selected, zeros, bits, direct);
        asc_reduce_sum(sum, selected, live);
        asc_storealign(out + 16U * block, sum, first);
        asc_select(selected, bits, zeros, direct);
        asc_reduce_sum(sum, selected, live);
        asc_storealign(out + 16U * block + 8U, sum, first);
    }
}

class CompactExchange {
    // Senders reuse the receiver arena. Four outstanding stores may
    // target different peers without changing row or notification order.
    static constexpr uint32_t txLanes = Ep16Layout::txLanes;
    static constexpr uint32_t txMask = txLanes - 1U;
    static_assert(txLanes >= 2U && (txLanes & txMask) == 0U && txLanes <= 4U);
    // Four independent accumulators, two payloads, one TX frame, four private
    // metadata frames, and one shared probe. All offsets are 32-byte aligned.
    static constexpr uint32_t inputs = 4 * hidden * 4;
    static constexpr uint32_t frame = inputs + 2 * hidden * 2;
    static constexpr uint32_t outputScratch = frame + packetBytes;
    static constexpr uint32_t meta = outputScratch + hidden * 2;
    static constexpr uint32_t flags = meta + 4 * 512;
    static constexpr uint32_t compare = flags + topK * fragments * 32;
    static constexpr uint32_t zeros = compare + 256;
    // ReadyRows writes one word at compare. Reserve a separate aligned
    // line in its padding for a compact-only launch on a smaller UB.
    static constexpr uint32_t bankScratch = zeros - 32U;
    static_assert(bankScratch >= compare + 32U);
    static constexpr uint32_t arena = Ep16Layout::CompactBytes(hidden, topK);
    static_assert(zeros + fragments * 32 <= arena);
    static_assert(arena <= 128 * 1024);
    struct Context {
        uint32_t token, remaining, planIndex;
        bool needPartial, done;
    };
public:
    static constexpr uint32_t stateOffset = bankScratch;
    __aicore__ inline void Run(const __gm__ UbxDispatch::CommArgs* args, GM_ADDR expert, GM_ADDR destinations,
                               GM_ADDR plan, GM_ADDR output, uint32_t own, uint32_t peer, uint32_t high,
                               uint32_t rows, uint32_t pitch, uint32_t bank)
    {
        rank_ = args->rank;
        args_ = args;
        const uint32_t core = GetBlockIdx();
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, arena);
        plans_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
        if (own) output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
        for (uint32_t i = 0; i < Ep16Layout::Tiles(rowHidden); ++i) {
            column_ = i * hidden;
            base_ = Ep16Layout::BankOffset(bank) + i * deep_ep::kPair8ShapeStripe;
            if (core < senders) Send(core, expert, destinations, rows, high);
            else Receive(core - senders, own, peer, pitch);
            PipeBarrier<PIPE_ALL>();
        }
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
    template <bool classified>
    __aicore__ inline void SendRow(LocalTensor<int32_t>& table, GlobalTensor<uint16_t>& expert,
                                   uint32_t index, uint32_t tile, uint32_t issued, uint32_t total, bool member = false)
    {
        const uint32_t owner = table.GetValue(3U * index);
        const uint32_t token = table.GetValue(3U * index + 1U), k = table.GetValue(3U * index + 2U);
        const bool relay = classified ? member : owner / 8U != rank_ / 8U;
        const uint32_t row = (relay ? relayRow : 0U) + token * slots + k;
        const uint32_t lane = issued & txMask;
        if (issued >= txLanes) WaitFlag<HardEvent::MTE3_MTE2>(lane);
        PayloadProbe::CopyAndPut(args_, relay ? owner ^ 8U : owner, CompactOffset(row),
                                 ub_[lane * packetBytes], expert[uint64_t(tile + index) * rowHidden + column_],
                                 lane, ValidWidth());
        if (issued + txLanes < total) SetFlag<HardEvent::MTE3_MTE2>(lane);
    }

    __aicore__ inline void Send(uint32_t core, GM_ADDR input, GM_ADDR route, uint32_t rows, uint32_t high)
    {
        const uint32_t begin = core * rows / senders, end = (core + 1U) * rows / senders;
        if (begin == end) return;
        GlobalTensor<uint16_t> expert;
        GlobalTensor<int32_t> destinations;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
        destinations.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route));
        constexpr uint32_t tileRows = Ep16Layout::tileRows;
        static_assert(txLanes * packetBytes + 14U * tileRows <= bankScratch);
        auto table = ub_[txLanes * packetBytes].ReinterpretCast<int32_t>();
        auto masks = ub_[txLanes * packetBytes + 12U * tileRows].ReinterpretCast<uint32_t>();
        for (uint32_t tile = begin; tile < end; tile += tileRows) {
            const uint32_t n = end - tile < tileRows ? end - tile : tileRows;
            if (tile != begin) UbxTransport::Sync<HardEvent::S_MTE2>(7);
            DataCopyPad(table, destinations[3U * tile], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            uint32_t sent = tile - begin;
            if (high <= 1U || n == 1U) {
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
                for (uint32_t i = 0; i < n; ++i) {
                    SendRow<false>(table, expert, i, tile, sent++, end - begin);
                }
                continue;
            }

            // Stagger simultaneous sends without changing destinations.
            const uint32_t pivot = (((core + 3U * rank_) & 7U) * (n < 32U ? n : 32U)) >> 3U;
            UbxTransport::Sync<HardEvent::MTE2_V>(7);
            ClassifyRows(reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, rank_ / 8U);
            UbxTransport::Sync<HardEvent::V_S>(7);
            for (uint32_t kind = 0; kind < 2U; ++kind) {
                for (uint32_t block = 0; block < (n + 31U) / 32U; ++block) {
                    uint32_t bits = masks.GetValue((2U * block + kind) * 8U);
                    bits = (bits >> pivot) | (bits << ((0U - pivot) & 31U));
                    while (bits) {
                        const uint32_t i = block * 32U + ((__builtin_ctz(bits) + pivot) & 31U);
                        bits &= bits - 1U;
                        SendRow<true>(table, expert, i, tile, sent++, end - begin, kind == 0U);
                    }
                }
            }
        }
    }

    __aicore__ inline uint64_t CompactOffset(uint32_t row) const
    {
        return base_ + uint64_t(row) * wire;
    }

    __aicore__ inline void Receive(uint32_t worker, uint32_t ownBs, uint32_t peerBs, uint32_t planPitch)
    {
        const bool relayOnly = worker < receivers / 2U;
        const uint32_t bs = relayOnly ? peerBs : ownBs;
        if (!relayOnly) worker -= receivers / 2U;
        if (worker >= bs) return;
        Duplicate(ub_[zeros].ReinterpretCast<float>(), 0.0f, fragments * 8);
        UbxTransport::Sync<HardEvent::V_MTE3>(7);
        wroteOutput_ = false;
        if (relayOnly) ReceiveIndependent<true>(worker, bs, planPitch);
        else ReceiveIndependent<false>(worker, bs, planPitch);
        queue_.Drain();
    }

    // Four resident contexts share one worker; each token keeps its own accumulator for its lifetime.
    template <bool relay>
    __aicore__ inline void ReceiveIndependent(uint32_t worker, uint32_t bs, uint32_t planPitch)
    {
        constexpr uint32_t workers = receivers / 2U;
        static_assert(flags - meta >= (maxTokens / workers) * 64U);
        const uint16_t count = uint16_t(1U + (bs - 1U - worker) / workers);
        const DataCopyParams stride{count, 2U, uint16_t((workers - 1U) * 2U), 0U};
        DataCopy(ub_[meta].ReinterpretCast<int32_t>(), plans_[(worker + (relay ? planPitch : 0U)) * 16U], stride);
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
        Context ctx[4];
        for (uint32_t c = 0; c < 4; ++c)
            ctx[c] = {worker + c * workers, 0U, c, false, true};
        bool pending;
        do {
            pending = false;
            for (uint32_t c = 0; c < 4; ++c) {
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
                if (!x.done) Advance(x, c, relay, offset);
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
        Ep16Reduce::ReadyRows(reinterpret_cast<__ubuf__ uint32_t*>(ub_[compare].GetPhyAddr()),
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
        Ep16Reduce::ReadyRows(reinterpret_cast<__ubuf__ uint32_t*>(ub_[partialReady].GetPhyAddr()),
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
                    reinterpret_cast<__ubuf__ Ep16Reduce::Element*>(ub_[inputs+lane*hidden*2].GetPhyAddr()), w);
        PipeBarrier<PIPE_V>();
        queue_.Release(lane);
    }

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
                Ep16Reduce::AddTwo(reinterpret_cast<__ubuf__ float*>(ub_[c*hidden*4].GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ Ep16Reduce::Element*>(ub_[inputs+al*hidden*2].GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ Ep16Reduce::Element*>(ub_[inputs+bl*hidden*2].GetPhyAddr()),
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
        auto out = ub_[frame].ReinterpretCast<Ep16Reduce::Element>();
        // The first result has no preceding store to drain.
        if (wroteOutput_) UbxTransport::Sync<HardEvent::MTE3_V>(7);
        wroteOutput_ = true;
        if (relay) {
            Cast(out, sum, RoundMode::CAST_RINT, hidden);
            PipeBarrier<PIPE_V>();
            PayloadProbe::Put(args_, rank_^8U, CompactOffset(partialRow+x.token), ub_[frame]);
        } else {
            out = ub_[outputScratch].ReinterpretCast<Ep16Reduce::Element>();
            Cast(out, sum, RoundMode::CAST_RINT, hidden);
            UbxTransport::Sync<HardEvent::V_MTE3>(7);
            DataCopy(output_[uint64_t(x.token) * rowHidden + column_], out.ReinterpretCast<uint16_t>(), ValidWidth());
        }
        x.done = true;
    }
    const __gm__ UbxDispatch::CommArgs* args_;
    Ep16Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    GlobalTensor<int32_t> plans_;
    GlobalTensor<uint16_t> output_;
    uint64_t base_;
    uint32_t rank_, column_;
    bool wroteOutput_;
};
}  // namespace UbxCombine::Ep16
